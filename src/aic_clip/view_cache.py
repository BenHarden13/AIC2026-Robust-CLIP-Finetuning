"""Use original fusion order with verified duplicate reuse and atomic view caches."""
import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

from .cache_identity import dataset_identity, digest, file_digest


def canonical_view(name, crop_size, allow_alias):
    if not allow_alias:
        return {'view': name, 'crop_size': crop_size}
    match = re.fullmatch(r'(center|fivecrop)(\d+)(f?)#(?:c(\d)|0)', name)
    if not match:
        raise ValueError('Unrecognized reviewed view geometry')
    mode, short, flipped, index = match.groups()
    short = int(short)
    region = 'center' if mode == 'center' or index == '4' else 'corner' + index
    if short == crop_size:
        region = 'full'
    return {'short': short, 'crop_size': crop_size, 'region': region, 'flip': bool(flipped)}


def validate_result(result, count, kind):
    tensors = result if kind == 'logits' else (result,)
    if kind == 'logits' and len(tensors) != 3:
        raise ValueError('Invalid logits cache structure')
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or len(tensor) != count:
            raise ValueError('Cache row mismatch')
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError('Nonfinite cache tensor')


class ViewCache:
    def __init__(self, module, repo, directory, proof_path, archive):
        self.module, self.repo, self.directory = module, Path(repo), Path(directory)
        self.dataset = dataset_identity(archive)
        proof = json.loads(Path(proof_path).read_text(encoding='utf-8'))
        pkg_dir = self.repo / 'src' / 'aic_clip'
        if not pkg_dir.exists():
            pkg_dir = self.repo / 'lab'
        self.code = {p.name: file_digest(p) for p in pkg_dir.glob('*.py')}
        self.allow_alias = (proof['directory_sha256'] == self.dataset['directory_sha256']
                            and proof['image_count'] == self.dataset['image_count']
                            and proof['all_dimensions'] == [500, 500]
                            and proof['predict_sha256'] == self.code['predict.py'])
        self.identity, self.namespace = None, None
        self.transforms, self.memory, self.records = {}, collections.OrderedDict(), []
        self.names, self.stats = None, {'computed_logits': 0, 'cache_hits': 0}
        self.original_logits = module.logits_for
        self.original_zoom = module.zoom_probs
        self.original_views = module.views_from_spec
        self.original_load = module.load_net
        self.original_export = module.export_submission

    def install(self):
        self.module.logits_for = self.logits_for
        self.module.zoom_probs = self.zoom_probs
        self.module.views_from_spec = self.views_from_spec
        self.module.load_net = self.load_net
        self.module.export_submission = self.export_submission

    def load_net(self, ckpt, device, use_ema=True, alpha=1., lora_alpha_mode='legacy'):
        result = self.original_load(ckpt, device, use_ema, alpha, lora_alpha_mode)
        requested = os.environ.get('REP_WEIGHT_KEY')
        if requested and result[2] != requested:
            raise ValueError('Requested checkpoint branch was not selected')
        self.identity = {'checkpoint_sha256': file_digest(ckpt), 'branch': result[2],
                         'alpha': alpha, 'lora_alpha_mode': lora_alpha_mode,
                         'source': self.code, 'dataset': self.dataset,
                         'torch': str(torch.__version__), 'wrapper_sha256': file_digest(__file__)}
        self.namespace = self.directory / digest(self.identity)
        self.namespace.mkdir(parents=True, exist_ok=True)
        print('CACHE_NAMESPACE', self.namespace, 'verified_square_alias', self.allow_alias, flush=True)
        return result

    def views_from_spec(self, spec, res_base=224):
        views = self.original_views(spec, res_base)
        for name, transform, crop, flip in views:
            key = (id(transform), crop, flip)
            self.transforms[key] = (name, canonical_view(name, res_base, self.allow_alias))
        return views

    def _remember(self, key, value):
        self.memory[key] = value
        self.memory.move_to_end(key)
        while len(self.memory) > 2:
            self.memory.popitem(last=False)

    def _obtain(self, key, names, kind, compute):
        if self.namespace is None:
            raise RuntimeError('Cache model identity not initialized')
        identity = digest({'key': key, 'names': list(names), 'kind': kind})
        target = self.namespace / (identity + '.pt')
        if identity in self.memory:
            self.stats['cache_hits'] += 1
            return self.memory[identity], target.name, 'memory'
        if target.exists():
            pack = torch.load(target, map_location='cpu', weights_only=True)
            if pack['identity'] != identity:
                raise ValueError('Cache identity mismatch')
            result = pack['result']
            origin = 'disk'
            self.stats['cache_hits'] += 1
        else:
            result = compute()
            validate_result(result, len(names), kind)
            temporary = target.with_suffix('.partial-' + str(os.getpid()))
            torch.save({'identity': identity, 'result': result, 'kind': kind}, temporary)
            os.replace(temporary, target)
            origin = 'computed'
            if kind == 'logits':
                self.stats['computed_logits'] += 1
        validate_result(result, len(names), kind)
        self._remember(identity, result)
        return result, target.name, origin

    def _record(self, names, record):
        if self.names is None:
            self.names = list(names)
            (self.namespace / 'manifest.json').write_text(
                json.dumps({'identity': self.identity, 'names': self.names,
                            'verified_square_alias': self.allow_alias}), encoding='utf-8')
        elif self.names != list(names):
            raise ValueError('Mixed query identities in one prediction run')
        self.records.append(record)
        (self.namespace / 'view_index.json').write_text(json.dumps(self.records, indent=2), encoding='utf-8')

    def logits_for(self, net, names, transform, device, batch=128, workers=8,
                   use_cache=True, crop_index=None, flip=False, is_test=False):
        transform_key = (id(transform), crop_index, flip)
        if not is_test or transform_key not in self.transforms:
            return self.original_logits(net, names, transform, device, batch, workers,
                                        use_cache, crop_index, flip, is_test)
        name, geometry = self.transforms[transform_key]
        key = {'geometry': geometry, 'batch': batch}
        start = time.monotonic()
        result, file, origin = self._obtain(
            key, names, 'logits',
            lambda: self.original_logits(net, names, transform, device, batch, workers,
                                         use_cache, crop_index, flip, is_test))
        self._record(names, {'kind': 'logits', 'view': name, 'file': file, 'geometry': geometry})
        print('VIEW_CACHE', name, origin, 'seconds', round(time.monotonic() - start, 2), flush=True)
        return result

    def zoom_probs(self, net, names, res, zoom, device, batch=64, workers=4,
                   is_test=False, use_cache=True):
        if not is_test:
            return self.original_zoom(net, names, res, zoom, device, batch, workers, is_test, use_cache)
        key = {'zoom': zoom, 'res': res, 'batch': batch}
        result, file, origin = self._obtain(
            key, names, 'zoom',
            lambda: self.original_zoom(net, names, res, zoom, device, batch, workers, is_test, use_cache))
        self._record(names, {'kind': 'zoom', 'view': 'zoom', 'file': file, 'zoom': zoom, 'res': res})
        print('ZOOM_CACHE', origin, flush=True)
        return result

    def export_submission(self, names, pred_idx, out_dir, meta=None):
        meta = dict(meta or {})
        meta.update(cache_namespace=str(self.namespace), view_cache_stats=self.stats,
                    verified_square_alias=self.allow_alias)
        return self.original_export(names, pred_idx, out_dir, meta)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--geometry-proof', type=Path, required=True)
    args, remaining = parser.parse_known_args()
    archive = os.environ.get('REP_TEST_ZIP')
    if not archive:
        raise SystemExit('Set the current-stage REP_TEST_ZIP explicitly')
    sys.path.insert(0, str(args.repo / 'src'))
    from aic_clip import predict
    torch.set_num_threads(4)
    cache = ViewCache(predict, args.repo, args.cache, args.geometry_proof, archive)
    cache.install()
    sys.argv = [sys.argv[0], *remaining]
    predict.main()


if __name__ == '__main__':
    main()
