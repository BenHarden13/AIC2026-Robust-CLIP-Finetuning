"""Keep dense rolling-window epoch checkpoints without keeping full models in RAM."""
import collections
import hashlib
import json
import os
from pathlib import Path
import torch


class RollingEpochSaver:
    def __init__(self, net, args, directory, start=12, window=6, every=100):
        self.net, self.args = net, args
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.start, self.every = int(start), int(every)
        self.history = collections.deque(maxlen=int(window))
        self.total, self.count = {}, 0
        self.records = []

    @torch.no_grad()
    def observe(self, batch_index):
        if batch_index % self.every:
            return
        for name, parameter in self.net.named_parameters():
            if parameter.requires_grad:
                value = parameter.detach().float()
                if name in self.total:
                    self.total[name].add_(value)
                else:
                    self.total[name] = value.clone()
        self.count += 1

    @torch.no_grad()
    def finish_epoch(self, epoch):
        if self.count == 0:
            raise RuntimeError('No dense snapshots collected in epoch')
        totals = {k: v.cpu() for k, v in self.total.items()}
        self.history.append((int(epoch), totals, self.count))
        self.total, self.count = {}, 0
        if epoch < self.start:
            return None
        state = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        count = sum(row[2] for row in self.history)
        for name in totals:
            accumulator = torch.zeros_like(totals[name])
            for _, values, _ in self.history:
                accumulator.add_(values[name])
            state[name] = (accumulator / count).to(state[name].dtype)
        tag = self.args.tag + '-ep' + str(epoch)
        output = self.directory / (tag + '.pt')
        payload = {'model_swad': state, 'args': vars(self.args), 'epoch': int(epoch),
                   'full_data': True, 'epoch_selection': {'type': 'dense_rolling6',
                   'epochs': [row[0] for row in self.history], 'snapshots': count}}
        temporary = output.with_suffix('.pt.tmp')
        torch.save(payload, temporary)
        os.replace(temporary, output)
        record = {'tag': tag, 'epoch': int(epoch), 'path': str(output), 'weights': 'model_swad',
                  'averaged_epochs': [row[0] for row in self.history], 'snapshots': count,
                  'bytes': output.stat().st_size}
        self.records.append(record)
        index = self.directory / (self.args.tag + '-epoch-index.json')
        tmp_index = index.with_suffix('.json.tmp')
        tmp_index.write_text(json.dumps({'training_tag': self.args.tag, 'checkpoints': self.records}, indent=2))
        os.replace(tmp_index, index)
        print('EPOCH_CANDIDATE_READY', json.dumps(record), flush=True)
        return record
