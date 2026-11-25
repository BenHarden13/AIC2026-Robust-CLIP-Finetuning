"""推理与后处理：多视图 TTA、均衡先验校正（logit adjustment）、出包校验。

  python -m lab.predict --ckpt artifacts/runs/<tag>.pt --views center224,flip224,fivecrop224 \
      --tau-sweep --val val_clean
  python -m lab.predict --ckpt ... --views ... --tau 0.3 --submit artifacts/submissions/xxx
"""
import argparse
import contextlib
import csv
import hashlib
import json
import os
import zipfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .clip_vit import MEAN, STD, sha256_file
from .data import TestSet, TrainSet, eval_transform, make_rows, n_classes_default, test_names
from .model import AdaptedCLIP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.environ.get("REP_REPORTS", os.path.join(ROOT, "reports", "repechage"))
NORM = T.Normalize(MEAN, STD)
def _ncls():
    """类别数从索引推导（各阶段不同：初赛/半决赛 500、复赛 750）。"""
    try:
        return n_classes_default()
    except Exception:
        return 750


N_CLASSES = _ncls()


def amp_ctx(device):
    """CPU 上不要构造 cuda autocast（Windows 下 CUDA_VISIBLE_DEVICES='' 仍会报
    Invalid device id）。"""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def views_from_spec(spec, res_base=224):
    """view 名 -> transform 列表。命名: {center|fivecrop}<short>[f]

    fivecrop = 四角 + 中心（torchvision FiveCrop 顺序即
    top-left, top-right, bottom-left, bottom-right, center），等价于队友方案里的
    「短边 <short>、四角与中心 <res_base>」。末尾加 f 表示再做水平翻转。
    """
    name = spec
    flip = name.endswith("f")
    if flip:
        name = name[:-1]
    for mode in ("fivecrop", "center"):
        if name.startswith(mode):
            short = int(name[len(mode):])
            break
    else:
        raise ValueError(f"无法解析视图 {spec}")
    pre = [T.Resize(short, interpolation=InterpolationMode.BICUBIC)]
    if mode == "center":
        return [(f"{spec}#0", T.Compose(pre + [T.CenterCrop(res_base), T.ToTensor(), NORM]),
                 None, flip)]

    return [(f"{spec}#c{i}",
             T.Compose(pre + [T.FiveCrop(res_base),
                              T.Lambda(lambda crops, index=i:
                                       NORM(T.ToTensor()(crops[index])))]),
             None, flip) for i in range(5)]


@torch.no_grad()
def logits_for(net, rows_or_names, transform, device, batch=128, workers=8,
               use_cache=True, crop_index=None, flip=False, is_test=False):
    if is_test:
        ds = TestSet(rows_or_names, transform)
    else:
        ds = TrainSet(rows_or_names, transform, use_cache)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    out, labels, feats = [], [], []
    for x, y in dl:
        if crop_index is not None:
            # collate 后形状是 (B, 5, 3, H, W)，crop 在 dim=1
            x = x[:, crop_index]
            assert x.dim() == 4, f"crop 选择后形状异常 {tuple(x.shape)}"
        if flip:
            x = torch.flip(x, dims=[3])
        x = x.to(device, non_blocking=True)
        with amp_ctx(device):
            f = net.forward_features(x)
            z = net.head(f)
        out.append(z.float().cpu())
        feats.append(F.normalize(f.float(), dim=-1).cpu())
        labels.append(y)
    return torch.cat(out), torch.cat(labels), torch.cat(feats)


@torch.no_grad()
def zoom_probs(net, rows_or_names, res, zoom, device, batch=64, workers=4,
               is_test=False, use_cache=True):
    """显著性引导的 zoom-in 视图概率（两遍前向，返回 softmax 概率）。

    第一遍按整图口径前向，取最后一块 ln_2 的输入里 patch token 的 L2 范数作显著性图；
    以最显著 patch 为中心裁出 `zoom` 比例的窗口，上采样回 res 再前向一次。
    实测（val_testlike，均衡口径，z=0.75 按 0.7/0.3 与整图融合）值 +0.3pp，
    且 Sinkhorn 之后仍有 +0.29pp；z=0.5 反而有害（视图本身只有 0.55）。
    """
    tf = eval_transform(res)
    ds = TestSet(rows_or_names, tf) if is_test else TrainSet(rows_or_names, tf, use_cache)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    tok = {}
    hk = net.visual.transformer[-1].ln_2.register_forward_hook(
        lambda m, i, o: tok.__setitem__("x", i[0].detach()))
    grid = res // 32
    s = int(res * zoom)
    half = s // 2
    out = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with amp_ctx(device):
            net(x)
        t = tok["x"][:, 1:]
        idx = t.float().norm(dim=-1).argmax(1)
        ry, rx = idx // grid, idx % grid
        cy = (ry * 32 + 16).clamp(half, res - s + half)
        cx = (rx * 32 + 16).clamp(half, res - s + half)
        y0, x0 = cy - half, cx - half
        xz = torch.stack([x[i, :, int(y0[i]):int(y0[i]) + s, int(x0[i]):int(x0[i]) + s]
                          for i in range(x.shape[0])])
        xz = F.interpolate(xz, size=(res, res), mode="bicubic", align_corners=False)
        with amp_ctx(device):
            zz = net(xz)
        out.append(zz.float().softmax(1).cpu())
    hk.remove()
    return torch.cat(out)


def load_net(ckpt, device, use_ema=True, alpha=1.0, lora_alpha_mode="legacy"):
    """加载 checkpoint；alpha<1 时做 WiSE-FT 式权重插值（与官方零样本权重混合）。

    - mode=lora：legacy 保持历史 A/B 同乘（增量 alpha**2）；residual 只缩放 B。
      两种模式均保留已解冻基座/LN；不是全部视觉权重的 WiSE-FT 插值。
    - mode=full：W = alpha*W1 + (1-alpha)*W0（对全部视觉参数）。
    - mode=adapter/vpt：基座本来就没动，插值是 no-op。
    """
    if lora_alpha_mode not in ("legacy", "residual"):
        raise ValueError(f"unknown lora_alpha_mode: {lora_alpha_mode}")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = payload["args"]
    # 必须与 train.build_model 用同一组结构参数：attn 池化 / layer_fuse / MLP-LoRA 都会
    # 引入额外权重，少了这些键就加载不了（曾导致最好的 attn checkpoint 出不了包）。
    net = AdaptedCLIP(classes=N_CLASSES, mode=a["mode"], layers=a["layers"],
                      bottleneck=a["bottleneck"], lora_rank=a["lora_rank"],
                      lora_alpha=a["lora_alpha"], lora_targets=tuple(a["lora_targets"].split(",")),
                      vpt_tokens=a["vpt_tokens"], head=a["head"],
                      pool=a.get("pool", "cls"), layer_fuse=a.get("layer_fuse", 0),
                      neck=a.get("neck", "none"),
                      layer_fuse_learn=a.get("layer_fuse_learn", False),
                      dora=a.get("dora", False),
                      head_scale=a.get("head_scale", 0.0),
                      lora_mlp=tuple(x for x in a.get("lora_mlp", "").split(",") if x),
                      tune_ln=a.get("tune_ln", False),
                      unfreeze_blocks=a.get("unfreeze_blocks", 0),
                      arc_s=a.get("arc_s", 30.0), arc_m=a.get("arc_m", 0.3),
                      arc_k=a.get("arc_k", 3), arc_type=a.get("arc_type", "cos"),
                      pool_queries=a.get("pool_queries", 1),
                      tune_proj=a.get("tune_proj", False))
    # 权重优先级：SWAD（密集累积）> SWA > EMA > 原始权重
    # REP_WEIGHT_KEY 可强制指定（用于在 val 上对比同一 ckpt 的不同权重平均）。
    _ov = os.environ.get("REP_WEIGHT_KEY", "")
    if _ov and _ov in payload:
        key = _ov
    elif "model_swad" in payload:
        key = "model_swad"
    elif "model_swa" in payload:
        key = "model_swa"
    elif use_ema and "model_ema" in payload:
        key = "model_ema"
    else:
        key = "model"
    net.load_state_dict(payload[key])
    if alpha != 1.0:
        if a["mode"] == "lora":
            with torch.no_grad():
                for n, p in net.visual.named_parameters():
                    if ".B_" in n or (lora_alpha_mode == "legacy" and ".A_" in n):
                        p.mul_(alpha)
        elif a["mode"] == "full":
            from .clip_vit import load_official_visual
            bsd = load_official_visual().state_dict()
            with torch.no_grad():
                for n, p in net.visual.named_parameters():
                    if n in bsd:
                        p.mul_(alpha).add_(bsd[n].to(p.dtype), alpha=1 - alpha)
    net.to(device)
    net.eval()
    return net, payload, key


def sinkhorn_balance(probs, iters=30, strength=1.0, eps=1e-8):
    """把预测的类别边缘拉向「每类 n/K」的均衡先验（官方测试集类别均衡，明文允许）。

    实测定律：它在**官方均衡测试集上值 +1.22**，但在长尾验证集上看起来是负的
    —— 判断与先验/后处理有关的改动必须用「均衡子集」口径。
    """
    P = probs.clone().float()
    n, K = P.shape
    target = n / K
    for _ in range(iters):
        col = P.sum(0, keepdim=True).clamp_min(eps)
        P = P * (target / col) ** strength
        P = P / P.sum(1, keepdim=True).clamp_min(eps)
    return P


def semantic_sinkhorn(probs, S, lam=0.0, iters=30, strength=1.0, eps=1e-8):
    """语义感知的均衡重标定：在均衡核里加入「语义距离」代价。

    lam=0 时**严格退化为普通 Sinkhorn**（可用来做无风险对照）。
    lam>0 时先把概率按语义代价重新加权：C[i,j] = 1 - (p_i · S)[j] 是该样本的预测分布
    到类 j 的期望语义距离（S 为 750×750 类相似度矩阵，由官方训练集特征自造），
    语义上远的类被压低、近的被抬起，再做「每类 n/K」的均衡归一。
    动机（OTMatch）：把鸟预测成另一只鸟的代价应小于预测成树。
    """
    P0 = probs.clone().float()
    if lam > 0:
        P0 = P0 * torch.exp(-lam * (1.0 - P0 @ S.to(P0.device).float()))
    return sinkhorn_balance(P0, iters, strength, eps)


def adjusted(logits, prior, tau):
    """logits + tau*log(prior)；tau=0 时恒等（交付的包一律 tau=0）。"""
    if tau and tau > 0 and prior is not None:
        return logits + tau * torch.log(prior.clamp_min(1e-12))[None, :]
    return logits


def export_submission(names, pred_idx, out_dir, meta=None):
    """写 pred_results.csv + submission.zip + verified.json 并逐项自检。

    格式：无表头、`文件名,四位类号`、行序 = 官方 test.zip 条目序。
    """
    os.makedirs(out_dir, exist_ok=True)
    assert len(names) == len(pred_idx), "预测数 != 测试图数"
    assert len({os.path.basename(n) for n in names}) == len(names), "测试文件名有重复"
    csv_path = os.path.join(out_dir, "pred_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows((os.path.basename(n), f"{int(p):04d}") for n, p in zip(names, pred_idx))
    zpath = os.path.join(out_dir, "submission.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="pred_results.csv")
    with zipfile.ZipFile(zpath) as zf:
        members = zf.namelist()
        assert members == ["pred_results.csv"], members
        assert zf.testzip() is None, "ZIP CRC 校验失败"
        rows = zf.read("pred_results.csv").decode("utf-8").replace("\r", "").split("\n")
    rows = [r for r in rows if r.strip()]
    assert len(rows) == len(names), f"CSV 行数 {len(rows)} != {len(names)}"
    got = [r.split(",")[0] for r in rows]
    assert got == [os.path.basename(n) for n in names], "CSV 行序与测试清单不一致"
    cls = [r.split(",")[1] for r in rows]
    assert all(len(c) == 4 and c.isdigit() and 0 <= int(c) < N_CLASSES for c in cls), "类号格式非法"
    info = {"rows": len(names), "zip_sha256": sha256_file(zpath),
            "csv_sha256": sha256_file(csv_path), "classes_used": len(set(cls)),
            "zip_members": members,
            "checks": "rows/order/member/CRC/class-format all passed"}
    info.update(meta or {})
    with open(os.path.join(out_dir, "verified.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    return info


def selftest():
    names = test_names()
    pred = [(i * 7) % N_CLASSES for i in range(len(names))]
    info = export_submission(names, pred, os.path.join(ROOT, "artifacts", "selftest-submit"),
                             {"selftest": True})
    print("selftest ok:", info["rows"], info["classes_used"], info["zip_sha256"][:16])


def retrieval_post(feats, Ftr, ytr, beta, n_cls, chunk=512):
    """Tip-Adapter 式检索读出：用训练集特征做 kNN，按相似度把训练标签聚成类别分数。

    feats: (n,d) 已 L2 归一化；Ftr: (m,d) 训练特征；ytr: (m,) 训练标签。
    A = softmax(beta * q·Ftr^T)，再把 A 按标签 scatter 到各类 -> (n, n_cls)。
    """
    dev = feats.device
    Fh, yh = Ftr.to(dev), ytr.to(dev).long()
    out = torch.empty(feats.shape[0], n_cls, dtype=torch.float32)
    for s0 in range(0, feats.shape[0], chunk):
        e0 = min(s0 + chunk, feats.shape[0])
        q = feats[s0:e0].float()
        A = (beta * (q @ Fh.float().t())).softmax(-1)
        pc = torch.zeros(e0 - s0, n_cls, device=dev)
        pc.scatter_add_(1, yh.unsqueeze(0).expand(e0 - s0, -1), A)
        out[s0:e0] = pc.cpu()
    return out


def query_expand(qfeat, Ftr, k=3, alpha=3.0, chunk=512):
    """α-QE：用 top-k 近邻特征做加权平均（权重 = 相似度^alpha），再重新归一化。"""
    dev = qfeat.device
    Fh = Ftr.to(dev).float()
    out = torch.empty_like(qfeat, dtype=torch.float32)
    for s0 in range(0, qfeat.shape[0], chunk):
        e0 = min(s0 + chunk, qfeat.shape[0])
        q = qfeat[s0:e0].float()
        sim = q @ Fh.t()
        v, idx = sim.topk(k, dim=1)
        w = v.clamp_min(0).pow(alpha)
        nb = Fh[idx]                                  # (c,k,d)
        out[s0:e0] = (nb * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-8)
    return F.normalize(out, dim=-1)


def build_cache(net, rows, res, device, batch, workers, path=None):
    """训练集特征缓存（L2 归一化）。命中 path 直接加载——这是导出耗时的大头，能复用就复用。"""
    if path and os.path.exists(path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        print(f"  retrieval cache: {os.path.basename(path)} n={d['F'].shape[0]}", flush=True)
        return d["F"], d["y"]
    tf = eval_transform(res=res)
    Fs, ys = [], []
    for s0 in range(0, len(rows), 20000):
        part = rows[s0:s0 + 20000]
        _, y, f = logits_for(net, part, tf, device, batch, workers)
        Fs.append(F.normalize(f.float(), dim=-1).half())
        ys.append(y)
    Ftr, ytr = torch.cat(Fs), torch.cat(ys)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"F": Ftr, "y": ytr}, path)
    print(f"  retrieval cache built: n={Ftr.shape[0]} dim={Ftr.shape[1]}", flush=True)
    return Ftr, ytr


def main():
    ap = argparse.ArgumentParser(description="CLIP ViT-B/32 微调权重 -> 测试集出包")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--view-fusion", default="logit", choices=["logit", "confwt"],
                    help="多视图融合：logit=均匀平均 logits（原行为）；confwt=按每视图每图置信度加权 softmax")
    ap.add_argument("--view-conf-pow", type=float, default=2.0, help="confwt 的置信度幂次")
    ap.add_argument("--views", default="center224")
    ap.add_argument("--res-base", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--val", default=None)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--val-rows", default=None)
    ap.add_argument("--exclude-val-file", default=None)
    ap.add_argument("--zoom-view", type=float, default=0.0,
                    help="显著性 zoom-in 视图的裁剪比例（0=关闭；val 上 0.75 最优，0.5 有害）")
    ap.add_argument("--zoom-weight", type=float, default=0.3,
                    help="zoom 视图与整图概率融合的权重")
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--tau-sweep", default=None)
    ap.add_argument("--taus", default=None)
    ap.add_argument("--uniform-prior", action="store_true")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lora-alpha-mode", choices=["legacy", "residual"], default="legacy",
                    help="legacy keeps historical alpha**2; residual scales LoRA delta by alpha")
    ap.add_argument("--alpha-sweep", default=None)
    ap.add_argument("--alphas", default=None)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--eval-jpeg-q", type=int, default=0)
    ap.add_argument("--train-set", default="train")
    ap.add_argument("--train-rows", default=None)
    ap.add_argument("--drop-rule-junk-train", action="store_true")
    ap.add_argument("--sinkhorn-iters", type=int, default=0)
    ap.add_argument("--sinkhorn-strength", type=float, default=1.0)
    for f in ("--retrieval-sweep", "--retrieval-auto"):
        ap.add_argument(f, action="store_true")
    ap.add_argument("--retrieval-betas", default="50")
    ap.add_argument("--retrieval-lams", default="0.25")
    ap.add_argument("--retrieval-taus", default="0")
    ap.add_argument("--retrieval-qviews", default="avg")
    ap.add_argument("--retrieval-res", type=int, default=0)
    ap.add_argument("--retrieval-exclude", default=None)
    ap.add_argument("--retrieval-cache", default=None)
    ap.add_argument("--retrieval-qe", type=int, default=0)
    ap.add_argument("--retrieval-qe-alpha", type=float, default=3.0)
    ap.add_argument("--retrieval-dbas", default="0")
    ap.add_argument("--retrieval-dedups", default="0.0")
    ap.add_argument("--report", default=None)
    ap.add_argument("--submit", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.ckpt:
        ap.error("非 --selftest 时必须给 --ckpt")
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    alphas = ([float(x) for x in a.alpha_sweep.split(",")] if a.alpha_sweep else [a.alpha])
    net, payload, used = load_net(a.ckpt, device, use_ema=not a.no_ema, alpha=alphas[0],
                                  lora_alpha_mode=a.lora_alpha_mode)
    print("checkpoint:", a.ckpt, "epoch", payload.get("epoch"), "weights:", used)
    view_list = []
    for s in a.views.split(","):
        view_list.extend(views_from_spec(s, a.res_base))
    print("views:", [v[0] for v in view_list], "alpha:", alphas, flush=True)
    if a.retrieval_sweep or a.retrieval_auto:
        print("  [warn] 检索融合尚未重建完成，本次按 beta=0 处理", flush=True)
    names = test_names()
    tacc, tfeat, pv_arg, pv_conf = None, None, {}, {}
    p_acc, w_acc = None, None
    for name, tf, ci, fl in view_list:
        z, _, fv = logits_for(net, names, tf, device, a.batch, a.workers,
                              crop_index=ci, flip=fl, is_test=True)
        if a.view_fusion == "confwt":
            pz = adjusted(z.float(), None, a.tau).softmax(1)
            wv = pz.max(1).values.clamp_min(1e-6).pow(a.view_conf_pow).unsqueeze(1)
            p_acc = pz * wv if p_acc is None else p_acc + pz * wv
            w_acc = wv if w_acc is None else w_acc + wv
        else:
            tacc = z if tacc is None else tacc + z
        tfeat = fv if tfeat is None else tfeat + fv
        pv_arg[name] = z.argmax(1).to(torch.int16)
        pv_conf[name] = z.float().softmax(1).max(1).values.to(torch.float16)
        print("  test view done:", name, flush=True)
    if a.view_fusion == "confwt":
        p = p_acc / w_acc.clamp_min(1e-8)
    else:
        tacc = tacc / len(view_list)
        p = adjusted(tacc, None, a.tau).softmax(1)
    if a.zoom_view > 0:
        pz = zoom_probs(net, names, a.res_base, a.zoom_view, device,
                        max(16, a.batch // 2), a.workers, is_test=True)
        p = (1 - a.zoom_weight) * p + a.zoom_weight * pz
        print(f"  zoom-in 视图: z={a.zoom_view} w={a.zoom_weight}", flush=True)
    if a.retrieval_betas and max(float(x) for x in a.retrieval_betas.split(",") if x) > 0:
        res_r = a.retrieval_res or a.res_base
        beta = max(float(x) for x in a.retrieval_betas.split(",") if x)
        lam = float(a.retrieval_lams.split(",")[0]) if a.retrieval_lams else 0.25
        ex = tuple(json.load(open(a.retrieval_exclude))) if a.retrieval_exclude else ()
        rows = make_rows(a.train_set, a.drop_rule_junk_train, ex)
        rep = os.environ.get("REP_REPORTS", "reports/repechage")
        stamp = f"e{payload.get('epoch','?')}-s{os.path.getsize(a.ckpt)}"
        cpath = a.retrieval_cache or os.path.join(
            rep, f"retrieval-cache-{os.path.basename(a.ckpt)}-r{res_r}-a{alphas[0]}-{stamp}.pt")
        Ftr, ytr = build_cache(net, rows, res_r, device, a.batch, a.workers, cpath)
        qfeat = F.normalize(tfeat.float() / len(view_list), dim=-1)
        if a.retrieval_qe:
            qfeat = query_expand(qfeat, Ftr, a.retrieval_qe, a.retrieval_qe_alpha)
            print(f"  alpha-QE: k={a.retrieval_qe}", flush=True)
        post = retrieval_post(qfeat, Ftr, ytr, beta, N_CLASSES)
        p = (1 - lam) * p + lam * post
        print(f"  retrieval blended: beta={beta} lam={lam} res={res_r}", flush=True)
    _p_pre = p
    if a.sinkhorn_iters:
        p = sinkhorn_balance(p, a.sinkhorn_iters, a.sinkhorn_strength)
        print(f"  sinkhorn 重标定: iters={a.sinkhorn_iters} strength={a.sinkhorn_strength}",
              flush=True)
    pred = p.argmax(1)
    try:
        os.makedirs(a.submit, exist_ok=True)
        torch.save({"names": [os.path.basename(n) for n in names],
                    "probs": p.detach().float().cpu(),
                    "probs_pre": _p_pre.detach().float().cpu(),
                    "feat": F.normalize(tfeat.detach().float(), dim=-1).cpu(),
                    "pv_arg": pv_arg, "pv_conf": pv_conf},
                   os.path.join(a.submit, "probs.pt"))
        print("  probs.pt 已写出", flush=True)
    except Exception as _e:
        print(f"  [warn] probs.pt 写出失败: {_e}", flush=True)
    info = export_submission(names, pred.tolist(), a.submit,
                             {"tau": a.tau, "views": a.views, "alpha": alphas[0],
                              "sinkhorn_iters": a.sinkhorn_iters,
                              "sinkhorn_strength": a.sinkhorn_strength,
                              "res_base": a.res_base, "ckpt": a.ckpt, "weights": used,
                              "lora_alpha_mode": a.lora_alpha_mode,
                              "view_fusion": a.view_fusion, "view_conf_pow": a.view_conf_pow,
                              "zoom_view": a.zoom_view, "zoom_weight": a.zoom_weight})
    print("submission:", json.dumps(info, ensure_ascii=False)[:260], flush=True)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump({"ckpt": a.ckpt, "weights": used, "submit": info}, f,
                      ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
