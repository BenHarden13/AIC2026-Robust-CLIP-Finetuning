"""阶段4：混合核转导平滑 + Sinkhorn 均衡指派，直接产出可提交的 submission.zip。

机制（这就是最终包 +1pp 的来源）
--------------------------------
1) 相似度图用**两路特征混合**：S = 0.65 * (微调模型测试特征) + 0.35 * (官方冻结 CLIP 特征)
   —— 只用测试集图像，属于推理期转导（transductive），不涉及训练，不需要标签。
2) 相似度加权 kNN 平滑：取 top-k 近邻，权重 softmax(sim * pow)，迭代 iters 次
   Q <- (1-a)*P0 + a*(邻居概率加权平均)。
3) 全局 Sinkhorn：按「测试集 750 类均衡」这一**数据集先验**（官方允许）做列归一化
   + 行归一化各 30 次，天然满足每类 ~N/750 张的均衡约束。KNN=6, pow=20, a=0.6,
   iters=3, wfroz=0.35 为留出验证选出的最优组合（改动见 reports/DAY-*-RESULTS.md）。

输出格式：zip 内 pred_results.csv，**无表头**，每行 `文件名,四位类号`（官方解析要求）。

用法
----
    python tools/postprocess_smooth.py --probs newscore/<tag>/probs.pt \
        --frozen $REP_CACHE/frozenclip-r224.pt --out newscore/<tag>-sm/submission.zip \
        [--k 6 --pow 20 --alpha 0.6 --iters 3 --wfroz 0.35 --sinkhorn-iters 30]
"""
import argparse
import csv
import io
import os
import zipfile

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="lab.predict 写出的 probs.pt（含 names/probs_pre/feat）")
    ap.add_argument("--frozen", required=True, help="tools/build_frozen_clip.py 写出的冻结特征 pt")
    ap.add_argument("--out", required=True, help="输出 submission.zip")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--pow", type=float, default=20.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--wfroz", type=float, default=0.35)
    ap.add_argument("--sinkhorn-iters", type=int, default=30)
    ap.add_argument("--n-class", type=int, default=750)
    a = ap.parse_args()

    d = torch.load(a.probs, map_location="cpu", weights_only=False)
    names, P0 = d["names"], d["probs_pre"].float()
    X = torch.nn.functional.normalize(d["feat"].float(), dim=-1)
    N = len(names)
    fz = torch.load(a.frozen, map_location="cpu", weights_only=False)
    assert fz["names"] == names, "冻结特征与模型概率的文件顺序不一致"
    Xf = torch.nn.functional.normalize(fz["feat"].float(), dim=-1)

    S = (1.0 - a.wfroz) * (X @ X.t()) + a.wfroz * (Xf @ Xf.t())
    S.fill_diagonal_(-1)
    sv, si = S.topk(a.k, dim=1)
    Wt = torch.softmax(sv * a.pow, dim=1)
    ar = torch.arange(N).unsqueeze(1).expand(-1, a.k).reshape(-1)
    wv = Wt.reshape(-1, 1)

    Q = P0.clone()
    for _ in range(a.iters):
        Wm = torch.zeros_like(P0)
        Wm.index_add_(0, ar, Q[si.reshape(-1)] * wv)
        Wn = torch.zeros_like(P0)
        Wn.index_add_(0, ar, wv.expand(-1, a.n_class))
        Q = (1 - a.alpha) * P0 + a.alpha * (Wm / Wn.clamp_min(1e-8))
    Q = Q / Q.sum(1, keepdim=True)

    # Sinkhorn：列目标 = N/750（数据集均衡先验）
    col_t = torch.full((a.n_class,), N / float(a.n_class))
    for _ in range(a.sinkhorn_iters):
        Q = Q * (col_t / Q.sum(0))
        Q = Q / Q.sum(1, keepdim=True)
    pred = Q.argmax(1)

    buf = io.StringIO()
    w = csv.writer(buf)
    for n, p in zip(names, pred.tolist()):
        w.writerow([n, "%04d" % p])           # 无表头
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pred_results.csv", buf.getvalue())
    print("WROTE %s rows=%d k=%d pow=%g a=%g it=%d wfroz=%g sinkhorn=%d"
          % (a.out, N, a.k, a.pow, a.alpha, a.iters, a.wfroz, a.sinkhorn_iters))


if __name__ == "__main__":
    main()
