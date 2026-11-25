"""阶段1（可选）：只用**训练集自身**构建噪声名单（完全合规，无任何外部数据/测试标签）。

合规性说明
----------
名单信号全部来自：官方 train.zip 的图 + train 自带的标签 + 我们自己训练出的特征模型特征。
不读取测试集标签、不引入任何额外数据集、不使用测试集参与训练。因此该名单可由
交付代码在官方数据上完整复现。

流程
----
1) 先按 scripts/stage2_train.sh 的参数训一个特征模型（例如默认 9 轮，本仓库用的是
   f26-e18snap-best.pt 这种早停轮快照，或用不着名单时直接跳过本阶段）。
2) 用该模型抽**训练集**特征 -> 训练集内 kNN 投票（排除自身）-> 自身标签票份额 < VOTE
   的行判为噪声。
3) 输出 JSON 名单，供 stage2_train.sh 的 --noisy-file 使用（配合 --loss cmae，
   噪声行走 MAE 支路、干净行走 CE+GCE，**不删除任何数据**）。

用法
----
    python tools/build_noise_knnself.py <probe_ckpt> [k] [vote_thresh] [out_json]

环境变量（与 lab/ 一致）：
    REP_REPORTS, REP_CACHE, REP_TRAIN_ZIP, REP_TEST_ZIP, REP_ROOT
"""
import os
import sys
import json
import collections

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.environ.get("REP_ROOT", "."), "src"))
sys.stdout.reconfigure(encoding="utf-8")

from aic_clip.data import make_rows                           # noqa: E402
from aic_clip.predict import load_net, logits_for, eval_transform  # noqa: E402

CK = sys.argv[1] if len(sys.argv) > 1 else "artifacts/runs/probe.pt"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 20
VOTE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(
    os.environ.get("REP_REPORTS", "reports/repechage"), "exclude-knnself.json")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = make_rows("train", False, ())
print("训练行:", len(rows), flush=True)
net, _, used = load_net(CK, dev, use_ema=False, alpha=1.0)
print("特征模型 ckpt:", CK, used, flush=True)
z, y, f = logits_for(net, rows, eval_transform(res=448), dev, 96, 8)
X = F.normalize(f.float(), dim=-1)
y = y.long()
N = X.shape[0]
names = [r["name"] for r in rows]
del net
torch.cuda.empty_cache()
print("特征:", tuple(X.shape), flush=True)

# 训练集内 kNN 投票（分块，排除自身）
excl = []
chunk = 2048
for s in range(0, N, chunk):
    e = min(s + chunk, N)
    S = X[s:e] @ X.t()
    for i in range(e - s):
        S[i, s + i] = -9.0                      # 排除自身
    v, ix = S.topk(K, dim=1)
    for i in range(e - s):
        cnt = collections.Counter(int(y[j]) for j in ix[i].tolist())
        own = cnt.get(int(y[s + i]), 0) / K
        if own < VOTE:
            excl.append(names[s + i])
    if s % 20480 == 0:
        print("  ..", s, "累计排除", len(excl), flush=True)

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(excl, open(OUT, "w"))
print("合规噪声名单:", len(excl), "(%.2f%%)" % (100 * len(excl) / N), "->", OUT, flush=True)
print("KNNSELF_DONE")
