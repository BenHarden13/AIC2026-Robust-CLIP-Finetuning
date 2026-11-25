"""复赛本地训练/评估主程序（独立于队友的冻结训练源，便于快速单变量对照）。

用法示例：
  python -m lab.train --tag ce-lora-r16-res224 --mode lora --res 224 --epochs 15
  python -m lab.train --tag ce-adapter-res224 --mode adapter --layers 6
所有结果写到 reports/repechage/runs/<tag>.json，checkpoint 到 artifacts/runs/<tag>.pt
"""
import argparse
import json
import math
import os
import random
import time

import contextlib

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import (TestSet, TrainSet, class_counts, eval_transform, make_rows,
                   n_classes_default, test_names, train_transform)
from .model import EMA, AdaptedCLIP, mixup_cutmix


class _FlagTrainSet(TrainSet):
    """TrainSet 包装：额外返回 per-sample noisy 标志（1.0=噪声，0.0=干净）。

    仅训练集在 --loss cmae 下使用；val/eval 仍走 TrainSet，保持 (img, cls) 二元组。
    """

    def __init__(self, rows, transform, use_cache=True, flag_by_name=None):
        super().__init__(rows, transform, use_cache)
        self._flag = flag_by_name or {}

    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, y, float(self._flag.get(self.rows[i]["name"], 0.0))


class _FlagIdxTrainSet(_FlagTrainSet):
    """ELR_LOSS: 再额外返回**训练行索引**，供 ELR 目标概率库按行寻址。"""

    def __getitem__(self, i):
        x, y, f = super().__getitem__(i)
        return x, y, f, i


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.environ.get("REP_REPORTS", os.path.join(ROOT, "reports", "repechage"))
RUNS = os.environ.get("REP_RUNS", os.path.join(ROOT, "artifacts", "runs"))
N_CLASSES = 750


def amp_ctx(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def hard_loss_mix(o, t, ls, mix_lambda, gce_q):
    """SOFT_TARGET 硬分支的 CE+GCE 凸组合，与 --loss mix 的构造逐项一致。

    默认 --soft-hard-loss ce 会把硬分支从配方里的 CE+GCE 换成纯 CE，
    于是「换损失」与「加教师」混在一起，无法归因。
    """
    ce = F.cross_entropy(o, t, label_smoothing=ls, reduction="none")
    logp = F.log_softmax(o.float(), dim=1)
    py = logp.gather(1, t.view(-1, 1)).squeeze(1)
    gce = -torch.expm1(gce_q * py) / gce_q
    return (1.0 - mix_lambda) * ce + mix_lambda * gce


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(a, classes):
    return AdaptedCLIP(classes=classes, mode=a.mode, layers=a.layers,
                       bottleneck=a.bottleneck, lora_rank=a.lora_rank,
                       lora_alpha=a.lora_alpha, lora_targets=tuple(a.lora_targets.split(",")),
                       vpt_tokens=a.vpt_tokens, head=a.head, pool=a.pool, neck=a.neck, layer_fuse_learn=a.layer_fuse_learn, dora=a.dora,
                       layer_fuse=a.layer_fuse, head_scale=a.head_scale,
                       lora_mlp=tuple(x for x in a.lora_mlp.split(",") if x),
                       tune_ln=a.tune_ln, unfreeze_blocks=a.unfreeze_blocks,
                       arc_s=a.arc_s, arc_m=a.arc_m, arc_k=a.arc_k,
                       arc_type=a.arc_type, arc_adaptive=a.arc_adaptive, ada_h=a.ada_h,
                       more_rank=a.more_rank,
                       pool_queries=a.pool_queries,
                       tune_proj=a.tune_proj,
                       attn_module=a.attn_module,
                       branch_k=a.branch_k, branch_csba=a.branch_csba,
                       attn_reduction=a.attn_reduction,
                       head_block=a.head_block,
                       head_block_expand=a.head_block_expand,
                       head_block_drop=a.head_block_drop,
                       head_dropout=a.head_dropout)



def load_teacher_net(path, device):
    """载入冻结的同架构 CLIP 视觉模型（co-teaching 的教师）。
    架构参数取自 ckpt 内保存的 args，保证与出包口径一致。"""
    pl = torch.load(path, map_location="cpu", weights_only=False)
    ta = pl.get("args", {})
    net = AdaptedCLIP(
        classes=n_classes_default(), mode=ta.get("mode", "lora"), layers=ta.get("layers", 6),
        bottleneck=ta.get("bottleneck", 64), lora_rank=ta.get("lora_rank", 16),
        lora_alpha=ta.get("lora_alpha", 32),
        lora_targets=tuple(x for x in ta.get("lora_targets", "q,v").split(",") if x),
        vpt_tokens=ta.get("vpt_tokens", 8), head=ta.get("head", "cosine"),
        pool=ta.get("pool", "cls"), layer_fuse=ta.get("layer_fuse", 0),
        head_scale=ta.get("head_scale", 0.0),
        lora_mlp=tuple(x for x in ta.get("lora_mlp", "").split(",") if x),
        tune_ln=ta.get("tune_ln", False), unfreeze_blocks=ta.get("unfreeze_blocks", 0),
        arc_s=ta.get("arc_s", 30.0), arc_m=ta.get("arc_m", 0.3), arc_k=ta.get("arc_k", 3),
        arc_type=ta.get("arc_type", "cos"), pool_queries=ta.get("pool_queries", 1),
        tune_proj=ta.get("tune_proj", False),
        attn_module=ta.get("attn_module", "none"),
        branch_k=ta.get("branch_k", 1), branch_csba=ta.get("branch_csba", False),
        attn_reduction=ta.get("attn_reduction", 16),
        head_block=ta.get("head_block", "none"),
        head_block_expand=ta.get("head_block_expand", 4),
        head_block_drop=ta.get("head_block_drop", 0.0),
        head_dropout=ta.get("head_dropout", 0.1))
    key = "model_swad" if "model_swad" in pl else ("model_swa" if "model_swa" in pl else "model")
    net.load_state_dict(pl[key])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class SAM:
    """Sharpness-Aware Minimization（Foret et al., ICLR'21）。

    `norm_only=True` 时只对 **LayerNorm 的 γ/β** 做对抗扰动（SAM-ON, NeurIPS'23,
    https://arxiv.org/abs/2306.04226）。选它的理由：该实现在 ViT 上给出的**主要是域偏移鲁棒性**
    （ViT-S/32 + AdamW：ImageNet-R 25.0→33.0、ImageNet-Sketch 13.7→19.4、ImageNetV2 48.4→53.7），
    而按我们实测的迁移率，鲁棒性类增益迁移 ~375%，远高于结构类（113%）。
    代价与全参数 SAM 相同（上升步都要一次完整反传），所以省的是显存不是时间。
    """

    def __init__(self, base, params, rho=0.05):
        self.base = base
        self.rho = float(rho)
        self.params = [p for p in params if p.requires_grad]
        self.e = [torch.zeros_like(p) for p in self.params]
        if not self.params:
            raise SystemExit("SAM: 扰动参数集为空——若用了 --sam-on，必须先 --tune-ln "
                             "（SAM-ON 扰动的就是 LayerNorm 的 γ/β，冻结着就没有可扰动的参数）")

    @torch.no_grad()
    def first_step(self):
        grads = [p.grad for p in self.params]
        total = torch.norm(torch.stack([g.norm(2) for g in grads if g is not None]), 2)
        scale = self.rho / (float(total) + 1e-12)
        for p, g, e in zip(self.params, grads, self.e):
            if g is None:
                e.zero_()
                continue
            e.copy_(g * scale)
            p.add_(e)
        self.base.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self):
        for p, e in zip(self.params, self.e):
            p.sub_(e)
        self.base.step()
        self.base.zero_grad(set_to_none=True)


@torch.no_grad()
def evaluate(net, dl, device, counts=None, res=224, n_cls=N_CLASSES):
    net.eval()
    logits, labels = [], []
    for x, y in dl:
        x = x.to(device, non_blocking=True)
        with amp_ctx(device):
            out = net(x)
        logits.append(out.float().cpu())
        labels.append(y)
    logits = torch.cat(logits)
    labels = torch.cat(labels)
    pred = logits.argmax(1)
    counts_l = torch.bincount(labels, minlength=n_cls)
    correct = torch.bincount(labels[pred == labels], minlength=n_cls)
    supported = counts_l > 0
    per_class = correct.float() / counts_l.clamp_min(1)
    m = {"micro": float((pred == labels).float().mean()),
         "macro": float(per_class[supported].mean()),
         "n_classes_eval": int(supported.sum()), "n": int(len(labels))}
    ge5 = supported & (counts_l >= 5)
    m["macro_sup5"] = float(per_class[ge5].mean()) if ge5.any() else None
    if counts is not None:
        order = torch.argsort(counts, descending=True)
        for name, grp in zip(("head", "mid", "tail"), torch.tensor_split(order, 3)):
            g = grp[supported[grp]]
            m[f"{name}_macro"] = float(per_class[g].mean()) if len(g) else None
    return m, logits, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="lora",
                    choices=["frozen", "adapter", "lora", "vpt", "full"])
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="适配模块（adapter/LoRA/prompt/骨干）的学习率")
    ap.add_argument("--lr-head", type=float, default=0.0,
                    help="分类头学习率；<=0 表示取 lr-head-mult * lr")
    ap.add_argument("--lr-head-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--bottleneck", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-targets", default="q,v")
    ap.add_argument("--lora-mlp", default="",
                    help="额外在 MLP 上挂 LoRA，逗号分隔 fc,proj（空=只挂注意力）。"
                         "文献共识：attention-only 是最弱配置，o_proj/MLP 更稳健")
    ap.add_argument("--tune-ln", action="store_true",
                    help="解冻所有 LayerNorm 的 γ/β（含 ln_pre/ln_post）。域偏移下最便宜的杠杆")
    ap.add_argument("--unfreeze-blocks", type=int, default=0,
                    help="整体解冻最后 N 个 transformer block 的**全部权重**（不只低秩增量）。"
                         "低噪声下全量微调改善特征提取器（TURN/IJCAI24），OOD 也最好（ICCV25）")
    ap.add_argument("--lr-full-mult", type=float, default=0.1,
                    help="被 --unfreeze-blocks 解冻的那些完整权重用的学习率倍率（相对 --lr）。"
                         "完整权重的合适 lr 比 LoRA 增量小一个量级")
    ap.add_argument("--vpt-tokens", type=int, default=8)
    ap.add_argument("--drift-penalty", type=float, default=0.0,
                    help="L2-SP 式漂移惩罚：lambda*sum||theta-theta0||^2（只作用于骨干/PEFT 参数，不含分类头）")
    ap.add_argument("--head", default="cosine", choices=["cosine", "linear", "arc", "mlp", "csba"])
    ap.add_argument("--branch-k", type=int, default=1,
                    help="CSBA 分支数（--head csba 时生效）；1=单分支（等同普通 arc 头）")
    ap.add_argument("--branch-csba", action="store_true",
                    help="开启 CSBA 的每分支通道重加权；不加则退化为纯多分支均值（基线）")
    ap.add_argument("--pool", default="cls", choices=["cls", "mean", "gem", "attn"],
                    help="读出方式：cls=只取CLS（官方）; mean/gem/attn 用 patch token 聚合")
    ap.add_argument("--layer-fuse", type=int, default=0,
                    help=">0 时对最后 k 个 block 的 CLS 取平均（多层级融合）")
    ap.add_argument("--feature-anchor", type=float, default=0.0,
                    help="函数空间锚定：lambda*(1-cos(f_微调, f_冻结CLIP))，抑制表征漂移（参数量级锚定已实测无效）")
    ap.add_argument("--feature-anchor-ckpt", default=None,
                    help="FEATURE_ANCHOR: 同架构的冻结参考 checkpoint；给定时替代官方 CLIP 作为特征锚")
    ap.add_argument("--oltr-loss", type=float, default=0.0,
                    help="OLTR 原型对齐损失权重：lambda*(1-cos(f, 类原型))，类原型按 batch 在线累计（长尾尾部对齐）")
    ap.add_argument("--attn-module", default="none", choices=["none", "se", "cbam"],
                    help="PATCH_ATTN：作用在 patch token 上的长尾注意力（se=通道重标定; cbam=通道+空间）。gamma 初始 0，起始恒等")
    ap.add_argument("--attn-reduction", type=int, default=16)
    ap.add_argument("--sem-ot-lambda", type=float, default=0.0,
                    help="OTMatch 风格语义惩罚权重：-log(sum_c p_c * A[y,c])，A 为类间语义亲和矩阵")
    ap.add_argument("--sem-ot-temp", type=float, default=0.1,
                    help="语义亲和矩阵的 softmax 温度（越小越尖，越接近硬标签）")
    ap.add_argument("--elr-lambda", type=float, default=0.0,
                    help="ELR_LOSS: 早期学习正则强度（0=关闭）；论文默认 3.0")
    ap.add_argument("--elr-beta", type=float, default=0.7,
                    help="ELR_LOSS: 目标概率的 EMA 系数")
    ap.add_argument("--elr-warmup", type=int, default=1,
                    help="ELR_LOSS: 前多少轮不施加（让早期预测稳定）")
    ap.add_argument("--superloss-beta", type=float, default=0.0,
                    help="SUPERLOSS: 形状参数 β（0=关闭）；论文默认 1.0")
    ap.add_argument("--superloss-q", type=float, default=0.5,
                    help="SUPERLOSS: τ 取的损失分位数")
    ap.add_argument("--superloss-ema", type=float, default=0.9,
                    help="SUPERLOSS: τ 的 EMA 系数")
    ap.add_argument("--sample-weight-file", default=None,
                    help="SAMPLE_WEIGHT: {names,w} 的 .pt；按训练行给逐样本损失权重")
    ap.add_argument("--sw-normalize", action="store_true",
                    help="SAMPLE_WEIGHT: 用 sum(wL)/sum(w) 归一（默认 mean）")
    ap.add_argument("--sample-weight-tau", type=float, default=1.0,
                    help="SAMPLE_WEIGHT: 权重幂次（w**tau；<1 更温和）")
    ap.add_argument("--sw-anneal-epoch", type=int, default=0,
                    help="SW_ANNEAL: 热身后第一轮使用原权重，第 N 轮线性退火到 1")
    ap.add_argument("--sw-warmup-epoch", type=int, default=1,
                    help="SW_SCHED2: 前 N 轮不加权（热身）")
    ap.add_argument("--oof-soft", default=None,
                    help="OOF_SOFT: {names,probs} 的 .pt；配合 --loss soft，软目标=alpha*onehot+(1-alpha)*oof")
    ap.add_argument("--oof-alpha", type=float, default=0.7,
                    help="OOF_SOFT: 硬标签权重 alpha")
    ap.add_argument("--soft-target-file", default=None,
                    help="SOFT_TARGET: {names,probs,alpha}；逐样本混合硬标签与教师分布；"
                         "硬分支走带 target margin 的 logits，教师分支走无 margin logits")
    ap.add_argument("--soft-hard-loss", default="ce", choices=["ce", "poly", "mix"],
                    help="SOFT_TARGET: 硬标签分支的损失（ce / poly / mix=CE+GCE 凸组合）")
    ap.add_argument("--online-teachers", default=None,
                    help="ONLINE_KD: 逗号分隔的冻结教师 ckpt；每个 batch 在学生同一增强视图上前向，"
                         "概率等权平均作软目标（替代预计算 --soft-target-file）")
    ap.add_argument("--online-alpha", type=float, default=0.5,
                    help="ONLINE_KD: 教师项权重；硬标签权重 = 1 - online_alpha")
    ap.add_argument("--online-teacher-alpha", type=float, default=0.9,
                    help="ONLINE_KD: 教师 LoRA 缩放（legacy，与出包 alpha .9 一致）")
    ap.add_argument("--soft-temp", type=float, default=1.0,
                    help="SOFT_TARGET: Hinton 温度 T；教师概率按 p^(1/T) 重归一，学生 logits/T，软项乘 T^2。"
                         "T=1 与原实现逐项一致")
    ap.add_argument("--otm-lambda", type=float, default=0.0,
                    help="OTMATCH (Tan et al. ICML 2024 L_un3): λ·Σ_k C[y,k]·p_k，C=1-cos(分类头类中心)，"
                         "动量 EMA 更新；把概率放到语义远类的代价更高。0=关闭")
    ap.add_argument("--otm-momentum", type=float, default=0.999,
                    help="OTMATCH: 代价矩阵 EMA 动量（论文默认 0.999）")
    ap.add_argument("--sem-ot-topk", type=int, default=20,
                    help="FIX(sem-ot-topk): 语义邻域取 top-k 个类")
    ap.add_argument("--sem-ot-alpha", type=float, default=0.3,
                    help="FIX(sem-ot-topk): 邻域质量占比（1-alpha 留给真类）")
    ap.add_argument("--coteach-keep", type=float, default=0.0,
                    help="co-teaching 丢弃比例：每个 batch 丢掉 loss 最大的这一比例样本（0=关闭）")
    ap.add_argument("--coteach-warmup", type=int, default=1,
                    help="前 N 轮不筛选，用全量样本（co-teaching 标准做法）")
    ap.add_argument("--teacher-ckpt", default=None,
                    help="教师 ckpt（同架构 CLIP）。给定时由教师算选择损失，否则退化为自步小损失筛选")
    ap.add_argument("--head-block", default="none", choices=["none", "cnx", "vit"],
                    help="池化前的头侧 token 混合块：cnx=ConvNeXt 风格; vit=一个 transformer block。零门控起手")
    ap.add_argument("--head-block-expand", type=int, default=4)
    ap.add_argument("--head-block-drop", type=float, default=0.0)
    ap.add_argument("--head-dropout", type=float, default=0.1,
                    help="--head mlp 时分类头内部的 dropout")
    ap.add_argument("--crop-min-final", type=float, default=None)
    ap.add_argument("--crop-ramp-start", type=float, default=0.65)
    ap.add_argument("--gsam-alpha", type=float, default=0.0)
    ap.add_argument("--sam-outer-clip", type=float, default=0.0)
    ap.add_argument("--score79-max-steps", type=int, default=0)
    ap.add_argument("--crop-min", type=float, default=0.7)
    ap.add_argument("--color-jitter", type=float, default=0.0)
    ap.add_argument("--randaugment", type=int, default=0,
                    help="RandAugment 的 num_ops（0=关闭）。这是实测迁移率最高(375%%)的杠杆")
    ap.add_argument("--sam-rho", type=float, default=0.0,
                    help="Sharpness-Aware Minimization 的邻域半径 rho（0=关闭，推荐 0.05）。"
                         "多一次完整反传，约 2 倍耗时")
    ap.add_argument("--sam-on", action="store_true",
                    help="SAM-ON：只扰动 LayerNorm 的 γ/β（NeurIPS'23）。在 ViT 上主要带来**域偏移鲁棒性**")
    ap.add_argument("--ogc-ratio", type=float, default=0.0,
                    help="OGC(AAAI'25)：可信/不可信样本分组反传，把不可信组梯度范数限制为可信组的该倍数；0=关")
    ap.add_argument("--tgp-lambda", type=float, default=0.0,
                    help="TGP(TrustCLIP, ACM MM'25)：剔除不可信梯度中与可信梯度冲突的平行分量，"
                         "λ∈[0,1] 为冲突分量的保留比例（0=完全投影掉）；0=关")
    ap.add_argument("--trust-conf", type=float, default=0.0,
                    help="可信样本判定：预测==标签 且 conf>该值（0=只要 argmax 与标签一致）")
    ap.add_argument("--dynfilter-frac", type=float, default=0.0,
                    help="动态筛选：每轮按 EMA 损失剔除最差该比例的样本（0=关）")
    ap.add_argument("--dynfilter-warmup", type=int, default=2,
                    help="动态筛选从第几轮之后开始（前 N 轮不剔）")
    ap.add_argument("--dynfilter-ema", type=float, default=0.9,
                    help="逐样本损失 EMA 系数")
    ap.add_argument("--supcon-lambda", type=float, default=0.0,
                    help="SupCon：可信样本（预测==标签）上的监督对比辅助损失权重（0=关）")
    ap.add_argument("--supcon-temp", type=float, default=0.1, help="SupCon 温度")
    ap.add_argument("--supcon-dim", type=int, default=128, help="SupCon 投影头维度（0=直接用骨干特征）")
    ap.add_argument("--neck", default="none", choices=["none", "bn"], help="BNNeck：头前 BatchNorm1d")
    ap.add_argument("--dora", action="store_true", help="DoRA：LoRA 增量归一化后单独学幅度（2024，重参数化）")
    ap.add_argument("--layer-fuse-learn", action="store_true", help="层融合权重可学习（初始=均匀）")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--poly-eps", type=float, default=1.0)
    ap.add_argument("--tce-t", type=float, default=0.5)
    ap.add_argument("--arc-s", type=float, default=30.0,
                    help="ArcFace 的 scale s（head=arc 时生效）")
    ap.add_argument("--arc-m", type=float, default=0.3,
                    help="ArcFace 的角度 margin（0.2~0.5 常用）")
    ap.add_argument("--arc-type", default="cos", choices=["cos", "arc"],
                    help="margin 形式：cos=加性余弦(CosFace，数值安全，默认)；"
                         "arc=三角公式(sqrt 在 cos→1 处梯度无穷大，会 NaN)")
    ap.add_argument("--arc-k", type=int, default=3,
                    help="每类子中心数 K（>=2 才有抗噪效果）")
    ap.add_argument("--blur-aug", type=float, default=0.0,
                    help="随机高斯模糊的概率。匹配官方测试集 sharpness 低约 18%% 的域偏移（域鲁棒性类）")
    ap.add_argument("--save-every", type=int, default=0,
                    help="每 N 轮额外保存一次快照 {tag}-ep{N}.pt（含 model 与 model_ema），供事后选最优轮")
    ap.add_argument("--train-tf", default="aug", choices=["aug", "testlike"],
                    help="训练变换：aug=常规增强；testlike=FixRes 式测试同构变换（Resize+CenterCrop+翻转）")
    ap.add_argument("--pre-resize", type=int, default=0,
                    help="训练图先按短边缩放到该像素再走常规增广（对齐官方测试集的输入密度，如 375）")
    ap.add_argument("--randaug-mag", type=int, default=7,
                    help="RandAugment 的 magnitude（torchvision 默认 9；CLIP 配方常用 9）")
    ap.add_argument("--erase", type=float, default=0.0)
    ap.add_argument("--jpeg-aug", type=float, default=0.0,
                    help="随机 JPEG 重编码增强的概率（对齐测试集的统一 JPEG 域）")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--cutmix", type=float, default=0.0)
    ap.add_argument("--ls", type=float, default=0.0)
    ap.add_argument("--loss", default="ce", choices=["ce", "gce", "sce", "boot", "mix", "mae", "cmae", "focal", "poly", "tce", "soft"],
                    help="ce=交叉熵; gce=广义交叉熵(梯度有界); sce=对称交叉熵; boot=自举(硬标签+模型软标签)")
    ap.add_argument("--gce-q", type=float, default=0.7)
    ap.add_argument("--mix-lambda", type=float, default=0.5,
                    help="mix 损失：loss = (1-lambda)*CE + lambda*GCE；lambda=0 退化为 CE，=1 退化为 GCE")
    ap.add_argument("--sce-alpha", type=float, default=0.5)
    ap.add_argument("--boot-beta", type=float, default=0.3,
                    help="boot 模式下软标签权重：loss = (1-beta)*CE(硬) + beta*CE(模型软标签)")
    ap.add_argument("--balanced-sample", action="store_true",
                    help="类别均衡采样（按 1/类频 加权有放回）：官方测试集均衡，长尾下应提升 macro/尾类")
    ap.add_argument("--la-tau", type=float, default=0.0,
                    help="训练期 logit adjustment（Menon et al.）：logits + tau*log(train_prior)，"
                         "直接学均衡后验；官方测试集是均衡的，故调大 tau 应提升官方命中率（推理不再做后处理）")
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--init-from", default=None,
                    help="从已有 checkpoint 热启动（做第二阶段定向微调用）")
    ap.add_argument("--accum", type=int, default=1,
                    help="梯度累积步数：等效 batch = batch*accum。CLIP 微调原文用 batch 2048，"
                         "而减少表示漂移正是其核心论点（我们有 8/20GB 显存，只能靠累积）")
    ap.add_argument("--drop-path", type=float, default=0.0,
                    help="stochastic depth：训练时每块以该概率整块跳过（ViT-B 标准 0.1；0=关闭）")
    ap.add_argument("--class-weight-file", default=None, help="外部类别权重文件({\"weight\": tensor(NCLS)})")
    ap.add_argument("--semantic-smooth-file", default=None, help="类间语义相似度矩阵文件")
    ap.add_argument("--semantic-smooth-alpha", type=float, default=0.0)
    ap.add_argument("--class-weight-power", type=float, default=0.0,
                    help=">0 时按 (1/类频数)^p 给损失加类别权重（温和的类别均衡；p=1 为完全逆频）")
    ap.add_argument("--head-scale", type=float, default=0.0,
                    help="余弦头的可学习 logit 温度初值（0=关闭，兼容历史）。CLIP 官方用 1/0.07≈14.3")
    ap.add_argument("--head-init-file", default=None,
                    help="直接加载预算好的原型矩阵（.pt，750×dim）。原型只依赖预训练权重，"
                         "所以可在本机算好带过来，省掉集群上那次全量前向。")
    ap.add_argument("--head-init", default="random", choices=["random", "prototype"],
                    help="分类头初始化：prototype=用各类在冻结特征上的类均值（原型）初始化。"
                         "文献（2307.11978）指出随机初始化的头在噪声下退化严重，而用预训练语义"
                         "初始化显著更好；我们没有类名，改用原型这一等价形式。")
    ap.add_argument("--tune-proj", action="store_true",
                    help="解冻 768->512 投影矩阵（表示侧改动，历史迁移率 240~270%%）")
    ap.add_argument("--pool-queries", type=int, default=1,
                    help="attn 池化的可学 query 数：>1 为多查询池化"
)
    ap.add_argument("--consistency-lambda", type=float, default=0.0,
                    help="尺度一致性正则系数：同一样本在 GPU 上插值出第二个尺度，"
                         "对两次预测加 KL(第二尺度 ‖ 第一尺度)（第二尺度 detach 作教师）。"
                         "这是**显式训练尺度不变性**，比单纯见过多尺度机制更强——"
                         "多尺度训练实测官方 +0.37（本地仅 +0.07），属迁移率最高的一族")
    ap.add_argument("--arc-drop-epoch", type=int, default=0,
                    help="到该轮时用模型自己的预测剔除可疑噪声样本再继续训（子中心 ArcFace 的剔除阶段）")
    ap.add_argument("--arc-drop-conf", type=float, default=0.7,
                    help="剔除阈值：预测≠标签且置信度超过它的样本被剔除")
    ap.add_argument("--marginal-penalty", type=float, default=0.0,
                    help="批级预测边缘向均匀分布拉平的惩罚系数 λ："
                         "loss += λ·KL(运行平均的预测类别边缘 ‖ 均匀)。"
                         "注：同一先验在推理期已由 Sinkhorn 实现（官方 +1.22）；"
                         "此项是训练期注入，实测其同族做法(la-tau)在均衡口径下为负，故预期冗余")
    ap.add_argument("--multi-scale", default="",
                    help="按 epoch 轮换训练分辨率，如 384,416,448,480,512。"
                         "域鲁棒性类改动（同 RandAugment 那一档，迁移率最高）；"
                         "模型按输入网格插值位置编码，天然支持变分辨率")
    ap.add_argument("--swa-every", type=int, default=0,
                    help=">0 时启用 SWAD 式按迭代密集累积（每 N 步累加一次可训练权重）。"
                         "文献（SWAD, NeurIPS21）显示密集+自适应窗口比末K轮各存一次平均更稳，收益可达 +1.6pt")
    ap.add_argument("--swa-epochs", type=int, default=0,
                    help=">0 时对训练末段这么多轮的**可训练参数**做等权平均（SWA），"
                         "另存为 model_swa。与 EMA 同族，产出单一模型；"
                         "Wortsman et al. 2022 在 CLIP ViT-B/32 上报告 EMA/SWA 可提升 +0.5~1.5。")
    ap.add_argument("--lr-decay", type=float, default=1.0,
                    help="分层学习率衰减：第 i 个 transformer block 的 lr = lr * lr_decay^(11-i)。"
                         "1.0=关闭；CLIP 微调常用 0.6~0.75（越靠后学得越多）")
    ap.add_argument("--drop-rule-junk", action="store_true")
    ap.add_argument("--exclude-file", default=None, help="额外排除名单 json(list of names)")
    ap.add_argument("--noisy-file", default=None,
                    help="噪声子集名单 json(list of names)：配合 --loss cmae，名单内用 MAE、其余用 CE（NLPrompt Eq.11）")
    ap.add_argument("--more-rank", type=int, default=0,
                    help="MORE(NeurIPS2025) 头部低秩尾类分支的秩；0=关闭")
    ap.add_argument("--more-amp", type=float, default=2.0,
                    help="MORE 正弦调度的峰值幅度 A")
    ap.add_argument("--arc-adaptive", action="store_true",
                    help="AdaFace 风格自适应 margin：用特征范数当图像质量代理，m_eff=m*(n+1)")
    ap.add_argument("--ada-h", type=float, default=0.33)
    ap.add_argument("--cmae-mae-weight", type=float, default=1.0,
                    help="cmae 中噪声子集 MAE 项的权重（MAE 梯度≈CE 的 2*p_y，可用此补偿其偏小）")
    ap.add_argument("--cal-lambda", type=float, default=0.0,
                    help="CAL（Rao et al. ICCV2021）反事实注意力项权重：最大化 有注意力 vs 关掉注意力 在真实类上的概率差；需配合 --attn-module")
    ap.add_argument("--auto-clean", action="store_true",
                    help="先用 lab.clean 自动甄别跨域/噪声样本（规则 §五.6 要求清洗可由代码复现），"
                         "产物 reports/repechage/exclude-auto.json 不存在时才计算")
    ap.add_argument("--no-cache", action="store_true", help="用原始 zip 图而不是对齐缓存")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--val", default="val_clean")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--train-set", default="train",
                    help="train = 只用划分出的训练部分；all = 全量（最终提交用）")
    ap.add_argument("--no-eval", action="store_true",
                    help="不留验证集、不评估，按固定轮数训练并保存 final（全量重训）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-logits", action="store_true")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--train-rows", default=None,
                    help="只用这份 JSON 名单里的训练图（OOF 折训练用）")
    ap.add_argument("--oof-rows", default=None,
                    help="训练结束后要对哪些图出预测概率（OOF 的留出折）")
    ap.add_argument("--oof-out", default=None,
                    help="OOF 概率输出路径（.pt，含 names/probs/labels）")
    ap.add_argument("--relabel", default=None,
                    help="标签修正映射 JSON（{name: new_cls}，由 tools/build_relabel.py 生成）")
    a = ap.parse_args()
    if a.score79_max_steps and a.epochs != 1:
        raise SystemExit("Bounded preflight requires exactly one epoch")
    if a.sam_on:
        raise SystemExit("Score79 requires the complete mixed trainable parameter set")

    seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if a.device == "cpu" else "cuda"))
    try:
        print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    except Exception:
        print("device:", device)

    extra = []
    if a.exclude_file:
        with open(a.exclude_file, encoding="utf-8") as f:
            extra += json.load(f)
    if a.auto_clean:
        auto_path = os.path.join(REP, "exclude-auto.json")
        if not os.path.exists(auto_path):
            from .clean import build_exclusion, clip_margins
            from .data import load_index
            rows_all = load_index()
            names, _ = build_exclusion(clip_margins(rows_all), rows_all)
            json.dump(names, open(auto_path, "w"))
            print(f"auto-clean: 生成 {auto_path}（{len(names)} 张）", flush=True)
        extra += json.load(open(auto_path, encoding="utf-8"))
    extra = tuple(extra)
    NCLS = n_classes_default()
    tr_rows = make_rows(a.train_set, a.drop_rule_junk, extra)
    va_rows = [] if a.no_eval else make_rows(a.val, False, extra)
    if a.train_frac < 1.0:
        rng = random.Random(a.seed)
        tr_rows = rng.sample(tr_rows, int(len(tr_rows) * a.train_frac))
    if a.limit_val:
        va_rows = va_rows[:a.limit_val]
    if a.train_rows:
        keepn = set(json.load(open(a.train_rows, encoding="utf-8")))
        tr_rows = [r for r in tr_rows if r["name"] in keepn]
        print(f"train-rows 过滤后 train={len(tr_rows)}")
    if a.relabel:
        with open(a.relabel, encoding="utf-8") as f:
            rl = json.load(f)
        changed = 0
        for r in tr_rows:
            nc = rl.get(r["name"])
            if nc is not None and int(nc) != int(r["cls"]):
                r["cls"] = f"{int(nc):04d}"  # data.py joins cls into the cache path, keep the str form
                changed += 1
        print(f"relabel: 改写 {changed} 张标签（映射 {len(rl)} 条）", flush=True)
    print(f"train={len(tr_rows)} val={len(va_rows)} cache={not a.no_cache}")
    flag_by_name = {}
    if a.noisy_file:
        with open(a.noisy_file, encoding="utf-8") as f:
            noisy_names = set(json.load(f))
        flag_by_name = {n: 1.0 for n in noisy_names}
        n_hit = sum(1 for r in tr_rows if r["name"] in noisy_names)
        print(f"cmae: 噪声名单 {len(noisy_names)} 条，命中当前训练 {n_hit} 张（用 MAE），其余 {len(tr_rows) - n_hit} 张用 CE", flush=True)
    if a.elr_lambda > 0 or a.sample_weight_file or a.dynfilter_frac > 0 or a.oof_soft or a.soft_target_file:
        assert a.mixup == 0.0 and a.cutmix == 0.0, "逐样本身份要求 mixup=cutmix=0"
        _fb = flag_by_name if a.loss == "cmae" else {}
        TRSET = (lambda rows, tf, uc: _FlagIdxTrainSet(rows, tf, uc, _fb))
    elif a.loss == "cmae":
        TRSET = (lambda rows, tf, uc: _FlagTrainSet(rows, tf, uc, flag_by_name))
    else:
        TRSET = TrainSet
    elr_state = [None]   # ELR_LOSS: [逐样本目标概率库]，首次用到时按 batch 宽度惰性创建
    # SAMPLE_WEIGHT: 按 tr_rows 顺序把权展开成逐行张量
    sw_bank = None
    if a.sample_weight_file:
        _swd = torch.load(a.sample_weight_file, map_location="cpu", weights_only=False)
        _wmap = dict(zip(list(_swd["names"]), _swd["w"].float().tolist()))
        _miss = sum(1 for r in tr_rows if r["name"] not in _wmap)
        _vals = [float(_wmap.get(r["name"], 1.0)) for r in tr_rows]
        sw_bank = torch.tensor(_vals, dtype=torch.float32).to("cuda" if torch.cuda.is_available() else "cpu") ** a.sample_weight_tau
        print(f"SAMPLE_WEIGHT: 载入 {len(_wmap)} 条权重，命中 {len(tr_rows) - _miss}/{len(tr_rows)} 行，"
              f"mean={float(sw_bank.mean()):.3f} min={float(sw_bank.min()):.4f} "
              f"max={float(sw_bank.max()):.3f} tau={a.sample_weight_tau}", flush=True)

    # OOF_SOFT: 逐行对齐的 OOF 软目标库（缺失行回退 one-hot）
    oof_bank = None
    if a.oof_soft:
        _od = torch.load(a.oof_soft, map_location="cpu", weights_only=False)
        _onames = list(_od["names"])
        _op = _od["probs"].float()
        _C = int(_op.shape[1])
        assert _C == NCLS, f"OOF_SOFT 类数 {_C} != {NCLS}"
        _omap = {n: i for i, n in enumerate(_onames)}
        _bank = torch.zeros(len(tr_rows), NCLS, dtype=torch.float32)
        _hit = 0
        for _i, r in enumerate(tr_rows):
            _j = _omap.get(r["name"])
            if _j is not None:
                _bank[_i] = _op[_j]
                _hit += 1
            else:
                _bank[_i, int(r["cls"])] = 1.0
        oof_bank = _bank.to("cuda" if torch.cuda.is_available() else "cpu")
        print(f"OOF_SOFT: 载入 {len(_onames)} 条，命中 {_hit}/{len(tr_rows)} 行，C={_C} alpha={a.oof_alpha}", flush=True)

    # SOFT_TARGET: 逐样本 alpha + 教师分布；硬分支与教师分支分开计算
    soft_q_bank = None
    soft_alpha_bank = None
    if a.soft_target_file:
        if a.oof_soft:
            raise SystemExit("--soft-target-file 与 --oof-soft 不能同时使用")
        if a.loss != "soft":
            raise SystemExit("--soft-target-file 需要配合 --loss soft")
        _sd = torch.load(a.soft_target_file, map_location="cpu", weights_only=False)
        _snames = list(_sd["names"])
        _sq = _sd["probs"].float()
        _sa = _sd["alpha"].float().flatten()
        assert _sq.shape[1] == NCLS, f"SOFT_TARGET 类数 {_sq.shape[1]} != {NCLS}"
        assert len(_snames) == _sq.shape[0] == len(_sa), "SOFT_TARGET names/probs/alpha 长度不一致"
        _smap = {n: i for i, n in enumerate(_snames)}
        _qbank = torch.zeros(len(tr_rows), NCLS, dtype=torch.float32)
        _abank = torch.zeros(len(tr_rows), dtype=torch.float32)
        _hit = 0
        for _i, r in enumerate(tr_rows):
            _j = _smap.get(r["name"])
            if _j is not None:
                _qbank[_i] = _sq[_j]
                _abank[_i] = _sa[_j].clamp(0.0, 1.0)
                _hit += 1
            else:
                _qbank[_i, int(r["cls"])] = 1.0
        _qbank = _qbank / _qbank.sum(1, keepdim=True).clamp_min(1e-12)
        if a.soft_temp != 1.0:
            _qbank = _qbank.clamp_min(1e-12).pow(1.0 / a.soft_temp)
            _qbank = _qbank / _qbank.sum(1, keepdim=True)
        _ytr = torch.tensor([int(r["cls"]) for r in tr_rows], dtype=torch.long)
        _qy = _qbank.gather(1, _ytr.view(-1, 1)).squeeze(1)
        soft_q_bank = _qbank.to(device)
        soft_alpha_bank = _abank.to(device)
        print(f"SOFT_TARGET: 载入 {len(_snames)} 条，命中 {_hit}/{len(tr_rows)} 行，C={NCLS} "
              f"alpha mean={float(_abank.mean()):.3f} min={float(_abank.min()):.4f} "
              f"max={float(_abank.max()):.3f} q_y mean={float(_qy.mean()):.3f} "
              f"hard_loss={a.soft_hard_loss}", flush=True)

    # ONLINE_KD: frozen teachers see the student's exact augmented batch; targets are recomputed per step.
    online_teachers = []
    if a.online_teachers:
        if a.soft_target_file or a.oof_soft:
            raise SystemExit("--online-teachers 不能与 --soft-target-file / --oof-soft 同用")
        if a.loss != "soft":
            raise SystemExit("--online-teachers 需要配合 --loss soft")
        if a.mixup or a.cutmix:
            raise SystemExit("--online-teachers 需要 mixup=cutmix=0（软目标逐样本对应）")
        from .predict import load_net as _load_teacher
        for _path in [p for p in a.online_teachers.split(",") if p]:
            _tn, _, _key = _load_teacher(_path, device, use_ema=True, alpha=a.online_teacher_alpha,
                                         lora_alpha_mode="legacy")
            _tn.eval()
            for _p in _tn.parameters():
                _p.requires_grad_(False)
            online_teachers.append(_tn)
            print(f"ONLINE_KD: teacher {os.path.basename(_path)} weights={_key} "
                  f"alpha={a.online_teacher_alpha}", flush=True)
        print(f"ONLINE_KD: {len(online_teachers)} teachers, online_alpha={a.online_alpha}, "
              f"hard_loss={a.soft_hard_loss}", flush=True)
    online_cache = {"key": None, "q": None}
    step_state = [0]
    otm_state = {"C": None, "step": -1}

    def otm_cost(head):
        """OTMatch cost C_kk' = 1 - <v_k, v_k'> from class directions (sub-center mean), EMA once per step."""
        if otm_state["step"] == step_state[0] and otm_state["C"] is not None:
            return otm_state["C"]
        with torch.no_grad():
            _w = head.weight.detach().float()
            _k = getattr(head, "k", 1)
            _v = torch.nn.functional.normalize(_w.view(-1, _k, _w.shape[1]).mean(1), dim=-1)
            _new = (1.0 - _v @ _v.T).clamp_min(0.0)
            _new.fill_diagonal_(0.0)
            if otm_state["C"] is None:
                otm_state["C"] = _new
            else:
                otm_state["C"].mul_(a.otm_momentum).add_(_new, alpha=1.0 - a.otm_momentum)
            otm_state["step"] = step_state[0]
        return otm_state["C"]

    if a.otm_lambda > 0:
        print(f"OTMATCH: lambda={a.otm_lambda} momentum={a.otm_momentum} "
              f"(cost from head class directions, detached)", flush=True)

    def online_targets(xm):
        """Teacher ensemble probabilities on this batch; reused by the SAM second pass on the same tensor."""
        key = (xm.data_ptr(), tuple(xm.shape), step_state[0])
        if online_cache["key"] != key:
            with torch.no_grad(), amp_ctx(device):
                q = sum(t.head(t.forward_features(xm)).float().softmax(1) for t in online_teachers)
            online_cache["key"], online_cache["q"] = key, (q / len(online_teachers)).detach()
            online_cache["computes"] = online_cache.get("computes", 0) + 1
            if step_state[0] <= 3 or step_state[0] % 500 == 0:
                print("CROP_TARGETS", json.dumps({"step": step_state[0], "computes": online_cache["computes"], "teachers": len(online_teachers)}), flush=True)
        return online_cache["q"]

    if a.train_tf == "testlike":
        import torchvision.transforms as _T
        tr_tf = _T.Compose([eval_transform(res=a.res), _T.RandomHorizontalFlip()])
        print("train-tf: testlike（FixRes 式：测试同构变换 + 翻转）", flush=True)
    else:
        tr_tf = train_transform(res=a.res, crop_min=a.crop_min, color_jitter=a.color_jitter,
                            pre_resize=a.pre_resize,
                            randaugment=a.randaugment, erase=a.erase,
                            randaug_mag=a.randaug_mag, blur=a.blur_aug,
                            jpeg_aug=a.jpeg_aug)
    va_tf = eval_transform(res=a.res)
    # 类别计数在均衡采样与 logit adjustment 两处都要用，必须先于 data loader 构建
    counts = class_counts(tr_rows, NCLS)
    if a.balanced_sample:
        from torch.utils.data import WeightedRandomSampler
        w = (1.0 / counts.clamp_min(1))
        sample_w = w[torch.tensor([int(r["cls"]) for r in tr_rows])]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(tr_rows), replacement=True)
        tr_dl = DataLoader(TRSET(tr_rows, tr_tf, not a.no_cache), batch_size=a.batch,
                           sampler=sampler, num_workers=a.workers, pin_memory=a.workers > 0,
                           drop_last=True, persistent_workers=False)   # multi-scale 要每轮换 transform，worker 必须重建
        print("balanced sampling: on", flush=True)
    else:
        tr_dl = DataLoader(TRSET(tr_rows, tr_tf, not a.no_cache), batch_size=a.batch,
                           shuffle=True, num_workers=a.workers, pin_memory=a.workers > 0,
                           drop_last=True, persistent_workers=False)   # multi-scale 要每轮换 transform，worker 必须重建
    # 验证集始终在主进程内加载：本机提交内存余量小，另开 worker 会在加载 torch DLL 时
    # 触发 WinError 1455（页面文件太小）而崩溃。
    va_dl = None if a.no_eval else DataLoader(
        TrainSet(va_rows, va_tf, not a.no_cache), batch_size=a.batch,
        shuffle=False, num_workers=0, pin_memory=False)

    net = build_model(a, NCLS).to(device)
    if a.init_from:
        pl = torch.load(a.init_from, map_location="cpu", weights_only=False)
        key = next(k for k in ("model_swad", "model_swa", "model_ema", "model") if k in pl)
        miss, unexp = net.load_state_dict(pl[key], strict=False)
        print(f"init-from: {os.path.basename(a.init_from)} ({key}) "
              f"缺失={len(miss)} 多余={len(unexp)} epoch={pl.get('epoch')}", flush=True)
    if a.head_init_file:
        proto = torch.load(a.head_init_file, map_location="cpu", weights_only=False)
        W = torch.nn.functional.normalize(proto["weight"].float(), dim=-1).to(device)
        assert W.shape == net.head.weight.shape, (W.shape, net.head.weight.shape)
        with torch.no_grad():
            net.head.weight.copy_(W)
            if hasattr(net.head, "bias"):
                net.head.bias.zero_()
        print(f"head-init-file: 载入原型 {tuple(W.shape)} ({os.path.basename(a.head_init_file)})",
              flush=True)
    elif a.head_init == "prototype" and not hasattr(net.head, "weight"):
        # MLP 头等没有单个 weight 矩阵，原型初始化整块不适用
        print("head-init=prototype: 该分类头无 weight 属性（如 MLP 头），跳过原型初始化",
              flush=True)
    elif a.head_init == "prototype":
        # 用「每类在冻结特征上的原型」初始化分类头（等价于从最近类均值解出发，而不是随机）。
        net.eval()
        sum_f = torch.zeros(NCLS, net.head.weight.shape[1], device=device)
        cnt_f = torch.zeros(NCLS, device=device)
        dl = DataLoader(TrainSet(tr_rows, va_tf, not a.no_cache), batch_size=a.batch,
                        shuffle=False, num_workers=a.workers,
                        pin_memory=a.workers > 0)
        with torch.no_grad():
            for x, y in dl:
                x = x.to(device, non_blocking=True)
                with amp_ctx(device):
                    f = net.forward_features(x)
                f = torch.nn.functional.normalize(f.float(), dim=-1)
                y = y.to(device)
                sum_f.index_add_(0, y, f)
                cnt_f.index_add_(0, y, torch.ones_like(y, dtype=torch.float))
        proto = sum_f / cnt_f.clamp_min(1)[:, None]
        miss = int((cnt_f == 0).sum())
        with torch.no_grad():
            W = torch.nn.functional.normalize(proto, dim=-1)
            k_ = getattr(net.head, "k", 1)
            if not hasattr(net.head, "weight"):
                # MLP 头等没有单个 weight 矩阵，原型初始化不适用
                print("head-init=prototype: 该分类头无 weight 属性（如 MLP 头），跳过原型初始化",
                      flush=True)
            elif net.head.weight.shape[0] != NCLS:
                # FIX(proto-multihead): 头部把每类展开成 rep 行（K 子中心 / 多分支），
                # rep 由 weight 的实际行数推出，避免用 head.k 推断（分支头没有 .k）。
                rep = max(1, net.head.weight.shape[0] // NCLS)
                Wk = W.repeat_interleave(rep, dim=0) + 0.02 * torch.randn_like(net.head.weight)
                net.head.weight.copy_(torch.nn.functional.normalize(Wk, dim=-1))
                print(f"head-init=prototype: 多头 rep={rep}（每类 {rep} 行）", flush=True)
            else:
                net.head.weight.copy_(W)
            if hasattr(net.head, "bias"):
                net.head.bias.zero_()
        print(f"head-init=prototype: 用 {NCLS - miss}/{NCLS} 类原型初始化分类头"
              f"（缺 {miss} 类）", flush=True)
    for _blk in net.visual.transformer:
        _blk.drop_path = a.drop_path
    if a.drop_path > 0:
        print(f"drop-path: {a.drop_path}（训练时随机整块跳过）", flush=True)
    sem = None
    if getattr(a, "semantic_smooth_file", None) and a.semantic_smooth_alpha > 0:
        _s = torch.load(a.semantic_smooth_file, map_location="cpu", weights_only=False)["sim"].float()
        sem = _s.to(device)
        print(f"semantic-smooth: alpha={a.semantic_smooth_alpha} 矩阵{tuple(_s.shape)}", flush=True)
    # SEM_OT: OTMatch 风格语义亲和矩阵 A（min-max 归一化 -> 按温度 softmax）
    sem_ot = None
    if a.sem_ot_lambda > 0:
        _mp = getattr(a, "semantic_smooth_file", None)
        if not _mp:
            print("sem-ot-lambda>0 但没给 --semantic-smooth-file，语义惩罚跳过", flush=True)
        else:
            _m = torch.load(_mp, map_location="cpu", weights_only=False)["sim"].float()
            # 逐行归一化：对角线上是该行最大值（99.7% 的行成立），归一到 1
            # FIX(sem-ot-topk): softmax+自校准在稀疏相似度矩阵上会退化成单位阵
            #（实测 temp=0.05 时对角权重 0.944、有效邻域 1.2 类，惩罚项等于 CE），
            # 改用 top-k 邻域 + alpha 混合：A[y,y]=1-alpha, A[y,c]=alpha*w_c (c∈topk)。
            _k = int(getattr(a, "sem_ot_topk", 20))
            _al = float(getattr(a, "sem_ot_alpha", 0.3))
            _m = _m.clone()
            _m.fill_diagonal_(0.0)
            _v, _i = _m.topk(min(_k, _m.shape[1] - 1), dim=1)
            _v = _v.clamp_min(0.0)
            _v = _v / _v.sum(1, keepdim=True).clamp_min(1e-9)
            _A = torch.zeros_like(_m)
            _A.scatter_(1, _i, _al * _v)
            _A[torch.arange(_A.shape[0]), torch.arange(_A.shape[0])] = 1.0 - _al
            sem_ot = _A.to(device)
            print(f"sem-ot(topk): lambda={a.sem_ot_lambda} alpha={_al} k={_k} "
                  f"对角={float(sem_ot.diagonal().mean()):.3f} "
                  f"行和={float(sem_ot.sum(1).mean()):.3f} "
                  f"近邻平均权重={float(_v.mean()):.4f}", flush=True)
    # OLTR_IMPL: 类原型（跨 batch 在线累计；由 fwd_loss 通过 nonlocal 更新）
    _proto = None; _cnt = None; _seen = None
    # LA: 均衡先验 logit 调整。必须在 oltr 守卫之外——否则不传 --oltr-loss 时
    # fwd_loss 会引用一个从未绑定的自由变量，首步直接 NameError。
    log_prior = torch.log(counts.clamp_min(1) / counts.sum()).to(device) if a.la_tau else None
    cw = None
    if getattr(a, "class_weight_file", None):
        _w = torch.load(a.class_weight_file, map_location="cpu", weights_only=False)["weight"].float()
        cw = (_w / _w.mean()).to(device)
        print(f"class-weight-file: 载入 {tuple(_w.shape)} min/max={float(_w.min()):.3f}/{float(_w.max()):.3f}", flush=True)
    elif a.class_weight_power > 0:
        w = counts.clamp_min(1).pow(-a.class_weight_power)
        cw = (w / w.mean()).to(device)
        print(f"class-weight-power={a.class_weight_power}: 类别权重 min/max="
              f"{float(cw.min()):.3f}/{float(cw.max()):.3f}", flush=True)
    print(f"trainable params: {net.n_trainable()/1e6:.3f} M")
    supcon_head = None
    if a.supcon_lambda > 0:
        with torch.no_grad():
            _fdim = net.forward_features(torch.zeros(2, 3, 224, 224, device=device)).shape[-1]
        if a.supcon_dim > 0:
            supcon_head = torch.nn.Sequential(
                torch.nn.Linear(_fdim, a.supcon_dim), torch.nn.ReLU(inplace=True),
                torch.nn.Linear(a.supcon_dim, a.supcon_dim)).to(device)
            print(f"SupCon: lambda={a.supcon_lambda} temp={a.supcon_temp} "
                  f"投影头 {_fdim}->{a.supcon_dim}", flush=True)
        else:
            print(f"SupCon: lambda={a.supcon_lambda} temp={a.supcon_temp} 直接用骨干特征", flush=True)

    # 分类头是随机初始化的、且要在冻结特征上学 750 类，需要比适配模块高一个量级的学习率；
    # 两者共用一个小 lr 是早期学得极慢的主因（本机对照已证实）。
    head_params = [p for n, p in net.named_parameters()
                   if p.requires_grad and n.startswith("head.")]
    other_params = [p for n, p in net.named_parameters()
                    if p.requires_grad and not n.startswith("head.")]
    lr_head = a.lr_head if a.lr_head > 0 else a.lr * a.lr_head_mult
    base_lrs = []
    groups = []

    # --unfreeze-blocks 解冻的那些**完整** block 权重单独走小一个量级的学习率：
    # 完整权重和低秩增量能承受的步长差一个数量级，混在一起会给前者过大的步长。
    full_params = []
    if a.unfreeze_blocks and a.lr_full_mult != 1.0:
        import re as _re2
        full_params = [p for n, p in net.named_parameters()
                       if p.requires_grad and not n.startswith("head.")
                       and _re2.match(r"visual\.transformer\.\d+\.", n)
                       and ".A_" not in n and ".B_" not in n and ".ln_" not in n]
        if full_params:
            keep = {id(p) for p in full_params}
            other_params = [p for p in other_params if id(p) not in keep]
            print(f"unfreeze-blocks: {len(full_params)} 个完整 block 权重用 lr="
                  f"{a.lr * a.lr_full_mult:g}，其余 PEFT 参数用 lr={a.lr:g}", flush=True)

    def _add(ps, lr, wd):
        """按学习率建组，同时把 1-D 参数（LayerNorm 的 γ/β、各种 bias、可学 logit 温度）
        拆到 weight_decay=0 的独立组。

        这是 open_clip `no_weight_decay()` 的做法（它显式排除 positional_embedding/
        class_embedding 这类 1-D 参数）。对 γ/β 施加 wd 会持续把它们拉向 0，
        在解冻 LayerNorm 之后会直接损害域偏移下的表现。
        """
        decay = [p for p in ps if p.ndim >= 2]
        nodecay = [p for p in ps if p.ndim < 2]
        for part, w in ((decay, wd), (nodecay, 0.0)):
            if part:
                groups.append({"params": part, "lr": lr, "weight_decay": w})
                base_lrs.append(lr)

    if full_params and a.lr_decay != 1.0:
        import re as _re_full
        full_ids = {id(p) for p in full_params}
        full_buckets = {}
        for n, p in net.named_parameters():
            if id(p) in full_ids:
                m = _re_full.search(r"transformer\.(\d+)\.", n)
                if m:
                    full_buckets.setdefault(int(m.group(1)), []).append(p)
        for i in sorted(full_buckets):
            _add(full_buckets[i], a.lr * a.lr_full_mult *
                 a.lr_decay ** (len(net.visual.transformer) - 1 - i), a.wd)
    elif full_params:
        _add(full_params, a.lr * a.lr_full_mult, a.wd)
    if other_params and a.lr_decay != 1.0:
        # 分层学习率衰减（CLIP 微调标准做法）：越靠后的 block 学习率越大。
        import re as _re
        nb = len(net.visual.transformer)
        other_ids = {id(p) for p in other_params}
        buckets, misc = {}, []
        for n, p in net.named_parameters():
            if id(p) not in other_ids:
                continue
            # 注意：本仓库的 visual.transformer 是 nn.ModuleList，参数名是
            # `visual.transformer.<i>.…`；旧正则只找 `resblocks.<i>.`（TorchScript 归档里的
            # 叫法），在本地结构下**永远匹配不到**，于是所有参数都掉进 misc 用同一个 lr——
            # 也就是说 --lr-decay 一直是静默失效的死代码。两种写法都接受。
            m = _re.search(r"(?:resblocks|transformer)\.(\d+)\.", n)
            (buckets.setdefault(int(m.group(1)), []).append(p) if m else misc.append(p))
        _add(misc, a.lr, a.wd)
        for i in sorted(buckets):
            _add(buckets[i], a.lr * (a.lr_decay ** (nb - 1 - i)), a.wd)
        print(f"lr-decay: {a.lr_decay} -> block lr {a.lr*(a.lr_decay**11):.2e} .. {a.lr:.2e}",
              f"({len(buckets)} 个 block 桶 / {len(misc)} 个非 block 参数)", flush=True)
    elif other_params:
        _add(other_params, a.lr, a.wd)
    if head_params:
        _add(head_params, lr_head, a.wd)
    params = [p for g in groups for p in g["params"]]
    if supcon_head is not None:
        _add(list(supcon_head.parameters()), a.lr, a.wd)
    opt = torch.optim.AdamW(groups)
    # 漂移惩罚的锚点：初始化时的骨干/PEFT 参数（分类头是随机初始化的，不锚定）
    anchor = {n: p.detach().clone() for n, p in net.named_parameters()
              if p.requires_grad and not n.startswith("head.")} if a.drift_penalty > 0 else {}
    print(f"lr: adapters={a.lr:g} head={lr_head:g} "
          f"(n_adapt={len(other_params)} n_head={len(head_params)})")
    steps_per_epoch = len(tr_dl)
    total = steps_per_epoch * a.epochs
    warm = max(1, int(total * a.warmup))

    def lr_at(step, base):
        if step < warm:
            return base * step / warm
        p = (step - warm) / max(1, total - warm)
        return base * 0.5 * (1 + math.cos(math.pi * p))

    ref_net = None
    ref_is_adapted = False
    if a.feature_anchor_ckpt:
        if a.feature_anchor <= 0:
            raise SystemExit("--feature-anchor-ckpt 需要同时给 --feature-anchor > 0")
        ref_net = build_model(a, NCLS).to(device)
        _pl = torch.load(a.feature_anchor_ckpt, map_location="cpu", weights_only=False)
        _key = next(k for k in ("model_swad", "model_swa", "model_ema", "model") if k in _pl)
        _miss, _unexp = ref_net.load_state_dict(_pl[_key], strict=False)
        ref_net.eval()
        ref_net.requires_grad_(False)
        ref_is_adapted = True
        print(f"feature anchor: ckpt={os.path.basename(a.feature_anchor_ckpt)} ({_key}) "
              f"missing={len(_miss)} unexpected={len(_unexp)} lambda={a.feature_anchor}", flush=True)
    elif a.feature_anchor > 0:
        from .clip_vit import load_official_visual
        ref_net = load_official_visual().to(device).eval()
        ref_net.requires_grad_(False)
        print(f"feature anchor: lambda={a.feature_anchor}", flush=True)
    more_step, more_total = [0], [1]   # MORE_TAIL 调度用
    step_state[0] = 0
    marg_state = [None]   # 运行平均的预测类别边缘（batch 16 单批噪声太大，不能直接用）
    ep_state = [1]        # 供 fwd_loss 读取当前 epoch（coteach warmup 用）
    super_state = [None]   # SUPERLOSS: τ 的滑动值
    teach_net = None
    if a.coteach_keep > 0 and a.teacher_ckpt:
        teach_net = load_teacher_net(a.teacher_ckpt, device)
        print(f"coteach: 教师已载入 {a.teacher_ckpt}，keep={a.coteach_keep} "
              f"warmup={a.coteach_warmup}", flush=True)
    elif a.coteach_keep > 0:
        print(f"coteach: 自步小损失筛选 keep={a.coteach_keep} warmup={a.coteach_warmup}", flush=True)
    ms_cycle = [int(x) for x in a.multi_scale.split(",") if x] if a.multi_scale else []
    ema = EMA(params, a.ema) if a.ema > 0 else None

    from .training_metrics import PlainTrainingAccuracy
    plain_accuracy = PlainTrainingAccuracy()

    def fwd_loss(xm, ya_, ybb, lam_, nf=None, idx=None):
        """一次前向 + 损失构造。SAM 要在扰动点再算一次，所以抽成函数。
        mixup/cutmix 必须在外面算好再传进来——否则两次调用会重采样，
        上升步和下降步就落在不同的 batch 上了（SAM 会失效）。"""
        with amp_ctx(device):
            # FIX(oltr+anchor): 统一走 forward_features+head 并**始终传 target**。
            # 原 anchor 分支用 net.head(feat_) 丢掉了 target → ArcFace margin 静默关闭；
            # 且 feat_ 仅在 anchor 开启时非 None → --oltr-loss 静默失效。
            feat_ = net.forward_features(xm)
            out_ = net.head(feat_, (ya_ if lam_ == 1.0 else None))
            if log_prior is not None:
                out_ = out_ + a.la_tau * log_prior[None, :]
            # SOFT_TARGET: 教师分支不应对原标签施加 target margin
            out_soft_ = None
            if soft_q_bank is not None or online_teachers:
                out_soft_ = net.head(feat_)
                if log_prior is not None:
                    out_soft_ = out_soft_ + a.la_tau * log_prior[None, :]

            # Metrics only: first unperturbed pass, no additional backbone call.
            with torch.no_grad():
                plain_logits = out_soft_ if out_soft_ is not None else net.head(feat_.detach())
                plain_accuracy.observe(step_state[0], plain_logits, ya_)

            def per_sample(o, t):
                if a.loss == "soft":
                    if online_teachers:
                        _q = online_targets(xm)
                        _hard = hard_loss_mix(o, t, a.ls, a.mix_lambda, a.gce_q)
                        _soft = -(torch.nn.functional.log_softmax(
                            out_soft_.float(), dim=1) * _q).sum(-1)
                        return (1.0 - a.online_alpha) * _hard + a.online_alpha * _soft
                    if soft_q_bank is not None:
                        if idx is None:
                            raise RuntimeError("SOFT_TARGET 需要逐样本 idx（请检查 TRSET）")
                        _a = soft_alpha_bank[idx].view(-1, 1)
                        _q = soft_q_bank[idx]
                        if a.soft_hard_loss == "poly":
                            _logp = torch.nn.functional.log_softmax(o.float(), dim=1)
                            _py = _logp.gather(1, t.view(-1, 1)).squeeze(1)
                            _hard = -_py + a.poly_eps * (1.0 - _py.exp())
                        elif a.soft_hard_loss == "mix":
                            _hard = hard_loss_mix(o, t, a.ls, a.mix_lambda, a.gce_q)
                        else:
                            _hard = torch.nn.functional.cross_entropy(
                                o.float(), t, label_smoothing=a.ls, reduction="none")
                        _soft = -(torch.nn.functional.log_softmax(
                            out_soft_.float() / a.soft_temp, dim=1) * _q).sum(-1) * (a.soft_temp ** 2)
                        return (1.0 - _a.squeeze(1)) * _hard + _a.squeeze(1) * _soft
                    # OOF_SOFT: 硬标签 + 袋外软目标混合
                    _t1 = torch.nn.functional.one_hot(t, o.shape[1]).float()
                    _sg = oof_bank[idx] if (idx is not None and oof_bank is not None) else _t1
                    _mix = a.oof_alpha * _t1 + (1.0 - a.oof_alpha) * _sg
                    return -(torch.nn.functional.log_softmax(o.float(), dim=1) * _mix).sum(-1)
                if a.loss == "ce":
                    if sem is not None:  # SEM_SMOOTH: 语义软标签
                        _t = torch.nn.functional.one_hot(t, o.shape[1]).float()
                        _t = (1 - a.semantic_smooth_alpha) * _t + a.semantic_smooth_alpha * sem[t]
                        return -(torch.nn.functional.log_softmax(o.float(), dim=1) * _t).sum(-1)
                    return F.cross_entropy(o, t, label_smoothing=a.ls,
                                           weight=cw, reduction="none")
                logp = F.log_softmax(o.float(), dim=1)
                py = logp.gather(1, t.view(-1, 1)).squeeze(1)
                if a.loss == "mix":   # MIX_LOSS: CE 与 GCE 混合（cw 由外层 _w 统一施加，此处不重复加权）
                    _ce = F.cross_entropy(o, t, label_smoothing=a.ls, reduction="none")
                    _gce = -torch.expm1(a.gce_q * py) / a.gce_q
                    return (1.0 - a.mix_lambda) * _ce + a.mix_lambda * _gce
                if a.loss == "mae":   # MAE_LOSS: L1 对 one-hot（NLPrompt CVPR25）
                    _t = torch.nn.functional.one_hot(t, o.shape[1]).float()
                    return (torch.softmax(o.float(), dim=1) - _t).abs().sum(1)
                if a.loss == "cmae":   # CMAE_LOSS: 干净子集 CE(+GCE 混合) + 噪声子集 MAE（NLPrompt Eq.11）
                    _ce = F.cross_entropy(o, t, label_smoothing=a.ls, reduction="none")
                    if a.mix_lambda > 0:   # CMAE_MIX: 干净子集改用 CE+GCE 混合（补回 mix 收益）
                        _ce = (1.0 - a.mix_lambda) * _ce \
                              + a.mix_lambda * (-torch.expm1(a.gce_q * py) / a.gce_q)
                    _t1 = torch.nn.functional.one_hot(t, o.shape[1]).float()
                    _mae = (torch.softmax(o.float(), dim=1) - _t1).abs().sum(1)
                    if nf is None:
                        return _ce
                    return torch.where(nf.bool(), a.cmae_mae_weight * _mae, _ce)
                if a.loss == "focal":
                    _pt = py.exp().clamp(1e-6, 1.0)
                    return (1.0 - _pt).pow(a.focal_gamma) * (-py)
                if a.loss == "poly":
                    return (-py) + a.poly_eps * (1.0 - py.exp())
                if a.loss == "tce":
                    return (1.0 - py.exp().clamp(1e-6, 1.0).pow(a.tce_t)) / max(a.tce_t, 1e-6)
                if a.loss == "gce":
                    return -torch.expm1(a.gce_q * py) / a.gce_q
                if a.loss == "sce":
                    p_ = logp.exp()
                    rce = -(p_ * (1 - p_).clamp_min(1e-7).log()).sum(1)
                    return a.sce_alpha * (-py) + (1 - a.sce_alpha) * rce
                soft = F.softmax(o.float(), dim=1).detach()
                return -((1 - a.boot_beta) * py + a.boot_beta * (soft * logp).sum(1))

            def _w(ls_, t_):
                return ls_ if cw is None else ls_ * cw[t_]

            if lam_ == 1.0:
                ps = _w(per_sample(out_, ya_), ya_)
            else:
                ps = (lam_ * _w(per_sample(out_, ya_), ya_)
                      + (1 - lam_) * _w(per_sample(out_, ybb), ybb))
            # SAMPLE_WEIGHT: 域密度比软重加权（IWERM）
            _wnorm = None
            if sw_bank is not None and idx is not None:
                # SW_ANNEAL: 先局部权重、后期拉平到 1
                _epoch = ep_state[0]
                _warm = max(0, a.sw_warmup_epoch)
                if _epoch <= _warm:
                    _wv = torch.ones_like(sw_bank[idx])
                elif a.sw_anneal_epoch > 0:
                    # First post-warmup epoch uses w; epoch E_flat reaches 1.
                    _span = a.sw_anneal_epoch - _warm - 1
                    _p = (1.0 if _span <= 0 else
                          min(max((_epoch - _warm - 1) / float(_span), 0.0), 1.0))
                    _wv = sw_bank[idx] + (1.0 - sw_bank[idx]) * _p
                else:
                    _wv = sw_bank[idx]
                ps = ps * _wv
                _wnorm = _wv
            # SUPERLOSS: 高损失样本梯度有界化（τ = 损失滑动分位数）
            if a.superloss_beta > 0:
                with torch.no_grad():
                    _qt = torch.quantile(ps.detach().float(), a.superloss_q)
                    super_state[0] = (_qt if super_state[0] is None
                                      else a.superloss_ema * super_state[0]
                                      + (1.0 - a.superloss_ema) * _qt)
                _d = ps - super_state[0]
                ps = _d * torch.sigmoid(a.superloss_beta * _d) + super_state[0]
            if a.sw_normalize and _wnorm is not None:
                loss_ = ps.sum() / _wnorm.sum().clamp_min(1e-8)
            else:
                loss_ = ps.mean()
            # COTEACH: 丢弃每个 batch 中 loss 最大的 keep 比例（小损失样本更可能是干净样本）
            if a.coteach_keep > 0 and ep_state[0] > a.coteach_warmup:
                with torch.no_grad():
                    if teach_net is not None:
                        _sel = torch.nn.functional.cross_entropy(
                            teach_net(xm).float(), ya_, reduction="none")
                    else:
                        _sel = ps.detach()
                _k = max(1, int(round(ps.numel() * (1.0 - a.coteach_keep))))
                _idx = torch.topk(_sel, _k, largest=False).indices
                loss_ = ps[_idx].mean()
            # CAL_LOSS: 反事实注意力（Rao et al. ICCV2021）
            if a.cal_lambda > 0 and getattr(net, "patch_attn", None) is not None:
                with amp_ctx(device):
                    net.attn_off = True
                    _out_cf = net.head(net.forward_features(xm), None)
                    net.attn_off = False
                _yy = ya_.view(-1, 1)
                _pf = out_.float().softmax(1).gather(1, _yy).squeeze(1)
                _pc = _out_cf.float().softmax(1).gather(1, _yy).squeeze(1).detach()
                loss_ = loss_ - a.cal_lambda * (_pf - _pc).mean()
            # MORE_TAIL: L += alpha(tau)*mean(pi_y * M(x))，alpha=A*sin(pi*tau/T)
            if getattr(net.head, "more_rank", 0) > 0:
                _M = net.head.more_discrepancy(xm)
                _pi = (1.0 / counts.clamp_min(1)).to(_M.device)
                _pi = (_pi / _pi.mean())[ya_]
                _tau = more_step[0] / max(1, more_total[0])
                _al = a.more_amp * math.sin(math.pi * min(_tau, 1.0))
                loss_ = loss_ + _al * (_pi * _M).mean()
            # OTMATCH: expected semantic cost of the prediction under the (noisy) label; C detached.
            if a.otm_lambda > 0 and lam_ == 1.0:
                _C = otm_cost(net.head)
                _p = torch.softmax(out_.float(), dim=1)
                loss_ = loss_ + a.otm_lambda * (_C[ya_] * _p).sum(1).mean()
            # SEM_OT: 用语义亲和矩阵惩罚“语义远邻上的高置信预测”
            if sem_ot is not None and a.sem_ot_lambda > 0:
                _p = torch.softmax(out_.float(), dim=1)
                _aff = (sem_ot[ya_] * _p).sum(1).clamp_min(1e-6)
                loss_ = loss_ + a.sem_ot_lambda * (-_aff.log()).mean()
            # ELR_LOSS: log(1-<p,t>) 抑制记忆噪声，并原地 EMA 更新目标库
            if a.elr_lambda > 0 and idx is not None and ep_state[0] > a.elr_warmup:
                if elr_state[0] is None:
                    elr_state[0] = torch.zeros(len(tr_rows), out_.shape[1],
                                               device=out_.device)
                    print(f"ELR: lambda={a.elr_lambda} beta={a.elr_beta} "
                          f"warmup={a.elr_warmup} 目标库={tuple(elr_state[0].shape)}",
                          flush=True)
                _q = torch.softmax(out_.float(), dim=1)
                _tgt = elr_state[0][idx]
                _dot = (_q * _tgt).sum(1).clamp(max=1.0 - 1e-6)
                loss_ = loss_ + a.elr_lambda * (-torch.log(1.0 - _dot)).mean()
                with torch.no_grad():
                    _new = a.elr_beta * _tgt + (1.0 - a.elr_beta) * _q.detach()
                    _new = _new / _new.sum(1, keepdim=True).clamp_min(1e-9)
                    elr_state[0][idx] = _new
        if a.oltr_loss > 0 and feat_ is not None:  # OLTR_IMPL: 原型对齐（跨 batch 累计）
            nonlocal _proto, _cnt, _seen
            _f = torch.nn.functional.normalize(feat_.float(), dim=-1)
            if _proto is None or _proto.shape[1] != _f.shape[1] or _proto.device != _f.device:
                _proto = torch.zeros(NCLS, _f.shape[1], device=_f.device)
                _cnt = torch.zeros(NCLS, device=_f.device)
                _seen = torch.zeros(NCLS, dtype=torch.bool, device=_f.device)
            with torch.no_grad():
                _proto.index_add_(0, ya_, _f)
                _cnt.index_add_(0, ya_, torch.ones_like(ya_, dtype=torch.float))
                _seen |= torch.zeros(NCLS, dtype=torch.bool, device=_f.device).scatter_(0, ya_, True)
                _pc = _proto / _cnt.clamp_min(1)[:, None]
                _pn = torch.nn.functional.normalize(_pc, dim=-1)
            _m = _seen[ya_]
            if _m.any():
                _cos = torch.nn.functional.cosine_similarity(_f[_m], _pn[ya_[_m]], dim=-1)
                loss_ = loss_ + a.oltr_loss * (1.0 - _cos).mean()
        if ref_net is not None:      # 函数空间锚定：特征与冻结参考的余弦漂移
            with torch.no_grad():
                ref = ref_net.forward_features(xm) if ref_is_adapted else ref_net(xm)
            loss_ = loss_ + a.feature_anchor * (
                1.0 - F.cosine_similarity(feat_.float(), ref.float(), dim=-1)).mean()
        if anchor:                   # L2-SP 漂移惩罚必须在 backward 之前加进 loss
            loss_ = loss_ + a.drift_penalty * sum(
                (p - anchor[n]).pow(2).sum() for n, p in net.named_parameters() if n in anchor)
        if a.accum > 1:
            loss_ = loss_ / a.accum
        if a.marginal_penalty > 0:
            with torch.no_grad():
                m_ = out_.float().softmax(1).mean(0)
                marg_state[0] = m_ if marg_state[0] is None else 0.99 * marg_state[0] + 0.01 * m_
            u_ = torch.full_like(marg_state[0], 1.0 / marg_state[0].numel())
            loss_ = loss_ + a.marginal_penalty * (
                marg_state[0] * (marg_state[0].clamp_min(1e-8).log() - u_.log())).sum()
        if a.consistency_lambda > 0:
            r2 = max(224, int(round(xm.shape[-1] * 0.85)))
            xm2 = torch.nn.functional.interpolate(xm, size=(r2, r2), mode="bilinear",
                                                  align_corners=False)
            with amp_ctx(device):
                out2_ = net(xm2, target=(ya_ if lam_ == 1.0 else None))
            p1_ = out_.float().softmax(1).clamp_min(1e-8)
            p2_ = out2_.float().softmax(1).detach().clamp_min(1e-8)
            loss_ = loss_ + a.consistency_lambda * (
                p2_ * (p2_.log() - p1_.log())).sum(1).mean()
        if a.supcon_lambda > 0 and lam_ == 1.0:
            with torch.no_grad():
                _tr = (out_.detach().float().argmax(1) == ya_)
            if int(_tr.sum()) >= 2:
                _feat = net.forward_features(xm)[_tr]
                if supcon_head is not None:
                    _feat = supcon_head(_feat)
                _feat = torch.nn.functional.normalize(_feat.float(), dim=-1)
                _lab = ya_[_tr]
                _sim = _feat @ _feat.t() / a.supcon_temp
                _n = _sim.shape[0]
                _m = torch.eye(_n, device=_sim.device, dtype=torch.bool)
                _pos = (_lab.view(-1, 1) == _lab.view(1, -1)) & (~_m)
                if bool(_pos.any()):
                    _sim = _sim.masked_fill(_m, -1e4)
                    _logp = torch.log_softmax(_sim, dim=1)
                    _posf = _pos.float()
                    loss_ = loss_ + a.supcon_lambda * (
                        -(_logp * _posf).sum(1) / _posf.sum(1).clamp_min(1.0)).mean()
        # OGC / TGP：可信（预测==标签）vs 不可信分组损失，供两段式梯度干预使用
        gt_grp = gu_grp = None
        if (a.ogc_ratio > 0 or a.tgp_lambda > 0) and lam_ == 1.0:
            with torch.no_grad():
                _prb = out_.detach().float().softmax(1)
                _cf, _pi = _prb.max(1)
                _m = (_pi == ya_)
                if a.trust_conf > 0:
                    _m = _m & (_cf > a.trust_conf)
            if bool(_m.any()):
                gt_grp = ps[_m].mean()
            if bool((~_m).any()):
                gu_grp = ps[~_m].mean()
        return loss_, out_, ya_, gt_grp, gu_grp

    sam = None
    if a.sam_rho > 0:
        if a.accum != 1:
            raise SystemExit("SAM 暂不支持与 --accum 同用（累积会破坏上升/下降两步的配对）")
        if a.sam_on:
            ps = [p for n, p in net.named_parameters()
                  if p.requires_grad and (".ln_" in n or n.startswith("visual.ln_"))]
            tag = "仅 LayerNorm γ/β"
        else:
            ps, tag = params, "全部可训练参数"
        from .score79_sam import Score79SAM
        sam = Score79SAM(opt, ps, rho=a.sam_rho, alpha=a.gsam_alpha, outer_clip=a.sam_outer_clip)
        print(f"SAM: rho={a.sam_rho} 扰动集={tag} "
              f"({len(sam.params)} 张量 / {sum(p.numel() for p in sam.params)/1e6:.4f}M，约占"
              f" {100*sum(p.numel() for p in sam.params)/max(1,sum(p.numel() for p in params)):.2f}%)",
              flush=True)
    from .epoch_checkpoints import RollingEpochSaver
    epoch_saver = RollingEpochSaver(net, a, RUNS) if not a.score79_max_steps else None
    history = []
    best = {"macro": -1}
    best_cand = -1.0   # 以「本轮评测选中的那个指标」自身的历史最优为准（见下方说明）
    step = 0
    more_total[0] = total   # MORE_TAIL: 正弦调度的 T
    t0 = time.time()
    swa_sum, swa_n = {}, 0
    swad_sum, swad_n = ({} if a.swa_every > 0 else None), 0   # SWAD：GPU 上密集累积
    dropped_n = [0]
    drop_idx = None
    dyn_ema = torch.zeros(len(tr_rows)) if a.dynfilter_frac > 0 else None
    for epoch in range(1, a.epochs + 1):
        net.train()
        ep_state[0] = epoch
        if (a.dynfilter_frac > 0 and epoch > a.dynfilter_warmup
                and dyn_ema is not None and len(dyn_ema) == len(tr_rows)):
            _k = int(len(tr_rows) * a.dynfilter_frac)
            if _k > 0:
                _keep = torch.topk(dyn_ema, len(tr_rows) - _k, largest=False).indices.sort().values.tolist()
                _prev = len(tr_rows)
                tr_rows = [tr_rows[i] for i in _keep]
                dyn_ema = torch.zeros(len(tr_rows))
                tr_dl = DataLoader(TRSET(tr_rows, tr_tf, not a.no_cache), batch_size=a.batch,
                                   shuffle=True, num_workers=a.workers,
                                   pin_memory=a.workers > 0, drop_last=True)
                print(f"dynfilter: 第 {epoch} 轮剔除损失最高 {_k} 张（{_prev} -> {len(tr_rows)}），EMA 库重置", flush=True)
        from .crop_curriculum import crop_min_for_epoch
        crop_ep = crop_min_for_epoch(a.crop_min, a.crop_min_final, epoch, a.epochs, a.crop_ramp_start)
        print(f"crop curriculum: epoch {epoch} -> crop_min={crop_ep:.6f}", flush=True)
        if ms_cycle or a.crop_min_final is not None:
            r_ep = ms_cycle[(epoch - 1) % len(ms_cycle)] if ms_cycle else a.res
            tr_dl.dataset.transform = train_transform(
                res=r_ep, crop_min=crop_ep, color_jitter=a.color_jitter, pre_resize=a.pre_resize,
                randaugment=a.randaugment, erase=a.erase, randaug_mag=a.randaug_mag,
                blur=a.blur_aug, jpeg_aug=a.jpeg_aug)
            print(f"multi-scale: epoch {epoch} -> res={r_ep}", flush=True)
        if a.arc_drop_epoch and epoch == a.arc_drop_epoch and drop_idx is None:
            # 子中心 ArcFace 的剔除阶段：模型已具备判别力，用它的预测找
            # 「预测!=标签 且 高置信」的可疑噪声样本，从剩余训练中剔除。
            # （原论文机制：噪声样本躲进非主导子中心 -> 剔除后恢复类内紧致度）
            net.eval()
            dl = DataLoader(TrainSet(tr_rows, eval_transform(res=a.res), not a.no_cache),
                            batch_size=a.batch, shuffle=False,
                            num_workers=a.workers, pin_memory=True)
            bad, seen = set(), 0
            with torch.no_grad():
                for x, y in dl:
                    x = x.to(device, non_blocking=True)
                    with amp_ctx(device):
                        conf, pred = net(x).float().softmax(1).max(1)
                    y = y.to(device)
                    for b in range(x.shape[0]):
                        i = seen + b
                        if int(pred[b]) != int(y[b]) and float(conf[b]) > a.arc_drop_conf:
                            bad.add(i)
                    seen += x.shape[0]
            drop_idx = bad
            dropped_n[0] = len(bad)
            tr_rows = [r for i, r in enumerate(tr_rows) if i not in drop_idx]
            print(f"arc-drop: 剔除可疑噪声 {len(bad)}/{seen} 张（预测!=标签 且 conf>{a.arc_drop_conf}），"
                  f"剩余训练 {len(tr_rows)} 张，继续 {a.epochs - epoch} 轮", flush=True)
            tr_dl = DataLoader(TRSET(tr_rows, tr_tf, not a.no_cache), batch_size=a.batch,
                               shuffle=True, num_workers=a.workers, pin_memory=a.workers > 0,
                               drop_last=True)
            net.train()
        plain_accuracy.reset_epoch()
        run_loss, seen, correct = 0.0, 0, 0
        t_epoch = time.time()
        for i, _batch in enumerate(tr_dl):
            idx_b = None
            if len(_batch) == 4:
                x, y, nf, idx_b = _batch
                nf = nf.to(device, non_blocking=True)
                idx_b = idx_b.to(device, non_blocking=True)
            elif len(_batch) == 3:
                x, y, nf = _batch
                nf = nf.to(device, non_blocking=True)
            else:
                x, y = _batch
                nf = None
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = lr_at(step, base)
            step += 1
            more_step[0] = step   # MORE_TAIL
            step_state[0] = step
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            xm, ya, ybb, lam = mixup_cutmix(x, y, a.mixup, a.cutmix)
            if sam is not None:
                loss, out, _, _, _ = fwd_loss(xm, ya, ybb, lam, nf, idx_b)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite first SAM loss")
                loss.backward()
                sam.first_step()                             # 上升：推到邻域边界
                loss_p, _, _, _, _ = fwd_loss(xm, ya, ybb, lam, nf, idx_b)    # 同一个 batch 重算
                if not bool(torch.isfinite(loss_p)):
                    sam.restore()
                    raise FloatingPointError("Nonfinite second SAM loss")
                loss_p.backward()
                sam.second_step()                            # 还原 + 基准优化器 step
                if ema:
                    ema.update(params)
            else:
                loss, out, _, gt_grp, gu_grp = fwd_loss(xm, ya, ybb, lam, nf, idx_b)
                if (a.ogc_ratio > 0 or a.tgp_lambda > 0) and a.accum == 1:
                    # OGC/TGP：两段式反传——先可信组，再不可信组并按规则修正，最后合并
                    opt.zero_grad(set_to_none=True)
                    if gt_grp is not None:
                        gt_grp.backward(retain_graph=True)
                    gc = [(p, p.grad.detach().clone()) for p in params if p.grad is not None]
                    opt.zero_grad(set_to_none=True)
                    if gu_grp is not None:
                        gu_grp.backward()
                    if gc:
                        nt = float(torch.sqrt(sum((g * g).sum() for _, g in gc)).clamp_min(1e-12))
                        _gs = [p.grad for p in params if p.grad is not None]
                        nu = float(torch.sqrt(sum((g * g).sum() for g in _gs))) if _gs else 0.0
                        if a.ogc_ratio > 0 and nu > a.ogc_ratio * nt:      # 限制不可信组范数
                            s = a.ogc_ratio * nt / max(nu, 1e-12)
                            for p in params:
                                if p.grad is not None:
                                    p.grad.mul_(s)
                        if a.tgp_lambda > 0:                              # 剔除冲突的平行分量
                            for p, g in gc:
                                if p.grad is None:
                                    continue
                                dot = float((p.grad * g).sum())
                                if dot < 0.0:
                                    p.grad.add_(g, alpha=-(1.0 - a.tgp_lambda) * dot / (nt * nt))
                        for p, g in gc:                                   # 合并可信梯度
                            if p.grad is None:
                                p.grad = g.clone()
                            else:
                                p.grad.add_(g)
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if ema:
                        ema.update(params)
                else:
                    loss.backward()
                    if (i + 1) % a.accum == 0:
                        torch.nn.utils.clip_grad_norm_(params, 5.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        if ema:
                            ema.update(params)
            if swad_sum is not None and epoch > a.epochs - a.swa_epochs                     and (i + 1) % a.swa_every == 0:
                with torch.no_grad():
                    for n_, p_ in net.named_parameters():
                        if p_.requires_grad:
                            q_ = p_.detach().float()
                            if n_ in swad_sum:
                                swad_sum[n_].add_(q_)
                            else:
                                swad_sum[n_] = q_.clone()
                    swad_n += 1
            if dyn_ema is not None and idx_b is not None:
                with torch.no_grad():
                    _psce = torch.nn.functional.cross_entropy(
                        out.detach().float(), ya, reduction="none").cpu()
                    dyn_ema[idx_b.cpu()] = (a.dynfilter_ema * dyn_ema[idx_b.cpu()]
                                            + (1.0 - a.dynfilter_ema) * _psce)
            if epoch_saver is not None:
                epoch_saver.observe(i + 1)
            run_loss += float(loss.detach()) * x.shape[0]
            seen += x.shape[0]
            with torch.no_grad():
                correct += int((out.float().argmax(1) == ya).sum())
            if i % a.log_every == 0:
                el = time.time() - t_epoch
                print(f"ep{epoch} {i}/{steps_per_epoch} loss={run_loss/max(seen,1):.3f} "
                      f"acc_plain={plain_accuracy.value:.3f} acc_margin={correct/max(seen,1):.3f} lr_h={lr_at(step, base_lrs[-1]):.2e} "
                      f"{seen/max(el,1e-9):.0f} img/s", flush=True)
            if a.score79_max_steps and step >= a.score79_max_steps:
                print("SCORE79_MAX_STEPS_REACHED", step, flush=True)
                break
        if epoch_saver is not None:
            epoch_saver.finish_epoch(epoch)
        if a.no_eval:
            history.append({"epoch": epoch, "loss": run_loss / max(seen, 1),
                            "train_acc_est": plain_accuracy.value, "train_acc_plain": plain_accuracy.value, "train_acc_margin": correct / max(seen, 1)})
            print(f"ep{epoch} done loss={run_loss/max(seen,1):.3f} "
                  f"acc_plain={plain_accuracy.value:.3f} acc_margin={correct/max(seen,1):.3f}", flush=True)
            os.makedirs(RUNS, exist_ok=True)
            payload = {"model": net.state_dict(), "args": vars(a), "epoch": epoch,
                       "full_data": True}
            if ema:
                backup = [p.detach().clone() for p in params]
                ema.copy_to(params)
                payload["model_ema"] = {k: v.clone() for k, v in net.state_dict().items()}
                for p, b in zip(params, backup):
                    p.detach().copy_(b)
            torch.save(payload, os.path.join(RUNS, a.tag + ".pt"))
            if a.swa_epochs > 0 and epoch > a.epochs - a.swa_epochs:
                with torch.no_grad():
                    for n_, p_ in net.named_parameters():
                        if p_.requires_grad:
                            t_ = p_.detach().float().cpu()
                            swa_sum[n_] = t_ if n_ not in swa_sum else swa_sum[n_] + t_
                swa_n += 1
            continue
        m, logits, labels = evaluate(net, va_dl, device, counts, n_cls=NCLS)
        rec = {"epoch": epoch, "loss": run_loss / max(seen, 1),
               "train_acc_est": plain_accuracy.value, "train_acc_plain": plain_accuracy.value, "train_acc_margin": correct / max(seen, 1), **m}
        if ema:
            backup = [p.detach().clone() for p in params]
            ema.copy_to(params)
            me, _, _ = evaluate(net, va_dl, device, counts, n_cls=NCLS)
            for p, b in zip(params, backup):
                p.detach().copy_(b)
            rec_ema = {f"ema_{k}": v for k, v in me.items()}
            rec.update(rec_ema)
        history.append(rec)
        if a.swa_epochs > 0 and epoch > a.epochs - a.swa_epochs:
            with torch.no_grad():
                for n_, p_ in net.named_parameters():
                    if p_.requires_grad:
                        t_ = p_.detach().float().cpu()
                        swa_sum[n_] = t_ if n_ not in swa_sum else swa_sum[n_] + t_
            swa_n += 1
        print("EVAL", json.dumps(rec, ensure_ascii=False), flush=True)
        cand = rec.get("ema_macro_sup5") if ema else None
        cand = cand if cand is not None else m["macro_sup5"]
        # 【修复】原条件是 cand > best["macro"]，而 best["macro"] 存的是当轮的**原始** macro。
        # 原始 macro 全程上升，所以这个条件几乎每轮都触发 -> 存档被反复覆盖，
        # 最终文件里的 model_ema 是**最后一轮**的 EMA，而不是 EMA 峰值那一轮。
        # 高容量+RA 的配置峰值出现在 ep9-12、之后回落，于是 SWA（末 6 轮平均）与
        # 末轮 EMA 都错过了峰值 —— ub4ra 就是这么丢分的（训练峰值 0.7762，导出只有 0.7826，
        # 反而低于峰值更低的 ub4 的 0.7851）。改成与 cand 自己的历史最优比较。
        if cand is not None and cand > best_cand:
            best_cand = cand
            best = {k: v for k, v in m.items()}
            if ema:
                best.update({f"ema_{k}": v for k, v in me.items()})
            best["epoch"] = epoch
            best["selected_by"] = cand
            os.makedirs(RUNS, exist_ok=True)
            payload = {"model": net.state_dict(), "args": vars(a), "metrics": best,
                       "epoch": epoch, "ema": bool(ema)}
            if ema:
                backup = [p.detach().clone() for p in params]
                ema.copy_to(params)
                payload["model_ema"] = {k: v.clone() for k, v in net.state_dict().items()}
                for p, b in zip(params, backup):
                    p.detach().copy_(b)
            torch.save(payload, os.path.join(RUNS, a.tag + ".pt"))
            if a.save_every > 0 and (epoch % a.save_every == 0 or epoch == a.epochs):
                _snap = {"model": {k: v.clone() for k, v in net.state_dict().items()},
                         "args": vars(a), "epoch": epoch}
                if ema:
                    _bk = [p.detach().clone() for p in params]
                    ema.copy_to(params)
                    _snap["model_ema"] = {k: v.clone() for k, v in net.state_dict().items()}
                    for p, b in zip(params, _bk):
                        p.detach().copy_(b)
                torch.save(_snap, os.path.join(RUNS, "%s-ep%d.pt" % (a.tag, epoch)))
                print("snapshot saved: %s-ep%d.pt" % (a.tag, epoch), flush=True)
    if a.oof_out:
        # OOF 教师产物：用该折训练出的最优权重，对**留出折**出概率。
        # 折是按真实重复组切的，留出折的图在训练侧没有近重复，所以这些概率是干净的。
        if not a.oof_rows:
            raise SystemExit("--oof-out 需要同时给 --oof-rows")
        from .predict import load_net
        net2, payload2, used = load_net(os.path.join(RUNS, a.tag + ".pt"), device, use_ema=True)
        res = int(payload2["args"].get("res", 224))
        want = set(json.load(open(a.oof_rows, encoding="utf-8")))
        rows = [r for r in make_rows(a.train_set, a.drop_rule_junk, extra) if r["name"] in want]
        tf = eval_transform(res=res)
        dl = DataLoader(TrainSet(rows, tf, not a.no_cache), batch_size=a.batch,
                        shuffle=False, num_workers=0)
        net2.eval()
        probs = []
        with torch.no_grad():
            for x, _ in dl:
                x = x.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    probs.append(net2(x).float().softmax(1).cpu())
        P = torch.cat(probs)
        d = os.path.dirname(a.oof_out)
        if d:
            os.makedirs(d, exist_ok=True)
        torch.save({"names": [r["name"] for r in rows], "probs": P,
                    "labels": torch.tensor([int(r["cls"]) for r in rows]),
                    "res": res, "tag": a.tag, "weights": used}, a.oof_out)
        print(f"OOF 写出 {a.oof_out} shape={tuple(P.shape)} weights={used} "
              f"res={res} n={len(rows)}", flush=True)

    if swa_n > 0:
        ck = os.path.join(RUNS, a.tag + ".pt")
        if os.path.exists(ck):
            pl = torch.load(ck, map_location="cpu", weights_only=False)
            sd = {k: v.detach().clone() for k, v in pl["model"].items()}
            for n_, s_ in swa_sum.items():
                if n_ in sd:
                    sd[n_] = (s_ / swa_n).to(sd[n_].dtype)
            pl["model_swa"] = sd
            pl["swa_epochs"] = swa_n
            torch.save(pl, ck)
            print(f"SWA: 平均末段 {swa_n} 轮可训练参数，已写入 {os.path.basename(ck)} 的 model_swa",
                  flush=True)
    if swad_n > 0:
        ck = os.path.join(RUNS, a.tag + ".pt")
        if os.path.exists(ck):
            pl = torch.load(ck, map_location="cpu", weights_only=False)
            sd = {k: v.detach().clone() for k, v in pl["model"].items()}
            for n_, s_ in swad_sum.items():
                if n_ in sd:
                    sd[n_] = (s_ / swad_n).to(sd[n_].dtype)
            pl["model_swad"] = sd
            pl["swad_steps"] = swad_n
            torch.save(pl, ck)
            print(f"SWAD: 密集累积 {swad_n} 次（每 {a.swa_every} 步）已写入 model_swad", flush=True)
    result = {"tag": a.tag, "args": vars(a), "history": history, "best": best,
              "minutes": (time.time() - t0) / 60}
    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(REP, "runs", a.tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("BEST", json.dumps(best, ensure_ascii=False))
    print(f"done in {result['minutes']:.1f} min -> reports/repechage/runs/{a.tag}.json")


if __name__ == "__main__":
    os.makedirs(os.path.join(REP, "runs"), exist_ok=True)
    main()
