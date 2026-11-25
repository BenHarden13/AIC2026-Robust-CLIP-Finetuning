"""可插拔适配层：frozen / adapter / lora / vpt / full + 余弦分类头。

所有模式都作用在官方 CLIP ViT-B/32 视觉编码器上（`clip_vit.VisionTransformer`）。
位置编码在分辨率变化时双三次插值（训练与推理一致）。
"""
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from .clip_vit import load_official_visual

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "artifacts", "weights", "ViT-B-32.pt")


class LoRAAttention(nn.Module):
    """在官方 in_proj_weight 的 q/v（或 q,k,v,o）上加低秩增量，基座冻结。"""

    def __init__(self, base, rank=16, alpha=32, targets=("q", "v"), dora=False):
        super().__init__()
        self.embed_dim = base.embed_dim
        self.num_heads = base.num_heads
        self.head_dim = base.head_dim
        self.in_proj_weight = base.in_proj_weight
        self.in_proj_bias = base.in_proj_bias
        self.out_proj = base.out_proj
        self.targets = tuple(targets)
        d = self.embed_dim
        self.scale = alpha / rank
        for name in ("q", "k", "v", "o"):
            if name in self.targets:
                setattr(self, f"A_{name}", nn.Parameter(torch.zeros(rank, d)))
                setattr(self, f"B_{name}", nn.Parameter(torch.zeros(d, rank)))
                nn.init.kaiming_uniform_(getattr(self, f"A_{name}"), a=math.sqrt(5))
                # B 初始化为 0 → 初始等价于原模型
        for p in (self.in_proj_weight, self.in_proj_bias):
            p.requires_grad_(False)
        self.dora = bool(dora)
        self.mag = nn.ParameterDict()
        if self.dora:
            # DoRA（Liu et al. 2024）：W' = m * (W0 + Δ)/||W0 + Δ||_c
            # m 初始化为 W0 的列范数 → 训练开始时 W' 严格等于 W0（恒等起点）
            # 幅度向量必须是 1 维：optimizer 的 _add() 会把 1 维参数放进 weight_decay=0 的组，
            # 2 维参数会被施加 wd（0.05），会把幅度逐步压向 0 → 等效权重崩坏（实测 -17.4pp）
            for name, sl in (("q", slice(0, d)), ("k", slice(d, 2 * d)), ("v", slice(2 * d, 3 * d))):
                if name in self.targets:
                    _m = self.in_proj_weight[sl].norm(dim=1).clone().detach()
                    self.mag[name] = nn.Parameter(_m, requires_grad=True)
            if "o" in self.targets:
                _mo = self.out_proj.weight.norm(dim=1).clone().detach()
                self.mag["o"] = nn.Parameter(_mo, requires_grad=True)
            for _n in list(self.mag.keys()):
                self.mag[_n].requires_grad_(True)

    def _part(self, x, name, W, b):
        if self.dora and name in self.targets:
            A, B = getattr(self, f"A_{name}"), getattr(self, f"B_{name}")
            V = W + self.scale * (B @ A)
            V = V / V.norm(dim=1, keepdim=True).clamp_min(1e-6)
            return F.linear(x, self.mag[name].unsqueeze(1) * V, b)
        y = F.linear(x, W, b)
        if name in self.targets:
            A, B = getattr(self, f"A_{name}"), getattr(self, f"B_{name}")
            y = y + self.scale * ((x @ A.t()) @ B.t())
        return y

    def forward(self, x):
        n, L, d = x.shape
        W, b = self.in_proj_weight, self.in_proj_bias
        q = self._part(x, "q", W[:d], b[:d])
        k = self._part(x, "k", W[d:2 * d], b[d:2 * d])
        v = self._part(x, "v", W[2 * d:], b[2 * d:])
        q = q.reshape(n, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(n, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(n, L, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n, L, d)
        out = self.out_proj(out)
        if "o" in self.targets:
            if self.dora:
                V = self.out_proj.weight + self.scale * (self.B_o @ self.A_o)
                V = V / V.norm(dim=1, keepdim=True).clamp_min(1e-6)
                out = F.linear(out, self.mag["o"].unsqueeze(1) * V, self.out_proj.bias)
            else:
                out = out + self.scale * ((out @ self.A_o.t()) @ self.B_o.t())
        return out


class LoRAMLP(nn.Module):
    """在官方 MLP 的 c_fc / c_proj 上加低秩增量，基座冻结。

    为什么需要它：只挂在注意力上的 LoRA 是文献里最弱的配置。Amazon Science 的
    target-module 研究结论是「o_proj 是单目标里最稳健的，qkv-only 不稳定」，
    Thinking Machines 的对照是「attention-only 即使参数量对齐也明显更差，MLP-only ≈ all-linear」，
    CVPR2025 DA-VPT 的 FGVC 部件消融也是 attention-only < MLP-only < 组合。
    我们此前只挂 q,v，正落在最弱那一档。
    """

    def __init__(self, base, rank=16, alpha=32, targets=("fc", "proj")):
        super().__init__()
        self.c_fc = base.c_fc
        self.gelu = base.gelu
        self.c_proj = base.c_proj
        self.targets = tuple(targets)
        d_in, d_hid = base.c_fc.in_features, base.c_fc.out_features
        self.scale = alpha / rank
        for name, (in_d, out_d) in (("fc", (d_in, d_hid)), ("proj", (d_hid, d_in))):
            if name in self.targets:
                setattr(self, f"A_{name}", nn.Parameter(torch.zeros(rank, in_d)))
                setattr(self, f"B_{name}", nn.Parameter(torch.zeros(out_d, rank)))
                nn.init.kaiming_uniform_(getattr(self, f"A_{name}"), a=math.sqrt(5))
        for p in (self.c_fc.weight, self.c_fc.bias, self.c_proj.weight, self.c_proj.bias):
            p.requires_grad_(False)

    def forward(self, x):
        h = self.c_fc(x)
        if "fc" in self.targets:
            h = h + self.scale * ((x @ self.A_fc.t()) @ self.B_fc.t())
        g = self.gelu(h)
        y = self.c_proj(g)
        if "proj" in self.targets:
            y = y + self.scale * ((g @ self.A_proj.t()) @ self.B_proj.t())
        return y


class Adapter(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, bottleneck),
                                 nn.GELU(), nn.Linear(bottleneck, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


class ArcHead(nn.Module):
    """Sub-center ArcFace 头（Deng et al., ECCV 2020）。

    每类 K 个子中心；训练时对**真实类**的角度加 margin（迫使类间角间隔 ≥ m），
    推理时每类取 K 个子中心的 max —— 输出仍是 C 维，下游管线不变。
    噪声鲁棒性的来源：错标/难样本可以贴到**同类**的另一个子中心上，不必硬拟合单一中心
    —— 这正是它为大规模噪声网络人脸数据设计的原因，也与 Herbarium 2022 冠军用它
    在细粒度+噪声上换 +1.4~1.7pt 的场景一致。
    """

    def __init__(self, dim, classes, s=30.0, m=0.3, k=3, arc_type="cos"):
        self.adaptive = False   # ADAFACE
        self.ada_h = 0.33
        self.norm_mu = None
        self.norm_sd = None
        super().__init__()
        self.classes, self.k = classes, int(k)
        self.s, self.m = float(s), float(m)
        # arc_type:
        #   "cos" —— 加性余弦 margin（CosFace, NeurIPS'18）：margined = cos - m。
        #            无 sqrt，数值绝对安全。默认用它。
        #   "arc" —— 标准 ArcFace 三角公式 cos(θ+m)。**数值陷阱**：
        #            sin = sqrt(1-cos²) 在 cos→1 处梯度为无穷大，而原型初始化恰好
        #            让真实类余弦非常接近 1 —— 集群实测 ep2 中段 loss 直接 NaN。
        self.arc_type = arc_type
        self.weight = nn.Parameter(torch.empty(classes * self.k, dim))
        nn.init.normal_(self.weight, std=0.01)

    def more_cos(self, x, tail=True):   # MORE_TAIL: 有/无低秩尾类分支的余弦 logits
        w = self.weight.float()
        if tail and getattr(self, "more_rank", 0) > 0:
            w = w + self.mB @ self.mA
        w = F.normalize(w, dim=-1)
        z = F.normalize(x.float(), dim=-1)
        return F.linear(z, w).view(-1, self.classes, self.k).amax(2)

    def more_discrepancy(self, x):   # MORE_TAIL: Eq.2 逐样本差异
        d = self.s * (self.more_cos(x, True) - self.more_cos(x, False))
        return (d * d).sum(1)

    def forward(self, x, target=None):
        w = F.normalize(self.weight.float(), dim=-1)            # (C*K, d)
        z = F.normalize(x.float(), dim=-1)                      # (B, d)
        cos = F.linear(z, w).view(-1, self.classes, self.k)     # (B, C, K)
        if target is None or not self.training:
            return self.s * cos.amax(dim=2)                     # 推理：每类取子中心 max
        t = target.view(-1)
        py = cos.gather(1, t.view(-1, 1, 1).expand(-1, 1, self.k)).squeeze(1)
        best = py.amax(dim=1)                                   # 该类最优子中心的 cos
        if self.arc_type == "arc":
            sin = (1.0 - best * best).clamp_min(1e-6).sqrt()
            cos_m, sin_m = math.cos(self.m), math.sin(self.m)
            margined = best * cos_m - sin * sin_m               # cos(θ + m)
            # easy-margin 保护：θ+m 越过 π 时退化为线性 margin，避免非单调
            margined = torch.where(best > math.cos(math.pi - self.m),
                                   margined, best - self.m * sin_m)
        else:
            if getattr(self, "adaptive", False):   # ADAFACE: 特征范数当质量代理的自适应 margin
                _n = x.float().norm(dim=-1)
                if self.training:
                    _mu, _sd = _n.mean(), _n.std().clamp_min(1e-6)
                    with torch.no_grad():
                        self.norm_mu = _mu if self.norm_mu is None else 0.99 * self.norm_mu + 0.01 * _mu
                        self.norm_sd = _sd if self.norm_sd is None else 0.99 * self.norm_sd + 0.01 * _sd
                    _m2, _s2 = _mu, _sd
                else:
                    _m2 = self.norm_mu if self.norm_mu is not None else _n.mean()
                    _s2 = self.norm_sd if self.norm_sd is not None else _n.std().clamp_min(1e-6)
                _nh = ((_n - _m2) / (_s2 / self.ada_h)).clamp(-1, 1).detach()
                margined = best - self.m * (_nh + 1.0)
            else:
                margined = best - self.m
        logits = cos.amax(dim=2)
        # 注意必须用**非原地** scatter：amax 的反向需要它的输出张量，
        # 原地改写会触发 "modified by an inplace operation"。
        logits = logits.scatter(1, t.view(-1, 1), margined.view(-1, 1))
        return self.s * logits


class Head(nn.Module):
    """余弦/线性分类头。

    `scale>0` 时引入**可学习 logit 温度** `logit_scale`（CLIP 官方做法，1/0.07≈14.3）。
    不加温度时 logits = 余弦相似度 ∈ [-1,1]，750 类下 softmax 近乎均匀（loss≈ln750=6.62），
    模型只能靠把权重范数"长出来"慢慢变尖 —— 头部长期欠拟合，而且 Adam 每步位移≈学习率，
    会在一轮内冲掉任何好初始化（如原型初始化）。scale=0 保持旧行为以兼容历史 checkpoint。
    """

    def __init__(self, dim, classes, kind="cosine", scale=0.0):
        super().__init__()
        self.kind = kind
        self.weight = nn.Parameter(torch.zeros(classes, dim))
        self.bias = nn.Parameter(torch.zeros(classes))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(dim))
        if scale and scale > 0:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(scale)))

    def forward(self, x, target=None):   # target 仅为与 ArcHead 同签名，此处不使用
        z = F.normalize(x.float(), dim=-1) if self.kind == "cosine" else x.float()
        logits = F.linear(z, self.weight, self.bias)
        if hasattr(self, "logit_scale"):
            logits = logits * self.logit_scale.exp()
        return logits


class CnxBlock(nn.Module):
    """ConvNeXt 风格的 token 混合块（作为分类头侧的增强，作用在 patch token 上）。

    depthwise 7x7 卷积 + 逆瓶颈 MLP + LayerNorm；残差 + **零门控** gamma，
    因此训练起点是恒等映射，不破坏 CLIP 预训练特征。
    """

    def __init__(self, dim, expand=4, drop=0.0):
        super().__init__()
        hid = int(dim * expand)
        self.norm = nn.LayerNorm(dim)
        self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.pw1 = nn.Linear(dim, hid)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hid, dim)
        self.drop = nn.Dropout(drop)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, h, grid=None):
        b, l, d = h.shape
        t = self.norm(h)
        if grid and (l == grid * grid + 1 or l == grid * grid):
            has_cls = (l == grid * grid + 1)
            tok = (t[:, 1:] if has_cls else t).transpose(1, 2).reshape(b, d, grid, grid)
            tok = self.dw(tok).reshape(b, d, -1).transpose(1, 2)
            t = torch.cat([t[:, :1], tok], 1) if has_cls else tok
        t = self.pw2(self.drop(self.act(self.pw1(t))))
        return h + self.gamma * self.drop(t)


class VitBlock(nn.Module):
    """一个标准 transformer block（DINOv2 风格）作为 head 侧增强，零门控起手。"""

    def __init__(self, dim, heads=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hid = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, int(heads), dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(hid, dim))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, h, grid=None):
        x = self.norm1(h)
        a, _ = self.attn(x, x, x, need_weights=False)
        h = h + self.gamma * a
        return h + self.gamma * self.mlp(self.norm2(h))


class MLPHead(nn.Module):
    """MLP 分类头（替代单层线性/余弦头），提升头部表达力。"""

    def __init__(self, dim, classes, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                 nn.Dropout(float(dropout)), nn.Linear(dim, classes))

    def forward(self, x, target=None):
        return self.net(x)


class PatchAttention(nn.Module):
    """作用在 CLIP ViT token 序列上的轻量注意力（长尾 / 多类不平衡友好）。

    动机：尾部类样本稀少，其判别性通道响应在训练中被头部类淹没。通道重标定
    （SE）放大弱响应通道、空间注意力（CBAM）聚焦判别区域，可在不换骨干、
    不引入额外数据的前提下改善尾部类。

    门控 gamma 初始化为 0：训练开始时是恒等映射，保证不破坏 CLIP 预训练特征
    （含噪微调的首要红线），是否启用交给优化器。
    kind: "se" = 仅通道；"cbam" = 通道 + 空间。
    """

    def __init__(self, dim, kind="se", reduction=16):
        super().__init__()
        self.kind = kind
        hid = max(8, dim // max(1, int(reduction)))
        self.fc1 = nn.Linear(dim, hid)
        self.fc2 = nn.Linear(hid, dim)
        if kind == "cbam":
            self.spatial = nn.Conv2d(2, 1, 7, padding=3)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, h, grid):
        a = torch.sigmoid(self.fc2(torch.relu(self.fc1(h.mean(1)))))[:, None, :]
        t = h * a
        if self.kind == "cbam":
            b, l, d = h.shape
            has_cls = (l == grid * grid + 1)
            if has_cls or l == grid * grid:
                m = (t[:, 1:] if has_cls else t).transpose(1, 2).reshape(b, d, grid, grid)
                sm = torch.sigmoid(self.spatial(
                    torch.cat([m.mean(1, keepdim=True), m.max(1, keepdim=True)[0]], 1)))
                sm = sm.reshape(b, -1).unsqueeze(-1)
                t = torch.cat([t[:, :1], t[:, 1:] * sm], 1) if has_cls else t * sm
        return h + self.gamma * t


class CSBABranchHead(nn.Module):
    """CSBA（arXiv 2606.05740）在单分支 CLIP 骨干上的适配版（见 tools/patch_csba.py 说明）。"""

    def __init__(self, dim, classes, k=3, csba=True, bottleneck=64, arc_s=30.0,
                 arc_m=0.3, arc_k=3, arc_type="cos", **kw):
        # FIX(csba-arcargs): 调用方传的是 arc_* 名，ArcHead 的形参是 s/m/k，需显式映射。
        super().__init__()
        self.branches = nn.ModuleList([
            ArcHead(dim, classes, s=arc_s, m=arc_m, k=arc_k, arc_type=arc_type, **kw)
            for _ in range(int(k))])
        self.csba = bool(csba)
        if self.csba:
            self.gates = nn.ModuleList([
                nn.Sequential(nn.Linear(dim, bottleneck), nn.GELU(), nn.Linear(bottleneck, dim))
                for _ in range(int(k))])
            for g in self.gates:
                nn.init.zeros_(g[-1].weight)
                nn.init.zeros_(g[-1].bias)
        else:
            self.gates = None

    @property
    def weight(self):
        return self.branches[0].weight

    def forward(self, x, target=None):
        if self.gates is None:
            return torch.stack([b(x, target) for b in self.branches], 0).mean(0)
        outs = []
        for b, g in zip(self.branches, self.gates):
            a = torch.sigmoid(g(x.float())).to(x.dtype)
            outs.append(b(x * a, target))
        return torch.stack(outs, 0).mean(0)


class AdaptedCLIP(nn.Module):
    """mode: frozen | adapter | lora | vpt | full"""

    def __init__(self, classes=750, mode="frozen", layers=6, bottleneck=64,
                 lora_rank=16, lora_alpha=32, lora_targets=("q", "v"),
                 vpt_tokens=8, head="cosine", weights=WEIGHTS,
                 pool="cls", layer_fuse=0, head_scale=0.0, neck="none", layer_fuse_learn=False,
                 dora=False,
                 lora_mlp=(), tune_ln=False, unfreeze_blocks=0,
                 arc_s=30.0, arc_m=0.3, arc_k=3, arc_type="cos",
                 arc_adaptive=False, ada_h=0.33,
                 more_rank=0,
                 pool_queries=1, tune_proj=False,
                 attn_module="none", attn_reduction=16,
                 branch_k=1, branch_csba=True,
                 head_block="none", head_block_expand=4,
                 head_block_drop=0.0, head_dropout=0.1):
        super().__init__()
        self.mode = mode
        self.pool = pool
        self.neck = neck
        self._neck_bn = None
        self.lf_w = None
        self.layer_fuse = layer_fuse
        self.lora_mlp = tuple(lora_mlp or ())
        self.tune_ln = bool(tune_ln)
        self.unfreeze_blocks = int(unfreeze_blocks or 0)
        self.pool_queries = int(pool_queries or 1)
        self.tune_proj = bool(tune_proj)
        self.visual = load_official_visual(weights)
        self.classes = classes
        d = 768
        self.attn_module = attn_module
        self.patch_attn = (PatchAttention(d, attn_module, attn_reduction)
                            if attn_module and attn_module != "none" else None)
        self.head_block = head_block
        if head_block == "cnx":
            self.token_block = CnxBlock(d, head_block_expand, head_block_drop)
        elif head_block == "vit":
            self.token_block = VitBlock(d, drop=head_block_drop)
        else:
            self.token_block = None
        blocks = self.visual.transformer

        if mode == "lora":
            for i, blk in enumerate(blocks):
                blk.attn = LoRAAttention(blk.attn, lora_rank, lora_alpha, lora_targets, dora=dora)
                if self.lora_mlp:
                    blk.mlp = LoRAMLP(blk.mlp, lora_rank, lora_alpha, self.lora_mlp)
            self.visual.requires_grad_(True)
            for n, p in self.visual.named_parameters():
                # 只放行 LoRA 的 A_/B_；tune_ln 时额外放行 LayerNorm 的 γ/β。
                # LN 微调是文献里对**域偏移**最便宜的杠杆（我们的验证集→测试集正是域偏移）。
                keep = n.startswith("transformer.") and (".A_" in n or ".B_" in n or ".mag." in n)
                if self.tune_proj and n.startswith("proj"):
                    keep = True   # 解冻 768->512 投影（ProLIP：单训 proj 在少样本上胜过全量微调）
                if self.tune_ln and (".ln_1." in n or ".ln_2." in n
                                     or n.startswith("ln_pre.") or n.startswith("ln_post.")):
                    keep = True
                if not keep:
                    p.requires_grad_(False)
            # 再整体解冻最后 N 个 block 的**全部权重**（不只低秩增量）。
            # 依据：TURN(IJCAI'24) 指出低噪声下全量微调改善特征提取器、高噪声才破坏，
            # 我们实测噪声仅 ~1.7%；ICCV'25《On the Robustness Tradeoff in Fine-Tuning》
            # 也显示全量微调的 OOD 鲁棒性最高。此前我们从未解冻过完整 block 权重。
            for i in range(len(blocks) - self.unfreeze_blocks, len(blocks)):
                if 0 <= i < len(blocks):
                    for p in blocks[i].parameters():
                        p.requires_grad_(True)
        elif mode == "adapter":
            self.visual.requires_grad_(False)
            for i in range(len(blocks) - layers, len(blocks)):
                blocks[i].adapter = Adapter(d, bottleneck)
        elif mode == "vpt":
            self.visual.requires_grad_(False)
            self.prompt = nn.Parameter(torch.zeros(vpt_tokens, d))
            nn.init.normal_(self.prompt, std=0.02)
            self.prompt_pos = nn.Parameter(torch.zeros(vpt_tokens, d))
        elif mode == "frozen":
            self.visual.requires_grad_(False)
        elif mode == "full":
            self.visual.requires_grad_(True)
        else:
            raise ValueError(mode)

        d2 = 768
        if pool == "attn":      # 可学习 query 对 patch token 做注意力池化
            self.attn_k = nn.Linear(d2, d2)
            self.attn_v = nn.Linear(d2, d2)
            if self.pool_queries > 1:
                self.attn_q = nn.Parameter(torch.zeros(self.pool_queries, d2))
                self.attn_proj = nn.Linear(self.pool_queries * d2, d2)
            else:
                self.attn_q = nn.Parameter(torch.zeros(d2))
            nn.init.normal_(self.attn_q, std=0.02)
        if neck == "bn":
            _od = getattr(getattr(self, "visual", None), "proj", None)
            _od = int(getattr(_od, "out_features", 0) or 512)
            self._neck_bn = nn.BatchNorm1d(_od)
        if layer_fuse and layer_fuse > 0 and layer_fuse_learn:
            self.lf_w = nn.Parameter(torch.zeros(int(layer_fuse)))
        if pool == "gem":       # GeM 池化（p 可学习）
            self.gem_p = nn.Parameter(torch.tensor(3.0))
        d2h = int(self.visual.proj.shape[1])
        if head == "csba":
            self.head = CSBABranchHead(d2h, classes, k=branch_k,
                                         csba=branch_csba, arc_s=arc_s,
                                         arc_m=arc_m, arc_k=arc_k,
                                         arc_type=arc_type)
        elif head == "arc":
            self.head = ArcHead(d2h, classes, s=arc_s, m=arc_m, k=arc_k, arc_type=arc_type)
            self.head.adaptive = bool(arc_adaptive)
            self.head.ada_h = float(ada_h)
            if int(more_rank) > 0:   # MORE_TAIL
                self.head.more_rank = int(more_rank)
                self.head.mA = nn.Parameter(torch.zeros(int(more_rank), d2h))
                nn.init.kaiming_uniform_(self.head.mA, a=math.sqrt(5))
                self.head.mB = nn.Parameter(torch.zeros(classes * arc_k, int(more_rank)))
        elif head == "mlp":
            self.head = MLPHead(d2h, classes, head_dropout)
        else:
            self.head = Head(d2h, classes, head, head_scale)

    def forward_features(self, x):
        v = self.visual
        grid = x.shape[-1] // v.patch_size
        h = v.conv1(x)
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(h.dtype) + torch.zeros(
            h.shape[0], 1, h.shape[-1], dtype=h.dtype, device=h.device)
        h = torch.cat([cls, h], dim=1)
        pos = v.interpolate_pos(grid).to(h.dtype)[None]
        if self.mode == "vpt":
            b = h.shape[0]
            # pos 目前是 (1, L, d)，显式展开到 batch，否则与提示词张量的 batch 维对不上
            pos = pos.expand(b, -1, -1)
            p = self.prompt.to(h.dtype)[None].expand(b, -1, -1)
            pp = self.prompt_pos.to(h.dtype)[None].expand(b, -1, -1)
            h = torch.cat([h[:, :1], p, h[:, 1:]], dim=1)
            pos = torch.cat([pos[:, :1], pp + pos[:, 1:2], pos[:, 1:]], dim=1)
        h = v.ln_pre(h + pos)
        cls_states = []
        for bi, blk in enumerate(v.transformer):
            if isinstance(blk, nn.Module) and hasattr(blk, "adapter"):
                h = blk.adapter(blk(h))
            else:
                h = blk(h)
            if self.layer_fuse:
                cls_states.append(h[:, 0])
        if self.patch_attn is not None and not getattr(self, "attn_off", False):
            # CAL_ATTN_OFF: attn_off=True 时跳过注意力分支（供 CAL 反事实前向使用）
            h = self.patch_attn(h, grid)
        if self.token_block is not None:   # HEAD_BLOCK: 头侧 token 混合（零门控起手）
            h = self.token_block(h, grid)
        # 读出：默认只取 CLS；细粒度下 patch 聚合/多层融合能保留局部判别信息
        # patch 注意力开启时走 pool 路径，否则 layer_fuse 会绕过模块（实测无效）
        if self.layer_fuse and self.layer_fuse > 0 and self.patch_attn is None:
            k = min(self.layer_fuse, len(v.transformer))
            if cls_states:
                st = torch.stack(cls_states[-k:], 0)
                if self.lf_w is not None:
                    pool_pre = (st * self.lf_w[:st.shape[0]].softmax(0)[:, None, None]).sum(0)
                else:
                    pool_pre = st.mean(0)
            else:
                pool_pre = h[:, 0]
            h = v.ln_post(pool_pre[:, None, :])
            feat = h[:, 0] @ v.proj
            return self._neck_bn(feat) if self._neck_bn is not None else feat
        h = v.ln_post(h)
        if self.pool == "cls":
            feat = h[:, 0]
        elif self.pool == "mean":
            feat = h[:, 1:].mean(1)
        elif self.pool == "gem":
            p = self.gem_p.clamp(1.0, 8.0)
            feat = h[:, 1:].clamp_min(1e-6).pow(p).mean(1).pow(1.0 / p)
        elif self.pool == "attn":
            x = h[:, 1:]
            vv = self.attn_v(x)          # 注意不能叫 v：外层 v = self.visual，会遮蔽
            if self.pool_queries > 1:
                a = torch.einsum("bld,qd->bql", self.attn_k(x), self.attn_q).softmax(-1)
                feat = self.attn_proj(torch.einsum("bql,bld->bqd", a, vv).reshape(x.shape[0], -1))
            else:
                a = (self.attn_k(x) @ self.attn_q).softmax(-1)
                feat = (a.unsqueeze(-1) * vv).sum(1)
        else:
            raise ValueError(self.pool)
        feat = feat @ v.proj
        return self._neck_bn(feat) if self._neck_bn is not None else feat

    def forward(self, x, target=None):
        # target 仅在训练时由 ArcFace 头使用（对真实类加角度 margin）；其余头忽略。
        return self.head(self.forward_features(x), target)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def n_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())


class EMA:
    def __init__(self, params, decay=0.999):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self, params):
        for s, p in zip(self.shadow, params):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    def copy_to(self, params):
        for s, p in zip(self.shadow, params):
            p.detach().copy_(s)


def mixup_cutmix(x, y, mixup=0.0, cutmix=0.0):
    """返回混合后的 (x, y_a, y_b, lam)。两者都开时随机二选一。"""
    if mixup <= 0 and cutmix <= 0:
        return x, y, y, 1.0
    use_cutmix = cutmix > 0 and (mixup <= 0 or torch.rand(1).item() < 0.5)
    lam = float(torch.distributions.Beta(1.0, 1.0).sample())
    perm = torch.randperm(x.shape[0], device=x.device)
    y_a, y_b = y, y[perm]
    if not use_cutmix:
        x = lam * x + (1 - lam) * x[perm]
    else:
        H, W = x.shape[-2:]
        rh, rw = int(H * (1 - lam) ** 0.5), int(W * (1 - lam) ** 0.5)
        cy, cx = torch.randint(H, (1,)).item(), torch.randint(W, (1,)).item()
        y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1 - ((y2 - y1) * (x2 - x1) / (H * W))
    return x, y_a, y_b, lam
