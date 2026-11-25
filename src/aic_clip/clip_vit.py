"""最小化的官方 CLIP ViT-B/32 视觉编码器实现（无外部依赖，便于自行插适配层）。

为什么自己写而不是直接用 openai/CLIP 包：
- 我们要在注意力/MLP/block 上插 LoRA、VPT、adapter，并在训练时插值位置编码提分辨率，
  需要完全控制 forward；
- 官方实现是「公开可获取的 CLIP ViT-B/32 实现」，赛题 §八(一) 明确允许。

正确性保证：加载官方 ViT-B-32.pt 时对 state_dict 做**严格键名比对**（不允许缺失/多余键），
键名完全吻合即说明结构与官方一致。
"""
import hashlib
import os
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
OFFICIAL_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LayerScale(nn.Module):
    def __init__(self, dim, init=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))


class QuickGELU(nn.Module):
    """官方 CLIP 用的激活：x * sigmoid(1.702x)，不是标准 GELU。"""

    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden)
        self.gelu = QuickGELU()
        self.c_proj = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Attention(nn.Module):
    """MultiheadAttention 的子集，权重名与官方 in_proj_weight/out_proj 对齐。"""

    def __init__(self, dim, heads):
        super().__init__()
        self.embed_dim = dim
        self.num_heads = heads
        self.head_dim = dim // heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)

    def forward(self, x):
        n, L, d = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(n, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(n, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(n, L, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n, L, d)
        return self.out_proj(out)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4, use_layerscale=False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        # 官方发布的 ViT-B/32 没有 LayerScale（init_values=None -> Identity），
        # 因此 state_dict 里没有 ls_*.gamma；默认保持一致。
        self.ls_1 = LayerScale(dim) if use_layerscale else nn.Identity()
        self.ln_2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))
        self.ls_2 = LayerScale(dim) if use_layerscale else nn.Identity()
        self.drop_path = 0.0          # stochastic depth：训练时以该概率整块跳过残差分支

    def forward(self, x):
        if self.training and self.drop_path > 0 and torch.rand(()).item() < self.drop_path:
            return x                  # 整块跳过（ViT 标准正则，DeiT III 推荐 ViT-B 用 0.1）
        x = x + self.ls_1(self.attn(self.ln_1(x)))
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution=224, patch_size=32, width=768, layers=12,
                 heads=12, output_dim=512):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.grid = input_resolution // patch_size
        self.conv1 = nn.Conv2d(3, width, patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.positional_embedding = nn.Parameter(torch.empty(self.grid * self.grid + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.ModuleList(
            [ResidualAttentionBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.empty(width, output_dim))

    def interpolate_pos(self, grid):
        """训练/推理分辨率变化时对位置表做双三次插值（CLS 不插值）。"""
        if grid == self.grid:
            return self.positional_embedding
        pos = self.positional_embedding[1:].reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos.float(), size=(grid, grid), mode="bicubic", align_corners=False)
        pos = pos.permute(0, 2, 3, 1).reshape(grid * grid, -1)
        cls = self.positional_embedding[:1]
        return torch.cat([cls, pos.to(self.positional_embedding.dtype)], dim=0)

    def forward_features(self, x, return_tokens=False):
        """返回 patch tokens（含 CLS 在 0 位）。"""
        grid = x.shape[-1] // self.patch_size
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.interpolate_pos(grid).to(x.dtype)
        x = self.ln_pre(x)
        for block in self.transformer:
            x = block(x)
        x = self.ln_post(x)
        return x if return_tokens else x[:, 0]

    def forward(self, x):
        pooled = self.forward_features(x)
        if self.proj is not None:
            pooled = pooled @ self.proj
        return pooled


def build_visual(output_dim=512):
    return VisionTransformer(input_resolution=224, patch_size=32, width=768,
                             layers=12, heads=12, output_dim=output_dim)


def load_official_visual(path=None, output_dim=512, check_keys=True):
    """加载官方 ViT-B/32 视觉权重。

    优先读 `tools/extract_visual_state.py` 抽出的普通 state_dict（快、稳），
    并同时校验官方 TorchScript 原文件的 SHA256；没有抽取文件时退回直接读原文件。
    """
    ts = path or os.path.join(_WEIGHTS_DIR, "ViT-B-32.pt")
    extracted = os.path.join(os.path.dirname(ts), "vit-b32-visual.pt")
    if os.path.exists(ts) and sha256_file(ts) != OFFICIAL_SHA256:
        raise ValueError("官方权重 SHA256 不符；拒绝加载。")
    if os.path.exists(extracted):
        visual = torch.load(extracted, map_location="cpu", weights_only=True)
    else:
        state = torch.load(ts, map_location="cpu", weights_only=False)
        # 官方 ViT-B-32.pt 是 TorchScript 归档：torch.load 返回 scripted module。
        if not isinstance(state, dict):
            state = state.state_dict()
        elif "state_dict" in state:
            state = state["state_dict"]
        visual = OrderedDict()
        for k, v in state.items():
            if not k.startswith("visual."):
                continue
            # TorchScript 归档去掉 Sequential 属性名：transformer.resblocks.N -> transformer.N
            visual[k[len("visual."):].replace("transformer.resblocks.", "transformer.")] = v
    model = build_visual(output_dim)
    mine = set(model.state_dict())
    theirs = set(visual)
    if check_keys and mine != theirs:
        raise ValueError("键名不匹配。缺失=%s 多余=%s"
                         % (sorted(mine - theirs)[:5], sorted(theirs - mine)[:5]))
    model.load_state_dict(visual, strict=True)
    return model


_WEIGHTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "weights")
