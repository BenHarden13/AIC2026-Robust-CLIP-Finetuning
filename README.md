<div align="center">

# Robust CLIP Fine-Tuning for Fine-Grained Recognition under Noisy Labels

**第八届全球校园人工智能算法精英大赛（AIC 2026）· 算法挑战赛 · 赛题 4**  
**复赛 省级二等奖（`78.7710%`）｜ 半决赛 / 国赛 国家级二等奖（`78.1270%`）**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/语言-简体中文-C8102E?style=for-the-badge" alt="简体中文"></a>
  <a href="README_EN.md"><img src="https://img.shields.io/badge/Language-English-1D4ED8?style=for-the-badge" alt="English"></a>
</p>

<p>
  <img src="https://img.shields.io/badge/AIC_2026-省二_%26_国二-D97706?style=flat-square" alt="Awards">
  <img src="https://img.shields.io/badge/Repechage-78.7710%25-16A34A?style=flat-square" alt="Repechage Score">
  <img src="https://img.shields.io/badge/Semifinal-78.1270%25-059669?style=flat-square" alt="Semifinal Score">
  <img src="https://img.shields.io/badge/Backbone-CLIP_ViT--B%2F32-6D28D9?style=flat-square" alt="Backbone">
  <img src="https://img.shields.io/badge/Inference-Single_Model_Only-0284C7?style=flat-square" alt="Single Model">
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Docker-0%2F49857_Diff-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-CA8A04?style=flat-square" alt="MIT License"></a>
</p>

</div>

> [!IMPORTANT]
> **TL;DR（30 秒速览）**  
> 在 **「锁定官方 OpenAI CLIP ViT-B/32 主干 · 严格单模型单流程推理 · 零外部数据 · 零人工清洗」** 的硬约束下，直面 500–750 类自然物种细粒度识别中的**高比例网络标签噪声**、**22 倍长尾分布**与**训练—测试域偏移**。  
> 项目历经 **初赛 (`62.52%`) → 复赛省二 (`78.7710%`) → 半决赛国二 (`78.1270%`)**，沉淀出一套完整的 **混合 PEFT + 多教师离线软监督蒸馏 + Margin 解耦鲁棒损失 + SAM / SafeAug / Early-Crop + 零误差 `23→12` 视图去重缓存 + 分块精确 Top-K 转导图传播 + Sinkhorn 均衡** 工程方案，并实现 **离线只读 Docker 容器 49,857 行逐行 `0` 差异复现**。
>
> **快速导航**：[核心思考与演进](#-核心设计思考为什么这样设计) · [论文—代码映射](#-paper-to-code-核心模块映射) · [消融与证伪](#-消融实测与负结果归档) · [研究纪律](docs/research-discipline.md) · [10 条踩坑手册](docs/known-pitfalls.md) · [复现验收](docs/reproduction.md)

---

## 🏆 赛事成绩与三阶段演进

全赛程所有最终提交均严格遵守：**单模型检查点（`inference_model_count = 1`） · 仅当阶段官方数据 · 官方公开 CLIP ViT-B/32 权重（SHA256 强校验） · 100% 自动化可复现**。

| 阶段 | 任务规模（类 / 训练 / 测试） | 起点基线 | 关键实测跃迁路径（均为官方线上 Top-1） | 最终官方分 | 奖项 / 状态 |
|---|---|---:|---|---:|---|
| **初赛** | 500 / 103,218 / 24,967 | `48.2076` | 冻结线性头 (`48.21`) → 末 2 层 Adapter+均衡头 (`58.38`) → 末 6 层 Adapter 30ep (`60.45`) → GCE 鲁棒损失 | **`62.5225`** | 晋级复赛 |
| **复赛** | 750 / 148,695 / 37,444 | `56.1505` | 早期 Adapter (`56.15`) → LoRA 288 (`63.83`) → 384+Attn+Sinkhorn (`67.91`) → RandAugment (`71.67`) → ArcFace+SWAD (`74.74`) → kNN自筛+SAM+混合核平滑 | **`78.7710`** | **省级二等奖** |
| **半决赛** | 500 / 90,197 / 49,857 | `75.1365` | 复赛配方迁移 (`75.14`) → SAM 锚点 (`76.95`) → 5 教师离线软监督单学生 (`77.80`) → GSAM ep19 (`77.89`) → SafeAug+Early-Crop+SAM ep20 | **`78.1270`** | **国家级二等奖** |

<details>
<summary><b>展开查看：复赛 7 组连续线上归因发现的「本地→线上迁移率三档规律」</b></summary>

| 改动类型 | 代表试验 | Δ本地 macro | Δ官方 Top-1 | 迁移率（Δ官方/Δ本地） | 机制洞察 |
|---|---|---:|---:|---:|---|
| **域鲁棒性** | 仅加 RandAugment (`num_ops=2`) | `+0.70` | **`+2.63`** | **375%** | 直击“异质网络训练图 → 规范测试图”域偏移；本地同域验证严重低估其价值 |
| **表征 / 结构** | 分辨率 384/448 + Attn/MLP-LoRA | `+0.23 ~ +1.26` | **`+0.54 ~ +3.39`** | **113%–269%** | 改善视觉骨干表征，但随模型变鲁棒呈现收益递减（`269% → 113%`） |
| **同域读出** | Tip-Adapter 检索融合 / 头部调优 | `+1.95 ~ +2.57` | `+0.59 ~ +0.69` | **27%–30%** | 仅提升同域拟合质量，难以跨越域偏移 |

> 这一规律直接改变了算力投向：停止在低迁移率的检索读出上空耗算力，优先投入**域对齐预处理（`pre-resize 375` / 多尺度）**、**抗噪泛化（SAM / SafeAug / 软监督）**与**表征微调**。详见 [`docs/research-discipline.md`](docs/research-discipline.md)。

</details>

---

## 🧩 端到端系统架构（半决赛国二单模型方案）

```mermaid
flowchart LR
    subgraph S1["Stage 1 · 离线多教师软监督（仅训练期，推理零加载）"]
        direction TB
        D0["官方训练集<br/>90,197 图 / 500 类"] --> T5["5 个同源多样化教师<br/>sf-sam / seed2026 / ep12<br/>cropmin60 / gen1-enskd"]
        T5 --> TV["4 中心视图平均<br/>448/512 × 翻转 · LoRA×0.81"]
        TV --> SOFT["gen2_soft.pt<br/>90,197 × 500 软标签缓存"]
    end

    subgraph S2["Stage 2 · 单学生鲁棒微调（从官方 CLIP ViT-B/32 起步）"]
        direction TB
        AUG["SafeAug (BICUBIC + CLIP 均值填充)<br/>Early-Crop 课程 (ep8–14: 0.7 → 0.9)<br/>384 / 448 / 512 多尺度"] --> BB["CLIP ViT-B/32 混合适配<br/>Q/K/V/O + MLP LoRA (r=16, α=32)<br/>Tune-LN + 解冻末 4 Block (lr×0.1)"]
        BB --> HEAD["末 4 层 CLS 融合<br/>Sub-Center CosFace (K=3, s=30, m=0.3)<br/>类原型初始化 (+1.31pp)"]
        HEAD --> LOSS["Margin 解耦联合损失<br/>硬分支(带 margin): 0.25·CE + 0.25·GCE<br/>软分支(无 margin): 0.50·TeacherCE"]
        SOFT --> LOSS
        LOSS --> OPT["SAM (ρ=0.05) + Cosine LR<br/>末 6 轮滚动密集平均 Rolling SWAD"]
    end

    subgraph S3["Stage 3 · 严格单模型推理与低内存转导后处理"]
        direction TB
        CKPT["唯一学生权重 model_swad<br/>(推理期 LoRA 增量 ×0.81)"] --> TTA["23 视图 confwt² 加权 TTA<br/>ViewCache 几何去重: 23 票 → 12 次前向<br/>(最大浮点误差 = 0.0)"]
        CKPT --> ZOOM["无检测器显著性 Zoom-in<br/>末层 Patch L2 范数定位 · 0.75 窗口"]
        TTA --> FUSE["融合后验 + 学生特征"]
        ZOOM --> FUSE
        FUSE --> GRAPH["512 行分块精确 Top-K 图传播<br/>k=15 · τ=20 · α=0.45 · 2 轮"]
        GRAPH --> SK["Sinkhorn 类别均衡最优传输<br/>30 步 · 官方均匀先验 (+1.25pp)"]
        SK --> OUT["pred_results.csv<br/>49,857 行 · Docker 0 差异验收"]
    end

    OPT --> CKPT
```

---

## 💡 核心设计思考：为什么这样设计？

> 竞赛项目的真正分水岭不在于“堆了多少 trick”，而在于**面对数据分布变化、数值崩塌与合规红线时的根因定位与工程取舍**。

### 1. 从“硬筛去噪”到“全量多教师软监督”的范式反转
* **发现反例**：复赛（750 类）中训练集内 $k=20$ kNN 自一致性硬筛有效（`+0.58~1.17pp`）。但半决赛（500 类，最小类仅 10 张，头尾比 22:1）数据审计显示，全局 hard-GMM 筛除 37.7% 样本后**直接掏空了 6 个完整类别**（包含 2 个原本有 **192 张图** 的困难类！）。细粒度物种存在天然近邻混淆，不可逆硬删除会同时摧毁尾类与难类边界。
* **解耦蒸馏**：保留 100% 官方训练图（90,197 张），以 5 个同源多样化教师离线构造 4 视图软标签 `gen2_soft.pt`，训练单学生采用 **Margin 解耦联合目标**：
  $$\mathcal{L} = \underbrace{0.25\,\mathcal{L}_{\text{CE}}(z_{\text{margin}}, y) + 0.25\,\mathcal{L}_{\text{GCE}}(z_{\text{margin}}, y)}_{\text{硬分支：加 CosFace margin，GCE 限制错标梯度}} + \underbrace{0.50\,\mathcal{L}_{\text{CE}}(z_{\text{plain}}, q_{\text{teacher}})}_{\text{软分支：不加 margin，保护类间分布几何}}$$
* **为什么软分支坚决不加 margin？** CosFace margin 仅对硬标签类 $y$ 施加角惩罚；若将其套在软标签分支上，错标样本会强行压低错误类 logit 并扭曲整个 500 维教师分布。解耦后，**合规单模型（`78.1270`）直接反超了被停用的双模型 50/50 概率集成（`77.6212`）**。

### 2. 手写 CLIP 底层 + 混合微调拓扑 + 底层数值排障
* **零外部依赖重实现 CLIP ViT-B/32**（[`clip_vit.py`](src/aic_clip/clip_vit.py)）：完整实现 `QuickGELU` 与动态双三次位置编码插值（无缝支持 `224 / 384 / 448 / 512`），加载 `ViT-B-32.pt` 前执行 **SHA256 哈希强校验**与 `state_dict` 严格全键名比对。
* **防灾难性遗忘混合拓扑**（[`model.py`](src/aic_clip/model.py)）：相比纯 `q,v` LoRA（欠拟合）与无约束全参微调（破坏预训练表征），采用 **`Q/K/V/O + MLP fc/proj` LoRA ($r=16, \alpha=32$) + Tune-LN + 解冻末 4 Block（`lr × 0.1`）**，接末 4 层 CLS 融合与**三子中心 CosFace（$K=3, s=30, m=0.3$）+ 类原型初始化（`+1.31pp`）**。
* **真实踩坑根因修复**（完整 10 条见 [`docs/known-pitfalls.md`](docs/known-pitfalls.md)）：
  * **ArcFace NaN**：标准 $\cos(\theta+m)$ 的 $\sqrt{1-\cos^2\theta}$ 在类原型初始化使 $\cos\theta\to 1$ 时梯度爆炸 → 切换无根号 CosFace 根治；
  * **DoRA 掉分 `-17.4pp`**：幅度参数声明为 2D 误入 `wd=0.05` 衰减组压垮范数 → 强制 1D 参数豁免 weight decay；
  * **Autograd 报错**：`amax` 反向依赖前向输出 → 目标类 margin 注入采用非原地 `scatter`。

### 3. 抑制噪声记忆：SAM + SafeAug 几何修复 + Early-Crop 课程 + Rolling SWAD
* **噪声记忆拐点**：无蒸馏长程训练至 18/24 轮时 `train_acc` 飙至 `98.5%`，但线上掉分 `-1.5pp`（背诵错标）。引入 **SAM ($\rho=0.05$)**（[`score79_sam.py`](src/aic_clip/score79_sam.py)，内置非有限梯度自动回滚保护）寻优平坦极小值；且实测普通 SAM（`78.1270`）优于 GSAM $\alpha=0.1$（`77.9664`），拒绝无效堆叠。
* **SafeAug + Early-Crop 课程**：审计发现 `torchvision.RandAugment` 默认 `NEAREST` 插值 + 黑边 `(0,0,0)` 填充破坏细粒度边缘，修复为 **`BICUBIC` + CLIP 均值填充**（[`data.py`](src/aic_clip/data.py)）；同时在 ep8–14 将 `crop_min` 从 `0.7 → 0.9` 线性收紧并留 6 轮收敛（[`crop_curriculum.py`](src/aic_clip/crop_curriculum.py)），前期学全局类间差异、后期聚焦主体细节。配合末 6 轮 336 快照**滚动窗口密集平均 Rolling SWAD**（[`epoch_checkpoints.py`](src/aic_clip/epoch_checkpoints.py)），两项合包线上再提 **`+0.24pp`（净多对 59 张测试图）**。

### 4. 单模型系统级推理加速与低内存转导后处理
* **几何等价视图去重缓存（`ViewCache`）**（[`view_cache.py`](src/aic_clip/view_cache.py)）：证明 500×500 测试图在 23 视图规格中仅含 **12 种唯一几何输入**。通过 SHA256 内容寻址绑定权重/源码/数据/PyTorch 版本并原子写盘，**严格保留 23 票次数权重与累加顺序、最大浮点误差为 `0.0`**，直接将主干推理计算量减半（重复视图耗时 `98s → 0.02s`）。
* **有界内存精确 Top-K 图传播 + Sinkhorn**（[`postprocess.py`](src/aic_clip/postprocess.py)）：49,857×49,857 稠密矩阵需 ~9.94 GB 内存；改写为 **512 行分块精确 Top-15 余弦传播**（单测误差 `< 1e-6`），叠加 30 步 Sinkhorn 类别均衡（单变量线上 **`+1.25pp`**）与末层 Patch 范数**无检测器显著性 Zoom-in**。

---

## 🔗 Paper-to-Code 核心模块映射

| 论文 / 方法思想 | 出处 | 本仓库实现位置 | 工程化改造要点 |
|---|---|---|---|
| **CLIP ViT-B/32** | Radford et al., ICML'21 | [`src/aic_clip/clip_vit.py`](src/aic_clip/clip_vit.py) | 零依赖手写 + 官方权重 SHA256 校验 + 动态双三次位置编码插值 |
| **LoRA / DoRA** | Hu et al., ICLR'22 / Liu et al., ICML'24 | [`LoRAAttention` / `LoRAMLP`](src/aic_clip/model.py) | 覆盖 Attention Q/K/V/O + MLP fc/proj；1D 幅度参数防 wd 崩塌 |
| **Sub-Center CosFace** | Deng et al., ECCV'20 / Wang et al., CVPR'18 | [`ArcHead`](src/aic_clip/model.py) | $K=3$ 子中心吸收噪声；规避 ArcFace $\cos\theta\to 1$ NaN 陷阱 |
| **GCE (Generalized CE)** | Zhang & Sabuncu, NeurIPS'18 | [`hard_loss_mix`](src/aic_clip/train.py) | 与 Label-Smoothed CE 0.5/0.5 凸组合，平衡去噪与细粒度拟合 |
| **SAM / GSAM** | Foret et al., ICLR'21 / Zhuang et al., ICLR'22 | [`Score79SAM`](src/aic_clip/score79_sam.py) | 统一可配置实现 + 非有限梯度自动恢复权重保护 |
| **SWAD / WiSE-FT** | Cha et al., NeurIPS'21 / Wortsman et al., CVPR'22 | [`RollingEpochSaver`](src/aic_clip/epoch_checkpoints.py) / [`load_net`](src/aic_clip/predict.py) | 内存友好滚动密集平均（336 快照）+ 推理期 LoRA 增量缩放 |
| **Transductive Graph + Sinkhorn OT** | Cuturi, NeurIPS'13 / Iscen et al., CVPR'19 | [`postprocess.py`](src/aic_clip/postprocess.py) / [`sinkhorn_balance`](src/aic_clip/predict.py) | 512 行分块精确 Top-K 规避 10GB 内存峰值 + 30 步均匀列缩放 |

---

## 📊 消融实测与负结果归档

### 关键正向增益（按实测口径严格区分，不盲目跨口径相加）

| 维度 | 组件 / 改动 | 评测口径 | 实测增益 | 归因说明 |
|---|---|---|---:|---|
| 域鲁棒增强 | RandAugment (`num_ops=2`) | 复赛官方线上（单变量） | **`+2.63 pp`** | 迁移率 375%，直接弥合训练—测试分布偏移 |
| 推理视角 | 23 视图 `confwt²` TTA + 显著性 Zoom (`0.75`) | 复赛 / 半决赛对照 | **`+2.0~3.0 pp`** | `zoom=0.75` 有效；`zoom=0.5` 丢失上下文反跌 |
| 优化节奏 | 早停 8–9 轮 / SAM ($\rho=0.05$) | 复赛留出 & 线上 | **`+1.40 / +0.5~0.6 pp`** | 延缓噪声标签记忆，寻找平坦极小值 |
| 头初始化 | 类原型初始化（Prototype Init） | 复赛本地留出 | **`+1.31 pp`** | 防止随机分类头早期破坏 CLIP 预训练特征 |
| 均衡先验 | Sinkhorn 类别均衡（30 步） | 半决赛官方线上（单变量） | **`+1.25 pp`** | `73.888 → 75.136`（复赛单变量实测 `+1.22 pp`） |
| 转导传播 | 余弦 kNN 图传播（$k=15, \alpha=0.45$, 2 轮） | 复赛 / 半决赛对照 | **`+1.00 pp`** | 借测试流形局部一致性平滑边界不确定样本 |
| 架构与损失 | Sub-Center CosFace + CE/GCE 凸组合 | 复赛本地留出 | **`+0.50 / +0.35 pp`** | 多子中心抗类内噪声；GCE 限制错标梯度 |
| 域与尺度 | `pre-resize 375` + 多尺度 `384/448/512` | 复赛本地留出 | **`+0.36 / +0.42 pp`** | 对齐测试集短边中位数与尺度分布 |
| 蒸馏与增强 | 5 教师软监督 + SafeAug + Early-Crop 课程 | 半决赛官方线上 | **`76.95 → 78.13`** | 合规单模型超越双模型 50/50 集成（`77.62`） |

### 已证伪 / 门控拦截的负结果（Negative Results）

| 方向 | 实测现象 | 根因分析与结论 |
|---|---|---|
| 纯 GCE / 纯 SCE 损失 | `-2.1 pp / -2.4 pp` | 过度压低难样本梯度，导致细粒度边界欠拟合；必须与 CE 凸组合 |
| 类别均衡重采样（Balanced Sampler） | `-0.78 pp` | 过采样极少尾类放大了噪声记忆，损害占比 >95% 的多数类 |
| 盲目拉长轮数（18 / 24 / 30 ep 无蒸馏） | `-1.4 ~ -2.4 pp` | `train_acc` 飙至 `98.5%`，模型背诵错标 |
| 全局 Hard-GMM 硬筛（半决赛） | 删 37.7% 样本、**掏空 6 类** | 含 2 个原本 192 张图的困难类，不可逆硬删风险过高 → 转向全量软监督 |
| Batch 内 SupCon（`batch=16`） | 无正收益 | 500 类随机采样下每 batch 期望同类正对仅 **`0.245` 对**，缺乏有效对比信号 |
| GSAM ($\alpha=0.1$) 叠加 SafeAug | `77.966` < SAM `78.127` | `-0.16 pp`，未提供优于普通 SAM 的线上泛化，舍弃 |
| `randaugment=3` / `zoom=0.5` | 留出对照净负收益 | 过度形变或裁丢关键上下文，维持 `randaugment=2` 与 `zoom=0.75` |

<details>
<summary><b>展开查看：最终半决赛学生模型与 5 教师核心超参一览</b></summary>

* **最终学生配置**（[`configs/semifinal_safeaug_ep20.json`](configs/semifinal_safeaug_ep20.json)）：`CLIP ViT-B/32` · `LoRA r=16, α=32 (Q/K/V/O + MLP fc/proj)` · `tune_ln=True` · `unfreeze_blocks=4 (lr×0.1)` · `layer_fuse=4` · `Sub-Center CosFace (K=3, s=30, m=0.3)` · `prototype head_init` · `SAM ρ=0.05 (GSAM α=0)` · `lr=2.5e-4, head_lr=1e-4, wd=0.05` · `20 epochs, batch=16, seed=42` · `multi_scale=384,448,512` · `SafeAug (BICUBIC + mean fill)` · `Early-Crop (ep8–14: 0.7→0.9)` · `Rolling SWAD (last 6 ep, 336 snapshots)`。
* **5 个训练期离线教师**（[`configs/teachers/`](configs/teachers/)，均从官方 CLIP 起步、仅用本阶段 90,197 张训练图、**推理期零加载**）：
  1. `sf-sam`：9ep 基础 SAM 锚点配方；
  2. `gs-seed2026`：不同随机种子（seed 2026）增加表示多样性；
  3. `gs-ep12`：12ep 较长训练视图；
  4. `gs-cropmin60`：更宽裁剪下限（`0.6`）强化全局上下文；
  5. `enskd-s42-a050`：由 `sf-sam + gs-seed2026` 构造的一代软标签学生。

</details>

---

## 📂 仓库结构与文档索引

```text
AIC2026-Robust-CLIP-Finetuning/
├── src/aic_clip/                   # 统一、零外部 CLIP 依赖的核心算法库
│   ├── clip_vit.py                 # 手写官方 CLIP ViT-B/32（SHA256 校验 + 动态双三次位置编码插值）
│   ├── model.py                    # AdaptedCLIP（Attention/MLP LoRA, DoRA, Sub-Center CosFace, LayerFuse）
│   ├── data.py                     # 多进程安全 ZIP 直读（每 worker 惰性句柄）+ SafeAug + JpegAug
│   ├── crop_curriculum.py          # 前松后紧裁剪面积课程调度
│   ├── score79_sam.py              # SAM / GSAM 统一实现 + 非有限梯度自动回滚保护
│   ├── epoch_checkpoints.py        # 内存友好滚动窗口密集权重平均（Rolling SWAD）
│   ├── train.py                    # 鲁棒微调主循环（CE+GCE+软监督、SAM、原型初始化）
│   ├── predict.py                  # 单模型多视图 TTA、显著性 Zoom-in、LoRA 缩放、Sinkhorn
│   ├── view_cache.py               # 几何等价视图去重与内容寻址原子缓存（23 票 → 12 次前向，0 误差）
│   ├── postprocess.py              # 512 行分块精确 Top-K 余弦图传播 + JS 一致性加权
│   └── cache_identity.py           # 数据集/源码/权重 SHA256 内容寻址工具
├── scripts/                        # 端到端命令行入口（train / infer / build_targets / validate）
├── tools/repechage/                # 数据零解码索引、并查集防泄漏划分、复赛 kNN 自筛与混合核平滑
├── configs/                        # 脱敏后的标准训练与 5 教师配方 JSON
├── docker/                         # 纯环境离线只读 Dockerfile 与跨平台一键复现验收脚本
├── tests/                          # 9 项核心算法与数值不变性单元测试（unittest / pytest 双兼容）
└── docs/
    ├── technical-report.md         # 三阶段完整技术演进复盘（初赛 → 复赛省二 → 半决赛国二）
    ├── research-discipline.md      # 研究纪律：迁移率三档规律、出包同口径对比与负结果规范
    ├── known-pitfalls.md           # 10 条底层数值、数据泄漏与系统并发踩坑排查手册
    └── reproduction.md             # 完整复现流程、Docker 0 差异验收标准与硬件确定性边界
```

---

## ⚡ 快速开始

```bash
# 1. 安装依赖并运行 9 项核心算法与数值回归测试（<1s）
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -m unittest discover -s tests -v

# 2. 下载并 SHA256 校验官方 OpenAI CLIP ViT-B/32 权重
python tools/repechage/fetch_weights.py artifacts/weights

# 3. 零解码扫描官方 zip 构建防重复泄漏索引与划分
REP_TRAIN_ZIP=/data/train.zip REP_TEST_ZIP=/data/test.zip REP_REPORTS=reports/stage \
  python tools/repechage/build_index.py
REP_REPORTS=reports/stage python tools/repechage/make_split.py

# 4. 离线软标签生成 → 单学生训练 → 单模型推理（支持 --smoke 快速预检）
python scripts/build_targets.py --train-zip /data/train.zip --reports-dir reports/stage --teacher-dir teachers/ --output outputs/gen2_soft.pt
python scripts/train.py --train-zip /data/train.zip --reports-dir reports/stage --targets outputs/gen2_soft.pt --output outputs/train
python scripts/infer.py --test-zip /data/test.zip --checkpoint outputs/train/runs/safeaug_ep20_reproduce-ep20.pt --output outputs/predict
```

> 离线只读容器化复现（`--network none --read-only`）与 Windows/Linux 完整验收步骤请见 [`docs/reproduction.md`](docs/reproduction.md)。

---

## 🛡 发布边界、合规声明与引用

* **发布边界**：本仓库仅开源算法源码、配方配置、单元测试、容器化工具与研究复盘文档，**不包含**赛事原始数据集（`train.zip`/`test.zip`）、预训练或微调模型权重、提交 CSV、任何个人账号/服务器路径或凭据。
* **合规声明**：所有获奖成绩均严格在单模型单流程、仅官方公开 CLIP ViT-B/32 权重、仅当阶段官方数据、无外部数据与无人工清洗的赛题约束下取得；赛事数据版权归主办方所有。
* **开源协议**：代码与文档采用 [MIT License](LICENSE)（Copyright © 2026 [BenHarden13](https://github.com/BenHarden13)）。

<details>
<summary><b>Citation (BibTeX)</b></summary>

```bibtex
@misc{aic2026_robust_clip_finetuning,
  author       = {BenHarden13},
  title        = {Robust CLIP Fine-Tuning for Fine-Grained Image Recognition under Noisy Labels (AIC 2026 Provincial 2nd \& National 2nd Prize)},
  year         = {2026},
  howpublished = {\url{https://github.com/BenHarden13/AIC2026-Robust-CLIP-Finetuning}}
}
```

</details>
