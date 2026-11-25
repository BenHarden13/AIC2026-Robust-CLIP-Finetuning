# Robust CLIP Fine-Tuning for Fine-Grained Image Recognition with Noisy Labels

<p align="center">
  <b>简体中文</b> | <a href="README_EN.md">English</a>
</p>

> **第八届全球校园人工智能算法精英大赛（AIC 2026）· 算法挑战赛 · 赛题 4**  
> **奖项荣誉：复赛 省级二等奖（78.7710%） ｜ 半决赛/国赛 国家级二等奖（78.1270%）**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone CLIP ViT-B/32](https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F32-412991)](https://github.com/openai/CLIP)
[![Single Model](https://img.shields.io/badge/Inference-Single%20Model%20Only-00A86B)](#合规边界与工程自律)
[![Docker Reproducible](https://img.shields.io/badge/Docker-Offline%20Reproducible-2496ED?logo=docker&logoColor=white)](docker/Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 项目简介

本项目是 **AIC 2026 算法挑战赛赛题 4《面向噪声标签数据的细粒度图像识别鲁棒微调》** 的完整算法方案与可复现工程实现。

赛题聚焦自然动植物细粒度视觉识别中的三大核心矛盾：**网络爬取带来的高比例标签噪声**、**显著的长尾类别不均衡**（最小类仅 10 张，头尾差距超 22 倍）以及**严格的工业合规边界**——全程限定 **OpenAI 官方 CLIP ViT-B/32** 视觉主干、**禁止任何外部数据与人工清洗**、**最终推理严格单模型单流程（禁止多模型集成）**。

围绕这些真实约束，项目历经 **初赛 → 复赛（省二） → 半决赛（国二）** 三个阶段的系统性迭代，构建了一套从**数据审计与防泄漏划分**、**混合参数高效微调与多教师软监督蒸馏**、**SAM 平坦化优化与 SafeAug 裁剪课程**，到**几何去重缓存加速推理、有界内存图传播与 Sinkhorn 均衡后处理**的端到端工程框架，并配套**离线只读 Docker 容器化复现验收链路**（49,857 条测试集预测结果逐行 **0 差异**复现）。

---

## 成绩演进总览

所有最终提交均严格满足：**单模型检查点（`inference_model_count = 1`） · 仅使用当阶段官方数据 · 仅使用官方 CLIP ViT-B/32 权重 · 全自动可复现**。

| 阶段 | 任务规模（类数 / 训练 / 测试） | 起点基线 | 关键跃迁节点 | 最终官方 Top-1 | 获奖 / 结果 |
|---|---|---:|---|---:|---|
| **初赛** | 500 类 / 103,218 / 24,967 | `48.2076`（冻结线性头） | 末 2 层 Adapter+均衡头 (`58.38`) → 末 6 层 Adapter 30ep (`60.45`) → GCE 鲁棒损失 | **`62.5225`** | 晋级复赛 |
| **复赛** | 750 类 / 148,695 / 37,444 | `56.1505`（初版 Adapter） | LoRA 288 (`63.83`) → 384+Attn+Sinkhorn (`67.91`) → RandAugment (`71.67`) → ArcFace+SWAD (`74.74`) → kNN自筛+SAM+混合核平滑 | **`78.7710`** | **省级二等奖** |
| **半决赛** | 500 类 / 90,197 / 49,857 | `75.1365`（复赛配方迁移） | SAM 锚点 (`76.95`) → 5 教师软监督单学生 (`77.80`) → GSAM ep19 (`77.89`) → SafeAug+Early-Crop+SAM ep20 | **`78.1270`** | **国家级二等奖** |

---

## 系统架构与全流程

```mermaid
flowchart LR
    subgraph S1["阶段一：离线训练期多教师软监督（仅用于生成训练目标，不参与推理）"]
        direction TB
        D0["官方训练集<br/>90,197 张 / 500 类"] --> T5["5 个同源多样化教师<br/>sf-sam / seed2026 / ep12 /<br/>cropmin60 / gen1-enskd"]
        T5 --> TV["4 中心视图均值<br/>(448/512 × 翻转, LoRA×0.81)"]
        TV --> SOFT["gen2_soft.pt<br/>90,197 × 500 软标签缓存"]
    end

    subgraph S2["阶段二：单学生鲁棒微调（从官方 CLIP ViT-B/32 起步）"]
        direction TB
        AUG["SafeAug (BICUBIC + CLIP 均值填充)<br/>+ Early-Crop 课程 (0.7 → 0.9)<br/>+ 384/448/512 多尺度"] --> BB["CLIP ViT-B/32 混合微调<br/>Q/K/V/O + MLP LoRA (r=16)<br/>+ Tune-LN + 解冻末 4 Block (lr×0.1)"]
        BB --> HEAD["末 4 层 CLS 融合<br/>+ 三子中心 CosFace (K=3, s=30, m=0.3)<br/>+ 类原型初始化"]
        HEAD --> LOSS["解耦联合目标<br/>硬分支(带 margin): 0.25·CE + 0.25·GCE<br/>软分支(无 margin): 0.50·TeacherCE"]
        SOFT --> LOSS
        LOSS --> OPT["SAM (ρ=0.05) + Cosine LR<br/>+ 末 6 轮滚动密集平均 (Rolling SWAD)"]
    end

    subgraph S3["阶段三：单模型合规推理与转导后处理（零参数更新）"]
        direction TB
        CKPT["唯一学生权重<br/>model_swad (LoRA×0.81)"] --> TTA["23 视图置信度平方加权 TTA<br/>ViewCache 几何去重: 23 票 → 12 次前向<br/>(最大数值误差 = 0)"]
        CKPT --> ZOOM["无检测器显著性 Zoom-in<br/>(末层 Patch L2 范数定位, 0.75 窗口)"]
        TTA --> FUSE["融合后验 + 学生视觉特征"]
        ZOOM --> FUSE
        FUSE --> GRAPH["512 行分块精确 Top-K 图传播<br/>(k=15, τ=20, α=0.45, 2 轮)"]
        GRAPH --> SK["Sinkhorn 均衡最优传输<br/>(30 步, 类别均匀先验)"]
        SK --> OUT["pred_results.csv<br/>49,857 行逐行 SHA256 校验"]
    end

    OPT --> CKPT
```

---

## 核心技术亮点与设计思考

比起罗列“用了哪些 trick”，本项目的核心价值在于**面对真实数据分布、约束边界和失败实验时的根因分析与工程取舍**。以下是五个最能体现思考深度的关键决策：

### 1. 范式演进：为什么在半决赛放弃“硬筛去噪”，转向“全量多教师软监督”？

* **问题诊断**：在复赛（750 类）中，使用自训探针模型在训练集内做 $k=20$ kNN 自一致性硬筛（剔除约 15% 低支持样本）带来了 $+0.58\sim1.17\text{pp}$ 增益。但在半决赛（500 类、头尾差异更极端）上做数据审计时发现，全局 hard-GMM 过滤虽然筛除了 37.7% 样本，却**直接掏空了 6 个完整类别**（其中包括 2 个原本有 **192 张图** 的高难度/高噪声类别，以及多个尾类）。
* **核心思考**：细粒度物种存在大量天然相似的近邻类，且小样本尾类的置信度天然偏低，**不可逆的硬删除会在去噪的同时摧毁难类与尾类边界**。此外，硬标签（one-hot）即使正确，也丢失了“鸟类 A 与鸟类 B 高度相近、但与植物 C 无关”的类间结构信息。
* **最终设计**：
  1. **保留 100% 官方训练图（90,197 张）**，零人工名单、零硬删除；
  2. 离线构建 **5 个同源多样化教师**（覆盖不同随机种子、训练轮数、裁剪尺度与上一代自蒸馏），在训练集上提取 4 视图平均概率构成 `gen2_soft.pt`；
  3. **硬/软分支几何解耦损失**：
     $$\mathcal{L} = 0.25\,\mathcal{L}_{\text{CE}}^{\text{margin}}(z_{\text{margin}}, y) + 0.25\,\mathcal{L}_{\text{GCE}}^{\text{margin}}(z_{\text{margin}}, y) + 0.50\,\mathcal{L}_{\text{CE}}(z_{\text{plain}}, q_{\text{teacher}})$$
     * **关键细节**：硬标签分支使用带标签平滑（0.1）的 CE 与有界梯度 GCE（$q=0.7$）凸组合，抑制高置信错标主导早期梯度，输入**带 CosFace margin** 的 logits；而教师软标签分支输入**不带 margin 的推理 logits**，避免把可能含噪的硬标签角间隔强行施加到平滑的教师概率分布上。
  4. **严格单模型落地**：五个教师仅在训练前参与软目标构造，**推理期完全不加载任何教师权重**，将多视图多教师的知识压缩至唯一学生检查点，在单模型合规边界内反超了不合规的双模型 50/50 概率集成（`77.80` → `78.13` vs 集成 `77.62`）。

### 2. 防灾难性遗忘的混合微调拓扑与底层数值陷阱排查

* **零外部依赖重写官方 CLIP 视觉主干**（[`src/aic_clip/clip_vit.py`](src/aic_clip/clip_vit.py)）：
  为了在注意力、MLP 和中间层灵活插入 LoRA/Adapter/Layer-Fuse 并支持多尺度训练，手写了精简版 `VisionTransformer`（含 `QuickGELU` 与动态双三次位置编码插值，无缝支持 `224 / 384 / 448 / 512` 输入），加载官方 `ViT-B-32.pt` 前执行 **SHA256 哈希强校验**与 `state_dict` 严格全键名对齐。
* **为什么不用纯 Attention-LoRA 或全参微调？**
  * 无约束全参微调在含噪数据下会迅速破坏 CLIP 预训练通用表征；
  * 仅在 `q,v` 上挂 LoRA 的表达容量明显不足。最终采用 **混合微调拓扑**：在注意力 `Q/K/V/O` 与 MLP `fc/proj` 上全面挂载 LoRA（$r=16, \alpha=32$），同时解冻全部 LayerNorm 与**末 4 个 Transformer Block（施加 $\times 0.1$ 较低学习率倍率）**，末端拼接末 4 层 CLS 特征接入**三子中心余弦分类头（Sub-center CosFace, $K=3, s=30, m=0.3$）**，并以训练集类原型初始化分类头（单点实测 **$+1.31\text{pp}$**）。子中心设计允许类内多姿态与疑似噪声样本贴附到不同子中心，天然缓解单中心塌缩。
* **三个真实踩坑与底层根因定位**（详见 [`src/aic_clip/model.py`](src/aic_clip/model.py)）：
  1. **ArcFace NaN 陷阱**：标准 ArcFace $\cos(\theta + m)$ 需要计算 $\sin\theta = \sqrt{1 - \cos^2\theta}$，在 $\cos\theta \to 1$ 处导数趋于无穷；而类原型初始化恰好令正确类余弦初始值极度接近 1，导致训练第 2 轮即出现 NaN 崩溃 → 切换为数值绝对安全的加性余弦间隔 **CosFace**（$\cos\theta - m$）。
  2. **DoRA 权重衰减崩塌（$-17.4\text{pp}$）**：实验 DoRA 时发现若幅度参数 `mag` 声明为 2D 张量，会被优化器分组逻辑纳入 `weight_decay=0.05`，训练中持续将幅度压向 0 引发表示崩溃 → 强制以 1D 参数声明并隔离至 `weight_decay=0` 参数组。
  3. **Autograd 原地改写报错**：`cos.amax(dim=2)` 的反向传播依赖前向输出张量，注入目标类 margin 时必须使用非原地 `logits.scatter(...)`。

### 3. 抑制噪声记忆：SAM 平坦极小值、SafeAug 修复与前松后紧裁剪课程

* **噪声记忆现象与 SAM**：实验日志清晰记录了噪声数据集的典型“早停拐点”——训练至 18/24 轮时训练拟合率高达 `98.5%`，但官方线上分数反而较 9/14 轮大幅倒退（$-1.5\text{pp}$），因为模型开始强行背诵错误标注。引入 **SAM（Sharpness-Aware Minimization, $\rho=0.05$）**（[`src/aic_clip/score79_sam.py`](src/aic_clip/score79_sam.py)）在参数邻域最坏点求更新，显著延缓噪声记忆；同时在严格对照中验证了 **GSAM（$\alpha=0.1$）线上 `77.966` 低于普通 SAM `78.127`**，坚持以实测为准、不盲目堆叠复杂变体。
* **SafeAug 几何插值与边界填充修复**（[`src/aic_clip/data.py`](src/aic_clip/data.py)）：
  代码审查发现 `torchvision.transforms.RandAugment` 默认采用 `NEAREST` 邻近插值与纯黑像素 `(0,0,0)` 填充，会在细粒度生物纹理上产生锯齿伪影与强黑边分布偏移。将其修复为 **`BICUBIC` 双三次插值 + CLIP 通道均值填充**。
* **Early-Crop 裁剪课程**（[`src/aic_clip/crop_curriculum.py`](src/aic_clip/crop_curriculum.py)）：
  20 轮训练中，将随机裁剪面积下限 `crop_min` 在第 8–14 轮由 `0.7` 线性收紧至 `0.9`，并留出最后 6 轮在 `0.9` 上平稳收敛。前期宽范围裁剪迫使网络学习全局结构与类间差异；后期收紧尺度聚焦主体细节、减少背景干扰。配合 **Rolling SWAD**（[`src/aic_clip/epoch_checkpoints.py`](src/aic_clip/epoch_checkpoints.py)），末 6 轮每 100 步累积 336 次快照导出平滑权重 `model_swad`，避免在多副本全模型权重上爆内存。SafeAug + Early-Crop 组合实测将单模型线上分从 `77.8902` 推升至 **`78.1270`（净多对 59 张测试图）**。

### 4. 单模型推理与系统级提速：零误差视图去重缓存 + 分块图传播 + Sinkhorn

* **无检测器显著性 Zoom-in**（[`src/aic_clip/predict.py`](src/aic_clip/predict.py)）：在不引入任何外部检测/分割模型的前提下，通过 forward hook 截取末层 Transformer `ln_2` 前的 Patch Token，以 $L_2$ 范数最大值定位前景显著中心，裁出 `0.75` 窗口双三次上采样再推理，按 `0.3` 权重与 23 视图置信度平方加权（`confwt^2`）后验融合。
* **几何等价视图去重缓存（`ViewCache`，前向算力直接减半、零浮点误差）**（[`src/aic_clip/view_cache.py`](src/aic_clip/view_cache.py)）：
  对 49,857 张 500×500 方形测试图做几何分析时发现，原 23 视图规格中 `center448` 与 `fivecrop448` 的 5 个裁剪、以及 `center512` 与 `fivecrop512` 中心在几何上严格重合——**23 票实际仅对应 12 种唯一几何输入**。设计了绑定权重/源码/数据集 SHA256 指纹与原子落盘的 `ViewCache`，在**完整保留 23 票次数权重与原始累加顺序**的前提下复用计算结果：实测 10 个重复视图耗时从 ~98s/视图降至 **0.02s**，GPU 逐张量对照最大概率误差 **严格为 `0.0`**。
* **有界内存精确 Top-K 图传播 + Sinkhorn 最优传输**（[`src/aic_clip/postprocess.py`](src/aic_clip/postprocess.py)）：
  49,857 张图若直接构建 $N \times N$ 稠密相似度矩阵需约 **9.94 GB** 连续内存；将其改写为 **512 行分块精确 Top-K**（$k=15, \tau=20, \alpha=0.45$, 2 次迭代），与稠密矩阵数学等价且内存恒定有界；随后结合赛题允许的“测试集类别均衡”先验执行 30 步 **Sinkhorn 迭代**（纯单变量线上实测 **$+1.25\text{pp}$**）。

### 5. 实验方法论、踩坑审计与工程自律

这是本项目中**最难被自动调参替代的工程思考**：

1. **总结出“本地验证 → 线上分数迁移率三档规律”**：
   复赛阶段通过 7 组连续线上对照发现，本地同域验证集的涨分并不能等比例迁移到测试集：
   * **域鲁棒性改动（如 RandAugment）**：迁移率高达 **375%**（本地 $+0.70$ → 线上 $+2.63$），因为直击网络训练图与规范测试图之间的分布偏移（我们在像素审计中还定位到复赛测试集统一为短边中位 375px、JPEG 量化表 q75，据此加入 `pre-resize 375` 获 $+0.36\text{pp}$）；
   * **表征/结构改动（分辨率/池化/MLP-LoRA）**：迁移率 **113%–269%**，且随着模型变鲁棒呈现收益递减；
   * **同域读出优化（kNN 检索融合等）**：迁移率仅 **27%–30%**。
   这一规律直接避免了在低迁移率方向空耗 GPU 算力。
2. **严谨的口径对齐与源码级自审**：
   * 发现并修复了 Linux `fork` 多进程 `DataLoader` 共享 `ZipFile` 句柄导致并发读取偏移错乱（`BadZipFile`）的问题 → 改为每 worker 进程惰性打开句柄（[`src/aic_clip/data.py`](src/aic_clip/data.py)）；
   * 编写基于 **16KB JPEG SOF 头部零解码扫描 + 并查集（Union-Find）** 的字节级重复组划分脚本（[`tools/repechage/build_index.py`](tools/repechage/build_index.py)），严格禁止同一重复图像跨 train/val 泄漏；
   * 源码审计及时发现早期版本“训练日志评估 EMA 权重、出包加载 SWAD 权重”导致的选型反转，以及字典浅拷贝造成 `model / swa / swad` 别名覆盖的问题，并建立固定同口径对比纪律；
   * **拒绝盲目复现论文黑箱**：排查并如实归档了多个在当前 CLIP+LoRA 短程微调场景下**负收益或无效的方向**（见下文消融表）。
3. **生产级离线容器化复现**（[`docker/`](docker/)）：
   构建了不含任何代码/模型/数据的纯环境 Docker 镜像（构建期强制断言 PyTorch/NumPy/Pillow 版本），通过 `--network none --read-only` 只读挂载代码与测试集，在半决赛交付验收中实现 **49,857 行全量预测与线上最高分提交包逐行 0 差异**。

---

## 消融实验与被证伪方向

### 正向关键组件增益（复赛 / 半决赛实测）

| 维度 | 组件 / 改动 | 口径 | 实测增益 | 说明 |
|---|---|---|---:|---|
| 分类头初始化 | 类原型初始化（Prototype Init） | 复赛本地留出 | **+1.31 pp** | 解决高维类别下随机头部早期破坏预训练表征的问题 |
| 后处理先验 | Sinkhorn 类别均衡（30 步） | 半决赛官方线上（单变量） | **+1.25 pp** | `73.888 → 75.136`；复赛实测 `+1.22 pp` |
| 转导后处理 | kNN 余弦图传播（$k=15, \alpha=0.45$, 2 轮） | 复赛 / 半决赛对照 | **+1.00 pp** | 利用测试流形局部一致性平滑低置信预测 |
| 域鲁棒增强 | RandAugment（`num_ops=2`） | 复赛官方线上（单变量） | **+2.63 pp** | 迁移率 375%，直接弥合训练/测试域差 |
| 优化策略 | 早停 8–9 轮（复赛）/ SAM ($\rho=0.05$) | 复赛本地 & 线上 | **+1.40 pp / +0.5~0.6 pp** | 显著延缓噪声标签记忆，平坦化损失地形 |
| 损失与头 | Sub-center CosFace ($K=3$) + CE/GCE 凸组合 | 复赛本地留出 | **+0.50 pp / +0.35 pp** | 子中心吸收类内噪声，GCE 限制错标梯度上限 |
| 域对齐 | `pre-resize 375` + 多尺度 384/448/512 | 复赛本地留出 | **+0.36 pp / +0.42 pp** | 对齐测试集短边中位数与尺度分布 |
| 推理视角 | 23 视图 `confwt^2` TTA + 显著性 Zoom (0.75) | 复赛 / 半决赛 | **+2.0~3.0 pp** | `zoom=0.75` 有效；`zoom=0.5` 会裁丢上下文呈负收益 |
| 蒸馏与增强 | 5 教师软监督 + SafeAug + Early-Crop 课程 | 半决赛官方线上 | **76.95 → 78.13** | 单模型超越双模型 50/50 集成（`77.62`） |

### 已证伪 / 未采纳方向（Negative Results）

* **纯 GCE / 纯 SCE 损失**：分别下降 `-2.1 pp / -2.4 pp`（过度抑制难样本梯度导致细粒度欠拟合；需与 CE 凸组合平衡）。
* **类别均衡重采样（Balanced Sampler）**：下降 `-0.78 pp`（过采样极少样本尾类放大噪声与过拟合，损害占比超 95% 的多数类）。
* **盲目延长训练轮数（18 / 24 / 30 轮无蒸馏）**：下降 `-1.4 ~ -2.4 pp`（`train_acc` 逼近 `98.5%`，模型背诵错标）。
* **全局硬 GMM 筛除（半决赛）**：误删 37.7% 样本并掏空 6 个类别，故改用全量温和软监督。
* **Batch 内有监督对比学习（SupCon, batch=16）**：在 500 类下随机 batch 内同类正样本对期望仅 **0.245 对/batch**，绝大多数 batch 缺乏有效正对。
* **GSAM ($\alpha=0.1$) 叠加 SafeAug**：半决赛线上实测 `77.966` 低于普通 SAM `78.127`（`-0.16 pp`），最终舍弃。
* **更激进增强（`randaugment=3`）与 `zoom=0.5`**：在半决赛留出对照中均呈现净负收益，未采纳。
* **双检查点概率集成**：虽曾测得 `77.62`，但违反单模型规则立即停用，改以多教师离线蒸馏单学生实现合规反超（`78.13`）。

---

## 仓库结构

```text
AIC2026-Robust-CLIP-Finetuning/
├── src/aic_clip/                   # 核心算法与工程库（统一、零外部 CLIP 依赖）
│   ├── clip_vit.py                 # 手写官方 CLIP ViT-B/32（SHA256 校验 + 动态双三次位置编码插值）
│   ├── model.py                    # AdaptedCLIP（Attention/MLP LoRA, DoRA, Sub-center CosFace, LayerFuse）
│   ├── data.py                     # 多进程安全 ZIP 直读 DataLoader + SafeAug + JpegAug
│   ├── crop_curriculum.py          # 前松后紧裁剪面积课程调度
│   ├── score79_sam.py              # SAM / GSAM 优化器封装（含非有限梯度保护与回滚）
│   ├── epoch_checkpoints.py        # 内存友好滚动窗口密集权重平均（Rolling SWAD）
│   ├── train.py                    # 鲁棒微调主训练管线（CE+GCE+多教师软标签、SAM、原型初始化）
│   ├── predict.py                  # 单模型多视图 TTA、显著性 Zoom-in、LoRA 增量缩放、Sinkhorn
│   ├── view_cache.py               # 几何等价视图去重与内容寻址原子缓存（23 票 → 12 次前向）
│   ├── postprocess.py              # 512 行分块精确 Top-K 余弦图传播 + JS 一致性软加权
│   └── cache_identity.py           # 数据集/源码/权重 SHA256 身份指纹工具
├── scripts/                        # 端到端命令行入口
│   ├── train.py                    # 学生训练入口（支持 --smoke / --dry-run）
│   ├── infer.py                    # 单模型全量推理与自动校验入口（支持 --smoke 32 图预检）
│   ├── build_targets.py            # 训练期 5 教师 4 视图离线软标签生成
│   └── validate.py                 # 预测 CSV 的 Micro / Macro / Per-class 评估
├── tools/repechage/                # 数据准备与复赛省二阶段代表工具
│   ├── fetch_weights.py            # 官方 CLIP ViT-B/32 断点下载 + SHA256 校验 + 视觉权重抽离
│   ├── build_index.py              # 16KB JPEG 头零解码扫描 + Union-Find 字节级重复组构建
│   ├── make_split.py               # 按重复组分层的防泄漏 train/val 划分
│   ├── build_noise_knnself.py      # 复赛训练集内 kNN 自一致性去噪名单构建
│   └── postprocess_smooth.py       # 复赛混合核（0.65 微调 + 0.35 冻结 CLIP）转导平滑
├── configs/                        # 脱敏后的标准超参配方（半决赛最终模型 + 5 教师配置）
├── docker/                         # 离线只读 Docker 复现环境与验收脚本（Linux / Windows）
├── tests/                          # Pytest 核心算法与数值不变性单元测试
└── docs/
    └── technical-report.md         # 深度技术复盘：三阶段演进、踩坑审计与完整实验分析
```

---

## 快速开始与复现指南

> **数据与权重声明**：本仓库不包含赛事原始数据集与大型模型权重文件。请自行准备赛事官方 `train.zip` / `test.zip`，并通过下方脚本下载官方公开的 OpenAI CLIP ViT-B/32 预训练权重。

### 1. 环境安装与自检

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

# 安装匹配 CUDA 版本的 PyTorch
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 运行核心模块单元测试（验证 SAM、分块图传播、CosFace、视图去重等）
python -m unittest discover -s tests -v   # 若已安装 pytest 也可直接运行 pytest -q
```

### 2. 下载官方 CLIP 权重并构建防泄漏索引

```bash
# 下载并校验 OpenAI CLIP ViT-B/32（SHA256: 40d36571...）
python tools/repechage/fetch_weights.py artifacts/weights

# 零解码扫描 zip 构建索引与按重复组分层划分
REP_TRAIN_ZIP=/data/train.zip REP_TEST_ZIP=/data/test.zip REP_REPORTS=reports/stage \
  python tools/repechage/build_index.py
REP_REPORTS=reports/stage python tools/repechage/make_split.py
```

### 3. 离线软标签生成、学生训练与单模型推理

```bash
# (1) 生成 5 教师 4 视图训练软标签（仅训练期使用）
python scripts/build_targets.py \
  --train-zip /data/train.zip \
  --reports-dir reports/stage \
  --teacher-dir teachers/ \
  --output outputs/gen2_soft.pt

# (2) 训练最终 SafeAug + Early-Crop + SAM 单学生模型（先用 --smoke 验证接线）
python scripts/train.py \
  --train-zip /data/train.zip \
  --reports-dir reports/stage \
  --targets outputs/gen2_soft.pt \
  --output outputs/train \
  --workers 8

# (3) 单模型端到端推理（23 视图去重缓存 + Zoom + 分块图传播 + Sinkhorn）
python scripts/infer.py \
  --test-zip /data/test.zip \
  --checkpoint outputs/train/runs/safeaug_ep20_reproduce-ep20.pt \
  --output outputs/predict \
  --workers 8
```

### 4. Docker 离线只读复现

```bash
# 构建纯环境镜像（不含代码/模型/数据，构建期强校验依赖版本）
docker build -t aic-sf26-repro:torch2.6.0-cu118 -f docker/Dockerfile docker/

# Linux / WSL 一键只读挂载复现（--network none --read-only）
WORKERS=8 bash docker/run_repro.sh /path/to/delivery_pkg /data/test.zip /path/to/repro-out
```

---

## 延伸阅读

* 完整三阶段演进历程、方法论复盘与工程踩坑实录：[`docs/technical-report.md`](docs/technical-report.md)
* 开源协议：[MIT License](LICENSE)
