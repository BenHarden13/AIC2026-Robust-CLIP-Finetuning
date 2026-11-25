# 10 条底层踩坑与根因排查手册（Known Pitfalls）

本文按真实排障经历整理了从**数值计算、优化器、数据管线到评估推理**的 10 个隐蔽陷阱及其根治方案，每个问题均对应项目源码中的实际防护设计。

---

### 1. 标准 ArcFace + 类原型初始化导致第 2 轮 NaN 崩溃
* **现象**：在启用 `--head-init prototype`（类原型初始化）后，使用标准 ArcFace 公式 $\cos(\theta+m) = \cos\theta\cos m - \sqrt{1-\cos^2\theta}\sin m$ 训练，第 2 轮中段 loss 直接变为 `NaN`。
* **根因**：$\frac{d}{dx}\sqrt{1-x^2} = \frac{-x}{\sqrt{1-x^2}}$ 在 $x=\cos\theta \to 1$ 处导数趋于无穷大；而类原型初始化恰好令大量正确样本的初始余弦相似度极其接近 `1.0`，在 bf16 混合精度下瞬间梯度爆炸。
* **修复**：默认切换为无根号的加性余弦间隔 **CosFace**（$\cos\theta - m$），数值绝对安全（[`src/aic_clip/model.py`](../src/aic_clip/model.py) `ArcHead`）。

### 2. DoRA 幅度参数误入 Weight Decay 导致性能崩塌 `-17.4 pp`
* **现象**：实验 DoRA（$W' = m \cdot \frac{W_0+\Delta}{\|W_0+\Delta\|_c}$）时，模型精度异常暴跌 `17.4` 个百分点。
* **根因**：优化器按惯例将 `ndim == 1` 的参数（bias / LayerNorm）放入 `weight_decay=0` 组、将 `ndim >= 2` 的参数放入 `weight_decay=0.05` 组。若 DoRA 的幅度向量 `mag` 声明为 2D `(out, 1)`，每步都会被施加权重衰减逐步压向 `0`，引发等效权重塌缩。
* **修复**：强制将 `mag` 声明为 1D 张量 `(out,)`，确保隔离至无衰减参数组（[`src/aic_clip/model.py`](../src/aic_clip/model.py) `LoRAAttention`）。

### 3. `amax` 后的原地 `scatter_` 破坏 Autograd 反向计算图
* **现象**：在多子中心分类头中对 `logits = cos.amax(dim=2)` 原地执行 `scatter_` 注入目标类 margin 时，反向传播直接抛出 `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`。
* **根因**：`amax` 的反向传播依赖前向输出张量本身定位最大值索引，原地改写会破坏梯度图。
* **修复**：严格使用非原地 `logits = logits.scatter(...)`（[`src/aic_clip/model.py`](../src/aic_clip/model.py) + 单元测试覆盖）。

### 4. Linux `fork` 多进程 `DataLoader` 共享 `ZipFile` 句柄踩坏偏移
* **现象**：在 Linux 集群直读官方 `train.zip` / `test.zip` 并开启 `--workers 8` 时，随机抛出 `zipfile.BadZipFile: Bad magic number for file header`。
* **根因**：若在 `Dataset.__init__` 中提前打开 `ZipFile`，Linux `DataLoader` 通过 `fork` 派生子进程时会共享同一底层文件描述符偏移量，并发 `seek/read` 互相踩踏。
* **修复**：`__init__` 中置 `self._zf = None`，在每个 worker 进程首次 `__getitem__` 时惰性打开独立 `ZipFile` 句柄（[`src/aic_clip/data.py`](../src/aic_clip/data.py)）。修复后 `workers 8→16` 将单轮耗时从 37 min 压至 18–21 min，GPU 利用率由 53% 升至 96%。

### 5. `torchvision.RandAugment` 默认 NEAREST 插值 + 纯黑填充伪影
* **现象**：细粒度物种旋转/剪切增强后边缘出现明显锯齿与纯黑三角区域，引入训练期分布外像素。
* **根因**：`torchvision.transforms.RandAugment` 默认参数为 `interpolation=NEAREST` 与 `fill=0`。
* **修复**：显式指定 `interpolation=InterpolationMode.BICUBIC` 与 `fill=[round(255 * v) for v in CLIP_MEAN]`（**SafeAug**，[`src/aic_clip/data.py`](../src/aic_clip/data.py)）。

### 6. Checkpoint 浅拷贝导致 `model` / `model_swa` / `model_swad` 指向同一权重
* **现象**：早期分析同一 checkpoint 内的原始权重、SWA 与 SWAD 分支时，三者读数完全一致。
* **根因**：保存脚本写了 `sd = payload['model']` 后原地覆盖张量，导致三个键实际共享同一字典引用，历史三分支对比失效。
* **修复**：独立实现深拷贝与滚动窗口保存器 [`RollingEpochSaver`](../src/aic_clip/epoch_checkpoints.py)，确保各分支严格隔离且无需多副本整模型常驻显存。

### 7. 训练日志打 EMA、出包用 SWAD 造成的跨轮次选型反转
* **现象**：复赛阶段训练日志显示 `18 epoch` 的验证分高于 `14 epoch`，但同流程出包提交后 `18 epoch` 反而比 `14 epoch` 低了 `1.51 pp`（`73.23` vs `74.74`）。
* **根因**：训练循环每轮验证默认打的是 `model_ema`，而正式推理加载的是 `model_swad`，两者并非同一组权重；且 18 轮开始记忆噪声标签。
* **修复**：确立“所有模型对比必须在最终出包权重与推理口径上执行”的铁律，并在半决赛采用固定末轮导出策略。

### 8. 全局 Hard-GMM 硬筛掏空 6 个完整类别
* **现象**：在半决赛 90,197 张训练图上用全局 GMM 筛除 34,025 张（37.7%）后，导出统计显示 6 个类剩余样本数为 `0`（含 2 个原本 192 张图的类 `0292` / `0375`）。
* **根因**：全局小损失假设会把类内视觉难度高的类别与低样本尾类整体误判为噪声。
* **修复**：彻底放弃半决赛硬删除，改为保留 100% 样本的**五教师离线软监督 + CE/GCE 混合损失**。

### 9. 49,857 张图稠密相似度矩阵内存飙升与 23 视图重复计算瓶颈
* **现象**：全量测试集 23 视图推理耗时 45–55 分钟；后处理直接算 `feat @ feat.T` 需分配 ~9.94 GB 连续内存。
* **根因**：(a) 500×500 方形图在 23 视图规格下存在 11 项几何严格重复（仅 12 种唯一输入）；(b) 稠密 $N \times N$ 矩阵对 Top-15 传播属于严重空间浪费。
* **修复**：实现内容寻址原子去重缓存 [`ViewCache`](../src/aic_clip/view_cache.py)（保留 23 票权重顺序、最大浮点误差 `0.0`，重复视图耗时 `98s → 0.02s`）与 512 行分块精确 Top-K 传播 [`postprocess.py`](../src/aic_clip/postprocess.py)。

### 10. 休眠损失与小 Batch 对比学习的隐藏陷阱
* **Batch 内 SupCon 失效**：在 500 类、`batch=16` 随机采样下，单批内同标签无序样本对期望仅 **0.245 对**，绝大多数批次根本没有正对，照搬论文必然无收益。
* **软分支误加 Arc Margin**：将含噪硬标签的 CosFace margin 施加在教师软标签分支上会系统性污染软分布几何，必须与硬分支解耦（`head(feat, target=None)`）。
* **SAM vs 非 SAM 梯度裁剪口径差异**：代码审查发现历史普通优化分支带 `clip_grad_norm_(5.0)` 而 SAM 分支未裁剪（二次梯度范数实测 9.76–18.75），因此在 [`Score79SAM`](../src/aic_clip/score79_sam.py) 中统一暴露可控的 `outer_clip` 与非有限梯度回滚保护。
