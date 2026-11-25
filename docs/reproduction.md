# 完整复现与离线 Docker 验收指南

本文说明如何在裸机环境或**离线只读 Docker 容器**中复现本仓库的单元测试、训练管线与单模型推理链路，并明确数值复现边界。

---

## 1. 参考环境与硬件要求

| 组件 | 锁定版本 / 推荐配置 |
|---|---|
| 操作系统 | Linux amd64（推荐）；Windows 需设置 `--workers 0` |
| Python | 3.11 |
| PyTorch / torchvision | `2.6.0+cu118` / `0.21.0+cu118` |
| NumPy / Pillow | `1.26.4` / `10.4.0` |
| 训练硬件 | 单卡 A100 20GB MIG 切片（学生 20ep 全量约 6 小时；建议内存 ≥32 GB、磁盘余量 ≥20 GB） |
| 推理硬件 | 任意 ≥8 GB 显存 CUDA GPU（启用 `ViewCache` 几何去重后 23 视图仅需 12 次唯一前向） |

---

## 2. 一键环境自检（无需赛事数据）

克隆仓库并安装依赖后，可直接运行 9 项核心算法与数值不变性回归测试（覆盖 SAM 升/降步与 NaN 回滚、Early-Crop 调度、512 行分块图传播 vs 稠密等价性、Sinkhorn 边缘收敛、LoRA 恒等初始化、Sub-Center CosFace 硬/软分支解耦、ViT 动态双三次位置编码插值、23→12 几何去重及 SafeAug）：

```bash
python -m unittest discover -s tests -v
```

---

## 3. 端到端链路复现（需自行准备官方 `train.zip` / `test.zip`）

### Step 0：官方权重校验与零解码索引

```bash
# 下载 OpenAI 官方 CLIP ViT-B/32 并强校验 SHA256 (40d36571...)
python tools/repechage/fetch_weights.py artifacts/weights

# 仅读 16KB JPEG 头构建逐图索引与字节级重复组，按组切分防泄漏
REP_TRAIN_ZIP=/data/train.zip REP_TEST_ZIP=/data/test.zip REP_REPORTS=reports/stage \
  python tools/repechage/build_index.py
REP_REPORTS=reports/stage python tools/repechage/make_split.py
```

### Step 1：生成训练期 5 教师离线软标签（不参与推理）

五个教师的配置存档在 [`configs/teachers/`](../configs/teachers/)（均从官方 CLIP 初始化、仅用当阶段训练图）。准备好 5 个教师检查点后运行：

```bash
python scripts/build_targets.py \
  --train-zip /data/train.zip \
  --reports-dir reports/stage \
  --teacher-dir teachers/ \
  --output outputs/gen2_soft.pt \
  --workers 8
```

> 支持追加 `--smoke` 仅在 48 张图上验证接线（产物标记 `smoke_only`，正式训练拒绝加载）。

### Step 2：训练最终单学生模型（SafeAug + Early-Crop + SAM）

```bash
# 3 步接线预检（验证配置解析、SAM 双步与数据管线）
python scripts/train.py \
  --train-zip /data/train.zip \
  --reports-dir reports/stage \
  --targets outputs/gen2_soft.pt \
  --output outputs/train_smoke \
  --workers 0 --smoke

# 完整 20 轮训练，导出末 6 轮滚动平均权重 model_swad
python scripts/train.py \
  --train-zip /data/train.zip \
  --reports-dir reports/stage \
  --targets outputs/gen2_soft.pt \
  --output outputs/train \
  --workers 8
```

### Step 3：单模型完整推理与结果自检

```bash
# 32 图快速预检
python scripts/infer.py \
  --test-zip /data/test.zip \
  --checkpoint outputs/train/runs/safeaug_ep20_reproduce-ep20.pt \
  --output outputs/infer_smoke \
  --workers 0 --smoke

# 49,857 张全量推理（23 视图去重缓存 + 显著性 Zoom + 分块图传播 + Sinkhorn 30 步）
python scripts/infer.py \
  --test-zip /data/test.zip \
  --checkpoint outputs/train/runs/safeaug_ep20_reproduce-ep20.pt \
  --output outputs/predict \
  --batch 48 --workers 8
```

输出目录自动生成：
- `pred_results.csv`：无表头两列 `文件名,四位类号`，行序严格对齐官方 `test.zip`；
- `submission.zip`：仅含 `pred_results.csv` 并经 CRC / 唯一性 / 类号范围全量自检；
- `reproduction_check.json`：记录检查点 SHA256、`inference_model_count=1`、视图缓存命中统计及全部固定推理参数。

---

## 4. 离线只读 Docker 容器化复现

[`docker/Dockerfile`](../docker/Dockerfile) 构建**纯运行环境镜像**（不含任何代码、模型或数据），并在构建期断言 PyTorch/NumPy/Pillow 精确版本：

```bash
# 构建纯环境镜像
docker build -t aic-sf26-repro:torch2.6.0-cu118 -f docker/Dockerfile docker/

# Linux / WSL 离线只读挂载复现（--network none --read-only）
WORKERS=8 bash docker/run_repro.sh /path/to/delivery_pkg /data/test.zip /path/to/repro-out

# Windows PowerShell 32 图预检 / 正式复现
.\docker\run_repro.ps1 -PackageDir '.\delivery_pkg' -TestZip 'D:\data\test.zip' -OutputDir '.\smoke-out' -Workers 0 -Smoke
.\docker\run_repro.ps1 -PackageDir '.\delivery_pkg' -TestZip 'D:\data\test.zip' -OutputDir '.\repro-out' -Workers 8
```

容器挂载策略：
| 宿主机目录 | 容器路径 | 权限 | 说明 |
|---|---|---|---|
| 代码与交付模型目录 | `/work` | `ro`（只读） | 防运行期篡改代码与权重 |
| 官方 `test.zip` | `/data/test.zip` | `ro`（只读） | 零解压直读测试集 |
| 独立输出目录 | `/out` | `rw`（可写） | 输出预测、缓存与验收报告 |

---

## 5. 复现边界说明

1. **推理链路可逐位复现**：在同批大小（`batch=48`）与匹配 CUDA 环境下，给定交付检查点执行推理链路，经官方验收记录实现 **49,857 行逐行差异为 `0`**、CSV SHA256 完全一致。
2. **重训存在正常硬件非确定性**：受 `bf16` 矩阵乘原子归约顺序、不同 GPU 架构及多 worker 增强流影响，从头重训的模型权重不会与历史检查点逐比特一致，但落在同一性能分布区间（典型波动 ±0.1–0.3 pp）。
