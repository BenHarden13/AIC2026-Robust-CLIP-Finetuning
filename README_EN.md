# Robust CLIP Fine-Tuning for Fine-Grained Image Recognition with Noisy Labels

<p align="center">
  <a href="README.md">简体中文</a> | <b>English</b>
</p>

> **8th Global Campus AI Algorithm Elite Competition (AIC 2026) · Algorithm Challenge · Track 4**  
> **Awards: Repechage Provincial 2nd Prize (78.7710%) ｜ Semifinal / National 2nd Prize (78.1270%)**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone CLIP ViT-B/32](https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F32-412991)](https://github.com/openai/CLIP)
[![Single Model](https://img.shields.io/badge/Inference-Single%20Model%20Only-00A86B)](#overview)
[![Docker Reproducible](https://img.shields.io/badge/Docker-Offline%20Reproducible-2496ED?logo=docker&logoColor=white)](docker/Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This repository presents the full algorithm design and reproducible engineering implementation for **AIC 2026 Track 4: Robust Fine-Tuning for Fine-Grained Image Recognition with Noisy Labels**.

The challenge targets fine-grained natural species recognition under three coupled real-world constraints: **high-rate web-crawled label noise**, **severe long-tail class imbalance** (down to 10 images/class, >22× head-to-tail ratio), and **strict industrial compliance boundaries**—locking the backbone exclusively to **OpenAI's official CLIP ViT-B/32**, banning external data and manual cleaning, and enforcing **strict single-model, single-pipeline inference** (no model ensembling at test time).

Across three progressive stages (**Preliminary → Repechage [Provincial 2nd] → Semifinal [National 2nd]**), this project builds an end-to-end framework covering **zero-decode data auditing and leakage-free splitting**, **hybrid PEFT + multi-teacher offline soft-target distillation**, **SAM flatness regularization with SafeAug and an early-crop curriculum**, **zero-error 23→12 geometric view deduplication caching**, **bounded-memory exact top-k transductive graph propagation + Sinkhorn optimal transport**, and an **offline read-only Docker verification pipeline** achieving **0/49,857 row discrepancy** against the top-scoring official submission.

---

## Score Progression Across Stages

Every final submission strictly adheres to: **single student checkpoint (`inference_model_count = 1`) · current-stage official data only · official CLIP ViT-B/32 weights only · fully automated and reproducible**.

| Stage | Scale (Classes / Train / Test) | Baseline | Key Milestones | Final Official Top-1 | Result / Award |
|---|---|---:|---|---:|---|
| **Preliminary** | 500 / 103,218 / 24,967 | `48.2076` (Frozen Linear) | Last-2 Adapter + Rebalance (`58.38`) → Last-6 Adapter 30ep (`60.45`) → GCE Robust Loss | **`62.5225`** | Advanced to Repechage |
| **Repechage** | 750 / 148,695 / 37,444 | `56.1505` (Initial Adapter) | LoRA 288 (`63.83`) → 384+Attn+Sinkhorn (`67.91`) → RandAugment (`71.67`) → ArcFace+SWAD (`74.74`) → kNN Self-Filter+SAM+Hybrid Smooth | **`78.7710`** | **Provincial 2nd Prize** |
| **Semifinal** | 500 / 90,197 / 49,857 | `75.1365` (Stage-2 Recipe) | SAM Anchor (`76.95`) → 5-Teacher Soft-KD Student (`77.80`) → GSAM ep19 (`77.89`) → SafeAug+Early-Crop+SAM ep20 | **`78.1270`** | **National 2nd Prize** |

---

## System Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Offline Multi-Teacher Soft Targets (Training-Only, Never Loaded at Inference)"]
        direction TB
        D0["Official Train Set<br/>90,197 imgs / 500 classes"] --> T5["5 Diverse Same-Origin Teachers<br/>sf-sam / seed2026 / ep12 /<br/>cropmin60 / gen1-enskd"]
        T5 --> TV["4 Center-View Average<br/>(448/512 × flip, LoRA×0.81)"]
        TV --> SOFT["gen2_soft.pt<br/>90,197 × 500 Soft Targets"]
    end

    subgraph S2["Stage 2: Single-Student Robust Fine-Tuning (Init from Official CLIP ViT-B/32)"]
        direction TB
        AUG["SafeAug (BICUBIC + CLIP Mean Fill)<br/>+ Early-Crop Curriculum (0.7 → 0.9)<br/>+ 384/448/512 Multi-Scale"] --> BB["Hybrid CLIP ViT-B/32 Adaptation<br/>Q/K/V/O + MLP LoRA (r=16)<br/>+ Tune-LN + Unfreeze Last 4 Blocks (lr×0.1)"]
        BB --> HEAD["Last-4 CLS Fusion<br/>+ Sub-Center CosFace (K=3, s=30, m=0.3)<br/>+ Class Prototype Init"]
        HEAD --> LOSS["Margin-Decoupled Joint Objective<br/>Hard (margin): 0.25·CE + 0.25·GCE<br/>Soft (plain): 0.50·TeacherCE"]
        SOFT --> LOSS
        LOSS --> OPT["SAM (ρ=0.05) + Cosine LR<br/>+ Rolling Last-6-Epoch SWAD (336 snapshots)"]
    end

    subgraph S3["Stage 3: Single-Model Compliant Inference & Transductive Post-Processing"]
        direction TB
        CKPT["Single Student Checkpoint<br/>model_swad (LoRA×0.81)"] --> TTA["23-View Confidence-Squared TTA<br/>ViewCache Dedup: 23 votes → 12 forwards<br/>(Max Float Diff = 0.0)"]
        CKPT --> ZOOM["Detector-Free Saliency Zoom-in<br/>(Last-Layer Patch L2 Norm, 0.75 crop)"]
        TTA --> FUSE["Fused Posteriors + Student Features"]
        ZOOM --> FUSE
        FUSE --> GRAPH["512-Row Chunked Exact Top-K Graph<br/>(k=15, τ=20, α=0.45, 2 iters)"]
        GRAPH --> SK["Sinkhorn Class Balancing<br/>(30 iters, uniform test prior)"]
        SK --> OUT["pred_results.csv<br/>49,857 Rows SHA256 Verified"]
    end

    OPT --> CKPT
```

---

## Core Technical Highlights & Engineering Rationale

Rather than stacking unverified tricks, every component in this codebase stems from **data audits, failure-mode root-cause analysis, and controlled ablations**:

### 1. Paradigm Shift: From Hard Filtering (Repechage) to Full-Data Multi-Teacher Soft Supervision (Semifinal)

* **Diagnosis**: While intra-train $k=20$ kNN self-consistency hard filtering gave $+0.58\sim1.17\text{pp}$ in Repechage (750 classes), auditing hard-GMM filtering on Semifinal (500 classes, harsher long-tail) revealed it removed 37.7% of training samples and **completely wiped out 6 classes to 0 samples**—including two hard classes originally containing **192 images each**.
* **Design Rationale**: Fine-grained species have strong inter-class visual overlap, and irreversible hard deletion destroys rare and hard-class decision boundaries. Switching to **100% full-data retention + 5-teacher offline 4-view soft-target distillation** (`gen2_soft.pt`) preserves every tail class while transferring rich inter-class similarity structure into a **single student model**.
* **Margin-Decoupled Joint Loss**:
  $$\mathcal{L} = 0.25\,\mathcal{L}_{\text{CE}}^{\text{margin}}(z_{\text{margin}}, y) + 0.25\,\mathcal{L}_{\text{GCE}}^{\text{margin}}(z_{\text{margin}}, y) + 0.50\,\mathcal{L}_{\text{CE}}(z_{\text{plain}}, q_{\text{teacher}})$$
  * The hard branch pairs label-smoothed CE (`0.1`) with bounded-gradient GCE ($q=0.7$) on **CosFace-margined logits** to cap noisy-label gradient dominance;
  * The soft distillation branch strictly uses **margin-free plain logits**, preventing a potentially noisy hard label $y$ from distorting the angular geometry of the 500-way teacher distribution.
  * **Outcome**: A strictly compliant single student (`78.1270%`) outperformed a non-compliant 2-model 50/50 ensemble (`77.6212%`, discarded).

### 2. Anti-Forgetting Hybrid Adaptation & Numerical Stability Debugging

* **Zero-Dependency Official CLIP Visual Re-implementation** ([`src/aic_clip/clip_vit.py`](src/aic_clip/clip_vit.py)): Custom minimal `VisionTransformer` (`QuickGELU`, dynamic bicubic positional embedding interpolation for `224 / 384 / 448 / 512`) with strict SHA256 verification and exact `state_dict` key matching against OpenAI's official `ViT-B-32.pt`.
* **Hybrid Adaptation Topology** ([`src/aic_clip/model.py`](src/aic_clip/model.py)): Combines `Q/K/V/O` + MLP `fc/proj` LoRA ($r=16, \alpha=32$), unfrozen LayerNorms, and **unfrozen last 4 Transformer blocks at `0.1×` learning rate**, feeding last-4 CLS fusion into a **Sub-Center CosFace Head** ($K=3, s=30, m=0.3$) initialized via **training class prototypes** (**`+1.31pp`** single-variable gain).
* **Three Root-Caused Numerical Pitfalls**:
  1. **ArcFace NaN Explosion**: Standard $\cos(\theta+m)$ computes $\sin\theta=\sqrt{1-\cos^2\theta}$, whose derivative blows up as $\cos\theta\to 1$—triggered immediately around epoch 2 when prototype initialization aligns features near $\cos\theta\approx 1$. Switching to additive cosine margin (**CosFace**, $\cos\theta - m$) eliminated NaNs permanently.
  2. **DoRA Magnitude Weight-Decay Collapse (`-17.4pp`)**: Declaring DoRA magnitude scalars as 2D tensors placed them into the `wd=0.05` optimizer group, decaying effective weights toward zero. Enforcing 1D parameter shape cleanly isolates them into `wd=0`.
  3. **Autograd In-Place Safety**: `cos.amax(dim=2)` requires its output tensor for backward; target margin injection uses out-of-place `logits.scatter(...)`.

### 3. Curbing Noise Memorization: SAM, SafeAug, Early-Crop Curriculum & Rolling SWAD

* **Noise Memorization & SAM**: Prolonged training without distillation (18–24 epochs) pushed noisy `train_acc` to `98.5%` while dropping online Top-1 by `-1.5pp`. **SAM ($\rho=0.05$)** ([`src/aic_clip/score79_sam.py`](src/aic_clip/score79_sam.py)) seeks flat minima and delays noisy-label memorization. Controlled online testing also showed standard SAM (`78.1270`) beat GSAM $\alpha=0.1$ (`77.9664`), so unnecessary complexity was rejected.
* **SafeAug Fix** ([`src/aic_clip/data.py`](src/aic_clip/data.py)): Audited `torchvision.transforms.RandAugment` and found its defaults (`NEAREST` interpolation + black `(0,0,0)` border fill) introduced aliasing and out-of-distribution black wedges; patched to **`BICUBIC` + CLIP channel-mean fill**.
* **Early-Crop Curriculum & Rolling SWAD** ([`crop_curriculum.py`](src/aic_clip/crop_curriculum.py), [`epoch_checkpoints.py`](src/aic_clip/epoch_checkpoints.py)): Linearly tightens `crop_min` from `0.7 → 0.9` over epochs 8–14 and holds `0.9` for the final 6 epochs (broad global context early, subject focus late), coupled with memory-bounded dense parameter averaging over the last 6 epochs (336 snapshots → `model_swad`). Together, SafeAug + Early-Crop delivered **`+0.24pp` (+59 net test images)** online.

### 4. Single-Model Inference Acceleration & Bounded-Memory Transductive Post-Processing

* **Detector-Free Saliency Zoom-in** ([`src/aic_clip/predict.py`](src/aic_clip/predict.py)): Hooks the last Transformer block's patch tokens, locates the foreground peak via max patch $L_2$ norm, crops a `0.75` window, and fuses it (`w=0.3`) with 23-view confidence-squared (`confwt^2`) TTA—requiring zero external detection models.
* **Zero-Error Geometric Deduplication Cache (`ViewCache`)** ([`src/aic_clip/view_cache.py`](src/aic_clip/view_cache.py)): Proved that for 500×500 square test images, the 23-view specification contains only **12 distinct geometric inputs**. `ViewCache` binds cache namespaces to SHA256 digests of weights, source code, archive metadata, and PyTorch version, preserving exact 23-vote multiplicities and summation order with **0.0 maximum probability error** while cutting forward compute nearly in half (duplicate views drop from ~98s to **0.02s**).
* **Bounded-Memory Exact Top-K Graph Propagation + Sinkhorn** ([`src/aic_clip/postprocess.py`](src/aic_clip/postprocess.py)): Avoids allocating a ~9.94 GB $49{,}857 \times 49{,}857$ dense similarity matrix by computing exact cosine top-15 neighbors in 512-row blocks ($\tau=20, \alpha=0.45$, 2 iterations), followed by 30-step **Sinkhorn balancing** under the officially permitted uniform test-class prior (**`+1.25pp`** isolated online gain).

### 5. Experimental Methodology, Engineering Audits & Reproducibility

1. **Three-Tier Local-to-Online Transferability Law**: Seven sequential online checkpoints in Repechage revealed systematic transfer ratios—**domain-robustness augmentations (RandAugment) transferred at 375%** (`+0.70` local → `+2.63` online), **backbone/resolution changes at 113–269%** (diminishing returns), and **in-domain readout tweaks at only 27–30%**. This directly governed compute allocation (including JPEG quantization / 375px short-side alignment).
2. **Systems & Audit Discipline**:
   * Fixed Linux `fork` DataLoader `ZipFile` file-descriptor race (`BadZipFile`) via per-worker lazy archive handles (boosting GPU utilization `53% → 96%`, halving epoch time);
   * Built 16KB JPEG SOF zero-decode header indexing + Union-Find exact-byte deduplication ([`tools/repechage/build_index.py`](tools/repechage/build_index.py)) to guarantee zero duplicate leakage across train/val;
   * Caught and fixed shallow-copy checkpoint aliasing (`model/swa/swad`) and EMA-val vs. SWAD-export evaluation mismatches.
3. **Offline Read-Only Docker Verification** ([`docker/`](docker/)): Environment-only container with build-time package assertions, `--network none --read-only` mounts, SHA256 manifests, and automated line-by-line verification (**0/49,857 row diff**).

---

## Ablation Summary & Negative Results

| Component | Protocol | Measured Delta | Key Takeaway |
|---|---|---:|---|
| Class Prototype Head Init | Repechage holdout | **+1.31 pp** | Prevents random head from corrupting pretrained features early |
| Sinkhorn Balancing (30 iters) | Semifinal online (isolated) | **+1.25 pp** | `73.888 → 75.136` (`+1.22 pp` in Repechage) |
| Cosine kNN Graph Propagation | Repechage / Semifinal | **+1.00 pp** | Smooths uncertain boundary cases over test feature manifold |
| RandAugment (`num_ops=2`) | Repechage online (isolated) | **+2.63 pp** | 375% local→online transfer ratio under domain shift |
| Early Stopping (8–9ep) / SAM ($\rho=0.05$) | Repechage holdout & online | **+1.40 / +0.5~0.6 pp** | Prevents late-epoch noisy-label memorization |
| Sub-Center CosFace + CE/GCE Mix | Repechage holdout | **+0.50 / +0.35 pp** | Multi-subcenter absorbs noisy outliers; GCE caps gradient |
| 23-View `confwt^2` + Saliency Zoom (0.75) | Repechage / Semifinal | **+2.0~3.0 pp** | `zoom=0.75` helps; `zoom=0.5` loses context and hurts |
| 5-Teacher Soft KD + SafeAug + Early-Crop | Semifinal online | **76.95 → 78.13** | Single student surpasses 2-model ensemble (`77.62`) |

**Documented Negative / Rejected Directions**: Pure GCE/SCE (`-2.1 / -2.4 pp`), balanced resampling (`-0.78 pp`), long un-distilled training (`-1.4 ~ -2.4 pp` via noise memorization), global hard-GMM filtering on Semifinal (emptied 6 classes), in-batch SupCon at `batch=16` (only `0.245` expected positive pairs/batch across 500 classes), GSAM $\alpha=0.1$ (`-0.16 pp` vs. standard SAM), `randaugment=3`, and `zoom=0.5`.

---

## Quick Start

> Raw competition archives (`train.zip` / `test.zip`) and large `.pt` checkpoints are excluded from this repository.

```bash
# 1. Setup environment & run unit tests (9 algorithmic & numerical invariant tests)
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -m unittest discover -s tests -v

# 2. Fetch & SHA256-verify official OpenAI CLIP ViT-B/32 weights
python tools/repechage/fetch_weights.py artifacts/weights

# 3. Build leakage-free duplicate-grouped index & split
REP_TRAIN_ZIP=/data/train.zip REP_TEST_ZIP=/data/test.zip REP_REPORTS=reports/stage \
  python tools/repechage/build_index.py
REP_REPORTS=reports/stage python tools/repechage/make_split.py

# 4. Offline soft targets -> student training -> single-model inference
python scripts/build_targets.py --train-zip /data/train.zip --reports-dir reports/stage --teacher-dir teachers/ --output outputs/gen2_soft.pt
python scripts/train.py --train-zip /data/train.zip --reports-dir reports/stage --targets outputs/gen2_soft.pt --output outputs/train
python scripts/infer.py --test-zip /data/test.zip --checkpoint outputs/train/runs/safeaug_ep20_reproduce-ep20.pt --output outputs/predict
```

For full offline read-only container reproduction, see [`docker/Dockerfile`](docker/Dockerfile) and [`docker/run_repro.sh`](docker/run_repro.sh). For the full 3-stage postmortem (in Chinese), see [`docs/technical-report.md`](docs/technical-report.md).
