<div align="center">

# Robust CLIP Fine-Tuning for Fine-Grained Recognition under Noisy Labels

**8th Global Campus AI Algorithm Elite Competition (AIC 2026) · Algorithm Challenge · Track 4**  
**Repechage Provincial 2nd Prize (`78.7710%`) ｜ Semifinal / National 2nd Prize (`78.1270%`)**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/语言-简体中文-C8102E?style=for-the-badge" alt="简体中文"></a>
  <a href="README_EN.md"><img src="https://img.shields.io/badge/Language-English-1D4ED8?style=for-the-badge" alt="English"></a>
</p>

<p>
  <img src="https://img.shields.io/badge/AIC_2026-Provincial_2nd_%26_National_2nd-D97706?style=flat-square" alt="Awards">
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
> **TL;DR**  
> Under strict competition constraints — **locked official OpenAI CLIP ViT-B/32 backbone · single-model single-pipeline inference · zero external data · zero manual cleaning** — this project tackles fine-grained species recognition (500–750 classes) plagued by **web-scale label noise**, **22× long-tail imbalance**, and **train–test domain shift**.  
> Progressing through **Preliminary (`62.52%`) → Repechage Provincial 2nd (`78.7710%`) → Semifinal National 2nd (`78.1270%`)**, we deliver a unified codebase featuring **hybrid PEFT + 5-teacher offline soft-target distillation**, **margin-decoupled robust loss**, **SAM + SafeAug + early-crop curriculum**, **zero-error `23→12` view deduplication cache**, **chunked exact top-k transductive graph propagation + Sinkhorn OT**, and an **offline read-only Docker workflow verified at `0/49,857` row discrepancy**.
>
> **Quick Links**: [Design Rationale](#-design-rationale-why-these-choices) · [Paper-to-Code Map](#-paper-to-code-mapping) · [Ablations & Negative Results](#-ablations--negative-results) · [Research Discipline (ZH)](docs/research-discipline.md) · [10 Known Pitfalls (ZH)](docs/known-pitfalls.md) · [Reproduction (ZH)](docs/reproduction.md)

---

## 🏆 Competition Results & Three-Stage Trajectory

All final submissions strictly enforce: **single student checkpoint (`inference_model_count = 1`) · current-stage official data only · SHA256-verified official CLIP ViT-B/32 weights · 100% automated reproducibility**.

| Stage | Scale (Classes / Train / Test) | Baseline | Verified Online Top-1 Progression | Final Official Top-1 | Award / Outcome |
|---|---|---:|---|---:|---|
| **Preliminary** | 500 / 103,218 / 24,967 | `48.2076` | Frozen Linear (`48.21`) → Last-2 Adapter+Rebalance (`58.38`) → Last-6 Adapter 30ep (`60.45`) → GCE Loss | **`62.5225`** | Advanced |
| **Repechage** | 750 / 148,695 / 37,444 | `56.1505` | Early Adapter (`56.15`) → LoRA 288 (`63.83`) → 384+Attn+Sinkhorn (`67.91`) → RandAug (`71.67`) → ArcFace+SWAD (`74.74`) → kNN Filter+SAM+Hybrid Smooth | **`78.7710`** | **Provincial 2nd** |
| **Semifinal** | 500 / 90,197 / 49,857 | `75.1365` | Stage-2 Recipe (`75.14`) → SAM Anchor (`76.95`) → 5-Teacher Soft-KD Student (`77.80`) → GSAM ep19 (`77.89`) → SafeAug+Early-Crop+SAM ep20 | **`78.1270`** | **National 2nd** |

<details>
<summary><b>Expand: Three-Tier Local-to-Online Transferability Law (7 Sequential Repechage Observations)</b></summary>

| Lever Category | Representative Experiment | ΔLocal Macro | ΔOnline Top-1 | Transfer Ratio | Root Mechanism |
|---|---|---:|---:|---:|---|
| **Domain Robustness** | RandAugment only (`num_ops=2`) | `+0.70` | **`+2.63`** | **375%** | Directly bridges heterogeneous web train vs. normalized test domain shift; severely underestimated by in-domain validation |
| **Representation / Structure** | 384/448 Res + Attn / MLP-LoRA | `+0.23 ~ +1.26` | **`+0.54 ~ +3.39`** | **113%–269%** | Improves visual backbone features, with diminishing returns as model grows stronger (`269% → 113%`) |
| **In-Domain Readout** | Tip-Adapter kNN Retrieval / Head | `+1.95 ~ +2.57` | `+0.59 ~ +0.69` | **27%–30%** | Overfits in-domain training/validation similarity without generalizing across domain shift |

</details>

---

## 🧩 End-to-End Architecture (Semifinal National 2nd Single-Model System)

```mermaid
flowchart LR
    subgraph S1["Stage 1 · Offline Multi-Teacher Soft Targets (Training-Only, Zero Inference Overhead)"]
        direction TB
        D0["Official Train Set<br/>90,197 imgs / 500 classes"] --> T5["5 Diverse Same-Origin Teachers<br/>sf-sam / seed2026 / ep12<br/>cropmin60 / gen1-enskd"]
        T5 --> TV["4 Center-View Average<br/>448/512 × flip · LoRA×0.81"]
        TV --> SOFT["gen2_soft.pt<br/>90,197 × 500 Soft Targets"]
    end

    subgraph S2["Stage 2 · Single-Student Robust Fine-Tuning (Official CLIP ViT-B/32 Init)"]
        direction TB
        AUG["SafeAug (BICUBIC + CLIP Mean Fill)<br/>Early-Crop Curriculum (ep8–14: 0.7 → 0.9)<br/>384 / 448 / 512 Multi-Scale"] --> BB["Hybrid CLIP ViT-B/32 Adaptation<br/>Q/K/V/O + MLP LoRA (r=16, α=32)<br/>Tune-LN + Unfreeze Last 4 Blocks (lr×0.1)"]
        BB --> HEAD["Last-4 CLS Fusion<br/>Sub-Center CosFace (K=3, s=30, m=0.3)<br/>Class Prototype Init (+1.31pp)"]
        HEAD --> LOSS["Margin-Decoupled Joint Objective<br/>Hard (margin): 0.25·CE + 0.25·GCE<br/>Soft (plain): 0.50·TeacherCE"]
        SOFT --> LOSS
        LOSS --> OPT["SAM (ρ=0.05) + Cosine LR<br/>Rolling Last-6-Epoch SWAD (336 snapshots)"]
    end

    subgraph S3["Stage 3 · Compliant Single-Model Inference & Bounded-Memory Post-Processing"]
        direction TB
        CKPT["Single Student model_swad<br/>(LoRA Delta ×0.81)"] --> TTA["23-View confwt² TTA<br/>ViewCache Dedup: 23 votes → 12 forwards<br/>(Max Float Diff = 0.0)"]
        CKPT --> ZOOM["Detector-Free Saliency Zoom-in<br/>Last-Layer Patch L2 Norm · 0.75 crop"]
        TTA --> FUSE["Fused Posteriors + Student Features"]
        ZOOM --> FUSE
        FUSE --> GRAPH["512-Row Chunked Exact Top-K Graph<br/>k=15 · τ=20 · α=0.45 · 2 iters"]
        GRAPH --> SK["Sinkhorn Class Balancing<br/>30 iters · Uniform Prior (+1.25pp)"]
        SK --> OUT["pred_results.csv<br/>49,857 Rows · Docker 0-Diff Verified"]
    end

    OPT --> CKPT
```

---

## 💡 Design Rationale: Why These Choices?

### 1. Paradigm Reversal: From Hard Filtering (Repechage) to Full-Data Multi-Teacher Soft Supervision (Semifinal)
* **Audit Evidence**: While intra-train $k=20$ kNN hard filtering helped in Repechage (`+0.58~1.17pp`), auditing global hard-GMM filtering on Semifinal (500 classes, 22× imbalance) revealed it discarded 37.7% of images and **wiped out 6 complete classes to 0 samples**—including two difficult classes originally containing **192 images each**.
* **Margin-Decoupled Joint Loss**: Retaining 100% of training samples (90,197 images), 5 same-origin teachers produce offline 4-view soft targets (`gen2_soft.pt`) trained into a single student via:
  $$\mathcal{L} = \underbrace{0.25\,\mathcal{L}_{\text{CE}}(z_{\text{margin}}, y) + 0.25\,\mathcal{L}_{\text{GCE}}(z_{\text{margin}}, y)}_{\text{Hard branch: CosFace margin + GCE gradient cap}} + \underbrace{0.50\,\mathcal{L}_{\text{CE}}(z_{\text{plain}}, q_{\text{teacher}})}_{\text{Soft branch: margin-free logits preserving inter-class geometry}}$$
* Keeping the soft branch strictly **margin-free** prevents a noisy hard label $y$ from penalizing the wrong class inside the teacher distribution. The resulting compliant single student (`78.1270%`) surpassed a discarded 2-checkpoint 50/50 ensemble (`77.6212%`).

### 2. Zero-Dependency CLIP Backbone, Hybrid PEFT & Numerical Debugging
* **Custom CLIP ViT-B/32** ([`clip_vit.py`](src/aic_clip/clip_vit.py)): Standalone `VisionTransformer` (`QuickGELU`, bicubic pos-embedding interpolation across `224/384/448/512`) with SHA256 weight verification and strict `state_dict` key checking.
* **Hybrid Adaptation** ([`model.py`](src/aic_clip/model.py)): `Q/K/V/O` + MLP `fc/proj` LoRA ($r=16, \alpha=32$) + Tune-LN + unfrozen last 4 blocks (`lr × 0.1`), feeding last-4 CLS fusion into prototype-initialized **Sub-Center CosFace** ($K=3, s=30, m=0.3$, `+1.31pp`).
* **Three Root-Caused Bugs Resolved**:
  1. **ArcFace NaN**: $\sin\theta=\sqrt{1-\cos^2\theta}$ has an unbounded derivative as $\cos\theta\to 1$ under prototype initialization → replaced with numerically safe CosFace ($\cos\theta - m$);
  2. **DoRA Collapse (`-17.4pp`)**: 2D magnitude tensors fell into `wd=0.05`, shrinking effective weights → enforced 1D shape (`wd=0`);
  3. **Autograd Safety**: `cos.amax(dim=2)` requires out-of-place `logits.scatter(...)` for margin injection.

### 3. Curbing Noise Memorization: SAM, SafeAug, Early-Crop Curriculum & Rolling SWAD
* **Flat Minima**: Un-distilled training beyond 14 epochs pushed noisy `train_acc` to `98.5%` while dropping online Top-1 by `-1.5pp`. **SAM ($\rho=0.05$)** ([`score79_sam.py`](src/aic_clip/score79_sam.py), with automatic non-finite gradient rollback) curbed memorization and outperformed GSAM $\alpha=0.1$ (`78.1270` vs. `77.9664`).
* **SafeAug + Early-Crop**: Patched `torchvision.RandAugment` from default `NEAREST` + black fill to **`BICUBIC` + CLIP channel-mean fill** ([`data.py`](src/aic_clip/data.py)), and ramped `crop_min` from `0.7 → 0.9` across epochs 8–14 with 6 final convergence epochs ([`crop_curriculum.py`](src/aic_clip/crop_curriculum.py)) and memory-bounded 336-snapshot **Rolling SWAD** ([`epoch_checkpoints.py`](src/aic_clip/epoch_checkpoints.py)), gaining **`+0.24pp` (+59 net test images)** online.

### 4. Inference Systems Engineering: Zero-Error `ViewCache` & Bounded-Memory Graph Propagation
* **Zero-Error `23→12` Deduplication** ([`view_cache.py`](src/aic_clip/view_cache.py)): Proved 500×500 square test images yield only **12 unique geometries** across 23 TTA votes. Content-addressed atomic caching (SHA256-bound to checkpoint, source, dataset, and PyTorch version) preserves exact 23-vote weights & order with **`0.0` max probability diff**, cutting duplicate view runtime from ~98s to **0.02s**.
* **Chunked Exact Top-K + Sinkhorn** ([`postprocess.py`](src/aic_clip/postprocess.py)): Replaces a ~9.94 GB $49{,}857^2$ dense similarity matrix with 512-row exact top-15 blocks (unit-tested `< 1e-6` vs. dense), followed by 30-step Sinkhorn balancing (**`+1.25pp`** isolated online gain) and detector-free last-layer patch-norm saliency zoom-in.

---

## 🔗 Paper-to-Code Mapping

| Method / Paper | Venue | Code Location | Engineering Adaptation |
|---|---|---|---|
| **CLIP ViT-B/32** | Radford et al., ICML'21 | [`src/aic_clip/clip_vit.py`](src/aic_clip/clip_vit.py) | Standalone impl + SHA256 check + bicubic pos-emb interpolation |
| **LoRA / DoRA** | Hu et al., ICLR'22 / Liu et al., ICML'24 | [`LoRAAttention` / `LoRAMLP`](src/aic_clip/model.py) | Attention Q/K/V/O + MLP fc/proj; 1D magnitude wd-free guard |
| **Sub-Center CosFace** | Deng et al., ECCV'20 / Wang et al., CVPR'18 | [`ArcHead`](src/aic_clip/model.py) | $K=3$ sub-centers for noise tolerance; NaN-safe additive margin |
| **GCE (Generalized CE)** | Zhang & Sabuncu, NeurIPS'18 | [`hard_loss_mix`](src/aic_clip/train.py) | 0.5/0.5 convex mix with label-smoothed CE |
| **SAM / GSAM** | Foret et al., ICLR'21 / Zhuang et al., ICLR'22 | [`Score79SAM`](src/aic_clip/score79_sam.py) | Unified ascent/descent + non-finite gradient rollback guard |
| **SWAD / WiSE-FT** | Cha et al., NeurIPS'21 / Wortsman et al., CVPR'22 | [`RollingEpochSaver`](src/aic_clip/epoch_checkpoints.py) / [`load_net`](src/aic_clip/predict.py) | Memory-bounded 336-snapshot rolling average + LoRA scaling |
| **Graph Prop + Sinkhorn OT** | Cuturi, NeurIPS'13 / Iscen et al., CVPR'19 | [`postprocess.py`](src/aic_clip/postprocess.py) / [`sinkhorn_balance`](src/aic_clip/predict.py) | 512-row exact top-k avoiding ~10 GB matrix + 30-step OT balancing |

---

## 📊 Ablations & Negative Results

| Component | Protocol | Measured Delta | Key Takeaway |
|---|---|---:|---|
| RandAugment (`num_ops=2`) | Repechage online (isolated) | **`+2.63 pp`** | 375% local→online transfer under strong domain shift |
| 23-View `confwt²` + Saliency Zoom (`0.75`) | Repechage / Semifinal | **`+2.0~3.0 pp`** | `zoom=0.75` helps; `zoom=0.5` loses context and hurts |
| Early Stopping (8–9ep) / SAM ($\rho=0.05$) | Repechage holdout & online | **`+1.40 / +0.5~0.6 pp`** | Delays noisy-label memorization via flat minima |
| Class Prototype Head Init | Repechage holdout | **`+1.31 pp`** | Prevents random head from corrupting pretrained representations |
| Sinkhorn Balancing (30 iters) | Semifinal online (isolated) | **`+1.25 pp`** | `73.888 → 75.136` (`+1.22 pp` in Repechage) |
| Cosine kNN Graph Propagation | Repechage / Semifinal | **`+1.00 pp`** | Exploits test manifold smoothness without parameter updates |
| Sub-Center CosFace + CE/GCE Mix | Repechage holdout | **`+0.50 / +0.35 pp`** | Multi-subcenter + bounded gradient noise resilience |
| 5-Teacher Soft KD + SafeAug + Early-Crop | Semifinal online | **`76.95 → 78.13`** | Compliant single student beats 2-model ensemble (`77.62`) |

**Rejected / Negative Experiments**: Pure GCE/SCE (`-2.1 / -2.4 pp`), balanced resampling (`-0.78 pp`), long un-distilled training (`-1.4 ~ -2.4 pp`), global hard-GMM filtering on Semifinal (emptied 6 classes), in-batch SupCon at `batch=16` (`0.245` expected positive pairs/batch across 500 classes), GSAM $\alpha=0.1$ (`-0.16 pp` vs. standard SAM), `randaugment=3`, and `zoom=0.5`.

---

## ⚡ Quick Start

```bash
# 1. Install dependencies & run 9 core algorithmic/numerical unit tests (<1s)
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -m unittest discover -s tests -v

# 2. Fetch & SHA256-verify official OpenAI CLIP ViT-B/32 weights
python tools/repechage/fetch_weights.py artifacts/weights

# 3. Zero-decode zip indexing & duplicate-grouped leakage-free split
REP_TRAIN_ZIP=/data/train.zip REP_TEST_ZIP=/data/test.zip REP_REPORTS=reports/stage \
  python tools/repechage/build_index.py
REP_REPORTS=reports/stage python tools/repechage/make_split.py

# 4. Offline soft targets -> single-student training -> single-model inference
python scripts/build_targets.py --train-zip /data/train.zip --reports-dir reports/stage --teacher-dir teachers/ --output outputs/gen2_soft.pt
python scripts/train.py --train-zip /data/train.zip --reports-dir reports/stage --targets outputs/gen2_soft.pt --output outputs/train
python scripts/infer.py --test-zip /data/test.zip --checkpoint outputs/train/runs/safeaug_ep20_reproduce-ep20.pt --output outputs/predict
```

---

## 🛡 Release Scope, License & Citation

* **Release Scope**: This repository releases clean source code, sanitized recipes, unit tests, offline Docker tooling, and engineering postmortems. It **excludes** competition datasets (`train.zip`/`test.zip`), model checkpoints, prediction CSVs, and any internal server paths or credentials.
* **License**: Released under the [MIT License](LICENSE) (Copyright © 2026 [BenHarden13](https://github.com/BenHarden13)). Competition datasets remain the property of the organizers.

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
