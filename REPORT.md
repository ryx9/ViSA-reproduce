# ViSA Reproduction Report (`CARGO`, `AG-ReID.v2`, `LAGPeR`)

**Model:** View-Aware Semantic Alignment ([ViSA](README.md), CVPR 2026) — `Baseline_multiview_ViSA` (`ViT-Base/16`, `256×128`)  
**Compute Platform:** Kaggle `NvidiaTeslaT4` × 2 (DDP, 16 GB VRAM per GPU, PyTorch `2.2.2+cu121`, AMP enabled)  
**Training Schedule:** `120` epochs per dataset (`SOLVER.IMS_PER_BATCH = 128`, `TEST.EVAL_PERIOD = 10`, `seed = 0`)  
**Archived Artifacts:** Metrics, configs, logs, and plots in [`artifacts/kaggle-final/`](artifacts/kaggle-final/); full `.pth` model weights archived on Kaggle (`rizwanabdullah05/visa-kaggle-artifacts`)

---

## 1. Executive Summary

All three aerial-ground person re-identification benchmarks defined in the ViSA repository—**CARGO**, **AG-ReID.v2**, and **LAGPeR**—were trained end-to-end for **120 epochs** across 2× Tesla T4 GPUs using a resumable multi-session Kaggle DDP runner (`~56h 52m` cumulative trainer time across 360 total epochs).

| Dataset | Primary Protocol | Best Checkpoint Epoch | Best Primary Rank-1 | Best Primary mAP | Final (Ep 120) Rank-1 | Final (Ep 120) mAP | Combined `metric` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CARGO** | `CARGO` (ALL) | **110** | 67.63% | 62.50% | 66.67% | 62.40% | **65.07** (Ep 110) / 64.53 (Ep 120) |
| **AG-ReID.v2** | `AG_ReID_v2` (A→C) | **120** | 88.88% | 83.06% | **88.88%** | **83.06%** | **85.97** (Ep 120) |
| **LAGPeR** | `LAGPeR_A2G` (A→G+) | **30** | 41.40% | 29.80% | 40.54% | 29.63% | **35.60** (Ep 30) / 35.09 (Ep 120) |

![ViSA Benchmark Overview](assets/benchmark_overview.png)

![Rank-1 and mAP Evaluation Curves](assets/eval_curves.png)

> **Note on `metric`:** FastReID computes `metric = (Rank-1 + mAP) / 2` on the first configured test dataset (`CARGO`, `AG_ReID_v2`, or `LAGPeR_A2G`) to select `model_best.pth`. Individual sub-protocols (such as `CARGO_AA` / `CARGO_GG`, `AG_ReID_v2_A2W`, and `LAGPeR_G2A`) peak at slightly different epochs and are reported separately in Section 5.

---

## 2. Experimental Setup & Hyperparameters

All runs launched via [`kaggle/train_wrapper.py`](kaggle/train_wrapper.py) wrapping [`tools/train_net.py`](tools/train_net.py) under 2-GPU DDP (`--num-gpus 2`) with ViT-Base ImageNet initialization (`jx_vit_base_p16_224-80ecf9dd.pth`, SHA-256 prefix `80ecf9dd`).

| Setting | CARGO | AG-ReID.v2 | LAGPeR |
| :--- | :---: | :---: | :---: |
| Config File | [`configs/CARGO/visa.yml`](configs/CARGO/visa.yml) | [`configs/AGReIDv2/visa.yml`](configs/AGReIDv2/visa.yml) | [`configs/LAGPeR/visa.yml`](configs/LAGPeR/visa.yml) |
| Backbone | `build_multiview_vit_backbone_ViSA` | `build_multiview_vit_backbone_ViSA` | `build_multiview_vit_backbone_ViSA` |
| Input Size (`SIZE_TRAIN` / `SIZE_TEST`) | `256 × 128` | `256 × 128` | `256 × 128` |
| Patch Stride (`STRIDE_SIZE`) | `[12, 12]` | `[12, 12]` | `[12, 10]` |
| MoE Experts / `TOP_K` | `8` / `2` | `8` / `2` | `8` / `3` |
| `PROMPT_DEPTH` / `PROMPT_LEN` | `2` / `16` | `2` / `16` | `2` / `8` |
| `HEADS.NUM_CLASSES` | `2500` | `807` | `2708` |
| `DATALOADER.NUM_INSTANCE` | `4` | `4` | `8` |
| Global Batch Size (`SOLVER.IMS_PER_BATCH`) | `128` (64/GPU) | `128` (64/GPU) | `128` (64/GPU) |
| Optimizer / Schedule | SGD (`lr=0.008`, `CosineAnnealingLR`, `warmup=2000`, `eta_min=1.6e-6`) | SGD (`lr=0.008`, `CosineAnnealingLR`, `warmup=2000`, `eta_min=1.6e-6`) | SGD (`lr=0.008`, `CosineAnnealingLR`, `warmup=2000`, `eta_min=1.6e-6`) |
| Mixed Precision (`SOLVER.AMP.ENABLED`) | `True` | `True` | `True` |
| Max Epochs / Eval Period | `120` / `10` | `120` / `10` | `120` / `10` |
| Peak GPU Memory (`max_mem` / GPU) | `13,028 MB` | `12,988 MB` | `14,319 MB` |
| Iterations / Epoch (`total iters`) | `388` (`46,560`) | `402` (`48,240`) | `318` (`38,160`) |

Exact resolved configurations for each run are stored in [`artifacts/kaggle-final/CARGO/config.yaml`](artifacts/kaggle-final/CARGO/config.yaml), [`artifacts/kaggle-final/AG_ReID_v2/config.yaml`](artifacts/kaggle-final/AG_ReID_v2/config.yaml), and [`artifacts/kaggle-final/LAGPeR/config.yaml`](artifacts/kaggle-final/LAGPeR/config.yaml).

---

## 3. Dataset Statistics & Data Integrity

| Dataset / Split | Subset | IDs | Images | Cameras | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CARGO** (`train`) | Train | 2,500 | 49,702 | 13 | Filtered corrupt train JPEGs via `VISA_CARGO_BAD_TRAIN_IMAGES` |
| `CARGO` (ALL) | Query / Gallery | 149 / 2,500 | 312 / 50,712 | 13 / 13 | Untouched evaluation split |
| `CARGO_AG` (Aerial → Ground) | Query / Gallery | 60 / 2,447 | 134 / 32,268 | 1 / 1 | Merged view cameras |
| `CARGO_GA` (Ground → Aerial) | Query / Gallery | 89 / 2,404 | 178 / 18,444 | 1 / 1 | Added to `DATASETS.TESTS` |
| `CARGO_AA` (Aerial → Aerial) | Query / Gallery | 60 / 2,404 | 134 / 18,444 | 5 / 5 | Same-view aerial |
| `CARGO_GG` (Ground → Ground) | Query / Gallery | 89 / 2,447 | 178 / 32,268 | 8 / 8 | Same-view ground |
| **AG-ReID.v2** (`train_all`) | Train | 807 | 51,530 | 3 | Aerial, CCTV, Wearable |
| `AG_ReID_v2` (Aerial → CCTV) | Query / Gallery | 534 / 534 | 2,356 / 6,347 | 1 / 1 | `exp1_aerial_to_cctv.txt` |
| `AG_ReID_v2_G2A` (CCTV → Aerial) | Query / Gallery | 534 / 534 | 1,811 / 14,362 | 1 / 1 | `exp4_cctv_to_aerial.txt` |
| `AG_ReID_v2_A2W` (Aerial → Wearable) | Query / Gallery | 519 / 519 | 2,209 / 12,912 | 1 / 1 | `exp2_aerial_to_wearable.txt` |
| `AG_ReID_v2_W2A` (Wearable → Aerial) | Query / Gallery | 519 / 519 | 2,340 / 12,568 | 1 / 1 | `exp5_wearable_to_aerial.txt` |
| **LAGPeR** (`bounding_box_train`) | Train | 2,708 | 40,770 | 12 | Cross-altitude ground & UAV |
| `LAGPeR_A2G` (Aerial → Ground) | Query / Gallery | 1,523 / 1,524 | 3,046 / 15,533 | 3 / 12 | `exp3_A2G+.txt` |
| `LAGPeR_G2A` (Ground → Aerial) | Query / Gallery | 1,523 / 1,524 | 3,046 / 7,717 | 6 / 6 | `exp4_G2A+.txt` |
| `LAGPeR_G2AG` (Ground → Aerial+Ground) | Query / Gallery | 1,523 / 1,524 | 3,046 / 20,204 | 6 / 18 | `exp5_G2A+G.txt` |

### CARGO Corrupt JPEG Quarantine

The upstream Kaggle CARGO dataset contains unreadable/truncated `.jpg` files in `train/Cam*/*.jpg`. Rather than modifying the evaluation benchmark or crashing mid-epoch inside PyTorch `DataLoader` workers, [`kaggle/runtime.py`](kaggle/runtime.py) performs a parallel `PIL.Image.verify()` pass over `train/` and passes the invalid filenames via `VISA_CARGO_BAD_TRAIN_IMAGES` to [`fastreid/data/datasets/cargo.py`](fastreid/data/datasets/cargo.py). This removes only broken training samples (`49,702` valid train images retained across `2,500` IDs), while **leaving all query and gallery evaluation splits 100% untouched**.

---

## 4. Engineering Fixes & Reproduction Infrastructure

Several bugs in the original repository prevented clean execution on PyTorch 2.2+, CUDA AMP, Python 3.10+, and ephemeral multi-session GPUs:

1. **Autograd & Device Safety in ViSA Backbone ([`vision_transformer_multiview_ViSA.py`](fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py))**:
   - Removed unused `from kiwisolver import strength` dependency.
   - Updated [`GraphConvolution.forward`](fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py#L575-L580) to construct identity matrix `I` on `device=adj.device, dtype=adj.dtype` (eliminating CPU/CUDA and FP16/FP32 mismatches under AMP).
   - Replaced in-place `load_balance_loss_s += ...` with out-of-place tensor addition for PyTorch 2.x autograd compatibility.
2. **PyTorch 2.x `ContiguousParams` + AMP + Checkpointing ([`defaults.py`](fastreid/engine/defaults.py), [`checkpoint.py`](fastreid/utils/checkpoint.py))**:
   - Bound `optimizer.zero_grad = partial(optimizer.zero_grad, set_to_none=False)` so PyTorch 2.x's `set_to_none=True` default does not break FastReID's `ContiguousParams` preallocated gradient buffer views.
   - Registered `grad_scaler` in `Checkpointer` checkpointables so AMP scaler state survives pause/resume.
   - Added `weights_only=False` fallback in `Checkpointer._load_file`, and persisted `best_metric`, `model_best`, periodic `model_{:04d}`, and `model_final`.
3. **Dataset & Cython Build Fixes ([`__init__.py`](fastreid/data/datasets/__init__.py), [`setup.py`](fastreid/evaluation/rank_cylib/setup.py))**:
   - Exported `AG_ReID_v2_A2W` and `AG_ReID_v2_W2A` from `fastreid.data.datasets`.
   - Preferred `setuptools.setup` with `distutils.core` fallback in `rank_cylib/setup.py` for Python 3.10+ compatibility.
4. **Resumable Kaggle 2×T4 DDP Orchestrator ([`kaggle/runtime.py`](kaggle/runtime.py), [`kaggle/train_wrapper.py`](kaggle/train_wrapper.py), [`kaggle/build_notebook.py`](kaggle/build_notebook.py))**:
   - Deterministic per-epoch checkpointing (`EpochCheckpoint`) capturing model, optimizer, LR scheduler, AMP `grad_scaler`, and per-rank Python/NumPy/PyTorch/CUDA RNG state, verified by [`kaggle/check_checkpoint.py`](kaggle/check_checkpoint.py).
   - Quota-aware `SessionBudgetReached` graceful exit (`SOLVER.MAX_EPOCH` preserved across sessions).
   - **Kaggle 19.5 GB `/kaggle/working` Disk Fix:** During `AG_ReID_v2` Epoch 1, staging `checkpoints.tar` inside `/kaggle/working/.visa-upload` while simultaneously retaining `CARGO` + `AG_ReID_v2` checkpoints exceeded Kaggle's 19.5 GB working disk limit. Resolved by staging uploads in `/tmp/visa-upload`, cleaning `/tmp/visa-uv-cache` and `kagglehub` download caches immediately after restore, pruning redundant `model_epoch_*.pth` on dataset completion, and reducing rolling `model_epoch_*.pth` retention from `2` to `1` when free disk drops below `6 GiB`.

---

## 5. Detailed Benchmark Results

### 5.1 CARGO (120 Epochs)

**Best `metric` Checkpoint (Epoch 110, `metric = 65.07`) & Final Checkpoint (Epoch 120):**

| Protocol | Best Ep 110 Rank-1 | Best Ep 110 mAP | Best Ep 110 mINP | Final Ep 120 Rank-1 | Final Ep 120 mAP | Peak Across All Evals (R1 / mAP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CARGO` (ALL) | **67.63%** | **62.50%** | 51.13% | 66.67% | 62.40% | 67.63% (Ep 80, 110) / 62.50% (Ep 110) |
| `CARGO_AG` (A→G) | **71.28%** | 66.66% | 57.40% | 70.21% | 66.89% | 71.28% (Ep 110) / 67.57% (Ep 100) |
| `CARGO_GA` (G→A) | 71.21% | 57.62% | 38.49% | **72.73%** | 58.29% | 74.24% (Ep 80) / 58.47% (Ep 100) |
| `CARGO_AA` (A→A) | 77.50% | 66.72% | 51.74% | **82.50%** | **68.05%** | 82.50% (Ep 120) / 68.05% (Ep 120) |
| `CARGO_GG` (G→G) | 85.71% | 81.33% | 74.02% | 85.71% | **81.43%** | 86.61% (Ep 80) / 81.43% (Ep 120) |

<details>
<summary>CARGO 10-Epoch Evaluation Trajectory (Epochs 10–120)</summary>

| Epoch | Mean Loss | `CARGO` R1 / mAP | `CARGO_AG` R1 / mAP | `CARGO_GA` R1 / mAP | `CARGO_AA` R1 / mAP | `CARGO_GG` R1 / mAP |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 4.8568 | 52.24 / 46.39 | 45.74 / 47.39 | 50.00 / 43.85 | 60.00 / 56.25 | 71.43 / 62.82 |
| 20 | 2.0820 | 58.33 / 53.42 | 56.38 / 55.30 | 62.12 / 52.72 | 70.00 / 58.45 | 81.25 / 74.37 |
| 30 | 1.3403 | 62.18 / 56.28 | 65.96 / 61.96 | 69.70 / 55.00 | 70.00 / 58.44 | 79.46 / 74.57 |
| 40 | 0.9925 | 64.42 / 58.12 | 64.89 / 61.86 | 63.64 / 54.18 | 72.50 / 62.79 | 83.04 / 77.89 |
| 50 | 0.7893 | 62.50 / 57.08 | 61.70 / 60.04 | 69.70 / 57.62 | 67.50 / 59.87 | 83.93 / 75.77 |
| 60 | 0.6522 | 65.06 / 58.97 | 67.02 / 62.43 | 68.18 / 56.64 | 72.50 / 62.79 | 83.04 / 77.26 |
| 70 | 0.5529 | 62.50 / 58.63 | 63.83 / 61.23 | 69.70 / 56.16 | 77.50 / 64.60 | 83.93 / 79.01 |
| 80 | 0.4835 | **67.63** / 62.02 | 69.15 / 65.22 | **74.24** / 57.57 | 80.00 / 67.96 | **86.61** / 80.36 |
| 90 | 0.4227 | 66.67 / 60.87 | 69.15 / 65.41 | 68.18 / 55.93 | 77.50 / 65.78 | 83.04 / 78.87 |
| 100 | 0.3880 | 66.99 / 62.46 | 70.21 / **67.57** | 71.21 / **58.47** | 77.50 / 66.04 | 85.71 / 80.49 |
| 110 | 0.3674 | **67.63** / **62.50** | **71.28** / 66.66 | 71.21 / 57.62 | 77.50 / 66.72 | 85.71 / 81.33 |
| 120 | 0.3605 | 66.67 / 62.40 | 70.21 / 66.89 | 72.73 / 58.29 | **82.50** / **68.05** | 85.71 / **81.43** |

</details>

![CARGO Training Curve](artifacts/kaggle-final/CARGO/training.png)

---

### 5.2 AG-ReID.v2 (120 Epochs)

**Best `metric` & Final Checkpoint (Epoch 120, `metric = 85.97`):**

| Protocol | Ep 120 Rank-1 | Ep 120 Rank-5 | Ep 120 Rank-10 | Ep 120 mAP | Ep 120 mINP | Peak Across All Evals (R1 / mAP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AG_ReID_v2` (A→C) | **88.88%** | 93.72% | 95.20% | **83.06%** | 62.26% | 88.96% (Ep 70) / **83.06%** (Ep 120) |
| `AG_ReID_v2_G2A` (C→A) | 88.35% | 92.88% | 94.59% | **81.51%** | 52.60% | 88.63% (Ep 110) / **81.51%** (Ep 120) |
| `AG_ReID_v2_A2W` (A→W) | 91.17% | 95.16% | 96.70% | **85.14%** | 59.07% | 91.35% (Ep 110) / **85.14%** (Ep 120) |
| `AG_ReID_v2_W2A` (W→A) | 87.69% | 92.86% | 94.57% | **81.71%** | 53.66% | 87.91% (Ep 110) / **81.71%** (Ep 120) |

<details>
<summary>AG-ReID.v2 10-Epoch Evaluation Trajectory (Epochs 10–120)</summary>

| Epoch | Mean Loss | `AG_ReID_v2` (A→C) R1 / mAP | `AG_ReID_v2_G2A` (C→A) R1 / mAP | `AG_ReID_v2_A2W` (A→W) R1 / mAP | `AG_ReID_v2_W2A` (W→A) R1 / mAP |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 1.0035 | 83.40 / 75.96 | 83.77 / 75.63 | 86.56 / 77.59 | 82.78 / 74.18 |
| 20 | 0.4519 | 85.23 / 78.23 | 84.15 / 77.39 | 87.51 / 79.79 | 84.19 / 77.19 |
| 30 | 0.2840 | 86.76 / 80.27 | 86.75 / 79.20 | 89.50 / 82.25 | 85.51 / 78.73 |
| 40 | 0.2490 | 88.41 / 80.90 | 86.58 / 79.54 | 90.13 / 82.88 | 85.77 / 79.09 |
| 50 | 0.2069 | 88.71 / 82.13 | 87.91 / 80.40 | 90.40 / 83.85 | 87.26 / 80.59 |
| 60 | 0.1854 | 88.67 / 82.24 | 87.91 / 80.97 | 90.81 / 84.18 | 86.88 / 80.57 |
| 70 | 0.1717 | **88.96** / 82.71 | 87.96 / 81.07 | 91.22 / 84.52 | 87.18 / 81.14 |
| 80 | 0.1597 | 87.95 / 82.32 | 88.13 / 80.88 | 91.26 / 84.77 | 87.48 / 81.09 |
| 90 | 0.1369 | 88.50 / 82.43 | 88.24 / 80.95 | 91.22 / 84.69 | 87.61 / 81.29 |
| 100 | 0.1358 | 88.62 / 82.63 | 87.96 / 81.22 | 91.17 / 84.91 | 87.61 / 81.49 |
| 110 | 0.1367 | 88.88 / 82.91 | **88.63** / 81.46 | **91.35** / 85.09 | **87.91** / 81.55 |
| 120 | 0.1351 | 88.88 / **83.06** | 88.35 / **81.51** | 91.17 / **85.14** | 87.69 / **81.71** |

</details>

![AG_ReID_v2 Training Curve](artifacts/kaggle-final/AG_ReID_v2/training.png)

---

### 5.3 LAGPeR (120 Epochs)

**Best `metric` Checkpoint (Epoch 30, `metric = 35.60`) & Final Checkpoint (Epoch 120):**

| Protocol | Best Ep 30 Rank-1 | Best Ep 30 mAP | Best Ep 30 mINP | Final Ep 120 Rank-1 | Final Ep 120 mAP | Peak Across All Evals (R1 / mAP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LAGPeR_A2G` (A→G+) | **41.40%** | **29.80%** | 12.00% | 40.54% | 29.63% | **41.40%** (Ep 30) / **29.80%** (Ep 30) |
| `LAGPeR_G2A` (G→A+) | 33.42% | 32.49% | 23.17% | 34.18% | 32.56% | **34.87%** (Ep 90) / **32.96%** (Ep 90) |
| `LAGPeR_G2AG` (G→A+G) | **22.09%** | **18.58%** | 7.58% | 21.21% | 17.55% | **22.09%** (Ep 30) / **18.58%** (Ep 30) |

<details>
<summary>LAGPeR 10-Epoch Evaluation Trajectory (Epochs 10–120)</summary>

| Epoch | Mean Loss | `LAGPeR_A2G` R1 / mAP / mINP | `LAGPeR_G2A` R1 / mAP / mINP | `LAGPeR_G2AG` R1 / mAP / mINP |
| :---: | :---: | :---: | :---: | :---: |
| 10 | 4.6139 | 36.38 / 26.08 / 9.96 | 29.71 / 29.28 / 20.75 | 21.41 / 17.33 / 7.01 |
| 20 | 0.8556 | 40.25 / 29.30 / 11.61 | 33.36 / 32.18 / 22.59 | 22.03 / 18.13 / 7.26 |
| 30 | 0.4336 | **41.40** / **29.80** / 12.00 | 33.42 / 32.49 / 23.17 | **22.09** / **18.58** / **7.58** |
| 40 | 0.2898 | 38.67 / 28.31 / 11.30 | 33.81 / 32.10 / 22.60 | 20.91 / 17.33 / 6.70 |
| 50 | 0.2511 | 39.99 / 29.36 / 11.91 | 33.98 / 32.52 / 22.81 | 22.03 / 17.74 / 7.08 |
| 60 | 0.2237 | 40.35 / 29.35 / 11.85 | 33.55 / 31.94 / 22.55 | 20.65 / 16.91 / 6.68 |
| 70 | 0.2123 | 39.95 / 28.87 / 11.53 | 33.91 / 32.31 / 22.70 | 20.29 / 16.76 / 6.63 |
| 80 | 0.1855 | 40.77 / 29.24 / 11.62 | 33.98 / 32.50 / 22.97 | 21.14 / 17.43 / 6.83 |
| 90 | 0.1892 | 40.35 / 29.42 / 11.94 | **34.87** / **32.96** / **23.54** | 20.85 / 17.56 / 6.95 |
| 100 | 0.1843 | 40.81 / 29.74 / 11.99 | 34.18 / 32.78 / 23.39 | 21.54 / 17.80 / 7.08 |
| 110 | 0.1740 | 41.04 / 29.73 / 12.00 | 34.31 / 32.71 / 23.29 | 20.91 / 17.56 / 7.00 |
| 120 | 0.1769 | 40.54 / 29.63 / **12.06** | 34.18 / 32.56 / 23.16 | 21.21 / 17.55 / 6.98 |

</details>

![LAGPeR Training Curve](artifacts/kaggle-final/LAGPeR/training.png)

---

## 6. Multi-Session Execution Log

Training ran sequentially across 10 Kaggle 2×T4 sessions spanning two weekly Kaggle GPU quota cycles (2026-12-08 to 2026-12-14 UTC):

| Dataset | Session | Epochs Covered | Trainer Wall Time | Throughput | Outcome |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CARGO** | 1 | `1 → 50` | `7h 59m 50s` | `1.1184 s/it` | `VISA_BUDGET_STOP` (checkpoint archived) |
| **CARGO** | 2 | `51 → 100` | `8h 36m 42s` | `1.2114 s/it` | `VISA_BUDGET_STOP` (checkpoint archived) |
| **CARGO** | 3 | `101 → 120` | `3h 12m 07s` | `1.1383 s/it` | Completed (`Ep 120`) |
| **AG-ReID.v2** | 1 | `1` | `~17m` | — | Interrupted by `/kaggle/working` 19.5 GB disk exhaustion on tar upload (fixed) |
| **AG-ReID.v2** | 2 | `2 → 54` | `8h 19m 01s` | `1.2329 s/it` | `VISA_BUDGET_STOP` (checkpoint archived) |
| **AG-ReID.v2** | 3 | `55 → 107` | `8h 20m 00s` | `1.2408 s/it` | `VISA_BUDGET_STOP` (checkpoint archived) |
| **AG-ReID.v2** | 4 | `108 → 120` | `2h 15m 51s` | `1.3036 s/it` | Completed (`Ep 120`) |
| **LAGPeR** | 1 | `1 → 40` | `5h 48m 54s` | `1.4039 s/it` | `VISA_BUDGET_STOP` (weekly GPU quota guard) |
| **LAGPeR** | 2 | `41 → 96` | `8h 17m 11s` | `1.4583 s/it` | `VISA_BUDGET_STOP` (checkpoint archived) |
| **LAGPeR** | 3 | `97 → 120` | `3h 45m 28s` | `1.4817 s/it` | Completed (`Ep 120`) |

![Multi-Session Kaggle Execution Timeline](assets/session_timeline.png)

![Loss Curves Across Multi-Session Resumes](assets/loss_curves.png)

---

## 7. Observations & Analysis

1. **Cross-View Asymmetry & Convergence Dynamics**:
   - On **AG-ReID.v2**, all four cross-view protocols improve smoothly through Epoch 120, with `mAP` reaching its peak at Epoch 120 (`83.06%` A→C, `81.51%` C→A, `85.14%` A→W, `81.71%` W→A) and `A2W` exceeding `91%` Rank-1.
   - On **CARGO**, training loss drops monotonically from `28.0+` (Epoch 1) to `0.3605` (Epoch 120). While same-view splits continue improving right to Epoch 120 (`CARGO_AA` hits `82.50%` Rank-1 / `68.05%` mAP and `CARGO_GG` reaches `81.43%` mAP at Ep 120), overall `CARGO` peaks at Epoch 110 (`67.63%` Rank-1 / `62.50%` mAP).
   - On **LAGPeR**, `LAGPeR_A2G` and `LAGPeR_G2AG` achieve their highest `Rank-1` / `mAP` relatively early at Epoch 30 (`41.40%` / `29.80%` and `22.09%` / `18.58%`) before plateauing as training loss continues declining toward `0.1740`, whereas `LAGPeR_G2A` continues improving until Epoch 90 (`34.87%` Rank-1 / `32.96%` mAP). Combining Aerial+Ground distractors in `LAGPeR_G2AG` (`20,204` gallery images across `18` cameras) remains the most challenging setting (`22.09%` peak Rank-1).
2. **Exact Resume Reproducibility**:
   - Restoring full optimizer, LR cosine scheduler, AMP `grad_scaler`, and per-rank CUDA/PyTorch/NumPy/Python RNG states produced seamless loss continuity across session boundaries without spikes or learning-rate resets.
