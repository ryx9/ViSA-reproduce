# ViSA — Aerial-Ground Person Re-Identification Reproduction

Official codebase with PyTorch 2.x/AMP compatibility fixes and resumable multi-session **Kaggle 2×T4** reproduction for:

> **View-Aware Semantic Alignment for Aerial-Ground Person Re-Identification** *(CVPR 2026)*  
> Quan Zhang, Zeqiang Cai, Peiming Zhao, Jingze Wu, Cailun Wu, Hongbo Chen, Jianhuang Lai

Full experimental logs, per-protocol breakdowns, engineering fixes, session timings, and analysis are documented in **[`REPORT.md`](REPORT.md)**.

---

## Reproduced Results Summary (120 Epochs, 2× Tesla T4 DDP)

![ViSA Benchmark Overview](assets/benchmark_overview.png)

| Benchmark | Protocol | Best Epoch | Best Rank-1 | Best mAP | Ep 120 Rank-1 | Ep 120 mAP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CARGO** | `CARGO` (ALL) | 110 | **67.63%** | **62.50%** | 66.67% | 62.40% |
| | `CARGO_AG` (Aerial → Ground) | 110 | **71.28%** | 66.66% | 70.21% | 66.89% |
| | `CARGO_GA` (Ground → Aerial) | 110 | 71.21% | 57.62% | **72.73%** | **58.29%** |
| | `CARGO_AA` (Aerial → Aerial) | 110 | 77.50% | 66.72% | **82.50%** | **68.05%** |
| | `CARGO_GG` (Ground → Ground) | 110 | 85.71% | 81.33% | 85.71% | **81.43%** |
| **AG-ReID.v2** | `AG_ReID_v2` (Aerial → CCTV) | 120 | **88.88%** | **83.06%** | **88.88%** | **83.06%** |
| | `AG_ReID_v2_G2A` (CCTV → Aerial) | 120 | **88.35%** | **81.51%** | **88.35%** | **81.51%** |
| | `AG_ReID_v2_A2W` (Aerial → Wearable) | 120 | **91.17%** | **85.14%** | **91.17%** | **85.14%** |
| | `AG_ReID_v2_W2A` (Wearable → Aerial) | 120 | **87.69%** | **81.71%** | **87.69%** | **81.71%** |
| **LAGPeR** | `LAGPeR_A2G` (Aerial → Ground) | 30 | **41.40%** | **29.80%** | 40.54% | 29.63% |
| | `LAGPeR_G2A` (Ground → Aerial) | 30 | 33.42% | 32.49% | **34.18%** | **32.56%** |
| | `LAGPeR_G2AG` (Ground → Aerial+Ground) | 30 | **22.09%** | **18.58%** | 21.21% | 17.55% |

> See [`REPORT.md`](REPORT.md) for peak scores across all evaluation checkpoints (e.g., `LAGPeR_G2A` peaks at Epoch 90 with `34.87%` Rank-1 / `32.96%` mAP, and `CARGO_GA` peaks at Epoch 80 with `74.24%` Rank-1).

---

## Training & Evaluation Curves

### Rank-1 & mAP Progression (Epochs 10–120)

![Evaluation Curves Across Benchmarks](assets/eval_curves.png)

### Loss Convergence & Seamless Multi-Session Resumption

![Loss Curves Across Multi-Session Resumes](assets/loss_curves.png)

### Kaggle 2×T4 Multi-Session Execution Timeline

![Multi-Session Kaggle Execution Timeline](assets/session_timeline.png)

<details>
<summary>Raw Kaggle Runtime Per-Dataset Training Plots (CARGO, AG-ReID.v2, LAGPeR)</summary>

| Benchmark | Raw Kaggle Training Plot |
| :--- | :--- |
| **CARGO** | ![CARGO Raw Training Curve](artifacts/kaggle-final/CARGO/training.png) |
| **AG-ReID.v2** | ![AG-ReID.v2 Raw Training Curve](artifacts/kaggle-final/AG_ReID_v2/training.png) |
| **LAGPeR** | ![LAGPeR Raw Training Curve](artifacts/kaggle-final/LAGPeR/training.png) |

</details>

---

## Key Additions & Fixes

- **PyTorch 2.x, CUDA & AMP Compatibility**:
  - Updated [`GraphConvolution`](fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py) identity matrix device/dtype matching and replaced in-place MoE load-balance loss accumulation for PyTorch 2.x autograd safety.
  - Preserved gradient buffers for `ContiguousParams` under PyTorch 2.x (`set_to_none=False`), checkpointed AMP `grad_scaler`, and added `weights_only=False` fallback in [`fastreid/utils/checkpoint.py`](fastreid/utils/checkpoint.py) and [`fastreid/engine/defaults.py`](fastreid/engine/defaults.py).
  - Restored `best_metric` across `--resume` runs and exported `AG_ReID_v2_A2W` / `AG_ReID_v2_W2A` in [`fastreid/data/datasets/__init__.py`](fastreid/data/datasets/__init__.py).
- **CARGO Training-Only Integrity Filter**:
  - Added optional `VISA_CARGO_BAD_TRAIN_IMAGES` filtering in [`fastreid/data/datasets/cargo.py`](fastreid/data/datasets/cargo.py) to skip corrupt JPEGs in `train/` only while keeping `query/` and `gallery/` splits unmodified.
- **Resumable Kaggle 2×T4 DDP Pipeline ([`kaggle/`](kaggle/))**:
  - Self-contained notebook packager ([`kaggle/build_notebook.py`](kaggle/build_notebook.py)), checkpoint/RNG unit test ([`kaggle/check_checkpoint.py`](kaggle/check_checkpoint.py)), per-epoch DDP checkpoint hook ([`kaggle/train_wrapper.py`](kaggle/train_wrapper.py)), and quota/disk-aware session orchestrator ([`kaggle/runtime.py`](kaggle/runtime.py)).

---

## Setup & Requirements

### 1. Environment

See [`INSTALL.md`](INSTALL.md) for base FastReID dependencies, or [`kaggle/requirements-training.txt`](kaggle/requirements-training.txt) for the verified PyTorch 2.2.2 + Python 3.10 stack:

```bash
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r kaggle/requirements-training.txt
python3 fastreid/evaluation/rank_cylib/setup.py build_ext --inplace
```

### 2. Pretrained Backbone & Datasets

1. Download the ImageNet ViT-Base pretrained checkpoint (`jx_vit_base_p16_224-80ecf9dd.pth`) and set `MODEL.BACKBONE.PRETRAIN_PATH` in [`configs/CARGO/visa.yml`](configs/CARGO/visa.yml), [`configs/AGReIDv2/visa.yml`](configs/AGReIDv2/visa.yml), and [`configs/LAGPeR/visa.yml`](configs/LAGPeR/visa.yml) (or pass it on the command line).
2. Place `CARGO`, `AG-ReID.v2`, and `LAGPeR` under `FASTREID_DATASETS` (default `./datasets`).

---

## Training & Evaluation

### Local GPU Training & Testing

Single GPU (`CARGO`):

```bash
CUDA_VISIBLE_DEVICES=0 python3 tools/train_net.py \
  --config-file ./configs/CARGO/visa.yml \
  MODEL.DEVICE "cuda:0" SOLVER.IMS_PER_BATCH 128
```

Multi-GPU DDP (`2 GPUs`):

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 tools/train_net.py \
  --config-file ./configs/CARGO/visa.yml \
  --num-gpus 2 SOLVER.IMS_PER_BATCH 128
```

Evaluation only:

```bash
CUDA_VISIBLE_DEVICES=0 python3 tools/train_net.py \
  --config-file ./configs/CARGO/visa.yml \
  --eval-only MODEL.WEIGHTS /path/to/model_best.pth
```

### Resumable Kaggle 2×T4 Reproduction

Verify checkpoint + `ContiguousParams` logic locally:

```bash
python3 kaggle/check_checkpoint.py
```

Build pushable Kaggle preflight & 2×T4 training notebooks in `kaggle/out/`:

```bash
python3 kaggle/build_notebook.py \
  --user <kaggle-username> \
  --artifact-dataset <kaggle-username>/visa-kaggle-artifacts \
  --monitor-dataset <kaggle-username>/visa-training-heartbeat \
  --batch-size 128 --max-epoch 120 --eval-period 10
```

---

## Repository Structure

```text
├── assets/                   # Publication summary figures, eval/loss curves, and timeline plots
├── artifacts/kaggle-final/   # Final 120-epoch metrics, configs, logs, and raw training plots
├── configs/                  # Dataset & model YAML configs (CARGO, AGReIDv2, LAGPeR)
├── fastreid/                 # ViSA backbone, losses, datasets, engine, and evaluation
├── kaggle/                   # Resumable Kaggle 2xT4 DDP runner, packager, and unit check
├── tools/                    # FastReID training entrypoint (train_net.py)
├── REPORT.md                 # Full technical report & benchmark analysis
└── README.md                 # Project overview, plots, and usage
```

> **Note:** Multi-gigabyte `.pth` checkpoint binaries are excluded from git and hosted on Kaggle (`rizwanabdullah05/visa-kaggle-artifacts`).

---

## Citation

```bibtex
@INPROCEEDINGS{zhang2026visa,
  author={Quan Zhang, Zeqiang Cai, Peiming Zhao, Jingze Wu, Cailun Wu, Hongbo Chen, Jianhuang Lai},
  booktitle={2026 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, 
  title={View-Aware Semantic Alignment for Aerial-Ground Person Re-Identification}, 
  year={2026},
  volume={},
  number={},
  pages={1-10},
}
```
