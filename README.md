# LViT-ViG: Fairness-Aware Lightweight Visual Computing Framework for Imbalanced Facial Expression Analysis in Low-Resource Clinical Settings

> **Submitted to:** The Visual Computer (Springer)  
> **Submission ID:** 86c30a77-c4ac-4265-b10b-21347aabfa4f  
> **Code DOI:** [Zenodo DOI — to be added upon acceptance]

---

## Overview

This repository contains the full implementation for our paper. We benchmark lightweight CNN and Vision Transformer architectures for facial expression recognition (FER) in autistic children, introducing:

1. **Unified Three-Stage Progressive Fine-Tuning Protocol** — a reproducible transfer learning framework applicable to any low-resource, imbalanced image classification domain.
2. **ViG Bias Mitigation Framework** — comprising pre-computed saliency caching, soft attention-weighted blending (α=0.6), and a composite face-zone spatial penalty loss to redirect spurious backbone attention from background regions toward diagnostically relevant facial features.

**Key results on FERAC:**

| Configuration | Accuracy | Macro F1 | Fear Recall | Latency (ms) |
|---|---|---|---|---|
| Swin-Tiny — Run A (Frozen baseline) | 0.7742 | 0.5371 | 0.20 | 1.96 |
| **Swin-Tiny — Run B (Protocol)** | **0.8065** | **0.6244** | 0.30 | **1.96** |
| Swin-Tiny — Run C (Protocol + ViG) | 0.7613 | 0.6025 | **0.50** | 1.96 |
| DenseNet-121 — Run B (Protocol) | 0.7484 | 0.6089 | — | 2.75 |

---

## Repository Structure

```
LViT-ViG-ASD-FER/
├── config.py           # All hyperparameters and architecture registry
├── train.py            # Main training entry point
├── requirements.txt
├── src/
│   ├── backbone.py     # Backbone loading, freeze/unfreeze helpers
│   ├── saliency.py     # GradCAM, saliency cache, soft blend, edge mask
│   ├── losses.py       # Cross-entropy and ViG saliency loss
│   ├── generators.py   # FeatureGenerator and ViGFeatureGenerator
│   ├── classifier.py   # Keras classifier head
│   ├── trainer.py      # keras_fit_stage, vig_stage1, manual_stage
│   ├── evaluate.py     # Metrics and evaluation utilities
│   └── visualize.py    # GradCAM audit, training curves, confusion matrices
└── notebooks/
    └── FERAC_LViT_ViG_Kaggle.ipynb   # Kaggle-ready notebook (single cell)
```

---

## Dataset

We use the **FERAC (Facial Emotion Recognition — Autistic Children)** dataset.

- Download: [Kaggle — ferac-dataset](https://www.kaggle.com/datasets/rajasreechaiti/ferac-dataset)
- 770 images across 4 classes: Neutral, Anger, Fear, Joy
- Split: 615 training / 155 test

| Class | Train | Test | Ratio |
|---|---|---|---|
| Joy | 370 | 93 | majority |
| Neutral | 147 | 37 | |
| Anger | 59 | 15 | |
| Fear | 39 | 10 | minority |

---

## Installation

```bash
git clone https://github.com/AkrishtSingh07/LViT-ViG-ASD-FER.git
cd LViT-ViG-ASD-FER
pip install -r requirements.txt
```

Tested on: Python 3.10, TensorFlow 2.12, PyTorch 2.0, CUDA 11.8, NVIDIA T4 GPU.

---

## Usage

### Train all architectures (both runs A, B, C)
```bash
python train.py
```

### Train a single architecture
```bash
python train.py --arch swin
python train.py --arch densenet
```

### Run specific ablation stages
```bash
python train.py --arch swin --runs BC    # skip frozen baseline
python train.py --arch swin --runs C     # ViG mitigation only
```

### On Kaggle
Add the FERAC dataset as a Kaggle input, then run `train.py` directly or use the notebook in `notebooks/`.

---

## Reproducibility

All experiments use:
- Fixed seeds: NumPy 42, TensorFlow global 42
- TensorFlow 2.12 / Keras, CUDA 11.8, cuDNN 8.6, Python 3.10
- Single NVIDIA T4 GPU (16 GB), batch size 4–8

Full augmentation pipeline and hyperparameters are defined in `config.py`.

---

## Three-Run Ablation Design

| Component | Run A | Run B | Run C |
|---|:---:|:---:|:---:|
| Minority-Class Oversampling | ✓ | ✓ | ✓ |
| 3-Stage Progressive Unfreezing | — | ✓ | ✓ |
| Class-Weighted Focal Loss | — | — | ✓ |
| Soft ViG Attention Blending (α=0.6) | — | — | ✓ |
| Pre-Computed Saliency Cache | — | — | ✓ |
| Face-Zone Spatial Penalty (λ=0.2) | — | — | ✓ |

Delta analysis: **ΔB = B − A** isolates the protocol contribution; **ΔC = C − B** isolates the ViG bias mitigation contribution.

---

## Citation

If you use this code or the FERAC benchmark configurations, please cite:

```bibtex
@article{singh2025lvitvig,
  author    = {Singh, Akrisht and Choudhary, Prakash and Saharan, Ravi
               and Choudhary, Ravi Raj},
  title     = {Fairness-Aware Lightweight Visual Computing Framework for
               Imbalanced Facial Expression Analysis in Low-Resource
               Clinical Settings},
  journal   = {The Visual Computer},
  year      = {2025},
  note      = {Under review}
}
```

---

## License

MIT License — see `LICENSE` for details.

---

## Contact

Corresponding author: **Prakash Choudhary** — prakash.choudhary@curaj.ac.in  
Department of Computer Science and Engineering, Central University of Rajasthan, India
