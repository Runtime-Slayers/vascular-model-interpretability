# NVST-ExplainableAI: Repaired 2D SwinV2 Grad-CAM & Score-CAM Attribution Suite

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/vascular-model-interpretability/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/vascular-model-interpretability/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/vascular-model-interpretability/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/vascular-model-interpretability/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/vascular-model-interpretability/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/vascular-model-interpretability)
[![fair-software.eu (3/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B%20%20%E2%97%8F%20%20%E2%97%8B-yellow)](https://fair-software.eu)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/vascular-model-interpretability)](https://api.reuse.software/info/github.com/Runtime-Slayers/vascular-model-interpretability)
[![codecov](https://codecov.io/gh/Runtime-Slayers/vascular-model-interpretability/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/vascular-model-interpretability)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Runtime-Slayers/vascular-model-interpretability/blob/main/NVST_Pure_ScoreCAM_Analytics.ipynb)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Runtime-Slayers/vascular-model-interpretability/HEAD)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
<!-- OPENSSF_BEST_PRACTICES_BADGE -->
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Track: Architecture-Defining XAI](https://img.shields.io/badge/Track-Architecture--Defining%20XAI-103A66.svg)](docs/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **Project Architecture vs. Domain Mapping**: This repository provides the **Post-Hoc Explainable AI (XAI) Architecture** for Swin Transformer V2 carotid imaging models, pairing repaired 2D spatial Grad-CAM (`NVST-Visualizer Pro`) and gradient-free Score-CAM (`NVST-Pure Pro`) with anatomical carotid ROI cropping and physical millimeter centroid calibration.

---

## 12-Channel Spatial Feature Decomposition

`FeatureEngine.compute_12_channels` maps the repaired 2D Grad-CAM attribution field into 12 morphological and spectral transforms:

| Channel ID | Feature Name | Mathematical Transform | Structural Proxy |
|---|---|---|---|
| **F01** | Vascular Density | `norm01(cam^2)` | Core high-activation regions |
| **F02** | Fractal Edge | `norm01(||grad(cam)||)` | Boundary gradient magnitude |
| **F03** | Texture Entropy | `norm01(Gaussian(cam, sigma=3))` | Diffuse vs. focal activation |
| **F04** | Lumen Tortuosity | `norm01(distTransform(cam > 100/255))` | Distance to thresholded wall |
| **F05** | Calcification | `norm01((1 - cam) * cam)` | Mid-attention boundary transitions |
| **F06** | Micro-Vessels | `norm01(abs(Laplacian(cam, CV_32F)))` | High-frequency spatial details |
| **F07** | Spectral Energy | `norm01(abs(DoG(sigma=2, 4)))` | Multi-scale band-pass energy |
| **F08** | Skeleton Nodes | `norm01(erode(cam, uint8 3x3))` | Eroded core arterial axis |
| **F09** | Inflammation Halo | `norm01(max(0, dilate(cam) - cam))` | Perivascular rim proxy |
| **F10** | Fiber Direction | `norm01(abs(Sobel_x) + abs(Sobel_y))` | Directional wall gradient |
| **F11** | Allostatic Stress | `norm01(cam >= P90)` | Top 10% hotspot mask |
| **F12** | Background Mask | `norm01(cam[cam > 0.2])` | Active foreground mask |

---

## Key Code Rectifications Applied
- **Fixed 1-Pixel Vertical Stripe Artifact**: Added unified `swin_2d_reshape_transform` (handling both 4D `(B, H, W, C)` and 3D `(B, L, C)` tensors) and passed it to **both** `GradCAM` (previously omitted!) and `ScoreCAM`.
- **Fixed Constant-1.0 Clinical Alert Trigger**: Replaced checks on min-max normalized `F11` (which forced `max == 1.0 > 0.8` on every scan) with unnormalized **Top-10% Focal Energy Share** and active coverage metrics.
- **Anatomical ROI Cropping & Checkpoint Loading**: Added `crop_carotid_roi` (`_rect.txt` / central carotid window) to remove vendor HUD text, plus `NVST_CHECKPOINT` loading and full-RGB composite overlays.
- **Fixed Markdown Table Syntax & OpenCV Kernels**: Used `uint8` morphology kernels and clean table formatting.

---

## Stage-by-Stage Technical Documentation (`docs/`)

| Stage | PDF Document | Scope |
|---|---|---|
| **Stage 01** | [Stage_01_SwinV2_Spatial_Reshape_Repair_and_ROI_Grounding.pdf](docs/Stage_01_SwinV2_Spatial_Reshape_Repair_and_ROI_Grounding.pdf) | Root cause & fix for 1-px vertical stripe bug, ROI cropping, checkpoints |
| **Stage 02** | [Stage_02_12_Channel_GradCAM_Feature_Decomposition.pdf](docs/Stage_02_12_Channel_GradCAM_Feature_Decomposition.pdf) | Mathematical specification of channels F01-F12 and 3D stress topology |
| **Stage 03** | [Stage_03_ScoreCAM_Gradient_Free_Saliency_and_Spatial_Metrics.pdf](docs/Stage_03_ScoreCAM_Gradient_Free_Saliency_and_Spatial_Metrics.pdf) | Gradient-free Score-CAM, `CF/` mm centroid calibration, RGB composite |
| **Stage 04** | [Stage_04_Automated_Clinical_Narrative_and_Comparative_XAI_Guide.pdf](docs/Stage_04_Automated_Clinical_Narrative_and_Comparative_XAI_Guide.pdf) | Focal concentration alert fix & Grad-CAM vs. Score-CAM selection guide |

---

## Installation & License
```bash
pip install -r requirements.txt
```
Licensed under the **MIT License** — see [LICENSE](LICENSE) and [SECURITY.md](SECURITY.md).
