# NVST-ExplainableAI: Advanced Explainable AI & 12-Channel Feature Attribution Visualizer

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Explainable AI](https://img.shields.io/badge/XAI-Score--CAM%20%2F%20Grad--CAM-brightgreen.svg)](https://github.com/jacobgil/pytorch-grad-cam)

This repository implements the clinical explainability and visual attribution modules of the **Neuro-Vascular Symbiotic Transformer (NVST)** framework. By applying post-hoc interpretability techniques, the visualizer extracts **12 semantic feature channels** from a deep Swin Transformer backbone to characterize vessel wall integrity and generate automated diagnostic summaries.

---

## 🔍 Visual Attribution Engine & The 12 Channels

We map deep feature representations from the final normalization layer of the Swin Transformer (`backbone.layers[-1].blocks[-1].norm1`) into 12 distinct physiological markers:

| Channel ID | Feature Name | Computation Logic | Clinical Significance |
|---|---|---|---|
| **F01** | Vascular Density | $n(\text{CAM}^2)$ | Density of active vascular bed |
| **F02** | Fractal Edge | $n(\sqrt{(\nabla_x \text{CAM})^2 + (\nabla_y \text{CAM})^2})$ | Boundary complexity & wall roughness |
| **F03** | Texture Entropy | $n(\text{GaussianFilter}(\text{CAM}, \sigma=3))$ | Diffuse vs. focal activation patterns |
| **F04** | Lumen Tortuosity | $n(\text{DistanceTransform}(\text{CAM}_{threshold}))$ | Curviness of the vascular line |
| **F05** | Calcification | $n((1 - \text{CAM}) \cdot \text{CAM})$ | Localized high-contrast wall density changes |
| **F06** | Micro-Vessels | $n(|\text{Laplacian}(\text{CAM})|)$ | Small branching vessel activation |
| **F07** | Spectral Energy | $n(|\text{Gaussian}_2 - \text{Gaussian}_4|)$ | Spatial frequency differences in vessel walls |
| **F08** | Skeleton Nodes | $n(\text{Erode}(\text{CAM}))$ | Principal structural axes |
| **F09** | Inflammation Halo | $n(\text{Dilate}(\text{CAM}) - \text{CAM})$ | Boundary inflammation/edema proxies |
| **F10** | Fiber Direction | $n(|\text{Sobel}_x| + |\text{Sobel}_y|)$ | Micro-fiber orientation |
| **F11** | Allostatic Stress | Top 90th percentile of CAM | Primary hotspots of pathological stress |
| **F12** | Background Mask | $\text{CAM} > 0.2$ | Region of interest extraction |

*(Where $n(x)$ represents min-max normalization to the $[0,1]$ range.)*

---

## 🧠 Methods: Score-CAM vs. Grad-CAM

This repository supports two visual attribution methods:
1. **Score-CAM (Gradient-Free)**: Recommended for critical diagnostics. It uses model predictions as weights for activation maps instead of gradients, eliminating gradient saturation noise.
2. **Grad-CAM (Gradient-Based)**: Lightweight and fast, ideal for quick screening.

---

## 📄 Automated Clinical Report Generation

The visualizer includes an engine that parses the 12 extracted feature vectors to construct a clinical narrative:
```text
NVST CLINICAL DEEP INFERENCE REPORT | ID: clin_0001
============================================================
1. VASCULAR INTEGRITY ANALYSIS:
   [!] HIGH CALCIFICATION RISK detected along vessel walls.
   [!] SIGNIFICANT TORTUOSITY identified. Hemodynamic stress likely.

2. ALLOSTATIC LOAD STATUS:
   [CRITICAL] Allostatic Stress Hotspots detected (Peak: 0.94).
   Immediate investigation of local tissue scaling violation recommended.
```

---

## 📁 Repository Structure

```
.
├── LICENSE
├── README.md
├── requirements.txt
├── NVST_Pure_ScoreCAM_Analytics.ipynb
└── NVST_Visualizer_GradCAM_Analytics.ipynb
```

---

## 🛠️ Installation & Setup

Install interpretability and standard libraries:
```bash
pip install -r requirements.txt
```

### Dataset Structure
The scripts expect a folder structure containing target images:
```
.
└── IMAGES/
    ├── clin_0001_L.tiff
    └── ...
```

---

## 🚀 Usage

Open the respective notebooks to execute the visualization pipelines:
- **`NVST_Pure_ScoreCAM_Analytics.ipynb`**: Run Score-CAM processing, calculate coverage ratios, compute hotspot centroids, and generate clinical reports.
- **`NVST_Visualizer_GradCAM_Analytics.ipynb`**: Generate standard 12-channel composite visual grids and overlays.

---

## ⚖️ License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
