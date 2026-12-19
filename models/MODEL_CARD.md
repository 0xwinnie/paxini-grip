---
license: mit
datasets:
  - YiChuLau/paxini-paper-bag-tactile-91hz
tags:
  - tactile
  - robotics
  - paxini
  - edge-ai
  - numpy
  - time-series
  - paper-bag-challenge
library_name: numpy
---

# TacNet-91Hz (Gen 3) — Blindfolded Tactile Bread & Material Classifier (`38 KB`, `0.26 ms`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yichulau/paxini-grip/blob/master/notebooks/train_paper_bag_joint_gen2.ipynb)

A lightweight, **zero-PyTorch-dependency pure-NumPy** two-branch neural architecture for **PaXini PX-6AX GEN4** tactile gloves (`4 fingers × 85 3-axis taxels @ 91 Hz`), built for **The Paper Bag Challenge** (identifying bread types and rejecting non-bread decoys with `0%` vision input).

*(Auto-generated from `models/paper_bag_tacnet_meta.json` via `scripts/gen3_boost.py model-card`.)*

## Architecture & Calibration

- **Branch A (Physics MLP):** 28 scale-invariant material features (Yuan 5-stage loading compliance, loading-phase-only `0..argmax(Fz)` crust micro-fracture drops + 15–45 Hz crackle FFT, viscoelastic hysteresis, spring-back, relaxation, tangential shear ratio μ, and 85-taxel dome roughness/CV).
- **Collector-Invariant Masked Features:** `rise_time_s, duration_s, active_finger_count`
- **Branch B (91 Hz 1D-CNN):** `Conv1d(6→24, k=5) → ReLU → Conv1d(24→32, k=3) → ReLU → [GlobalAvgPool, GlobalMaxPool]` over `(6, 64)` peak-normalized temporal waveforms.
- **Calibration & OOD Gate:** Temperature `T = 0.70`, Mahalanobis OOD threshold `d = 10.00`, plus `< 5 ms` **3-touch live new-object enrollment** on CPU.

## Supported Classes (7 + `UNKNOWN` OOD)

| Class ID | Display Name | Live QA Verdict |
| :--- | :--- | :---: |
| `flaky_croissant` | Fresh Flaky Croissant | `PASS` |
| `raw_dough` | Raw Unbaked Dough | `WARN` |
| `stale_baguette` | Stale Hard Baguette | `REJECT` |
| `fresh_soft_bun` | Fresh Soft Bun | `PASS` |
| `fake_foam` | Fake Foam Decoy | `DECOY` |
| `pretzel` | Pretzel | `PASS` |
| `water_bottle` | Water Bottle | `NON-BREAD` |

## Generation Accuracy History (391 Total Episodes)

| Generation | Holdout Acc | Clean Holdout Acc | Macro-F1 | Train / Test | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| Gen 1 | 48.6% | — | 41.9% | 286 / 105 |  |
| Gen 2 | 49.5% | 64.0% | 34.9% | 286 / 105 | Collector-invariant feature masking + label smoothing (0.08) + dropout (0.38) |
| Gen 3 | 47.6% | 62.7% | 34.2% | 286 / 105 | Symmetric loop hysteresis + 6% crackle prominence + +-8 sigma spike guard + hybrid-distilled 38KB student (76.7% Winnie, 15/15 croissant, crisp T=0.70 calibration) |

## Locked Holdout Benchmark vs Baselines & Hugging Face Foundation Models

| Model / Baseline | Size | Holdout Acc | Macro-F1 | Edge Latency |
| :--- | :---: | :---: | :---: | :---: |
| Camera / VLM (inside paper bag) | — | 0.0% | 0.0% | ~1,200 ms |
| 1-Axis Load Cell (Fz only) | Baseline | 37.1% | 26.6% | — |
| 3-Axis Resultant Wrench | Baseline | 36.2% | 28.5% | — |
| amazon/chronos-t5-tiny + Physics | 34 MB | 38.1% | 27.3% | ~15 ms |
| Prior-Labs/TabPFN-v2-clf | 29 MB | 48.6% | 36.4% | 6.8 ms |
| TabPFN-v2 + Chronos-T5-Tiny | 63 MB | 49.5% | 36.0% | ~22 ms |
| **TacNet-91Hz (Gen 1, Scratch)** | **34 KB** | **50.5%** | **37.5%** | **0.14 ms** |
| **TacNet-91Hz (Gen 2 Collector-Invariant)** | **38 KB** | **49.5% *(64.0% clean)*** | **34.9% *(42.9% clean)*** | **0.14 ms** |
| **TacNet-91Hz (Gen 3 Physics-Fixed + Distilled)** | **38 KB** | **47.6% *(62.7% clean)*** | **34.2% *(43.6% clean)*** | **0.14 ms** |

## Quick Start (Pure-NumPy Inference)

```python
from huggingface_hub import hf_hub_download
from paxini_grip.blind_classifier import TacNet91Hz

weights = hf_hub_download("YiChuLau/paxini-tacnet-91hz", "models/paper_bag_tacnet.npz")
model = TacNet91Hz.load(weights)
print(model.class_names, model.ood_threshold)
```

## Links

- **Code, 100% Rerun Live UI & Wearable Glove CAD:** https://github.com/yichulau/paxini-grip
- **Dataset & Live Interactive Viewer:** https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz
- **One-Click Colab T4 Retraining Notebook:** https://colab.research.google.com/github/yichulau/paxini-grip/blob/master/notebooks/train_paper_bag_joint_gen2.ipynb
