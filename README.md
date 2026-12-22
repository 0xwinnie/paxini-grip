# paxini-grip — The Paper Bag Challenge (Blindfolded Tactile Bread & Material AI)

> **Tape over the camera. Reach into an opaque paper bakery bag wearing a 4-finger PaXini GEN4 tactile glove (`340` 3-axis taxels @ `91 Hz`). One 1.5-second squeeze identifies *what type of bread* you're holding — or catches a *non-bread decoy* — in `0.26 ms` with `0%` vision input.**

Built for **real PaXini PX-6AX GEN4** multidimensional fingertips, visualized **100% in Rerun (`rerun-sdk`)**, and powered by a **Two-Tier Recursive `TacNet-91Hz`** model that gets smarter on every confirmed press and can learn a brand-new mystery object live in **3 touches**.

- **Hugging Face Model & Card:** [`YiChuLau/paxini-tacnet-91hz`](https://huggingface.co/YiChuLau/paxini-tacnet-91hz) ([models/MODEL_CARD.md](models/MODEL_CARD.md) · `38 KB` Gen-3 physics-fixed & distilled NumPy weights + full HF benchmark)
- **Hugging Face Dataset & Live Viewer:** [`YiChuLau/paxini-paper-bag-tactile-91hz`](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz) (`391` real multi-collector 91 Hz GEN4 episodes across 7 classes)
- **Colab T4 Trainer (Public Auto-Fetch):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yichulau/paxini-grip/blob/master/notebooks/train_paper_bag_joint_gen2.ipynb)

---

## For Judges: Test Everything in 2 Minutes (No Glove Needed!)

| What You Want to Verify | 1-Click / 1-Command Action |
| :--- | :--- |
| **Browse the 391 real episodes live** *(no install)* | Open the interactive [Hugging Face Dataset Viewer](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz) |
| **Reproduce full GPU training + TabPFN-v2 / Chronos benchmark** | Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yichulau/paxini-grip/blob/master/notebooks/train_paper_bag_joint_gen2.ipynb) → **Runtime → Run all** *(auto-pulls public HF dataset, no Drive access needed)* |
| **Verify exact holdout accuracy & `0.14 ms` CPU latency locally** | `.venv/bin/python scripts/gen3_boost.py eval` *(auto-downloads public `391`-ep HF zip)* |
| **Watch real 91 Hz 340-taxel 3D fingertip domes in Rerun** | `.venv/bin/python scripts/gen3_boost.py replay` *(auto-downloads + opens Rerun)* |
| **Run all 179 repo policy, parity & unit tests** | `.venv/bin/python scripts/verify_repo.py` |

---

## Live Demo Highlight: Open-Air Soft Bread QA (2-Finger Pinch + Gemini VLM — 12 / 12 Frozen Eval)

Using **2 opposing PaXini GEN4 fingertips** (Thumb + Index, `170` 3-axis taxels @ `91 Hz` — matching an industrial 2-finger parallel robot gripper) paired with **Gemini Flash-Lite VLM (`--camera 0`)** in Rerun:

| Live Frozen Benchmark (`--mode eval --reset-online`) | Trials | Accuracy | Avg Confidence | Key 85-Taxel Physics |
| :--- | :---: | :---: | :---: | :--- |
| **`fresh_soft_bread` (`PASS`)** | **6 / 6** | **100.0%** | **85.7%** *(75–95%)* | `comp = 29–55 mm²/N`, `kPa/N = 120–158` |
| **`non_bread` (`REJECT`)** | **6 / 6** | **100.0%** | **82.4%** *(60–91%)* | `comp = 2.5–3.9 mm²/N`, `kPa/N = 219–296` *(incl. soft decoys caught via `kPa/N` + `+vlm_guard`)* |
| **Total (Frozen, 0 Online Drift)** | **12 / 12** | **100.0% (Macro-F1: 100%)** | **+66.4 pp margin** | **0** false positives · **0** false negatives · **0** 1-finger idle taps |

- **Model (`29.4 KB`, `0.15 ms` CPU):** [models/soft_bread_tacnet.npz](models/soft_bread_tacnet.npz) trained on 72 opposing-pinch episodes (`89.6%` strict 3-touch unseen-specimen CV via [scripts/train_soft_bread_binary.py](scripts/train_soft_bread_binary.py)).
- **Tactile Decoy Override (`🚨 CAMERA FOOLED`):** Open-air `--camera 0` fuses Gemini Flash-Lite + PaXini GEN4, while strong PaXini non-bread/decoy readings (`>= 62%`) automatically override a fooled camera.
- **Opposing-Pinch Guard (`--pinch`):** Requires both fingertips in contact so accidental 1-finger taps never trigger false verdicts.

**Run the live Open-Air Soft Bread QA demo (2-touch consensus + Gemini VLM + Rerun):**
```bash
# Live Learning Mode (adapts on feedback)
.venv/bin/paxini-grip challenge \
  --model models/soft_bread_tacnet.npz \
  --online-state models/soft_bread_online_state.npz \
  --camera 0 --pinch --votes 2 --mode learn --calibrate --audio --spawn

# Frozen Evaluation Mode (reproduces objective Accuracy / Macro-F1 scoreboard)
.venv/bin/paxini-grip challenge \
  --model models/soft_bread_tacnet.npz \
  --online-state models/soft_bread_online_state.npz \
  --reset-online --camera 0 --pinch --votes 2 --mode eval --calibrate --audio --spawn

# 3D Soft Bread Digital Twin + Golden Freshness Band + Calibrated Non-Bread Gate
.venv/bin/paxini-grip map --camera 0 --pinch --calibrate --audio --spawn
```

---

## Why The Paper Bag Challenge?

Cameras and VLMs dominate 2026 demos, yet **vision is blind to internal material physics**:
- Inside an opaque paper bag, a camera sees **0%**.
- Even uncovered, visually similar items (a realistic foam decoy, a stale crust, underbaked raw dough, or a pretzel misread as dough) fool optical classifiers.
- A cheap \$5 1-axis load cell only measures scalar push force (`Fz`) — it confuses a soft bun, raw dough, and a kitchen sponge.

A **4-finger × 85-taxel 3-axis PaXini GEN4 array (`340` taxels @ `91 Hz`)** measures what a master baker's hands actually feel:
1. **Scale-Invariant Compliance (`mm²/N`) & Yuan 5-Stage Loading Stiffness** — contact patch area growth per Newton across `20/40/60/80/100%` load (works identically on gentle or firm squeezes).
2. **91 Hz Loading-Phase Crust Micro-Fractures (`0..argmax(Fz)`) & 15–45 Hz Crackle FFT** — catches microscopic flaky croissant crackle strictly during compression (never on release).
3. **3-Axis Tangential Shear Ratio ($\mu = F_{xy}/F_z$) & Stick-Slip Reversals** — separates tacky raw dough and lye pretzel crusts from dry foam or smooth bottles.
4. **Viscoelastic Hysteresis, Spring-Back & Relaxation** — separates airy elastic crumb from plastic raw dough and synthetic foam snap-back.
5. **85-Taxel Spatial Roughness & CV** — resolves fine dome pressure texture and multi-finger load balance across each fingertip.

---

## System Architecture

```mermaid
flowchart LR
    G4["4-Finger PaXini GEN4 Glove\n340 3-Axis Taxels @ 91 Hz\n(0x17 Resilient Streaming)"]
    GUARD["AutoTare + Contact Hysteresis\n& Bag-Entry Guard\n(Ignores Bag-Wall Brushes)"]
    EXT["Deterministic Extractor\n28 Scale-Invariant Physics\n+ (6, 64) 91 Hz Waveforms"]
    MODEL["Pure-NumPy TacNet-91Hz\n34 KB · 0.26 ms CPU\nTemp Calibration + Mahalanobis OOD"]
    TIER1["Tier-1 Online Adapter (<5 ms)\nEnter=Confirm · 1-7=Correct (2x)\nn=3-Touch New Object · u=Undo"]
    UI["100% Rerun 6-Panel UI\nCAMERA BLIND Banner · 3D Domes\nProbabilities · macOS Voice Reveal"]
    TIER2["Tier-2 Colab T4 Retrain\nexport-colab (SHA-256 Dedup +\nLocked sample_id Split -> Gen N+1)"]

    G4 --> GUARD --> EXT --> MODEL --> TIER1 --> UI
    TIER1 -->|"GOLD / SILVER .npz"| TIER2
    TIER2 -->|"34 KB .npz (<1e-5 Parity)"| MODEL
```

---

## What It Detects (Bread Types, Non-Bread Decoys & Unknown Objects)

The current **Gen-3 Physics-Fixed & Hybrid-Distilled `TacNet-91Hz`** model ([models/paper_bag_tacnet.npz](models/paper_bag_tacnet.npz), `38 KB`) is trained on **391 real multi-collector GEN4 episodes** across **7 classes** + open-set OOD rejection (`76.7%` Winnie unseen-specimen holdout with **`15/15` flaky croissant**, `62.7%` clean holdout, `0.14 ms` CPU latency):

| Class | Category | Key Tactile Signature | Live Verdict |
| :--- | :--- | :--- | :---: |
| **`flaky_croissant`** | Bread | High compliance + **91 Hz loading-phase crust crackle drops** + plastic layer collapse | `PASS` |
| **`raw_dough`** | Bread (Unbaked) | Soft compliance + zero crackle + **high shear stickiness ($\mu$)** + low spring-back | `WARN` |
| **`stale_baguette`** | Bread (Stale) | **Ultra-low compliance**, high `kPa/N`, rigid crust, zero airy rebound | `REJECT` |
| **`fresh_soft_bun`** | Bread | Very high compliance + zero crackle + **high elastic spring-back** | `PASS` |
| **`pretzel`** | Bread | Medium compliance + **elevated lye-crust tangential shear ($\mu$)** + chewy bounce | `PASS` |
| **`fake_foam`** | **Non-Bread Decoy** | Soft force-wise, but synthetic snap-back, distinct dome roughness & zero crackle | `DECOY` |
| **`water_bottle`** | **Non-Bread Decoy** | Rigid smooth cylindrical wall, ultra-low shear & compliance | `NON-BREAD` |
| **`UNKNOWN (OOD)`** | **Open-Set Gate** | High Mahalanobis distance in 32-dim embedding space (`d > 9.12`) → *press `n` to learn in 3 touches!* | `UNKNOWN` |

---

## Real Benchmark Results (391 Episodes · 105-Episode Locked Cross-Collector Holdout)

Evaluated apples-to-apples on unseen physical specimens across **two independent collectors & gloves** (see [models/hf_benchmark_summary.json](models/hf_benchmark_summary.json) and [models/paper_bag_tacnet_meta.json](models/paper_bag_tacnet_meta.json)):

| Model | Type / Size | Locked Holdout Acc | Macro-F1 | Edge Latency |
| :--- | :--- | :---: | :---: | :---: |
| Camera / Gemini VLM *(inside bag)* | Vision-only | **0.0%** *(blind)* | 0.0% | ~1,200 ms |
| 1-Axis Load Cell (`Fz` peak/rise only) | Baseline | 37.1% | 26.6% | — |
| 3-Axis Resultant Wrench *(no 85-taxel map)* | Baseline | 36.2% | 28.5% | — |
| `amazon/chronos-t5-tiny` + Physics | Hugging Face TSFM (`34 MB`) | 38.1% | 27.3% | ~15 ms |
| ExtraTrees (28 Physics Features) | scikit-learn | 41.0% | 28.1% | ~3 ms |
| `Prior-Labs/TabPFN-v2-clf` | Hugging Face Tabular FM (`29 MB`) | 48.6% | 36.4% | 6.8 ms |
| `TabPFN-v2` + `Chronos-T5-Tiny` | Hugging Face Fusion (`63 MB`) | 49.5% | 36.0% | ~22 ms |
| **`TacNet-91Hz` (Ours, Gen 1)** | **Pure NumPy (`34 KB`)** | **50.5%** | **37.5%** | **0.26 ms** |
| **`TacNet-91Hz` (Ours, Gen 2 Collector-Invariant)** | **Pure NumPy (`34 KB`)** | **49.5% *(64.0% clean)*** | **34.9% *(42.9% clean)*** | **0.26 ms** |

> *Gen 2 masks collector-timing shortcuts (`rise_time_s`, `duration_s`, `active_finger_count`) + adds label smoothing (`0.08`), cutting validation loss from `3.15 → 1.77` (`1.20` on clean 4-finger episodes), raising `fake_foam` decoy recall from `47% → 70%` (`91%` precision), and hitting **`64.0%`** once an older dead-finger specimen (`pretzel_A`) is excluded.*

---

## Two-Tier Recursive Learning ("Every Squeeze Makes It Smarter")

To improve continuously **without model collapse or label drift**, every touch passes an explicit trust gate:
- **`GOLD` (`1.0×` confirm / `2.0×` human correction):** 1-key confirmation on stage (`Enter`/`y` or `1`–`7`) or labeled `collect-bag` capture.
- **`SILVER` (`0.7×` cross-modal teacher):** When the camera is uncovered and Gemini VLM agrees with a high-confidence tactile call.
- **`UNVERIFIED` (zero weight drift):** Logged for inspection only — never mutates weights.

1. **Tier 1 — Instant On-Device Adaptation (`< 5 ms`, pure NumPy):**
   - Blends `60%` `TacNet-91Hz` backbone + `40%` online prototype & regularized Ridge head.
   - **Live 3-Touch Enrollment (`n`):** Hand it a brand-new object never seen in training → squeeze 3 times → drop it back in the paper bag → recognized blindfolded immediately!
   - **Instant Rollback (`u`):** Undoes the last online update cleanly.
2. **Tier 2 — Deep Backbone Retraining (`Gen 1 → Gen 2 → Gen 3` on Colab T4):**
   - `paxini-grip export-colab` merges historical + live verified datasets, deduplicates by SHA-256, keeps a locked `sample_id` benchmark split, and assigns `2×` sample weight to human corrections.
   - Colab enforces a **No-Regression Gate** and **`< 1e-5` PyTorch-to-NumPy parity check** before exporting the next `34 KB` `.npz`.

---

## Quick Start

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run The Paper Bag Challenge Live (Real Hardware + 100% Rerun)
Tape over your webcam (or omit `--camera`) so vision is at `0%`, hold your gloved hand open in the air for 2 seconds during `--calibrate`, then reach into the paper bag:
```bash
paxini-grip challenge --calibrate --camera 0 --audio
```
**Live 1-Key Controls in Terminal:**
- `Enter` / `y` — Confirm prediction (`GOLD`, `1×`, updates Tier-1 online model + saves `.npz`)
- `1`–`9` — Correct label (`GOLD`, `2×` hard-example weight, adapts in `< 5 ms`)
- `n` — **3-Touch Live Enrollment** of a brand-new mystery object
- `u` — Undo last online update
- `q` — Save online state & exit cleanly

### 3. Collect New Labeled Training Data (Open-Air + Optional Webcam Keyframes)
```bash
# Collect 15 opposing-pinch squeezes per specimen (varies grip & force ~2-6 N)
paxini-grip collect --label fresh_soft_bread --sample-id soft_bread_B --target 15 --pinch --calibrate --camera 0 --audio
paxini-grip collect --label non_bread --sample-id non_bread_soft --target 15 --pinch --calibrate --camera 0 --audio
```
*(Pass `--label auto --camera 0` for hands-free Gemini VLM auto-labeling during collection; `collect-bag` remains supported as an alias.)*

### 4. Export & Train on Google Colab T4 GPU (`Gen N → Gen N+1`)
```bash
paxini-grip export-colab \
  --datasets data/datasets/paper_bag_v1 data/datasets/paper_bag_live \
  --benchmark-split data/exports/paper_bag_split.json \
  --out paper_bag_gen_next.zip
```
Run **[notebooks/train_paper_bag_joint_gen2.ipynb](notebooks/train_paper_bag_joint_gen2.ipynb)** (or [notebooks/train_paper_bag_tacnet.ipynb](notebooks/train_paper_bag_tacnet.ipynb)) on Google Colab T4 GPU, then drop the exported `paper_bag_tacnet.npz` + `paper_bag_tacnet_meta.json` into `models/`.

> **Why use Google Colab T4 GPU when `TacNet-91Hz` is only `38 KB` at inference?**
> 1. **Most cost-effective training setup for a rapid demo:** Because this is a live hardware demo and prototype, Colab T4 gives us on-demand CUDA training for pennies per generation (no dedicated GPU workstation or cloud cluster needed), while keeping the exact same PyTorch export pipeline ready to scale to production bakery fleets later.
> 2. **Zero PyTorch/CUDA bloat on the edge laptop:** Live inference runs in **pure NumPy (`0.26 ms` CPU)** with `rerun-sdk` + `paxini-sdk` so the stage laptop stays lightweight, offline-capable, and free of 2 GB PyTorch installs or thermal throttling during 91 Hz streaming.
> 3. **GPU-backed foundation-model benchmarking & augmentation sweeps:** Tier-2 training runs collector-invariant augmentation sweeps (time-warp, finger-dropout, amplitude jitter), temperature scaling, and Mahalanobis OOD calibration — **plus** head-to-head CUDA benchmarks against Hugging Face `Prior-Labs/TabPFN-v2-clf` and `amazon/chronos-t5-tiny` on the exact same locked holdout split.
> 4. **Reproducible multi-collector collaboration & clean Two-Tier split:** Multiple teammates upload their glove captures to one shared bundle and run the identical pinned Colab notebook, exporting bit-verified (`< 1e-5` PyTorch↔NumPy parity) `.npz` weights + an auditable Model Card JSON (`Gen-1 → Gen-2 → Gen-3`) — while **Tier-1** adapts live on-laptop in `< 5 ms` with zero internet needed on stage.

### 5. Replay Recorded 91 Hz Episodes in Rerun (No Glove Required)
```bash
paxini-grip replay-dataset data/datasets/pretzel_vs_fake --spawn
```

### 6. Gen-4 Active Tactile Exploration (Multi-Point + Surface Slide + 4-Finger Validation)
Collect structured multi-region + surface-slide explorations (grouped under `sample_id` + `exploration_id`, preserving individual `.npz` touches and 4-finger spatial/timing kinematics), run the active exploration Blind Challenge in **Learning** or **Frozen Evaluation** mode, and compare 2-finger vs 4-finger performance (Experiments A–E):
```bash
# 1. Guided object-level collection (e.g., baguette, toast, croissant, pretzel)
paxini-grip collect-explore \
  --label croissant --sample-id croissant_C --explorations 5 \
  --operator-id yc --calibrate --audio --spawn

# 2. Active Exploration Blind Challenge — Learning Mode (adapts across entire exploration)
paxini-grip challenge --explore --mode learn --blind --calibrate --audio --spawn

# 3. Active Exploration Blind Challenge — Frozen Evaluation Mode (zero weight drift + live Accuracy/Macro-F1)
paxini-grip challenge --explore --mode eval --blind --calibrate --audio --spawn

# 4. Run 2-Finger vs 4-Finger & Active Exploration Validation Matrix (Experiments A-E)
.venv/bin/python scripts/eval_gen4_matrix.py
```

### 7. Gen-3 Boost & Offline Holdout Evaluation
```bash
# Audit thin-class gaps (stale_baguette, water_bottle, pretzel)
.venv/bin/python scripts/gen3_boost.py plan

# Run guided 3-item hardware boost (~5-10 min on PaXini GEN4 glove)
.venv/bin/python scripts/gen3_boost.py collect --out data/datasets/paper_bag_gen3 --calibrate --audio

# Evaluate models/paper_bag_tacnet.npz offline accuracy & latency (auto-downloads public HF bundle!)
.venv/bin/python scripts/gen3_boost.py eval

# Replay real 91 Hz 340-taxel 3D domes in Rerun without a glove (auto-downloads public HF bundle!)
.venv/bin/python scripts/gen3_boost.py replay

# Auto-generate (and optionally --push) the Hugging Face Model Card from paper_bag_tacnet_meta.json
.venv/bin/python scripts/gen3_boost.py model-card --out models/MODEL_CARD.md
```

### 7. Mandatory Repo Policy & Test Verification
```bash
.venv/bin/python scripts/verify_repo.py
```
Enforces the **100% Rerun-only visualization policy** (zero Streamlit/Gradio/Plotly/Matplotlib in `paxini_grip/`), **no mock mode in live Rerun runners**, single GEN4 stream gateway & contact detector invariants, notebook AST/weight-key/secret linting, dynamic CLI `--help` checks across all 26 subcommands, and the full `pytest` suite (`172` tests).

---

## Wearable Glove Hardware & 3D-Printable PAXINI-DexUMI Exoskeleton

Beyond software and `TacNet-91Hz`, this repository includes the complete **wearable glove mechanical design** — from the rapid nitrile/Velcro prototype used for initial data capture to a custom **3D-printable PAXINI-DexUMI wearable exoskeleton** engineered specifically around real **PaXini PX-6AX GEN4** dimensions.

| Concept & Ergonomic Layout | Studio Render of Exported Watertight STLs |
| :---: | :---: |
| ![PAXINI-DexUMI Wearable Glove Design](docs/paxini_dexumi_design.jpg) | ![PAXINI-DexUMI 3D-Printable STL Preview](cad/paxini_dexumi/dexumi_stl_preview.png) |

### Key Mechanical Design Decisions
1. **Dorsal Hub Relocation (`40.5 × 40.5 × 10.5 mm`):** Moves the PaXini USB-C High-Speed Communication Board **off the palm** onto the back of the hand so the palm stays unobstructed when reaching deep into an opaque paper bag.
2. **Rigid GEN4 Fingertip Caps (`15 × 20 mm` housing):** Locks all 4 **PaXini GEN4 `DP-S2015-Elite`** fingertip modules onto `Thumb`, `Index`, `Middle`, and `Ring`/`Little` pads without sliding, eliminating the phantom zero-area Velcro strap pre-load that causes drift on soft fabric gloves.
3. **Articulated Anti-Drift Dorsal Linkages (`M3` pin pivots + internal FPC channel):** Guides each fragile FPC ribbon along the dorsal side of the finger with knuckle relief loops — directly preventing cable-pinch `25.5 N` saturation and `0x17` board warnings.
4. **Integrated Dorsal ArUco Tag Recesses (`16.4 × 16.4 mm`):** Rigidly indexes printable fingertip pose tags ([docs/aruco_fingertip_tags_300dpi.png](docs/aruco_fingertip_tags_300dpi.png)) for optional training-time 3D pose supervision while keeping live Paper Bag Challenge inference 100% vision-free.
5. **35° Wrist Ego-UMI Camera Dock (`1/4"-20` slot):** Optional angled mount for a 1080p wrist camera during dataset collection (`collect-bag --camera 0`).

### 3D-Printable CAD Parts (`cad/paxini_dexumi/`)

All 7 watertight binary STLs (`1 BU = 1 mm`) are ready for FDM/SLA slicing and parametrically generated by [scripts/build_dexumi_stl.py](scripts/build_dexumi_stl.py):

| STL File | Component | Key Fit & Function |
| :--- | :--- | :--- |
| [`01_dorsal_paxini_hub.stl`](cad/paxini_dexumi/01_dorsal_paxini_hub.stl) | Dorsal PaXini Adapter Hub | Houses the `40.5 × 40.5 × 10.5 mm` GEN4 USB-C board on the back of the hand |
| [`02_dorsal_link_finger.stl`](cad/paxini_dexumi/02_dorsal_link_finger.stl) | Finger Dorsal Linkage (×3) | Articulated `M3` pivot linkage with enclosed dorsal FPC ribbon channel |
| [`02b_dorsal_link_thumb.stl`](cad/paxini_dexumi/02b_dorsal_link_thumb.stl) | Thumb Dorsal Linkage | Opposable-angle dorsal linkage tailored for thumb flexion |
| [`03_fingertip_cap_finger.stl`](cad/paxini_dexumi/03_fingertip_cap_finger.stl) | Finger GEN4 Tip Cap (×3) | Snug `15 × 20 mm` GEN4 pocket + dorsal `16.4 × 16.4 mm` ArUco recess |
| [`03b_fingertip_cap_thumb.stl`](cad/paxini_dexumi/03b_fingertip_cap_thumb.stl) | Thumb GEN4 Tip Cap | Contoured thumb pad saddle + dorsal ArUco tag frame |
| [`04_ego_umi_wrist_camera_mount.stl`](cad/paxini_dexumi/04_ego_umi_wrist_camera_mount.stl) | Wrist Ego-UMI Camera Dock | 35° downward-angled `1/4"-20` mount for training-time RGB capture |
| [`05_dexumi_full_assembly.stl`](cad/paxini_dexumi/05_dexumi_full_assembly.stl) | Complete Assembled Reference | Full-glove CAD assembly for fit & clearance inspection |

Regenerate all STLs and the EEVEE studio render from scratch with Blender:
```bash
/Applications/Blender.app/Contents/MacOS/Blender --background --python scripts/build_dexumi_stl.py
```

- **Quick-Build Fabric Glove & BOM:** [docs/glove_blueprint.jpg](docs/glove_blueprint.jpg), [docs/glove_design.md](docs/glove_design.md), and [hardware/glove_parts.md](hardware/glove_parts.md)
- **Printable Fingertip ArUco Tags (300 DPI):** [docs/aruco_fingertip_tags_300dpi.png](docs/aruco_fingertip_tags_300dpi.png)
- **Benchtop Press-Rig 3D CAD (OpenSCAD / GLB / STL):** [hardware/final_3d/README.md](hardware/final_3d/README.md)

---

## Verified Hardware Setup

- **Tactile Sensor:** PaXini **PX-6AX GEN4** High-Speed Communication Board (`Paxini__Adapter`, USB CDC-ACM `28E9:018A`, firmware `ADAPTER_FW02.40`), macOS `/dev/cu.usbmodem*`, `921600` baud, `~91 Hz` auto-push, 2–4 fingertips × **85 3-axis distributed taxels** (`PXSR-STDDP03E`).
- **Fault Resilience:** `stream_auto_push_resilient()` in [paxini_grip/sensor.py](paxini_grip/sensor.py) automatically recovers from single-fingertip `0x17` health warnings and masks any loose/pinched FPC pegged at `25.5 N` saturation so healthy fingers keep streaming cleanly.
- **USB-C Cable Rule:** Never use 5A e-marked PD charging-only cables (e.g., Hynetek `0x2E99`); use a verified USB data cable. If a board stalls with `buffered 0 bytes`, unplug & replug USB for 2 seconds to power-cycle the MCU.
- **Stage Runbook:** See [docs/paper_bag_challenge_guide.md](docs/paper_bag_challenge_guide.md).

---

## Repository Layout

```text
paxini-grip/
├── paxini_grip/
│   ├── blind_classifier.py     # TacNet-91Hz (pure NumPy), 28-phys + (6,64) extractor, Bag Guard, Tier-1/2 recursive learning
│   ├── challenge_runner.py     # 100% Rerun Paper Bag Challenge UI, collect-bag, covered-camera detector & macOS voice reveal
│   ├── tactile_mapper.py       # Multi-board GEN4 resilient streaming, 3D column-carving voxel mapper & live Rerun QA
│   ├── voxel_map.py            # AutoTareTracker, Open-Set Bread Gate, scale-invariant tactile physics
│   ├── rerun_ui.py             # 100% Rerun 3D 85-taxel dome mesh & shear arrow renderer
│   ├── dataset_recorder.py     # 91 Hz lossless .npz + RGB keyframe + manifest exporter
│   ├── vision_vlm.py           # Optional Gemini VLM teacher + 30 fps local tracker + ArUco fingertip pose
│   ├── sensor.py, boards.py    # PaXini GEN4/GEN3 USB drivers, quiesce/retry & 0x17 resilient auto-push
│   ├── bakery_qa.py, features.py # Loading-phase crust crackle, AACC/TPA & Avrami 72h staling analytics
│   └── cli.py                  # `paxini-grip` CLI (`challenge`, `collect-bag`, `export-colab`, `map`, `viewer`, `replay-dataset`, ...)
├── notebooks/
│   ├── train_paper_bag_joint_gen2.ipynb  # 391-ep 7-class joint trainer + HF TabPFN-v2 / Chronos benchmark + parity export
│   └── train_paper_bag_tacnet.ipynb      # Single-bundle Colab T4 GPU trainer + RGB keyframe gallery
├── models/
│   ├── MODEL_CARD.md                     # Auto-generated Hugging Face Model Card (synced to YiChuLau/paxini-tacnet-91hz)
│   ├── paper_bag_tacnet.npz              # Trained Gen-2 7-class collector-invariant pure-NumPy weights (38 KB)
│   ├── paper_bag_tacnet_meta.json        # Class map, spoken templates, accuracy history & ablation metrics
│   └── hf_benchmark_summary.json         # TacNet-91Hz vs Hugging Face TabPFN-v2 & Amazon Chronos benchmark
├── docs/
│   └── paper_bag_challenge_guide.md      # 20-min collection guide, Gen 1->2->3 loop & 90-second stage choreography
├── scripts/
│   ├── gen3_boost.py                     # Guided 3-item Gen-3 hardware boost, Colab zip packager & offline evaluator
│   ├── build_dexumi_stl.py               # Blender parametric CAD builder for 3D-printable PAXINI-DexUMI glove mounts
│   └── verify_repo.py                    # Mandatory Rerun-only policy linter, invariants, syntax/CLI check & pytest gate
├── cad/paxini_dexumi/                    # 3D-printable STLs + EEVEE preview for dorsal hub, linkages & fingertip caps
├── tests/
│   ├── test_blind_classifier.py          # 22 unit/integration tests for TacNet-91Hz, OOD, Tier-1/2 & notebook parity
│   ├── test_collect_release.py           # Contact onset/hold hysteresis & no-tare regression tests
│   └── test_*.py                         # Full SDK, press-rig, bakery QA & repo policy test suite (172 tests)
└── firmware/, hardware/, resources/      # Legacy Arduino/ESP32 press-rig firmware, schematics & bakery science references
```

---

## License
MIT — see [LICENSE](LICENSE).
