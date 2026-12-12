---
name: visuo-tactile-research
description: >-
  Distilled research playbook from 8 foundational visuo-tactile robotics arXiv papers
  (Points 1-8: Yuan 1704.03955, NeuralFeels 2312.13469, ReSkin 2111.00071, AnySkin 2409.08276,
  3D-ViTac 2410.24091, Touch-GS 2403.09875, VTacO 2303.14498, FruitTouch 2602.18991).
  Use when designing or improving tactile softness/freshness estimation, visuo-tactile 3D
  reconstruction, hand-occlusion handling, multi-finger calibration, fingertip pose tracking,
  or citing robotics literature for paxini-grip.
---

# Visuo-Tactile Robotics Research Playbook (Points 1–8)

This skill distills **8 foundational arXiv publications** directly relevant to building 3-axis distributed tactile fingertip + camera systems for deformable food/bread QA (`paxini-grip`). Every point links the paper's verified core mechanism, experimental benchmark, failure mode, and concrete application to this codebase.

---

## Point 1 — Shape- & Speed-Independent Softness Estimation
- **Paper:** *Shape-Independent Hardness Estimation Using Deep Learning and a GelSight Tactile Sensor* — W. Yuan, C. Zhu, A. Owens, M. A. Srinivasan, E. H. Adelson (MIT, ICRA) · [arXiv:1704.03955](https://arxiv.org/abs/1704.03955)
- **Core Insight:** Humans estimate hardness **cutaneously** (how contact area & local deformation evolve as force rises), without needing exact robot displacement or controlled pressing speed.
- **Key Engineering Patterns:**
  1. **Baseline subtraction:** Always subtract the resting unloaded frame/taxel baseline before extracting features.
  2. **Force- & speed-invariant loading window:** Slice a normalized fixed-length sequence strictly during the **loading phase** (`contact_start .. peak_force`), starting only after force crosses a clean threshold. Augment/evaluate across multiple peak cutoffs so light squeezes and firm squeezes yield identical softness estimates.
  3. **Known Failure Mode (Sharp Ridges):** High surface curvature / narrow ridges (e.g., pointy baguette ears or narrow crust edges) cause softness models to **over-estimate hardness** because contact area grows more slowly on sharp geometry.
- **How to apply in `paxini-grip`:**
  - Keep `crackle_drops` and loading curves strictly on `0..argmax(fz)` (`paxini_grip/voxel_map.py`, `paxini_grip/features.py`).
  - Prefer scale-invariant ratios (`compliance = area_mm2 / peak_fz_n`, `springback_pct`, relative crackle thresholds) over raw peak force alone, and watch for edge/ridge contacts on small baguette slices.

---

## Point 2 — Online Visuo-Tactile 3D Perception & Occlusion Robustness
- **Paper:** *Neural Feels with Neural Fields: Visuo-Tactile Perception for In-Hand Manipulation* — S. Suresh, H. Qi, T. Wu, T. Fan et al. (Meta FAIR / CMU, *Science Robotics*) · [arXiv:2312.13469](https://arxiv.org/abs/2312.13469)
- **Core Insight:** **"Touch is vision, albeit local."** Fusing global RGB/RGB-D vision with local multi-finger tactile contacts into a single posed 3D object field breaks the fatal bottleneck of vision-only tracking: **hand/finger occlusion during contact**.
- **Key Engineering Patterns & Benchmarks:**
  1. **Flip the SLAM frame:** Given known camera extrinsics and fingertip poses, optimize the **object's pose & 3D shape** relative to the sensors rather than localizing sensors in a static map.
  2. **Alternating geometry + pose updates:** Separate online 3D surface refinement from real-time pose tracking so neither corrupts the other.
  3. **Verified impact under occlusion:** Achieves `81%` reconstruction F-score, `4.7 mm` pose drift from scratch (`2.3 mm` with shape prior), and up to **`94%` tracking improvement** over vision-only methods under heavy occlusion.
- **How to apply in `paxini-grip`:**
  - Freeze/hold the visual bread bounding box during active finger occlusion (`_touch_active=True` in `paxini_grip/vision_vlm.py`) and use a multi-strike occlusion grace window so reaching hands never clear `has_bread`.
  - Anchor tactile QA pins in **object-relative `(u_norm, v_norm)` coordinates** so stamps track smoothly with handheld moving bread.

---

## Point 3 — 3-Axis Magnetic Elastomer Skins & Drift Adaptation
- **Paper:** *ReSkin: Versatile, Replaceable, Lasting Tactile Skins* — R. Bhirangi, T. Hellebrekers, C. Majidi, A. Gupta (CMU, CoRL) · [arXiv:2111.00071](https://arxiv.org/abs/2111.00071)
- **Core Insight:** Elastomer skins embedded with magnetic microparticles over 3-axis magnetometers measure normal + tangential shear via magnetic flux changes $\Delta B = (\Delta B_x, \Delta B_y, \Delta B_z)$, decoupling replaceable soft contact pads from electronics (same sensing family as Paxini Hall-effect 3-axis taxel arrays).
- **Key Engineering Patterns:**
  1. **Always use differential ($\Delta$) baselines:** Elastomers creep and drift over temperature and time; re-zero resting readings cleanly (`--calibrate`) and filter single-taxel flicker.
  2. **Few-shot / self-supervised recalibration:** Because elastomer response varies across samples and aging, pair a general physics/pretrained model with a fast 20–30 second local calibration step (`paxini-grip calibrate-gate`) to lock onto the exact hardware instance.
- **How to apply in `paxini-grip`:**
  - Always zero GEN4 boards before sessions (`--calibrate`), require multi-taxel contact (`Fz >= 0.35 N` and `>= 3` active taxels) to reject cable-flex/drift noise, and keep `data/bread_gate.json` local to each physical sensor board.

---

## Point 4 — Mechanical Alignment & Zero-Shot Cross-Sensor Transfer
- **Paper:** *AnySkin: Plug-and-Play Skin Sensing for Robotic Touch* — R. Bhirangi, V. Pattabiraman, E. Erciyes, Y. Cao et al. (NYU, 2024) · [arXiv:2409.08276](https://arxiv.org/abs/2409.08276)
- **Core Insight:** **Mechanical alignment dominates sensor consistency** — even a **1 mm lateral offset** between a soft elastomer skin and its sensing PCB introduces MORE signal variance than manufacturing differences between completely separate skins.
- **Key Engineering Patterns & Benchmarks:**
  1. **Self-aligning, repeatable mounts:** Physical alignment guides + uniform post-cure magnetization enable zero-shot transfer of visuo-tactile policies to swapped skins (only `15.6%` avg drop while vastly outperforming cameras-only).
  2. **Pure-tactile slip detection:** Temporal 3-axis `(Fx, Fy, Fz)` sequences cleanly detect slip vs. no-slip across 40 unseen objects of varying weights and surface textures without cameras.
- **How to apply in `paxini-grip`:**
  - When mounting Paxini GEN4 fingertips onto a glove, handheld probe, or press rig, enforce rigid, repeatable fingertip seating — loose tape/velcro shifts shear ratios (`Fxy / Fz`) and corrupts calibration.
  - Monitor tangential shear ratio (`shear_ratio_mu = Fxy / Fz`) as a direct friction/slip/crust-stickiness indicator.

---

## Point 5 — Unified 3D Visuo-Tactile Space & Live Operator Feedback
- **Paper:** *3D-ViTac: Learning Fine-Grained Manipulation with Visuo-Tactile Sensing* — B. Huang, Y. Wang, X. Yang, Y. Luo, Y. Li (Columbia / UIUC / UW, CoRL 2024) · [arXiv:2410.24091](https://arxiv.org/abs/2410.24091)
- **Core Insight:** Instead of processing vision and touch in separate late-fusion black boxes, **project dense multi-finger tactile readings directly into the same 3D coordinate space as the visual geometry**, synchronized in time.
- **Key Engineering Patterns:**
  1. **Tight temporal synchronization:** Log camera frames and multi-finger tactile frames on one shared monotonic timeline (`session_s` in Rerun).
  2. **Real-time visual tactile feedback for human operators:** Displaying live tactile heatmaps on screen while a human operates the gripper dramatically improves grasp quality on fragile items (eggs, grapes, crusty bread) by preventing both drops and crushing.
  3. **Per-taxel load characterization:** Characterize individual taxel curves and spatial grid uniformity across loads (`scripts/bench_check.py`) before trusting spatial variance metrics.
- **How to apply in `paxini-grip`:**
  - Project tactile presses directly onto the 3D Bread Digital Twin mesh (`slam/voxels/loaf` in `paxini_grip/tactile_mapper.py`) and render live 85-taxel domes + `Fz`/`Fxy`/`Area` waveforms side-by-side in Rerun so operators immediately see contact quality.

---

## Point 6 — Uncertainty-Weighted Bayesian Vision + Touch Fusion (GPIS)
- **Paper:** *Touch-GS: Visual-Tactile Supervised 3D Gaussian Splatting* — A. Swann, M. Strong, W. K. Do, G. S. Camps et al. (Stanford, 2024) · [arXiv:2403.09875](https://arxiv.org/abs/2403.09875)
- **Core Insight:** Raw sparse tactile touches cannot directly supervise a full 3D scene — first fuse touches into a continuous **Gaussian Process Implicit Surface (GPIS)** with both surface points and normal gradients (`±ε` inside/outside), producing **geometry + per-point uncertainty**.
- **Key Engineering Patterns:**
  1. **Bayesian depth/geometry fusion:** Treat camera estimates as a **global prior** (higher uncertainty on featureless/occluded surfaces) and tactile contacts as **high-precision local measurements** (low variance). Wherever a finger has touched, touch overrides the visual prior; untouched areas retain the visual prior.
  2. **Uncertainty-aware reconstruction:** Dramatically beats vision-only or touch-only on few-view scenes and surfaces where cameras fail (reflective, dark, or uniform textures).
- **How to apply in `paxini-grip`:**
  - Use Gemini + GrabCut as the **global visual prior** for bread shape, size, and crust color, and let real Paxini GEN4 touches **override and carve** the local 3D surface elevation & internal QA state wherever probed (`ColumnCarvingBreadMap.set_shape_from_vision` + `_carve_patch`).
  - Keep track of **map coverage (`explored_cols / total_cols`)** and show AR target reticles (`◎ LEFT / CENTER / RIGHT`) on high-uncertainty unexplored regions.

---

## Point 7 — Deformable In-Hand Reconstruction & Practical Fingertip Pose Tracking
- **Paper:** *Visual-Tactile Sensing for In-Hand Object Reconstruction (VTacO / VTacOH)* — W. Xu, Z. Yu, H. Xue, R. Ye et al. (2023) · [arXiv:2303.14498](https://arxiv.org/abs/2303.14498)
- **Core Insight:** Standard watertight Signed Distance Fields (SDFs) struggle on thin, open, or deformed geometries; **Winding Number Fields (WNF)** handle open surfaces, holes, and thin deformable structures cleanly.
- **Key Engineering Patterns (Fingertip Localization Without a Robot Arm):**
  1. **Option A — Printed ArUco markers on fingertips:** Attach small OpenCV ArUco tags to the back of each tactile fingertip for direct 6-DoF fingertip pose tracking from a single webcam.
  2. **Option B — Hand-kinematics inference (`VTacOH`):** Estimate hand pose (e.g., MANO / hand landmarks) from the RGB stream and infer fingertip sensor poses via kinematic offsets — achieving accuracy nearly identical to ground-truth marker poses.
- **How to apply in `paxini-grip`:**
  - Current `paxini-grip map --camera 0` uses aligned bread-ROI frame differencing (`locate_touch_in_roi`) for zero-marker setup.
  - **Next accuracy upgrade:** When upgrading to a 2-to-4 finger sensory glove, attach tiny ArUco stickers to the fingertip backs (or run hand-landmark tracking) to get exact 3D `(x, y, z)` pose for every individual Paxini fingertip even during simultaneous multi-finger pinches!

---

## Point 8 — Gentle Food Gripping & Pairwise Softness Ranking
- **Paper:** *FruitTouch: A Perceptive Gripper for Gentle and Scalable Fruit Harvesting* — R. Zhang, M. A. Mirzaee, W. Yuan (UIUC, IEEE RA-L 2026) · [arXiv:2602.18991](https://arxiv.org/abs/2602.18991)
- **Core Insight:** On natural, biological foods (strawberries, cherry tomatoes, artisan bread), absolute durometer ground-truth is hard to define and shape varies wildly — **pairwise relative softness ranking** (comparing a test press sequence + normal force against a known reference of the same food type) is far more accurate and practical than unconstrained regression.
- **Key Engineering Patterns & Benchmarks:**
  1. **Unified lightweight perception-control loop (`>= 15 Hz`):** Combines normal force estimation (`MAE 0.267 N`, `3.04% MAPE`), shear force (`MAE 0.149 N`, `9.37% MAPE`), frame-by-frame slip detection (contact-region centroid velocity vs. surface marker displacement), and softness ranking.
  2. **Same-category comparison:** Compare softness *within* the same food product (e.g., fresh croissant vs. test croissant; fresh baguette vs. test baguette) using a Golden Fresh Reference (`paxini_grip/bakery_qa.py`, `--save-golden`).
  3. **Damage-free food QA:** Tactile closed-loop feedback keeps peak contact forces gentle enough to prevent crushing/bruising while still extracting internal ripeness/freshness.
- **How to apply in `paxini-grip`:**
  - Always grade bread relative to its own category / Golden Fresh Reference (`--save-golden "Fresh Croissant"` / `--golden data/golden_reference.json`) rather than applying one rigid force cutoff across croissants, soft buns, and crusty baguettes.
  - Use Gemini Vision to identify the bread category first, then apply Paxini's non-destructive press & bounce-back test within that category.

---

## Quick Synthesis Checklist (When Designing or Tuning `paxini-grip`)

| Engineering Question | Paper Backing | Action in `paxini-grip` |
| :--- | :--- | :--- |
| How to stay invariant to how hard a human squeezes? | **#1 Yuan (1704.03955)** | Use loading-only `0..peak` windows, baseline subtraction, `Area / Fz` compliance, and relative bounce-back / crackle ratios. |
| How to stop hand occlusion from breaking vision? | **#2 NeuralFeels (2312.13469)** | Freeze visual tracker during `_touch_active`, apply 2-strike occlusion grace window, store pins in bread-relative `(u, v)`. |
| How to handle elastomer drift & sensor swaps? | **#3 ReSkin (2111.00071) & #4 AnySkin (2409.08276)** | Always `--calibrate`, use rigid self-aligning mounts (`< 1 mm` shift), and run `calibrate-gate` per hardware rig. |
| How to fuse camera + 85-taxel fingertips cleanly? | **#5 3D-ViTac (2410.24091) & #6 Touch-GS (2403.09875)** | Project touches onto the 3D Bread Digital Twin on one synced timeline (`session_s`); vision sets global prior, touch overrides locally. |
| How to track 2–4 handheld fingertips accurately? | **#7 VTacO (2303.14498)** | Use aligned ROI diff for markerless demo; upgrade to fingertip ArUco tags or hand-landmark kinematics for 4-finger glove pose. |
| How to grade natural bread accurately across shapes? | **#8 FruitTouch (2602.18991)** | Classify bread type via vision first, then compare softness & bounce-back against a **same-type Golden Fresh Reference** (`--save-golden`). |
