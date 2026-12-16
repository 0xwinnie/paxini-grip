# Paper-Bag Challenge Operator Guide (`TacNet-91Hz`)

End-to-end operator runbook for the **Blindfolded Paper-Bag Tactile Challenge** using Paxini GEN4 distributed fingertips (`2` or `4` fingers × `85` 3-axis taxels @ ~91 Hz), the **100% Rerun live cockpit**, and the **Two-Tier Recursive Learning** loop (`< 5 ms` live Tier-1 adaptation + Google Colab Tier-2 `Gen 1 → Gen 2 → Gen 3` retraining).

---

## 0. Hardware Pre-Check (2 Minutes)

1. Plug in 1 or 2 Paxini GEN4 High-Speed Communication Boards (`Paxini__Adapter`, `28E9:018A`, `/dev/cu.usbmodem*`) using **verified USB data cables** (never 5A e-marked PD charge-only cables).
2. Confirm boards enumerate and stream at ~91 Hz:
   ```bash
   paxini-grip list
   paxini-grip smoke --board high-speed --port /dev/cu.usbmodem* --calibrate --duration 3
   ```
3. Verify each active fingertip reports **85 taxels** and clean zero baseline after `--calibrate`.

---

## 1. 20-Minute Data Collection (`paxini-grip collect-bag`)

Collect **25–30 valid squeezes per class** across **at least 3–5 distinct physical specimens (`--sample-id`) per class**. Grouping by `--sample-id` ensures `benchmark_split.json` holds out *entire unseen loaves/objects* for honest generalization scores.

### Default 5 Mystery Classes

| Class Slug (`--label`) | Display Name | QA Status | Tactile Signature (91 Hz, 85 Taxels) |
|---|---|---|---|
| `flaky_croissant` | Fresh Flaky Croissant | `PASS` | High loading-phase crackle drops + 15–45 Hz FFT energy, moderate-high compliance, rough dome CV |
| `raw_dough` | Raw Unbaked Dough | `WARN` | Soft/plastic, very low spring-back (~25–35%), high stress relaxation & sticky tangential shear `μ` |
| `stale_baguette` | Stale Hard Baguette | `REJECT` | Very low compliance, high peak pressure (`kPa/N`), steep loading slope, zero crackle drops |
| `fresh_soft_bun` | Fresh Soft Bun | `PASS` | Cloud-soft high compliance, high spring-back (~80–85%), gentle low shear |
| `fake_foam` | Fake Foam Decoy | `DECOY` | Synthetic high bounce (~93% spring-back), ultra-low relaxation, ultra-uniform taxels (low CV/roughness) |

### Collection Commands (Vary Specimen IDs & Squeeze Strengths)

Keep fingers relaxed in free air during `--calibrate`, then perform deliberate **1.0–2.0 s** grasps (mix gentle ~1.5 N and firm ~4 N squeezes, varied angles). The **Bag-Entry Guard** automatically rejects brief `< 0.45 s`, `< 1.0 N`, or `< 4 taxels` bag-wall brushes.

```bash
# Example: 3 specimens x 10 grasps = 30 GOLD episodes per class (~3-4 min/class)
paxini-grip collect-bag --label flaky_croissant --sample-id croiss_01 --target 10 --calibrate --audio
paxini-grip collect-bag --label flaky_croissant --sample-id croiss_02 --target 10 --audio
paxini-grip collect-bag --label flaky_croissant --sample-id croiss_03 --target 10 --audio

paxini-grip collect-bag --label raw_dough       --sample-id dough_01  --target 10 --audio
paxini-grip collect-bag --label raw_dough       --sample-id dough_02  --target 10 --audio
paxini-grip collect-bag --label raw_dough       --sample-id dough_03  --target 10 --audio

paxini-grip collect-bag --label stale_baguette  --sample-id stale_01  --target 10 --audio
paxini-grip collect-bag --label stale_baguette  --sample-id stale_02  --target 10 --audio
paxini-grip collect-bag --label stale_baguette  --sample-id stale_03  --target 10 --audio

paxini-grip collect-bag --label fresh_soft_bun  --sample-id bun_01    --target 10 --audio
paxini-grip collect-bag --label fresh_soft_bun  --sample-id bun_02    --target 10 --audio
paxini-grip collect-bag --label fresh_soft_bun  --sample-id bun_03    --target 10 --audio

paxini-grip collect-bag --label fake_foam       --sample-id foam_01   --target 10 --audio
paxini-grip collect-bag --label fake_foam       --sample-id foam_02   --target 10 --audio
paxini-grip collect-bag --label fake_foam       --sample-id foam_03   --target 10 --audio
```

> **Optional tips:**
> - Default output folder is `data/datasets/paper_bag_v1` (override with `--out`).
> - Add `--no-viewer` for headless rapid collection, or `--spawn` to open a fresh Rerun window.
> - To capture deliberate negative bag-wall brushes for diagnostics, pass `--allow-bag-wall`.
> - Inspect dataset balance anytime with `paxini-grip replay-dataset data/datasets/paper_bag_v1 --summary-only`.

---

## 2. Export & Google Colab Recursive Training (`Gen 1 → Gen 2 → Gen 3`)

### Step 2A — Export Gen 1 Bundle

```bash
paxini-grip export-colab \
  --datasets data/datasets/paper_bag_v1 \
  --out data/exports/paper_bag_v1.zip \
  --benchmark-split data/exports/benchmark_split.json \
  --test-fraction 0.2
```

What `export-colab` guarantees:
- **Skips `UNVERIFIED`** episodes automatically (only `GOLD` and `SILVER` enter training).
- **Deduplicates** identical episodes by raw `tactile_taxels + resultant_wrench` SHA-256.
- **Applies trust weights:** `2.0` for live human corrections (`was_correction=True`), `1.0` for `GOLD`, `0.7` for `SILVER`.
- **Locks `benchmark_split.json`** by `sample_id`, so Gen 1, Gen 2, and Gen 3 are evaluated on the **exact same unseen holdout specimens**.

### Step 2B — Train in Google Colab

1. Open **`notebooks/train_paper_bag_tacnet.ipynb`** in Google Colab (`Runtime → Run all`).
2. In **Cell 1**, upload `paper_bag_v1.zip` (or mount Google Drive and set `DATASET_ZIP_PATH`).
3. Wait ~20–40 seconds as Cells 2–7:
   - Audit class balance and plot 91 Hz `Fz`, shear `μ`, and 15–45 Hz loading crackle FFT spectra.
   - Extract exact 28-dim `x_phys` + `(6, 64)` `x_seq` tensors (byte-for-byte parity with `paxini_grip/blind_classifier.py`) with 4× physics-preserving training augmentations.
   - Train the two-branch `TacNet-91Hz` model with weighted CE + metric center/separation loss.
   - Fit temperature scaling, shrinkage Mahalanobis OOD detector, confusion matrix, and pitch-deck ablation chart *(1-Axis Load Cell vs. 3-Axis Wrench vs. Full 4-Finger × 85-Taxel `TacNet-91Hz`)*.
   - Verify PyTorch-vs-Pure-NumPy forward-pass parity (`max_abs_diff < 1e-5`) and auto-download both files.
4. Copy the downloaded artifacts into `models/`:
   ```bash
   mkdir -p models
   mv ~/Downloads/paper_bag_tacnet.npz models/paper_bag_tacnet.npz
   mv ~/Downloads/paper_bag_tacnet_meta.json models/paper_bag_tacnet_meta.json
   ```

### Step 2C — Recursive Gen 2 / Gen 3 Upgrade (After Live Sessions)

Every confirmation (`Enter`), correction (`1`-`9`), `SILVER` camera match, and 3-touch new class enrollment during `paxini-grip challenge` saves full-rate 91 Hz episodes into `data/datasets/paper_bag_live`.

Merge your base dataset + live session episodes while preserving the locked benchmark split:

```bash
paxini-grip export-colab \
  --datasets data/datasets/paper_bag_v1 data/datasets/paper_bag_live \
  --out data/exports/paper_bag_gen2.zip \
  --benchmark-split data/exports/benchmark_split.json
```

Upload **both** `paper_bag_gen2.zip` **and** your previous `models/paper_bag_tacnet_meta.json` in Cell 1 of the Colab notebook:
- Cell 5 automatically increments `model_generation` (`Gen 1 → Gen 2 → Gen 3`), appends to `accuracy_history` (plotted live inside Rerun!), and enforces the **No-Regression Gate** (blocks export if holdout accuracy drops below Gen N).
- Drop the new `paper_bag_tacnet.npz` + `paper_bag_tacnet_meta.json` into `models/` and pass `--reset-online` on your next `paxini-grip challenge` launch so Tier-1 starts clean on top of the stronger Gen N+1 backbone.

---

## 3. Live Paper-Bag Challenge (`paxini-grip challenge`)

### Launch Commands

**On-stage blindfolded demo (webcam covered with black tape + spoken TTS reveals):**
```bash
paxini-grip challenge \
  --model models/paper_bag_tacnet.npz \
  --calibrate \
  --camera 0 \
  --audio \
  --spawn
```
> Covering the webcam lens automatically triggers `detect_camera_occluded` (`mean_luma < 18` or `std_luma < 12`) and stamps the bold red **`CAMERA BLIND — 0% VISION INPUT (PURE TOUCH)`** banner on the Rerun feed. Add `--blind` to force the blind banner even without a webcam or without tape.

**Practice / calibration session with unoccluded camera (enables automatic `SILVER` cross-modal vision-teacher updates when confidence ≥ 85% and not OOD):**
```bash
paxini-grip challenge \
  --model models/paper_bag_tacnet.npz \
  --calibrate \
  --camera 0 \
  --audio
```

**Zero-training quick test (uses built-in physics-calibrated Gen 0 bootstrap model if `models/paper_bag_tacnet.npz` does not exist yet):**
```bash
paxini-grip challenge --calibrate --blind --audio --spawn
```

### Live 1-Key Terminal Controls (Tier-1 Recursive Learning, `< 5 ms`)

Keep focus in the terminal running `paxini-grip challenge` while the Rerun 6-panel cockpit is projected on screen:

| Key | Action | Trust Tier / Weight | Effect |
|---|---|---|---|
| `Enter` or `y` | **Confirm** last prediction | `GOLD` (`1.0×`) | Updates Tier-1 online head, saves episode to `data/datasets/paper_bag_live`, persists `models/paper_bag_online_state.npz`. |
| `1` – `9` | **Correct** last prediction to class `#k` | `GOLD` (`2.0×`) | Applies `2.0×` correction weight immediately (`< 5 ms`), saves corrected episode for Gen N+1 Colab training. |
| `n` | **3-Touch Live Enrollment** (new mystery object!) | `GOLD` (`1.0×` × 3) | Prompts for new class name, captures next 3 valid grasps, enrolls class live on stage, announces *"Learned `<name>` in 3 touches!"* |
| `u` | **Undo** last online update or enrollment | — | Pops undo stack cleanly and restores prior Tier-1 weights & telemetry. |
| `q` | **Save & Quit** | — | Cleanly saves `--online-state` and exits. |

> **Safety guarantee:** Any unconfirmed touch stays `UNVERIFIED` and **never** mutates online weights or enters Colab exports.

---

## 4. 90-Second On-Stage Choreography & Stage Checklist

### 90-Second Demo Script

| Time | Beat | Operator Action | What Judges See & Hear |
|---|---|---|---|
| **0:00 – 0:15** | **The Blindfold Proof** | Place black tape over the webcam lens (or point to `--blind`). Place 3 opaque brown paper bags on the table. | Rerun Panel 1 stamps **`CAMERA BLIND — 0% VISION INPUT (PURE TOUCH)`**. Zero vision tricks. |
| **0:15 – 0:35** | **Bag 1 — Crisp vs. Stale** | Reach gloved hand into Bag 1 (Flaky Croissant) for a 1.5 s squeeze, then release. Pull it out to reveal. | Rerun 3D domes light up with shear arrows + 91 Hz micro-fracture spikes. TTS announces: *"Fresh Flaky Croissant! 96% sure — 4 loading crackle drops!"* |
| **0:35 – 0:55** | **Bag 2 — Decoy Catch** | Reach into Bag 2 (Fake Foam Decoy or Stale Baguette). Squeeze 1.5 s, release, reveal. | Smooth curve with zero crackle + ultra-low taxel CV flags **`DECOY`** (`Fake Foam Decoy`) or **`REJECT`** (`Stale Hard Baguette`). Point to the **Ablation Card** showing why a $5 1-axis load cell fails here. |
| **0:55 – 1:20** | **Bag 3 — Live 3-Touch Learning (`n`)** | Invite a judge to drop an **unseen object** (e.g., sponge, brioche, avocado) into Bag 3. First squeeze triggers **Mahalanobis OOD (`UNKNOWN`)**. Press `n`, type the object name, squeeze **3 times**. Then squeeze a **4th time** blind. | System announces *"Unknown mystery material — press N to teach me in 3 touches."* After 3 touches (`< 5 ms`), the 4th touch nails the judge's brand-new object live! |
| **1:20 – 1:30** | **Recursive Flywheel Close** | Point to Rerun Panel 6 (**Recursive Learning Telemetry & Model Evolution Curve**). | Show `Gen 1 → Gen 2` holdout accuracy climb + live `GOLD` / `2.0×` correction counts — every touch makes the factory model smarter with zero cloud dependency on the line. |

### T-30 Min Stage Checklist

- [ ] **Cables:** Verified USB data cables connected to Paxini GEN4 board(s); `paxini-grip list` sees `/dev/cu.usbmodem*`.
- [ ] **Calibration:** Run `--calibrate` with gloved fingers relaxed in free air (no table contact).
- [ ] **Model check:** `models/paper_bag_tacnet.npz` and `models/paper_bag_tacnet_meta.json` present (check generation & holdout accuracy in Rerun Panel 6).
- [ ] **Clean online state (optional):** Pass `--reset-online` if you want a fresh Tier-1 counter before the pitch (or keep pre-warmed state if desired).
- [ ] **Audio check:** Mac volume at ~80%, `--audio` enabled, verify `say -v Samantha` is audible through room speakers / HDMI.
- [ ] **Screen layout:** Rerun window maximized on projector (`--spawn`); terminal window visible on laptop screen for 1-key controls (`Enter`, `1-9`, `n`, `u`).
- [ ] **Props staged:** 4 opaque paper bags, fresh croissant, stale baguette, soft bun, raw dough (in thin film), fake foam decoy, black gaffer tape for lens, and 1 surprise judge object.

### Rapid Fallbacks (Never Debug on Stage)

| Issue | Instant Recovery |
|---|---|
| Board stops streaming | Unplug/replug USB data cable (resets GEN4 MCU in 2 s) and relaunch `paxini-grip challenge --calibrate --blind --audio`. |
| Accidental mis-press on stage | Press `u` immediately to undo the last online update, or ignore (`UNVERIFIED` never corrupts weights). |
| Webcam permission / index issue | Drop `--camera 0` and pass `--blind` — tactile 3D domes, reveal card, probabilities, and TTS keep running at full 91 Hz. |
| Model file missing | `paxini-grip challenge` automatically falls back to the calibrated **Gen 0 Bootstrap Model** + live Tier-1 `n` enrollment. |
