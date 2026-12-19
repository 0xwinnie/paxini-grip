# Paxini-Grip Repository Rules

These rules apply unconditionally to every code edit, script, skill, and review in this repository.

## 1. Rerun-ONLY Visualization (Non-Negotiable)
- **ALL visualization, live 3D surfaces, force plots, and QA UI MUST be built 100% with `rerun-sdk` (`paxini_grip/rerun_ui.py`, CLI `paxini-grip viewer`).**
- **NEVER** add, import, recommend, or depend on any alternative visualization or web UI framework:
  - Banned Python UI/viz frameworks: `streamlit`, `gradio`, `dash`, `panel`, `bokeh`, `plotly`, `altair`, `flask`, `fastapi`, `uvicorn`, `tornado`, `aiohttp`, `tkinter`, `PyQt5`, `PyQt6`, `PySide6`, `wx`, `pyvista`, `open3d`, `vispy`, `nicegui`, `reflex`, and `matplotlib` inside `paxini_grip/`.
  - Banned WebGL / JS viewers in runtime code: `three.js`, `babylon.js`, `webgl`, `chart.js`, `d3`, or custom browser-based live dashboards.
- Do not create `*dashboard*.py` files. All live UI changes go into `paxini_grip/rerun_ui.py` using `rerun` and `rerun.blueprint`.

## 2. Real Hardware Only in Viewer & Live Runners (No Mock Viewer)
- **NEVER** add `--mock`, `run_mock`, or synthetic demo generators to `paxini_grip/rerun_ui.py`, `paxini_grip/tactile_mapper.py`, `paxini_grip/challenge_runner.py`, or `paxini-grip viewer`.
- Target hardware (verified 11 Dec 2026):
  - **Paxini GEN4 High-Speed Communication Board**: `Paxini__Adapter` (USB CDC-ACM `28E9:018A`), firmware `ADAPTER_FW02.40`, macOS port `/dev/cu.usbmodem*`, 921600 baud, ~91 Hz auto-push, 2-to-4 active fingertips × **85 distributed taxels** each, driven via `paxini-sdk` (`HighSpeedHandBoard`).
  - **USB-C cable rule**: Never use 5A e-marked PD charging-only cables (e.g. Hynetek `0x2E99`); use a verified USB data cable.
  - **Press rig motion controller**: Arduino Uno R3 + CNC Shield V3 (X-axis slot, `STEP=D2, DIR=D5, EN=D8`, MS1+MS2 jumpers = 1/8 microstepping = 200 steps/mm) + A4988 (`Vref ≈ 0.8 V`) + 12 V 6 A PSU, flashed via `cd firmware && pio run -e uno -t upload`.

## 3. Industrial Bread QA Focus
- Target product is **crusty artisan bread / baguette / bánh mì QA** and the **Paper Bag Blindfolded Tactile Challenge** for commercial manufacturers and industrial judges.
- Every QA metric and Rerun panel must highlight **capabilities unique to an 85-taxel 3-axis array** (impossible with a camera or $5 single-axis load cell):
  - 91 Hz loading-phase crust micro-fracture drops (`count_drops` strictly on `0..argmax(fz)` — never on the unloading ramp)
  - 3-axis tangential shear (`Fxy`)
  - Contact Area (`mm²`), Peak Pressure (`kPa`), and Center of Pressure (`CoP`)
  - L/R fingertip imbalance / cavity CV across the 2–4 × 85 taxels
  - Actionable 4-class factory verdicts (`PASS`, `REJECT`, `ALERT`, `WARN`) + live Batch Yield %.

## 4. Mandatory Verification Gate & Enforced Invariants
Before finishing any code change or commit, run:
```bash
.venv/bin/python scripts/verify_repo.py
```
This runs every policy linter, syntax/AST check, dynamic CLI `--help` check, and `pytest`.

| Rule / Invariant | Automated Enforcer |
| :--- | :--- |
| 100% Rerun-only visualization (zero banned UI/viz frameworks or WebGL/HTML assets) | `check_rerun_only_policy` (`scripts/verify_repo.py`) + `test_rerun_only_policy_passes` |
| No `--mock` / `run_mock` in live hardware Rerun runners (`rerun_ui.py`, `tactile_mapper.py`, `challenge_runner.py`) | `check_rerun_only_policy` (`scripts/verify_repo.py`) + `test_hardware_runners_mock_guard_catches_mock_in_challenge_runner` |
| Single GEN4 stream gateway (`paxini_grip.sensor.stream_auto_push_resilient`); fail-fast `_BoardWorker.snapshot()` | `check_stream_gateway_invariant` (`scripts/verify_repo.py`) + `test_stream_gateway_invariant_passes_and_catches_raw_call` + `test_board_worker_snapshot_fails_fast_on_stream_error` |
| Single canonical fingertip contact detector (`paxini_grip.voxel_map.is_fingertip_contact`) | `check_single_contact_detector_invariant` (`scripts/verify_repo.py`) + `test_single_contact_detector_invariant_passes_and_catches_inline_formula` + `tests/test_collect_release.py` |
| Every CLI subcommand's `--help` parses cleanly (no Python 3.14 `argparse` `%` crashes) | `check_syntax_and_cli` via `paxini_grip.cli.build_parser()` (`scripts/verify_repo.py`) + `test_cli_build_parser_covers_all_subcommands` |
| Colab notebooks compile cleanly (AST), match all 18 `TacNet91Hz` `REQUIRED_WEIGHT_KEYS`, and commit zero secrets (`hf_...` / `AIza...` / `sk-...`) | `check_notebooks_and_secrets_invariant` (`scripts/verify_repo.py`) + `test_notebooks_and_secrets_invariant_passes_and_catches_real_mistakes` |
| Loading-phase-only crust crackle detection (`0..argmax(fz)`) | `test_strict_loading_phase_only_crackle_detection` (`tests/test_blind_classifier.py`) |
