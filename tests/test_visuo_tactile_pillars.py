"""Unit tests for all 4 Visuo-Tactile Research Hackathon Pillars.

Covers:
  - Pillar 1: Category-Locked GoldenLibrary + Yuan 5-stage loading-only profile
  - Pillar 2: Dual-Finger ArUco 3D tracking + printable 12 mm tag generator
  - Pillar 3: GPIS/RBF uncertainty surface + active PRESS NEXT target + 3-touch certification
  - Pillar 4: Non-Destructive Force Guard + 3-Axis Crust Shear + lossless 85-taxel replay
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from paxini_grip.bakery_qa import (
    GoldenLibrary,
    build_golden_reference,
    compare_to_golden,
    compare_yuan_profiles,
    extract_yuan_loading_profile,
    load_golden_library,
    normalize_bread_category,
    save_golden_library,
)
from paxini_grip.tactile_mapper import format_slam_summary_md, run_replay
from paxini_grip.vision_vlm import BreadVisionDetection, detect_aruco_fingertips
from paxini_grip.voxel_map import (
    ColumnCarvingBreadMap,
    FingerTouchFeatures,
    classify_crust_shear,
    evaluate_force_guard,
)


def _make_loading_episode(compliance_mm2_per_n: float, peak_fz: float, n_load: int = 20) -> list[tuple[float, ...]]:
    """Build a synthetic press-and-release sample sequence with exact compliance."""
    t_load = np.linspace(0.0, 1.0, n_load)
    fz_load = np.power(t_load, 1.1) * peak_fz
    area_load = fz_load * compliance_mm2_per_n
    fz_unload = fz_load[::-1] * 0.85
    area_unload = area_load[::-1] * 0.90
    samples = [(0.0, 0.0, float(f), float(a)) for f, a in zip(fz_load, area_load)]
    samples.extend((0.0, 0.0, float(f), float(a)) for f, a in zip(fz_unload[1:], area_unload[1:]))
    return samples


# --- Pillar 1: Category-Locked Golden Library + Yuan 5-Stage Profile ---


def test_yuan_5_stage_profile_is_speed_and_force_invariant():
    fast_light = _make_loading_episode(compliance_mm2_per_n=65.0, peak_fz=1.2, n_load=10)
    slow_firm = _make_loading_episode(compliance_mm2_per_n=65.0, peak_fz=2.6, n_load=45)

    p_fast = extract_yuan_loading_profile(fast_light)
    p_slow = extract_yuan_loading_profile(slow_firm)
    assert p_fast is not None and p_slow is not None
    assert len(p_fast) == 5 and len(p_slow) == 5

    res = compare_yuan_profiles(p_fast, p_slow)
    assert abs(res["yuan_stiffness_delta_pct"]) < 5.0
    assert res["yuan_match_pct"] > 94.0


def test_yuan_5_stage_detects_stale_stiffening():
    fresh_p = extract_yuan_loading_profile(_make_loading_episode(68.0, 1.8))
    stale_p = extract_yuan_loading_profile(_make_loading_episode(28.0, 1.8))
    assert fresh_p is not None and stale_p is not None

    res = compare_yuan_profiles(stale_p, fresh_p)
    assert res["yuan_stiffness_delta_pct"] > 100.0  # much stiffer than fresh
    assert res["yuan_match_pct"] < 55.0


def test_golden_library_category_matching_and_camera_blind_verdict(tmp_path: Path):
    assert normalize_bread_category("Flaky Pastry / Croissant") == "croissant"
    assert normalize_bread_category("Baguette Slice") == "baguette"
    assert normalize_bread_category("Soft Milk Bun / Brioche") == "soft_roll"

    lib = GoldenLibrary()
    croissant_ref = build_golden_reference(
        "Fresh Croissant",
        compliances=[66.0, 70.0, 68.0],
        springbacks=[85.0, 88.0, 86.0],
        crackles=[2.0, 3.0, 2.0],
        normalized_curves=[],
        yuan_profiles=[[72.0, 70.0, 68.0, 66.0, 64.0]],
    )
    baguette_ref = build_golden_reference(
        "Fresh Baguette",
        compliances=[42.0, 44.0],
        springbacks=[80.0, 82.0],
        crackles=[4.0, 3.0],
        normalized_curves=[],
        yuan_profiles=[[46.0, 45.0, 43.0, 42.0, 40.0]],
    )
    lib.upsert(croissant_ref)
    lib.upsert(baguette_ref)

    lib_path = tmp_path / "golden_library.json"
    save_golden_library(lib_path, lib)
    loaded = load_golden_library(lib_path, legacy_path=None)

    matched = loaded.match("Buttery Croissant")
    assert matched.bread_type == "Fresh Croissant"
    assert matched.is_custom is True
    assert matched.yuan_loading_5 is not None and len(matched.yuan_loading_5) == 5

    # Fresh croissant -> MATCHES FRESH
    res_fresh = compare_to_golden(
        {"mean_compliance": 66.0, "mean_springback_pct": 85.0},
        matched,
        live_yuan_5=[70.0, 69.0, 67.0, 65.0, 63.0],
        visual_ok=True,
    )
    assert res_fresh["in_spec"] is True
    assert "MATCHES FRESH" in str(res_fresh["delta_line"])

    # Stale croissant that still looks visually fresh -> CAMERA BLIND!
    res_stale = compare_to_golden(
        {"mean_compliance": 24.0, "mean_springback_pct": 52.0},
        matched,
        live_yuan_5=[26.0, 25.0, 24.0, 23.0, 22.0],
        visual_ok=True,
    )
    assert res_stale["in_spec"] is False
    assert res_stale["camera_blind"] is True
    assert "CAMERA BLIND" in str(res_stale["delta_line"])
    assert "STIFFER" in str(res_stale["delta_line"])


# --- Pillar 2: Dual-Finger ArUco Tracking & Tag Generator ---


def test_detect_aruco_fingertips_and_printable_sheet(tmp_path: Path):
    # Place ID 0 (Ring-Tip) inside bread box and ID 1 (Little-Tip) outside bread box
    canvas = np.full((480, 640, 3), 255, dtype=np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m0 = cv2.cvtColor(cv2.aruco.generateImageMarker(d, 0, 72), cv2.COLOR_GRAY2BGR)
    m1 = cv2.cvtColor(cv2.aruco.generateImageMarker(d, 1, 72), cv2.COLOR_GRAY2BGR)
    canvas[180:252, 220:292] = m0  # center (256, 216) -> inside bbox (160, 140, 460, 340)
    canvas[40:112, 520:592] = m1   # center (556, 76) -> outside bbox

    tips = detect_aruco_fingertips(canvas, bbox_xyxy=(160, 140, 460, 340))
    assert "Ring-Tip" in tips and "Little-Tip" in tips
    px0, py0, u0, v0, on0 = tips["Ring-Tip"]
    assert abs(px0 - 256.0) < 3.0 and abs(py0 - 216.0) < 3.0
    assert 0.25 < u0 < 0.40 and 0.30 < v0 < 0.45
    assert on0 is True

    _, _, _, _, on1 = tips["Little-Tip"]
    assert on1 is False

    # Verify printable sheet generator script outputs valid detectable markers
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from generate_aruco_tags import generate_aruco_sheet

    out_png = generate_aruco_sheet(tmp_path / "tags.png", tag_mm=12.0, dpi=200, copies_per_id=2)
    assert out_png.exists()
    sheet_img = cv2.imread(str(out_png))
    assert sheet_img is not None
    sheet_tips = detect_aruco_fingertips(sheet_img)
    assert {"Ring-Tip", "Little-Tip"}.issubset(sheet_tips.keys())


def test_dual_finger_aruco_simultaneous_carving():
    vmap = ColumnCarvingBreadMap(length_mm=160.0, width_mm=70.0, height_mm=45.0)
    f1 = FingerTouchFeatures("Ring-Tip", 1.8, 120.0, 95.0, 52.0, 2.0, 0.25, 18.0, 0.20, 18.0, 0.6, 0.2, 1.4, springback_pct=82.0)
    f2 = FingerTouchFeatures("Little-Tip", 1.6, 110.0, 88.0, 55.0, 1.0, 0.22, 16.0, 0.22, 20.0, 0.6, 0.2, 1.5, springback_pct=80.0)

    vmap.record_grasp(
        [f1, f2],
        all_finger_names=["Ring-Tip", "Little-Tip"],
        finger_xy_mm={"Ring-Tip": (35.0, 0.0), "Little-Tip": (125.0, 0.0)},
        vision_confirmed_bread=True,
    )
    left_probed = [c for c in vmap.columns if c.updates > 0 and c.x_mm < 65.0]
    right_probed = [c for c in vmap.columns if c.updates > 0 and c.x_mm > 95.0]
    assert len(left_probed) > 0 and len(right_probed) > 0


# --- Pillar 3: GPIS Uncertainty Surface, Active Target & 3-Touch Certification ---


def test_gpis_uncertainty_field_active_target_and_certification():
    vmap = ColumnCarvingBreadMap(length_mm=150.0, width_mm=60.0, height_mm=45.0)
    ft = FingerTouchFeatures("Ring-Tip", 1.6, 110.0, 90.0, 56.0, 2.0, 0.24, 15.0, 0.20, 18.0, 0.6, 0.2, 1.4, springback_pct=84.0)

    # Touch #1 on far left -> neighbors gain smooth GPIS confidence (0 < c < 1), active target moves away from left!
    s1 = vmap.record_grasp([ft], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(25.0, 0.0), vision_confirmed_bread=True)
    halo_cols = [c for c in vmap.columns if c.updates == 0 and 0.10 < c.confidence < 0.99]
    assert len(halo_cols) > 0
    assert s1["mean_confidence_pct"] > s1["coverage_pct"]

    nxt = vmap.next_uncertain_target_uv()
    assert nxt is not None
    zone_name, u_nxt, _, uncert = nxt
    assert u_nxt > 0.40  # moved away from left touch at u=0.17
    assert zone_name in ("CENTER", "RIGHT")
    assert uncert > 50.0

    # Touches #2 and #3 on center and right -> certifies loaf in 3 touches!
    vmap.record_grasp([ft], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(75.0, 0.0), vision_confirmed_bread=True)
    s3 = vmap.record_grasp([ft], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(125.0, 0.0), vision_confirmed_bread=True)
    assert s3["loaf_certified"] is True
    assert vmap.next_uncertain_target_uv() is None

    # Multi-finger live deformation produces smooth mesh with depressed vertices under both contacts
    v_rest, tris, _ = vmap.to_deformable_mesh()
    v_squish, _, _ = vmap.to_deformable_mesh(live_contacts=[(35.0, 0.0, 2.0), (115.0, 0.0, 2.0)])
    assert len(tris) > 0
    assert float(v_squish[:, 2].mean()) < float(v_rest[:, 2].mean())


# --- Pillar 4: Force Guard, Crust Shear & Lossless 85-Taxel Replay ---


def test_force_guard_and_crust_shear_classification():
    assert evaluate_force_guard(0.3)["status"] == "LIGHT"
    assert evaluate_force_guard(1.8)["status"] == "SAFE"
    assert evaluate_force_guard(1.8)["safe"] is True
    assert evaluate_force_guard(3.1)["status"] == "FIRM"
    fg_bad = evaluate_force_guard(4.2)
    assert fg_bad["status"] == "CRUSH_RISK"
    assert fg_bad["crush_risk"] is True

    fg_rock = evaluate_force_guard(15.0, compliance_mm2_per_n=2.1)
    assert fg_rock["status"] == "ROCK_HARD"
    assert "ROCK-HARD CRUST" in str(fg_rock["label"])

    # Label stabilizer prevents 1-frame Croissant -> Soft Roll flicker
    from paxini_grip.vision_vlm import WebcamVisionWorker

    w = WebcamVisionWorker(camera_index=0, api_key="test-key")
    assert w._stabilize_label("Croissant") == "Croissant"
    assert w._stabilize_label("Soft Roll") == "Croissant"  # single-frame flicker ignored
    assert w._stabilize_label("Soft Roll") == "Soft Roll"  # 2 consecutive frames confirm real change

    # Quick firm press (85 ms @ 1.9 N) on vision-confirmed bread is accepted (not dropped as <100 ms)
    vmap_q = ColumnCarvingBreadMap(length_mm=120.0, width_mm=60.0, height_mm=45.0)
    quick_firm = FingerTouchFeatures(
        "Ring-Tip", peak_fz_n=1.9, peak_kpa=260.0, contact_area_mm2=48.0,
        compliance_mm2_per_n=25.0, crackle_drops=0.0, shear_ratio_mu=0.9,
        taxel_cv=0.30, springback_pct=95.0, contact_duration_s=0.085,
    )
    sq = vmap_q.record_grasp([quick_firm], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(60.0, 0.0), vision_confirmed_bread=True)
    assert sq["gate_is_bread"] is True and sq["grasp_count"] == 1

    assert classify_crust_shear(0.25)["code"] == "DRY_CRISP"
    assert classify_crust_shear(0.85)["code"] == "NORMAL_CRUST"
    assert classify_crust_shear(1.55)["code"] == "TACKY_SOGGY"
    assert classify_crust_shear(1.55)["tacky"] is True


def test_rock_hard_stale_bread_with_crackle_is_rejected_not_fresh_crispy():
    """Real 2-day-old rock-hard bread (10–23 N, 1–3 mm²/N, 2900 kPa, crackle=2) MUST be REJECT."""
    from paxini_grip.voxel_map import classify_column_state

    rock_hard = FingerTouchFeatures(
        "Little-Tip", peak_fz_n=13.8, peak_kpa=2977.0, contact_area_mm2=31.0,
        compliance_mm2_per_n=2.26, crackle_drops=2.0, shear_ratio_mu=0.60,
        relax_pct=27.0, taxel_cv=0.34, hysteresis_pct=0.0, springback_pct=100.0,
        contact_duration_s=3.6,
    )
    assert classify_column_state(rock_hard) == "stale_hard"

    # Even mixed with 2 lighter brushes on the same loaf, rock-hard stale crust MUST trigger REJECT (not WARN/PASS)
    vmap = ColumnCarvingBreadMap(length_mm=120.0, width_mm=60.0, height_mm=45.0)
    light_brush = FingerTouchFeatures(
        "Little-Tip", peak_fz_n=1.2, peak_kpa=192.0, contact_area_mm2=67.0,
        compliance_mm2_per_n=55.0, crackle_drops=0.0, shear_ratio_mu=0.6,
        taxel_cv=0.25, springback_pct=100.0, contact_duration_s=0.14,
    )
    vmap.record_grasp([light_brush], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(30.0, 0.0), vision_confirmed_bread=True)
    vmap.record_grasp([light_brush], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(60.0, 0.0), vision_confirmed_bread=True)
    s3 = vmap.record_grasp([rock_hard], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(90.0, 0.0), vision_confirmed_bread=True)
    assert s3["qa_code"] == "REJECT"
    assert s3["freshness_score"] <= 42.0


def test_summary_markdown_and_lossless_peak_taxels_replay(tmp_path: Path):
    vmap = ColumnCarvingBreadMap(length_mm=140.0, width_mm=60.0, height_mm=45.0)
    ft = FingerTouchFeatures("Ring-Tip", 1.9, 130.0, 100.0, 52.0, 2.0, 1.50, 16.0, 0.22, 18.0, 0.6, 0.2, 1.5, springback_pct=84.0)
    for x in (25.0, 70.0, 115.0):
        summary = vmap.record_grasp([ft], all_finger_names=["Ring-Tip", "Little-Tip"], override_xy_mm=(x, 0.0), vision_confirmed_bread=True)

    det = BreadVisionDetection(
        has_bread=True, bread_type="Croissant", confidence=0.95,
        bbox_xyxy=(100, 100, 300, 240), visual_quality="golden flaky crust", visual_ok=True,
    )
    md = format_slam_summary_md(
        summary, ["Ring-Tip"], mode="walk", n_boards=1, n_fingers=2,
        vision_det=det, live_peak_fz=1.9, aruco_active=["Ring-Tip", "Little-Tip"],
    )
    assert "LOAF CERTIFIED" in md
    assert "SAFE NON-DESTRUCTIVE" in md
    assert "ArUco 3D Tracking" in md
    assert "Tacky / High-Drag" in md

    # Verify lossless 85-taxel + yuan_loading_5 replay works end-to-end with --no-viewer
    jsonl_p = tmp_path / "lossless.jsonl"
    peak_85 = [[2, -1, 18] if i < 20 else [0, 0, 0] for i in range(85)]
    events = [
        {"event": "shape", "bread_type": "Croissant", "shape": "crescent", "size_mm": [125.0, 62.0, 48.0], "bi": 64.0},
        {
            "event": "bread_grasp",
            "finger_name": "Little-Tip",
            "peak_fz_n": 1.85,
            "peak_kpa": 128.0,
            "contact_area_mm2": 98.0,
            "compliance_mm2_per_n": 53.0,
            "crackle_drops": 2.0,
            "shear_ratio_mu": 0.26,
            "springback_pct": 85.0,
            "contact_duration_s": 0.55,
            "touch_uv": [0.45, 0.50],
            "yuan_loading_5": [64.0, 60.0, 56.0, 54.0, 52.0],
            "peak_taxels": peak_85,
        },
    ]
    jsonl_p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    g_out = tmp_path / "golden_ref.json"
    rc = run_replay(jsonl_p, speed=0.0, golden_path=g_out, save_golden_label="Fresh Croissant", no_viewer=True)
    assert rc == 0
    assert g_out.exists()
    assert (tmp_path / "golden_library.json").exists()


def test_wearable_dataset_recorder_npz_keyframes_manifest_and_rerun_badge(tmp_path: Path):
    from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder, load_dataset_manifest
    from paxini_grip.tactile_mapper import format_fingers_md

    ds_dir = tmp_path / "wearable_ds"
    rec = VisuoTactileDatasetRecorder(
        ds_dir, task="artisan_croissant_qa", finger_names=("Ring-Tip", "Little-Tip"), n_taxels=85
    )

    t_len = 25
    ts = np.linspace(10.0, 10.28, t_len).tolist()
    one_85 = [(1, -1, 14) if i < 18 else (0, 0, 0) for i in range(85)]
    zero_85 = [(0, 0, 0) for _ in range(85)]
    taxels_seq = [[one_85, zero_85] for _ in range(t_len)]
    wrench_seq = [[(0.2, -0.1, 1.8), (0.0, 0.0, 0.0)] for _ in range(t_len)]
    metrics_seq = [[(72.0, 145.0, 0.22), (0.0, 0.0, 0.0)] for _ in range(t_len)]
    aruco_seq = [[(0.42, 0.51), (0.58, 0.49)] for _ in range(t_len)]
    rgb_dummy = np.full((64, 96, 3), (80, 140, 210), dtype=np.uint8)

    meta = rec.save_episode(
        timestamps_s=ts,
        taxels_seq=taxels_seq,
        wrench_seq=wrench_seq,
        metrics_seq=metrics_seq,
        aruco_uv_seq=aruco_seq,
        keyframes_bgr={"start": rgb_dummy, "peak": rgb_dummy, "release": rgb_dummy},
        metadata={
            "object_label": "Croissant",
            "qa_code": "PASS",
            "local_state": "fresh_soft",
            "aruco_tracked": True,
            "relax_pct": float("nan"),
        },
    )
    assert meta["episode_id"] == "ep_0001"
    assert meta["n_frames"] == t_len
    assert meta["relax_pct"] is None
    assert set(meta["keyframes"].keys()) == {"start", "peak", "release"}

    # Verify exact ML tensor shapes inside compressed .npz
    npz = np.load(ds_dir / meta["npz_file"])
    assert npz["tactile_taxels"].shape == (t_len, 2, 85, 3)
    assert npz["tactile_taxels"].dtype == np.int16
    assert npz["resultant_wrench"].shape == (t_len, 2, 3)
    assert npz["contact_metrics"].shape == (t_len, 2, 3)
    assert npz["aruco_uv"].shape == (t_len, 2, 2)
    assert npz["timestamps_s"][0] == 0.0

    # Re-opening the same directory continues episode numbering cleanly from manifest
    rec2 = VisuoTactileDatasetRecorder(ds_dir, task="artisan_croissant_qa")
    assert rec2.episode_count == 1 and rec2.total_frames == t_len
    manifest = load_dataset_manifest(ds_dir)
    assert manifest["episode_count"] == 1 and manifest["total_frames"] == t_len

    # Verify Rerun Batch & Fingers panel displays live ML Dataset Logged counter
    md = format_fingers_md(
        [("Ring-Tip", "ring_tip")],
        {"Ring-Tip": {"fz_n": 1.8, "peak_kpa": 145.0, "area_mm2": 72.0, "shear_n": 0.22}},
        dataset_stats=rec.stats(),
    )
    assert "ML Dataset Logged" in md and "`1` episodes" in md and "`25` tactile frames" in md

    # Verify summarize_dataset + run_replay_dataset end-to-end (--no-viewer)
    from paxini_grip.dataset_recorder import summarize_dataset
    from paxini_grip.tactile_mapper import run_replay_dataset

    s = summarize_dataset(ds_dir)
    assert s["episode_count"] == 1 and s["total_frames"] == t_len
    assert s["aruco_tracked_pct"] == 100.0
    assert s["by_qa"]["PASS"] == 1
    assert run_replay_dataset(ds_dir, episode_id="ep_0001", speed=0.0, no_viewer=True) == 0


def test_auto_tare_drift_guard_and_camera_box_verdict_flip():
    from paxini_grip.tactile_mapper import camera_box_style
    from paxini_grip.voxel_map import AutoTareTracker

    # 1. AutoTare neutralizes slow 0.22 N thermal/strap drift when resting quietly, never eats real 1.8 N press
    tare = AutoTareTracker(["Ring-Tip"], settle_s=1.0, ema_alpha=0.25)
    t = 0.0
    for _ in range(30):
        t += 0.1
        _, _, fz = tare.apply("Ring-Tip", 0.02, -0.01, 0.22, t, in_contact=False)
    assert fz < 0.05  # drifted 0.22 N resting baseline tared cleanly back toward 0!

    # Real 1.80 N press during contact stays intact and does not corrupt baseline
    _, _, fz_press = tare.apply("Ring-Tip", 0.1, 0.0, 1.80, t + 0.1, in_contact=True)
    assert fz_press > 1.50

    # 2. Camera box flips Emerald Green -> Bright Crimson Red with CAMERA BLIND on stale REJECT
    det = BreadVisionDetection(
        has_bread=True, bread_type="Croissant", confidence=0.95,
        bbox_xyxy=(100, 100, 320, 260), visual_quality="golden flaky crust", visual_ok=True,
    )
    c_idle, _, l_idle = camera_box_style(det, qa_code=None)
    assert c_idle == (46, 204, 113) and "Vision OK" in l_idle

    c_rej, _, l_rej = camera_box_style(det, qa_code="REJECT", freshness_score=42.0)
    assert c_rej == (239, 68, 68) and "CAMERA BLIND" in l_rej and "42/100" in l_rej

    c_pass, _, l_pass = camera_box_style(det, qa_code="PASS", freshness_score=96.0, loaf_certified=True)
    assert c_pass == (46, 204, 113) and "CERTIFIED FRESH" in l_pass


def test_grabcut_tight_snap_bbox_and_contour_extraction():
    from paxini_grip.vision_vlm import refine_bbox_and_contour

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Loose Gemini box (100, 100, 420, 340), actual bread silhouette occupies inner 65% of box
    sil = np.zeros((60, 80), dtype=np.uint8)
    cv2.ellipse(sil, (40, 30), (24, 18), 0, 0, 360, 255, -1)

    ref_box, ref_sil, contour_uv = refine_bbox_and_contour(img, (100, 100, 420, 340), sil)
    rx1, ry1, rx2, ry2 = ref_box
    assert rx1 > 130 and rx2 < 390
    assert ry1 > 120 and ry2 < 320
    assert ref_sil.shape[0] > 10 and ref_sil.shape[1] > 10
    assert contour_uv is not None and len(contour_uv) >= 5
    assert contour_uv[0] == contour_uv[-1]  # closed polygon
    assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in contour_uv)

    # Fresh dough category + 4-finger single-board ArUco mapping
    from paxini_grip.vision_vlm import build_aruco_finger_map

    assert normalize_bread_category("Fresh Dough") == "fresh_dough"
    assert normalize_bread_category("Proofed Sourdough Dough Ball") == "fresh_dough"
    amap = build_aruco_finger_map(["Thumb-Tip", "Index-Tip", "Ring-Tip", "Little-Tip"])
    assert amap == {0: "Ring-Tip", 1: "Little-Tip", 2: "Index-Tip", 3: "Thumb-Tip"}


def test_fresh_dough_force_invariant_proofing_qa_and_black_glove_contact():
    """Firm 4.1-4.5 N presses on soft elastic Fresh Dough MUST PASS via AACC 0.6-2.5 N compliance,
    while collapsed low-bounce dough triggers ALERT and matte-black glove is detected on bright dough.
    """
    from paxini_grip.vision_vlm import locate_touch_in_roi
    from paxini_grip.voxel_map import classify_column_state, extract_finger_touch_features

    # Synthetic 91 Hz curve matching real Fresh Dough ep_0004/ep_0005:
    # yields softly at 0.8-2.4 N (area 65-90 mm², kPa 240-330), then bottoms out at 4.5 N (area 38 mm², kPa 816),
    # and bounces back elastically on release.
    samples = []
    t = 0.0
    load_pts = [
        (0.4, 48.0, 120.0), (0.8, 65.0, 190.0), (1.2, 78.0, 240.0),
        (1.6, 84.0, 260.0), (2.0, 80.0, 290.0), (2.4, 72.0, 340.0),
        (3.2, 52.0, 560.0), (4.1, 40.0, 760.0), (4.5, 37.0, 816.0),
    ]
    unload_pts = list(reversed(load_pts[:-1]))
    for fz, area, kpa in load_pts + unload_pts:
        samples.append((0.6 * fz, 0.4 * fz, fz, area, kpa, 0.30, t, 1.4))
        t += 0.04

    ft = extract_finger_touch_features("Ring-Tip", samples)
    assert ft is not None
    assert abs(ft.peak_fz_n - 4.5) < 1e-6
    assert ft.compliance_mm2_per_n < 12.0           # peak compliance collapsed on table bottom-out
    assert ft.std_compliance_mm2_per_n >= 25.0      # AACC 0.6-2.5 N standardized compliance stays soft!
    assert ft.early_compliance_mm2_per_n >= 60.0    # Yuan Stage-1 initial yield stays high!
    assert classify_column_state(ft, is_dough=True) == "fresh_soft"

    vmap = ColumnCarvingBreadMap(length_mm=180.0, width_mm=90.0, height_mm=50.0)
    vmap.product_label = "Fresh Dough"
    s = vmap.record_grasp([ft], all_finger_names=["Ring-Tip"], override_xy_mm=(90.0, 0.0), vision_confirmed_bread=True)
    assert s["qa_code"] == "PASS"
    assert "Optimal Proofed Dough" in str(s["qa_label"])
    assert float(s["freshness_score"]) >= 85.0

    # Over-proofed collapsed dough (soft, zero bounce-back) -> ALERT
    over_proofed = FingerTouchFeatures(
        "Ring-Tip", peak_fz_n=1.8, peak_kpa=240.0, contact_area_mm2=72.0,
        compliance_mm2_per_n=40.0, crackle_drops=0.0, shear_ratio_mu=1.1,
        taxel_cv=0.25, hysteresis_pct=68.0, springback_pct=32.0,
        std_compliance_mm2_per_n=42.0, std_kpa=210.0, early_compliance_mm2_per_n=95.0,
        contact_duration_s=0.8,
    )
    assert classify_column_state(over_proofed, is_dough=True) == "underbaked_gummy"
    vmap2 = ColumnCarvingBreadMap(length_mm=180.0, width_mm=90.0, height_mm=50.0)
    vmap2.product_label = "Fresh Dough"
    s2 = vmap2.record_grasp([over_proofed], all_finger_names=["Ring-Tip"], override_xy_mm=(90.0, 0.0), vision_confirmed_bread=True)
    assert s2["qa_code"] == "ALERT"
    assert "Over-Proofed" in str(s2["qa_label"])

    # Matte-black glove resting on pale bright dough (zero frame diff vs ref_roi) is STILL detected!
    bright_dough = np.full((360, 480, 3), 210, dtype=np.uint8)
    cv2.rectangle(bright_dough, (130, 120), (210, 220), (15, 15, 15), -1)  # black glove finger
    ref_same = bright_dough[80:300, 80:400].copy()
    loc = locate_touch_in_roi(bright_dough, (80, 80, 400, 300), ref_same)
    assert loc is not None
    assert 120 <= loc[0] <= 220 and 110 <= loc[1] <= 230

    # Thumb-Tip low-pressure wide-pad dough press (ep_0059/ep_0060: 4.2 N, 192 kPa, 100% bounce) -> PASS!
    thumb_dough = FingerTouchFeatures(
        "Thumb-Tip", peak_fz_n=4.2, peak_kpa=192.0, contact_area_mm2=21.0,
        compliance_mm2_per_n=5.0, crackle_drops=0.0, shear_ratio_mu=0.16,
        taxel_cv=0.32, hysteresis_pct=15.0, springback_pct=85.0,
        std_compliance_mm2_per_n=6.9, std_kpa=144.0, early_compliance_mm2_per_n=10.4,
        contact_duration_s=1.2,
    )
    assert classify_column_state(thumb_dough, is_dough=True) == "fresh_soft"

    # Brick-hard dense unproofed dough (>= 1600 kPa) still REJECTS!
    brick_dough = FingerTouchFeatures(
        "Ring-Tip", peak_fz_n=6.5, peak_kpa=1750.0, contact_area_mm2=25.0,
        compliance_mm2_per_n=3.8, crackle_drops=0.0, shear_ratio_mu=0.25,
        taxel_cv=0.28, hysteresis_pct=5.0, springback_pct=95.0,
        std_compliance_mm2_per_n=9.0, std_kpa=820.0, early_compliance_mm2_per_n=14.0,
        contact_duration_s=0.9,
    )
    assert classify_column_state(brick_dough, is_dough=True) == "stale_hard"

    # Velcro-strap stuck-finger recovery: AutoTareTracker zeroes steady 0.95 N strap bias even while in_contact=True!
    from paxini_grip.voxel_map import AutoTareTracker

    tare = AutoTareTracker(["Thumb-Tip", "Middle-Tip"])
    fz_out = 0.95
    for step in range(40):
        _, _, fz_out = tare.apply("Middle-Tip", 0.0, 0.0, 0.95, t_s=step * 0.15, in_contact=True)
    assert fz_out < 0.25
