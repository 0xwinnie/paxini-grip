"""Tests for 2-Stage Open-Set BreadGate, Column-Carving Bread Voxel Map & Tactile Mapper."""
import numpy as np
import pytest

from paxini_grip.voxel_map import (
    BreadGate,
    ColumnCarvingBreadMap,
    FingerTouchFeatures,
    classify_column_state,
    extract_finger_touch_features,
    finger_anatomical_offsets,
    load_bread_gate,
    load_profiles,
    save_bread_gate,
    save_calibrated_profile,
)


def test_extract_finger_touch_features_timing_hysteresis_and_crackle():
    # Porous bread touch: high loading force, weaker unloading force (high hysteresis), 0.8s duration
    load_fz = [0.2, 0.7, 1.3, 1.9, 2.2]
    unload_fz = [1.4, 0.9, 0.5, 0.25, 0.1]
    fzs = load_fz + unload_fz
    ts = np.linspace(0.0, 0.8, len(fzs))
    samples = [(0.1, 0.0, fz, 45.0, 95.0, 0.3, float(t), 2.8) for fz, t in zip(fzs, ts)]
    ft = extract_finger_touch_features("Ring-Tip", samples)
    assert ft is not None
    assert ft.peak_fz_n == pytest.approx(2.2)
    assert ft.crackle_drops == 0.0  # unloading ramp must NOT trigger crackle drops
    assert ft.contact_duration_s == pytest.approx(0.8)
    assert ft.hysteresis_pct > 20.0
    assert ft.spatial_roughness == pytest.approx(2.8)

    # Zero-load flicker (<0.08 N) returns None
    noise = [(0.1, -0.1, 0.0, 0.0, 0.0, float("nan"), 0.01 * i, float("nan")) for i in range(10)]
    assert extract_finger_touch_features("Ring-Tip", noise) is None


def test_stage1_bread_gate_physics_rejects_tap_rigid_and_finger():
    gate = BreadGate()

    # 1. Brief tap (< 0.22 s) -> rejected
    tap = FingerTouchFeatures("Ring-Tip", 1.2, 90.0, 30.0, 25.0, 0.0, 0.1, contact_duration_s=0.10)
    r_tap = gate.evaluate([tap])
    assert not r_tap.is_bread and "Tap" in r_tap.category

    # 2. Rigid desk / phone hit (fast rise, tiny compliance, low hysteresis) -> rejected
    desk = FingerTouchFeatures(
        "Ring-Tip", 3.5, 280.0, 20.0, 6.0, 0.0, 0.05,
        hysteresis_pct=5.0, contact_duration_s=0.6, rise_time_s=0.03,
    )
    r_desk = gate.evaluate([desk])
    assert not r_desk.is_bread and "Rigid" in r_desk.category

    # 3. Elastic human finger touch (symmetric low hysteresis, low relax, 0 crackle, smooth pad) -> rejected
    finger = FingerTouchFeatures(
        "Ring-Tip", 1.5, 110.0, 48.0, 32.0, 0.0, 0.12,
        hysteresis_pct=8.0, relax_pct=4.0, contact_duration_s=0.8, rise_time_s=0.18, spatial_roughness=1.8,
    )
    r_finger = gate.evaluate([finger])
    assert not r_finger.is_bread and "Finger" in r_finger.category

    # 4. Real crusty bread (crackle + higher hysteresis + porous relaxation) -> accepted!
    bread = FingerTouchFeatures(
        "Ring-Tip", 1.4, 105.0, 50.0, 36.0, 3.0, 0.20,
        hysteresis_pct=38.0, relax_pct=22.0, contact_duration_s=0.9, rise_time_s=0.25, spatial_roughness=3.1,
    )
    r_bread = gate.evaluate([bread])
    assert r_bread.is_bread and r_bread.bread_prob > 0.8


def test_calibrated_bread_gate_roundtrip_and_map_protection(tmp_path):
    finger_obs = [
        FingerTouchFeatures("Ring-Tip", 1.6, 120.0, 42.0, 26.0, 0.0, 0.10,
                            hysteresis_pct=9.0, relax_pct=5.0, taxel_cv=0.22, rise_time_s=0.14, spatial_roughness=1.7)
        for _ in range(5)
    ]
    bread_obs = [
        FingerTouchFeatures("Ring-Tip", 1.3, 95.0, 54.0, 42.0, 3.5, 0.22,
                            hysteresis_pct=40.0, relax_pct=24.0, taxel_cv=0.45, rise_time_s=0.28, spatial_roughness=3.2)
        for _ in range(5)
    ]
    gate_path = tmp_path / "bread_gate.json"
    save_bread_gate(gate_path, bread_obs, {"Finger": finger_obs})
    gate = load_bread_gate(gate_path)
    assert gate.is_calibrated

    vmap = ColumnCarvingBreadMap(bread_gate=gate)
    # Poking with a finger MUST be rejected and MUST NOT carve the voxel map
    s_rej = vmap.record_grasp([finger_obs[0]], all_finger_names=("Ring-Tip", "Little-Tip"))
    assert s_rej["gate_is_bread"] is False
    assert s_rej["qa_code"] == "NOT_BREAD"
    assert s_rej["coverage_pct"] == 0.0 and s_rej["rejected_touches"] == 1

    # Touching with real bread MUST pass Stage-1 gate and carve the voxel map
    s_ok = vmap.record_grasp([bread_obs[0]], all_finger_names=("Ring-Tip", "Little-Tip"))
    assert s_ok["gate_is_bread"] is True
    assert s_ok["coverage_pct"] > 0.0 and s_ok["grasp_count"] == 1


def test_column_carving_bread_type_convergence_and_defect_localization():
    vmap = ColumnCarvingBreadMap(length_mm=180.0, width_mm=65.0, voxel_mm=5.0)
    fingers = ["Thumb", "Index", "Middle", "Ring"]

    baguette_grasp = [
        FingerTouchFeatures(
            f, peak_fz_n=1.4, peak_kpa=110.0, contact_area_mm2=52.0,
            compliance_mm2_per_n=37.0, crackle_drops=4.0, shear_ratio_mu=0.18,
            taxel_cv=0.25, hysteresis_pct=36.0, relax_pct=20.0, contact_duration_s=0.9,
        )
        for f in fingers
    ]
    s1 = vmap.record_grasp(baguette_grasp, all_finger_names=fingers)
    vmap.record_grasp(baguette_grasp, all_finger_names=fingers)
    s3 = vmap.record_grasp(baguette_grasp, all_finger_names=fingers)

    assert s3["coverage_pct"] > s1["coverage_pct"] > 0.0
    assert s3["bread_type"] == "Crusty Baguette / Bánh Mì"
    assert s3["bread_confidence_pct"] > s1["bread_confidence_pct"]
    assert s3["qa_code"] == "PASS"

    # Re-touching with a hollow cavity overwrites those columns and raises WARN
    hollow = [
        FingerTouchFeatures(
            f, peak_fz_n=0.35, peak_kpa=25.0, contact_area_mm2=55.0,
            compliance_mm2_per_n=155.0, crackle_drops=0.0, shear_ratio_mu=0.15,
            taxel_cv=1.35, hysteresis_pct=45.0, relax_pct=25.0, contact_duration_s=0.9,
        )
        for f in fingers
    ]
    s4 = vmap.record_grasp(hollow, all_finger_names=fingers)
    assert s4["qa_code"] == "WARN" and "x ≈" in str(s4["defect_zone"])

    centers, half_sizes, colors = vmap.to_voxel_boxes()
    assert centers.shape == half_sizes.shape == colors.shape


def test_soft_bun_and_profile_roundtrip(tmp_path):
    vmap_bun = ColumnCarvingBreadMap()
    bun = [
        FingerTouchFeatures(
            f, peak_fz_n=0.6, peak_kpa=35.0, contact_area_mm2=68.0,
            compliance_mm2_per_n=113.0, crackle_drops=0.0, shear_ratio_mu=0.10,
            taxel_cv=0.2, hysteresis_pct=32.0, relax_pct=18.0, contact_duration_s=0.8,
        )
        for f in ("Ring-Tip", "Little-Tip")
    ]
    vmap_bun.record_grasp(bun, all_finger_names=("Ring-Tip", "Little-Tip"))
    s = vmap_bun.record_grasp(bun, all_finger_names=("Ring-Tip", "Little-Tip"))
    assert s["bread_type"] == "Soft Milk Bun / Brioche" and s["qa_code"] == "PASS"

    stale_feat = FingerTouchFeatures("Ring-Tip", 3.2, 220.0, 25.0, 7.8, 0.0, 0.14)
    assert classify_column_state(stale_feat) == "stale_hard"

    p = tmp_path / "profiles.json"
    save_calibrated_profile(p, "Custom Banh Mi", bun)
    loaded = load_profiles(p)
    assert "Custom Banh Mi" in loaded
    assert len(finger_anatomical_offsets(4)) == 4


def test_vision_confirmed_bread_accepts_quick_and_stale_presses():
    vmap = ColumnCarvingBreadMap()
    # A 120 ms firm press on a thin baguette slice is rejected in blind mode as a tap,
    # but accepted and graded when Gemini Vision already confirmed bread in the frame.
    quick_slice = [
        FingerTouchFeatures(
            "Ring-Tip", peak_fz_n=1.2, peak_kpa=65.0, contact_area_mm2=58.0,
            compliance_mm2_per_n=48.3, crackle_drops=2.0, shear_ratio_mu=0.14,
            taxel_cv=0.22, hysteresis_pct=20.0, relax_pct=12.0, contact_duration_s=0.12,
        )
    ]
    s_blind = vmap.record_grasp(quick_slice, all_finger_names=("Ring-Tip",), vision_confirmed_bread=False)
    assert s_blind["gate_is_bread"] is False and s_blind["grasp_count"] == 0

    s_vis = vmap.record_grasp(quick_slice, all_finger_names=("Ring-Tip",), vision_confirmed_bread=True)
    assert s_vis["gate_is_bread"] is True and s_vis["grasp_count"] == 1

    # A rock-hard stale crust press also passes when Vision confirms it is bread (graded STALE, not desk!)
    stale_hard = [
        FingerTouchFeatures(
            "Ring-Tip", peak_fz_n=4.0, peak_kpa=240.0, contact_area_mm2=32.0,
            compliance_mm2_per_n=8.0, crackle_drops=0.0, shear_ratio_mu=0.10,
            taxel_cv=0.15, hysteresis_pct=5.0, relax_pct=2.0, contact_duration_s=0.35, rise_time_s=0.04,
        )
    ]
    s_stale = vmap.record_grasp(stale_hard, all_finger_names=("Ring-Tip",), vision_confirmed_bread=True)
    assert s_stale["gate_is_bread"] is True and s_stale["grasp_count"] == 2


def test_dynamic_silhouette_morphs_voxel_map_for_different_bread_shapes():
    vmap = ColumnCarvingBreadMap()

    # 1. Small flat baguette slice (65 x 50 x 20 mm) with circular mask
    yy, xx = np.mgrid[0:32, 0:32]
    circle_mask = (((xx - 16) ** 2 + (yy - 16) ** 2) <= 13 ** 2).astype(np.uint8) * 255
    n_slice = vmap.set_shape_from_vision(
        circle_mask, length_mm=65.0, width_mm=50.0, height_mm=20.0,
        shape_kind="slice", crust_rgb=(210, 165, 105),
    )
    assert n_slice > 50 and vmap.shape_from_vision
    assert vmap.length_mm == pytest.approx(65.0) and vmap.height_mm == pytest.approx(20.0)
    assert vmap.voxel_mm < 3.0  # fine voxel pitch for small bread slice
    slice_heights = [c.nominal_height_mm for c in vmap.columns]
    # Slice should have a relatively flat top (min/max >= 0.72)
    assert min(slice_heights) / max(slice_heights) >= 0.72

    # 2. Crescent croissant silhouette (140 x 85 x 42 mm) — hollow C-shape has lower fill than rectangle
    outer = ((xx - 16) ** 2 + (yy - 16) ** 2) <= 14 ** 2
    inner = ((xx - 16) ** 2 + (yy - 22) ** 2) <= 10 ** 2
    crescent_mask = (outer & (~inner)).astype(np.uint8) * 255
    n_crois = vmap.set_shape_from_vision(
        crescent_mask, length_mm=140.0, width_mm=85.0, height_mm=42.0,
        shape_kind="crescent", crust_rgb=(195, 130, 60),
    )
    assert n_crois > 40 and vmap.length_mm == pytest.approx(140.0)
    centers, half_sizes, colors = vmap.to_voxel_boxes()
    assert centers.shape == (n_crois, 3) and half_sizes.shape == (n_crois, 3)
    # Warm crust tint (R > B) on unexplored voxels
    assert float(colors[:, 0].mean()) > float(colors[:, 2].mean()) + 15.0


def test_press_and_bounceback_functional_test():
    # Good elastic bread: presses in and bounces back strongly (high springback_pct) -> PASS
    good_bounce = FingerTouchFeatures(
        "Ring-Tip", peak_fz_n=1.6, peak_kpa=75.0, contact_area_mm2=72.0,
        compliance_mm2_per_n=45.0, crackle_drops=0.0, shear_ratio_mu=0.12,
        taxel_cv=0.18, hysteresis_pct=18.0, springback_pct=82.0, relax_pct=8.0, contact_duration_s=0.6,
    )
    assert classify_column_state(good_bounce) == "fresh_soft"

    # Underbaked gummy dough: stays squished (low springback_pct < 48%) -> underbaked_gummy
    no_bounce = FingerTouchFeatures(
        "Ring-Tip", peak_fz_n=1.6, peak_kpa=75.0, contact_area_mm2=72.0,
        compliance_mm2_per_n=45.0, crackle_drops=0.0, shear_ratio_mu=0.12,
        taxel_cv=0.18, hysteresis_pct=65.0, springback_pct=35.0, relax_pct=12.0, contact_duration_s=0.6,
    )
    assert classify_column_state(no_bounce) == "underbaked_gummy"

    vmap = ColumnCarvingBreadMap()
    s = vmap.record_grasp([good_bounce], all_finger_names=("Ring-Tip",), vision_confirmed_bread=True)
    assert s["qa_code"] == "PASS" and s["mean_springback_pct"] == pytest.approx(82.0)


def test_deformable_textured_3d_mesh_and_double_bite_tpa():
    from paxini_grip.voxel_map import baker_root_cause_diagnosis

    vmap = ColumnCarvingBreadMap()
    yy, xx = np.mgrid[0:32, 0:32]
    sil = (((xx - 16) ** 2 + (yy - 16) ** 2) <= 13 ** 2).astype(np.uint8) * 255
    tex = np.full((64, 64, 3), (210, 155, 80), dtype=np.uint8)
    vmap.set_shape_from_vision(
        sil, length_mm=120.0, width_mm=65.0, height_mm=45.0,
        shape_kind="crescent", crust_rgb=(200, 150, 80), texture_rgb=tex,
    )

    verts_rest, tris, cols_rest = vmap.to_deformable_mesh()
    assert len(verts_rest) > 100 and len(tris) > 100
    assert cols_rest.shape == (len(verts_rest), 3)

    # Pressing the center at 2.5 N visibly indents the 3D mesh downward in real time!
    verts_press, tris_p, _ = vmap.to_deformable_mesh(live_contact=(60.0, 0.0, 2.5))
    assert len(tris_p) == len(tris)
    n_top = len(vmap.columns)
    assert float(verts_press[:n_top, 2].mean()) < float(verts_rest[:n_top, 2].mean()) - 0.3

    # Double-bite TPA on the same zone computes tpa_springiness_pct + Freshness Score
    bite = FingerTouchFeatures(
        "Ring-Tip", peak_fz_n=1.8, peak_kpa=85.0, contact_area_mm2=72.0,
        compliance_mm2_per_n=40.0, crackle_drops=1.0, shear_ratio_mu=0.14,
        taxel_cv=0.20, hysteresis_pct=12.0, springback_pct=88.0, relax_pct=6.0, contact_duration_s=0.6,
    )
    vmap.record_grasp([bite], all_finger_names=("Ring-Tip",), override_xy_mm=(60.0, 0.0), vision_confirmed_bread=True)
    s2 = vmap.record_grasp([bite], all_finger_names=("Ring-Tip",), override_xy_mm=(62.0, 1.0), vision_confirmed_bread=True)
    assert s2["freshness_score"] >= 82.0
    assert s2["tpa_springiness_pct"] >= 80.0
    diag = baker_root_cause_diagnosis(s2, visual_ok=True, browning_index=78.0)
    assert "spring-back" in diag.lower()

    zones = vmap.next_target_zones_uv()
    assert len(zones) == 3
    # Center zone is now explored; Left & Right targets still guide the operator
    assert any(z[0] == "CENTER" and z[3] is True for z in zones)
    assert any(z[0] == "LEFT" and z[3] is False for z in zones)


def test_tactile_mapper_rerun_blueprint():
    pytest.importorskip("rerun")
    from paxini_grip import tactile_mapper

    bp2 = tactile_mapper.build_mapper_blueprint([("Ring-Tip", "ring_tip"), ("Little-Tip", "little_tip")])
    bp4 = tactile_mapper.build_mapper_blueprint(
        [("B1-Thumb", "b1_thumb"), ("B1-Index", "b1_index"), ("B2-Middle", "b2_middle"), ("B2-Ring", "b2_ring")]
    )
    assert bp2 is not None and bp4 is not None
