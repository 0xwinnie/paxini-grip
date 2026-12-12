"""Tests for the 100% Rerun industrial Bread QA viewer."""
import numpy as np
import pytest

pytest.importorskip("rerun")

from paxini_grip import rerun_ui


def test_resolve_surface_coords_and_normals_gen4():
    coords, label = rerun_ui.resolve_surface_coords(85)
    assert coords.shape[0] >= 85 and coords.shape[1] == 3
    assert "PXSR-STDDP03E" in label or "85" in label
    normals = rerun_ui.compute_dome_normals(coords)
    assert normals.shape == coords.shape
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)


def test_compute_contact_metrics():
    coords, _ = rerun_ui.resolve_surface_coords(85)
    pts = [(0, 0, 0)] * 80 + [(1, -1, 4)] * 5
    m = rerun_ui.compute_contact_metrics(coords, 0.2, -0.1, 2.0, pts, 85)
    assert m["fz_n"] == pytest.approx(2.0)
    assert m["shear_n"] == pytest.approx(np.hypot(0.2, -0.1))
    assert m["area_mm2"] > 8.0  # 5 active taxels * ~2.08 mm²
    assert m["peak_kpa"] > 100.0  # 0.4 N on ~2.08 mm² ≈ 192 kPa


def test_build_blueprint_three_column_industrial():
    bp = rerun_ui.build_blueprint([("Ring-Tip", "ring_tip"), ("Little-Tip", "little_tip")])
    assert bp is not None


def test_score_press_episode_and_markdown():
    # Stale: high force, smooth unloading ramp must NOT trigger crackle drops
    stale = {
        "Ring-Tip": [(0.0, 0.0, x, 40.0) for x in (0.5, 1.5, 2.5, 3.4, 3.4, 2.0, 0.5)],
        "Little-Tip": [(0.0, 0.0, x, 38.0) for x in (0.5, 1.4, 2.4, 3.2, 3.2, 1.9, 0.4)],
    }
    v, s = rerun_ui.score_press_episode(stale, recovery_override=0.65)
    assert v["code"] == "REJECT" and s["crackle"] == 0.0 and s["peak_area"] == pytest.approx(39.0)

    # Hollow cavity: big L/R mismatch
    hollow = {
        "Ring-Tip": [(0.1, 0.0, x, 65.0) for x in (0.3, 0.9, 1.5, 1.5, 0.8, 0.3)],
        "Little-Tip": [(0.1, 0.0, x, 15.0) for x in (0.1, 0.2, 0.35, 0.35, 0.2, 0.1)],
    }
    v2, s2 = rerun_ui.score_press_episode(hollow, recovery_override=0.80)
    assert v2["code"] == "WARN"

    s["id"], s2["id"] = "#1", "#2"
    md = rerun_ui.format_qa_markdown([s, s2], v2)
    assert "WARN — Hollow / Uneven Crumb" in md and "Yield:" in md


def test_paxini_dp_s2716_capsule_field_and_moments():
    import rerun as rr

    cap_pos, cap_nrm = rerun_ui.build_paxini_capsule_field()
    assert cap_pos.shape[0] > 600 and cap_pos.shape[1] == 3
    np.testing.assert_allclose(np.linalg.norm(cap_nrm, axis=1), 1.0, atol=1e-4)
    # Exact 27 x 16 x 13 mm capsule envelope
    assert float(cap_pos[:, 1].max() - cap_pos[:, 1].min()) == pytest.approx(27.0, abs=0.5)
    assert float(cap_pos[:, 0].max() - cap_pos[:, 0].min()) == pytest.approx(16.0, abs=0.5)
    assert float(cap_pos[:, 2].max() - cap_pos[:, 2].min()) == pytest.approx(13.0, abs=0.5)

    coords, _ = rerun_ui.resolve_surface_coords(85)
    normals = rerun_ui.compute_dome_normals(coords)
    pts = [(0, 0, 0)] * 70 + [(3, -2, 18)] * 15
    m = rerun_ui.compute_contact_metrics(coords, 0.4, -0.2, 2.5, pts, 85)
    assert "mx_nmm" in m and "my_nmm" in m and "mz_nmm" in m

    rr.init("paxini_capsule_test", spawn=False)
    rerun_ui.log_finger_frame(rr, "ring_tip", coords, normals, m, pts, show_arrows=True)
