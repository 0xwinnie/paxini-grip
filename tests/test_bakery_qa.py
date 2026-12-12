"""Tests for Golden Fresh TPA Envelope, 72h Avrami Staling Forecaster, Factory ROI & Real Replay."""
import json
from pathlib import Path

import numpy as np
import pytest

from paxini_grip.bakery_qa import (
    build_golden_reference,
    compare_to_golden,
    compute_factory_roi,
    default_golden_reference,
    forecast_staling_avrami,
    load_golden_reference,
    normalize_episode_curve,
    save_golden_reference,
)


def test_golden_reference_build_roundtrip_and_comparison(tmp_path: Path):
    # Realistic press-and-release samples: (fx, fy, fz, area)
    samples = [
        (0.0, 0.0, 0.2, 15.0),
        (0.0, 0.0, 0.9, 45.0),
        (0.0, 0.0, 1.8, 76.0),
        (0.0, 0.0, 1.2, 60.0),
        (0.0, 0.0, 0.4, 30.0),
    ]
    curve = normalize_episode_curve(samples)
    assert curve is not None and len(curve[0]) == 20 and len(curve[3]) == 20

    ref = build_golden_reference("Golden Croissant", [62.0, 58.0], [92.0, 88.0], [1.0, 0.0], [curve])
    out = tmp_path / "golden.json"
    save_golden_reference(out, ref)
    loaded = load_golden_reference(out)
    assert loaded.is_custom and loaded.bread_type == "Golden Croissant"
    assert loaded.ref_compliance_mm2_per_n == pytest.approx(60.0)
    assert loaded.ref_springback_pct == pytest.approx(90.0)

    # Fresh loaf lands IN SPEC; stiff/collapsed stale loaf flags DRIFT
    c_fresh = compare_to_golden({"mean_compliance": 56.0, "mean_springback_pct": 88.0}, loaded)
    assert c_fresh["in_spec"] is True and "IN SPEC" in str(c_fresh["delta_line"])

    c_stale = compare_to_golden({"mean_compliance": 18.0, "mean_springback_pct": 42.0}, loaded)
    assert c_stale["in_spec"] is False and "DRIFT" in str(c_stale["delta_line"])


def test_avrami_72h_staling_forecast_fresh_vs_stale():
    fc_fresh = forecast_staling_avrami(
        freshness_score=94.0, mean_compliance=62.0, mean_springback_pct=96.0, mean_crackle=1.0
    )
    assert len(fc_fresh.hours) == 37 and fc_fresh.hours[-1] == pytest.approx(72.0)
    assert fc_fresh.remaining_shelf_life_h >= 34.0
    assert "SHIP REGIONAL" in fc_fresh.routing_action
    assert np.all(np.diff(fc_fresh.firmness_curve) > 0)

    fc_stale = forecast_staling_avrami(
        freshness_score=32.0, mean_compliance=9.5, mean_springback_pct=44.0, mean_crackle=0.0
    )
    assert fc_stale.remaining_shelf_life_h < 6.0
    assert "HOLD LOT" in fc_stale.routing_action


def test_factory_roi_and_replay_pipeline(tmp_path: Path):
    pytest.importorskip("rerun")
    from paxini_grip import tactile_mapper

    roi = compute_factory_roi([
        {"idx": 1, "bread": "Croissant", "freshness": "95/100", "bounce": "99%", "qa_code": "PASS"},
        {"idx": 2, "bread": "Baguette", "freshness": "38/100", "bounce": "42%", "qa_code": "REJECT"},
    ])
    assert roi["yield_pct"] == pytest.approx(50.0)
    assert roi["total_roi_usd_yr"] > 100_000.0

    # Replay a minimal recorded real-format JSONL session in-memory and save Golden Reference
    sess = tmp_path / "recorded.jsonl"
    events = [
        {"ts": "12:58:24", "event": "shape", "bread_type": "Croissant", "shape": "crescent", "size_mm": [120, 60, 50], "bi": 78.0},
        {
            "ts": "12:58:37", "event": "bread_grasp", "grasp": 1, "touch_uv": [0.45, 0.50],
            "peak_fz_n": 1.2, "peak_kpa": 190.0, "contact_area_mm2": 72.0, "compliance_mm2_per_n": 60.0,
            "crackle_drops": 1.0, "shear_ratio_mu": 0.4, "taxel_cv": 0.2, "hysteresis_pct": 8.0,
            "springback_pct": 92.0, "contact_duration_s": 0.6, "rise_time_s": 0.2, "spatial_roughness": 1.6,
        },
    ]
    sess.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    g_out = tmp_path / "golden_from_replay.json"

    rc = tactile_mapper.run_replay(
        sess, speed=0.0, golden_path=g_out, save_golden_label="Recorded Croissant", no_viewer=True
    )
    assert rc == 0 and g_out.exists()
    g_loaded = load_golden_reference(g_out)
    assert g_loaded.is_custom and g_loaded.bread_type == "Recorded Croissant"
    assert default_golden_reference().is_custom is False
