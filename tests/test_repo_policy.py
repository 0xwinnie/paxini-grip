"""Automated repository policy checks enforced during every pytest run.

Guarantees:
  - Rerun-only visualization (zero Streamlit/Gradio/Plotly/WebGL/Matplotlib inside paxini_grip)
  - Zero *dashboard*.py files
  - Zero mock mode inside paxini_grip/rerun_ui.py
  - pyproject.toml declares rerun-sdk and no banned UI dependencies
"""
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verifier():
    path = REPO_ROOT / "scripts" / "verify_repo.py"
    spec = importlib.util.spec_from_file_location("verify_repo", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_rerun_only_policy_passes():
    mod = _load_verifier()
    errors = mod.check_rerun_only_policy(REPO_ROOT)
    assert errors == [], "Policy violations:\n" + "\n".join(errors)


def test_cli_help_parses_cleanly():
    mod = _load_verifier()
    errors = mod.check_syntax_and_cli(REPO_ROOT)
    assert errors == [], "Syntax/CLI violations:\n" + "\n".join(errors)


def test_stream_gateway_invariant_passes_and_catches_raw_call(tmp_path):
    mod = _load_verifier()
    assert mod.check_stream_gateway_invariant(REPO_ROOT) == []

    # Proof: fails on a real past mistake (direct board.stream_auto_push call outside sensor.py)
    bad_pkg = tmp_path / "paxini_grip"
    bad_pkg.mkdir()
    (bad_pkg / "bad_viewer.py").write_text(
        "def run(hand, cfg):\n    for f in hand.stream_auto_push(config=cfg):\n        pass\n",
        encoding="utf-8",
    )
    errs = mod.check_stream_gateway_invariant(tmp_path)
    assert len(errs) == 1 and "stream_auto_push_resilient" in errs[0]


def test_board_worker_snapshot_fails_fast_on_stream_error():
    import pytest
    from paxini_grip.tactile_mapper import _BoardWorker

    w = _BoardWorker("/dev/cu.usbmodemFAKE", board_idx=0)
    w.error = RuntimeError("auto-push reg write failed, code 0x17")
    with pytest.raises(RuntimeError, match="code 0x17"):
        w.snapshot()
    seq, forces, dist = w.snapshot(raise_on_error=False)
    assert seq == 0 and forces == {} and dist == {}


def test_single_contact_detector_invariant_passes_and_catches_inline_formula(tmp_path):
    mod = _load_verifier()
    assert mod.check_single_contact_detector_invariant(REPO_ROOT) == []

    # Proof: fails on a real past mistake (inline is_active or if (fz >= ...))
    bad_pkg = tmp_path / "paxini_grip"
    bad_pkg.mkdir()
    (bad_pkg / "drifting_runner.py").write_text(
        "def step(fz, threshold_n, max_lsb, threshold_lsb):\n"
        "    is_active = (fz >= threshold_n) or (max_lsb >= threshold_lsb)\n"
        "    if (fz >= threshold_n) or (max_lsb >= threshold_lsb):\n"
        "        return True\n"
        "    return is_active\n",
        encoding="utf-8",
    )
    errs = mod.check_single_contact_detector_invariant(tmp_path)
    assert len(errs) == 2
    assert all("is_fingertip_contact" in e for e in errs)


def test_canonical_is_fingertip_contact_modes():
    from paxini_grip.voxel_map import is_fingertip_contact

    assert not is_fingertip_contact(1.5, [(0, 0, 2)] * 85, holding=True, relaxed=False)
    assert is_fingertip_contact(1.5, [(0, 0, 2)] * 85, holding=True, relaxed=True)
    assert not is_fingertip_contact(1.0, [(0, 0, 3), (0, 0, 3)], holding=False, relaxed=False)
    assert is_fingertip_contact(1.0, [(0, 0, 3), (0, 0, 3)], holding=True, relaxed=False)
    assert is_fingertip_contact(1.0, [(0, 0, 4), (0, 0, 3)], holding=False, relaxed=False)
    assert not is_fingertip_contact(0.1, [(0, 0, 9), (0, 0, 9)], holding=True, relaxed=True)
