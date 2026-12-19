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


def test_hardware_runners_mock_guard_catches_mock_in_challenge_runner(tmp_path):
    mod = _load_verifier()
    pkg = tmp_path / "paxini_grip"
    pkg.mkdir()
    (pkg / "rerun_ui.py").write_text("import rerun as rr\n", encoding="utf-8")
    (pkg / "challenge_runner.py").write_text(
        "def run_mock():\n    return '--mock'\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text('dependencies = ["rerun-sdk"]\n', encoding="utf-8")
    errs = mod.check_rerun_only_policy(tmp_path)
    assert any("challenge_runner.py" in e and "hardware-only" in e for e in errs)


def test_notebooks_and_secrets_invariant_passes_and_catches_real_mistakes(tmp_path):
    import json

    mod = _load_verifier()
    assert mod.check_notebooks_and_secrets_invariant(REPO_ROOT) == []

    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()
    # Proof 1: Colab IndentationError (real mistake from session) + missing weight keys
    bad_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": ["if True:\n    x = 1\n  else:\n    x = 2\n"],
                "outputs": [],
                "execution_count": None,
            }
        ],
    }
    (nb_dir / "train_paper_bag_broken.ipynb").write_text(json.dumps(bad_nb), encoding="utf-8")

    # Proof 2: Hardcoded secret token in Python module
    pkg = tmp_path / "paxini_grip"
    pkg.mkdir()
    fake_tok = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    (pkg / "leaked.py").write_text(f'TOKEN = "{fake_tok}"\n', encoding="utf-8")

    errs = mod.check_notebooks_and_secrets_invariant(tmp_path)
    assert any("syntax/indentation error" in e for e in errs), errs
    assert any("REQUIRED_WEIGHT_KEYS" in e for e in errs), errs
    assert any("Hugging Face token" in e for e in errs), errs


def test_cli_build_parser_covers_all_subcommands():
    import argparse
    from paxini_grip.cli import build_parser

    parser = build_parser()
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert subs
    names = set(subs[0].choices.keys())
    for required in ("viewer", "map", "replay", "calibrate-gate", "collect-bag", "challenge", "export-colab"):
        assert required in names, f"Missing CLI subcommand {required!r}"


def test_water_bottle_qa_status_is_non_bread_and_gen3_boost_cli_valid():
    import json
    from paxini_grip.blind_classifier import DEFAULT_QA_STATUS_MAP

    assert DEFAULT_QA_STATUS_MAP["water_bottle"] == "NON-BREAD"
    assert DEFAULT_QA_STATUS_MAP["fake_foam"] == "DECOY"

    meta_path = REPO_ROOT / "models" / "paper_bag_tacnet_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["qa_status_map"]["water_bottle"] == "NON-BREAD"

    spec = importlib.util.spec_from_file_location("gen3_boost", REPO_ROOT / "scripts" / "gen3_boost.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    assert "plan" in parser.format_help()
    assert "eval" in parser.format_help()
    assert "replay" in parser.format_help()
    assert "model-card" in parser.format_help()
    assert len(mod.GEN3_BOOST_TARGETS) == 3
    assert "YiChuLau/paxini-paper-bag-tactile-91hz" in mod.HF_PUBLIC_BUNDLE_URL

    card = mod.render_model_card(meta_path, REPO_ROOT / "models" / "paper_bag_tacnet.npz")
    assert "YiChuLau/paxini-paper-bag-tactile-91hz" in card
    assert "`NON-BREAD`" in card
    assert "colab.research.google.com/github/yichulau/paxini-grip" in card
