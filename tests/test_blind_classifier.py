"""Comprehensive tests for paxini_grip.blind_classifier, challenge_runner, and Colab notebook.

Covers:
  - Deterministic episode tensor extraction (28-dim physics + 6x64 temporal),
    2-finger & 4-finger inputs, NaN/Inf safety, force-scale invariance, and
    strict loading-phase-only crackle drop detection.
  - Bag-entry guard rejecting brief/light/narrow bag-wall brushes.
  - Pure-NumPy TacNet91Hz Conv1D + Linear parity against an independent reference
    loop (< 1e-5), save/load roundtrip, bootstrap model, and Mahalanobis OOD.
  - Tier-1 OnlineRecursiveAdapter (GOLD confirm, GOLD correction weight=2.0,
    SILVER vision-teacher, UNVERIFIED no-op, 3-touch live enrollment, undo,
    save_state/load_state).
  - Tier-2 merge_and_export_colab_bundle (multi-dir merge, UNVERIFIED filtering,
    sha256 deduplication, locked benchmark_split.json across Gen 1 -> Gen 2,
    correction sample_weight=2.0).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from paxini_grip.blind_classifier import (
    DEFAULT_MYSTERY_CLASSES,
    EMBED_DIM,
    MODEL_SCHEMA,
    PHYS_FEATURE_DIM,
    REQUIRED_WEIGHT_KEYS,
    SEQ_CHANNELS,
    SEQ_LEN,
    EpisodeTensors,
    OnlineRecursiveAdapter,
    TacNet91Hz,
    evaluate_bag_entry_guard,
    extract_episode_from_npz,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)


# ---------------------------------------------------------------------------
# Synthetic Tactile Episode Generators (Pure NumPy, Deterministic)
# ---------------------------------------------------------------------------


def _make_synthetic_episode(
    *,
    n_frames: int = 120,
    fps: float = 91.0,
    n_fingers: int = 2,
    n_taxels: int = 85,
    peak_fz: float = 4.0,
    compliance: float = 60.0,
    shear_mu: float = 0.18,
    hysteresis_factor: float = 0.85,
    taxel_roughness: float = 0.3,
    loading_drops: int = 0,
    unloading_drops: int = 0,
    active_taxels: int = 40,
    peak_kpa_per_n: float = 35.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build deterministic synthetic tactile episode arrays (ts, taxels, wrench, metrics, names)."""
    rng = np.random.default_rng(seed)
    ts = np.arange(n_frames, dtype=np.float64) / fps
    peak_idx = n_frames // 2

    # Smooth rise (0..peak_idx) and release (peak_idx..n_frames-1)
    t_load = np.linspace(0.0, 1.0, peak_idx + 1)
    t_unload = np.linspace(0.0, 1.0, n_frames - peak_idx)
    fz_load = peak_fz * np.sin(0.5 * np.pi * t_load)
    fz_unload = peak_fz * np.cos(0.5 * np.pi * t_unload)

    # Inject sharp micro-fracture drops ONLY on loading ramp if requested
    if loading_drops > 0:
        positions = np.linspace(int(0.2 * peak_idx), int(0.8 * peak_idx), loading_drops, dtype=int)
        for pos in positions:
            if 1 <= pos < len(fz_load) - 1:
                fz_load[pos] = max(0.05, fz_load[pos] - 0.18 * peak_fz)

    # Inject big drops ONLY on unloading ramp if requested (must NEVER count as crackle!)
    if unloading_drops > 0:
        positions = np.linspace(2, max(3, len(fz_unload) - 3), unloading_drops, dtype=int)
        for pos in positions:
            if 1 <= pos < len(fz_unload) - 1:
                fz_unload[pos] = max(0.0, fz_unload[pos] - 0.35 * peak_fz)
                if pos + 1 < len(fz_unload):
                    fz_unload[pos + 1] = min(peak_fz * 0.95, fz_unload[pos] + 0.25 * peak_fz)

    fz_curve = np.concatenate([fz_load, fz_unload[1:]])
    # Contact area scales linearly with compliance * Fz on load, and hysteresis_factor on unload
    area_load = compliance * fz_load
    area_unload = compliance * fz_unload * hysteresis_factor
    area_curve = np.concatenate([area_load, area_unload[1:]])

    kpa_curve = peak_kpa_per_n * fz_curve

    wrench = np.zeros((n_frames, n_fingers, 3), dtype=np.float64)
    metrics = np.zeros((n_frames, n_fingers, 3), dtype=np.float64)
    taxels = np.zeros((n_frames, n_fingers, n_taxels, 3), dtype=np.float64)

    # Base spatial profile across active dome taxels
    active_n = max(1, min(n_taxels, active_taxels))
    spatial_weights = np.zeros((n_taxels,), dtype=np.float64)
    if taxel_roughness > 0:
        raw_w = np.clip(1.0 + rng.normal(0.0, taxel_roughness, size=active_n), 0.1, 3.0)
    else:
        raw_w = np.ones((active_n,), dtype=np.float64)
    spatial_weights[:active_n] = raw_w / np.mean(raw_w)

    phase_angle = np.linspace(0.0, 2.0 * np.pi, n_frames)
    for fi in range(n_fingers):
        f_scale = 1.0 + 0.03 * (fi - (n_fingers - 1) / 2.0)
        fz_f = np.clip(fz_curve * f_scale, 0.0, None)
        shear_f = fz_f * shear_mu
        wrench[:, fi, 0] = shear_f * np.cos(phase_angle)
        wrench[:, fi, 1] = shear_f * np.sin(phase_angle)
        wrench[:, fi, 2] = fz_f

        metrics[:, fi, 0] = np.clip(area_curve * f_scale, 0.0, None)
        metrics[:, fi, 1] = np.clip(kpa_curve * f_scale, 0.0, None)
        metrics[:, fi, 2] = shear_f

        # Distribute normal force across active taxels (in LSB units, ~10 LSB/N)
        taxels[:, fi, :, 2] = (fz_f[:, None] * 10.0) * spatial_weights[None, :]
        taxels[:, fi, :, 0] = (wrench[:, fi, 0][:, None] * 2.0) * (spatial_weights[None, :] > 0)
        taxels[:, fi, :, 1] = (wrench[:, fi, 1][:, None] * 2.0) * (spatial_weights[None, :] > 0)

    names = [f"Finger-{i}" for i in range(n_fingers)]
    return ts, taxels, wrench, metrics, names


def _write_mock_dataset_dir(
    root: Path,
    episodes_spec: list[dict],
) -> Path:
    """Create a realistic dataset directory with manifest.json, episodes/*.npz, and *_meta.json."""
    ep_dir = root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    manifest_eps = []
    for idx, spec in enumerate(episodes_spec, start=1):
        ep_id = spec.get("episode_id", f"ep_{idx:04d}")
        ts, tax, wr, met, names = _make_synthetic_episode(
            peak_fz=spec.get("peak_fz", 4.0),
            compliance=spec.get("compliance", 60.0),
            loading_drops=spec.get("loading_drops", 0),
            seed=spec.get("seed", idx),
        )
        npz_rel = f"episodes/{ep_id}.npz"
        meta_rel = f"episodes/{ep_id}_meta.json"
        np.savez_compressed(
            root / npz_rel,
            timestamps_s=ts,
            tactile_taxels=tax.astype(np.float32),
            resultant_wrench=wr.astype(np.float32),
            contact_metrics=met.astype(np.float32),
        )
        meta = {
            "episode_id": ep_id,
            "object_label": spec["label"],
            "sample_id": spec["sample_id"],
            "trust_tier": spec.get("trust_tier", "GOLD"),
            "was_correction": spec.get("was_correction", False),
            "n_frames": int(len(ts)),
            "duration_s": float(ts[-1] - ts[0]),
            "finger_names": names,
            "npz_file": npz_rel,
            "meta_file": meta_rel,
        }
        (root / meta_rel).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest_eps.append(meta)

    manifest = {
        "schema": "paxini_visuo_tactile_v1",
        "episode_count": len(manifest_eps),
        "episodes": manifest_eps,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# 1. Shared Deterministic Extractor Tests
# ---------------------------------------------------------------------------


class TestExtractEpisodeTensors:
    def test_shapes_dtypes_and_determinism(self):
        ts, tax, wr, met, names = _make_synthetic_episode(n_fingers=2, seed=7)
        ep1 = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        ep2 = extract_episode_tensors(ts, tax, wr, met, finger_names=names)

        assert isinstance(ep1, EpisodeTensors)
        assert ep1.x_phys.shape == (PHYS_FEATURE_DIM,)
        assert ep1.x_phys.dtype == np.float32
        assert ep1.x_seq.shape == (SEQ_CHANNELS, SEQ_LEN)
        assert ep1.x_seq.dtype == np.float32
        assert np.all(np.isfinite(ep1.x_phys))
        assert np.all(np.isfinite(ep1.x_seq))

        # Bit-for-bit determinism
        np.testing.assert_array_equal(ep1.x_phys, ep2.x_phys)
        np.testing.assert_array_equal(ep1.x_seq, ep2.x_seq)
        assert ep1.summary == ep2.summary

        # Required summary keys
        for key in (
            "compliance_mm2_per_n",
            "crackle_drops",
            "crackle_fft_power",
            "hysteresis_pct",
            "springback_pct",
            "relax_pct",
            "shear_ratio_mu",
            "taxel_cv",
            "peak_kpa_per_n",
            "peak_fz_n",
            "duration_s",
            "active_fingers",
        ):
            assert key in ep1.summary
            assert np.isfinite(ep1.summary[key])

    def test_nan_and_inf_safety(self):
        ts, tax, wr, met, names = _make_synthetic_episode(n_fingers=2, seed=11)
        ts[5] = np.nan
        ts[10] = np.inf
        tax[15, 0, 3, 2] = np.nan
        tax[20, 1, 7, 2] = -np.inf
        wr[25, 0, 2] = np.inf
        wr[30, 1, 0] = np.nan
        met[35, 0, 0] = np.nan
        met[40, 1, 1] = np.inf

        ep = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        assert ep.x_phys.shape == (PHYS_FEATURE_DIM,)
        assert ep.x_seq.shape == (SEQ_CHANNELS, SEQ_LEN)
        assert np.all(np.isfinite(ep.x_phys))
        assert np.all(np.isfinite(ep.x_seq))
        assert all(np.isfinite(v) for v in ep.summary.values())

    def test_force_scale_invariance(self):
        """Light (3N) vs firm (6N) linear squeeze on the same material must yield matching scale-invariant tensors."""
        ts, tax1, wr1, met1, names = _make_synthetic_episode(
            peak_fz=3.0, compliance=65.0, shear_mu=0.22, loading_drops=3, seed=42
        )
        # Scale forces, taxels, contact area, and peak pressure uniformly by 2x
        scale = 2.0
        ep_light = extract_episode_tensors(ts, tax1, wr1, met1, finger_names=names)
        ep_firm = extract_episode_tensors(
            ts, tax1 * scale, wr1 * scale, met1 * scale, finger_names=names
        )

        # Sequence tensor is peak-normalized across all 6 channels
        np.testing.assert_allclose(ep_light.x_seq, ep_firm.x_seq, atol=1e-4, rtol=1e-4)

        # Scale-invariant physics features must agree closely
        scale_invariant_indices = [
            0, 1,           # early & peak compliance
            2, 3, 4, 5, 6,  # Yuan 5-stage ratios
            7, 8, 9,        # crackle drops & loading FFT bandpower
            10, 11, 12,     # hysteresis, springback, relaxation
            13, 14, 15, 16, # shear mu stats & reversals
            17, 18,         # taxel CV & roughness
            19, 20,         # peak kPa/N & active taxel fraction
            21, 22, 23,     # timing & ratio
            24, 25, 26, 27, # finger counts, CVs, normalized slope
        ]
        np.testing.assert_allclose(
            ep_light.x_phys[scale_invariant_indices],
            ep_firm.x_phys[scale_invariant_indices],
            atol=1e-3,
            rtol=1e-2,
        )

    def test_two_finger_and_four_finger_support_and_npz_roundtrip(self, tmp_path: Path):
        for n_f in (2, 4):
            ts, tax, wr, met, names = _make_synthetic_episode(n_fingers=n_f, seed=100 + n_f)
            ep = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
            assert ep.x_phys.shape == (PHYS_FEATURE_DIM,)
            assert ep.x_seq.shape == (SEQ_CHANNELS, SEQ_LEN)
            assert ep.x_phys[24] == pytest.approx(float(n_f))
            assert len(ep.finger_names) == n_f

            # Also verify metrics_seq=None fallback path
            ep_no_met = extract_episode_tensors(ts, tax, wr, metrics_seq=None, finger_names=names)
            assert ep_no_met.x_phys.shape == (PHYS_FEATURE_DIM,)
            assert np.all(np.isfinite(ep_no_met.x_phys))

            # Verify extract_episode_from_npz roundtrip
            npz_path = tmp_path / f"ep_{n_f}f.npz"
            meta_path = tmp_path / f"ep_{n_f}f_meta.json"
            np.savez_compressed(
                npz_path,
                timestamps_s=ts,
                tactile_taxels=tax,
                resultant_wrench=wr,
                contact_metrics=met,
            )
            meta_path.write_text(json.dumps({"finger_names": names}), encoding="utf-8")
            ep_loaded = extract_episode_from_npz(npz_path)
            np.testing.assert_allclose(ep_loaded.x_phys, ep.x_phys, atol=1e-6)
            np.testing.assert_allclose(ep_loaded.x_seq, ep.x_seq, atol=1e-6)
            assert ep_loaded.finger_names == tuple(names)

    def test_strict_loading_phase_only_crackle_detection(self):
        """Inject massive force drops ONLY on the unloading ramp and assert crackle_drops == 0!"""
        ts, tax, wr, met, names = _make_synthetic_episode(
            peak_fz=5.0,
            loading_drops=0,
            unloading_drops=6,
            seed=21,
        )
        ep_unload_only = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        assert ep_unload_only.x_phys[7] == 0.0, "crackle_drops_mean must ignore unloading ramp drops"
        assert ep_unload_only.x_phys[8] == 0.0, "crackle_drops_max must ignore unloading ramp drops"
        assert ep_unload_only.summary["crackle_drops"] == 0.0

        # Sanity check: drops on the loading ramp ARE detected
        ts_l, tax_l, wr_l, met_l, names_l = _make_synthetic_episode(
            peak_fz=5.0,
            loading_drops=4,
            unloading_drops=0,
            seed=21,
        )
        ep_load = extract_episode_tensors(ts_l, tax_l, wr_l, met_l, finger_names=names_l)
        assert ep_load.x_phys[7] >= 3.0
        assert ep_load.x_phys[8] >= 3.0
        assert ep_load.summary["crackle_drops"] >= 3.0


# ---------------------------------------------------------------------------
# 2. Bag-Entry Guard Tests
# ---------------------------------------------------------------------------


class TestBagEntryGuard:
    def test_rejects_short_light_and_narrow_bag_brushes(self):
        # Too brief (< 0.45s)
        res_short = evaluate_bag_entry_guard(duration_s=0.25, peak_fz_n=3.5, active_taxels=20)
        assert not res_short.accepted
        assert "brief" in res_short.reason.lower() or "0.45" in res_short.reason

        # Too light (< 1.0N)
        res_light = evaluate_bag_entry_guard(duration_s=1.2, peak_fz_n=0.65, active_taxels=20)
        assert not res_light.accepted
        assert "force" in res_light.reason.lower() or "1.00" in res_light.reason

        # Too narrow (< 4 active taxels)
        res_narrow = evaluate_bag_entry_guard(duration_s=1.2, peak_fz_n=2.5, active_taxels=2)
        assert not res_narrow.accepted
        assert "taxel" in res_narrow.reason.lower()

        # Combined bag-wall brush via EpisodeTensors
        ts, tax, wr, met, names = _make_synthetic_episode(
            n_frames=20, fps=91.0, peak_fz=0.5, active_taxels=2, seed=5
        )
        ep_brush = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        res_ep_brush = evaluate_bag_entry_guard(ep_brush)
        assert not res_ep_brush.accepted

    def test_accepts_valid_deliberate_grasp(self):
        res_scalar = evaluate_bag_entry_guard(duration_s=1.3, peak_fz_n=3.2, active_taxels=24)
        assert res_scalar.accepted
        assert res_scalar.duration_s == pytest.approx(1.3)
        assert res_scalar.peak_fz_n == pytest.approx(3.2)
        assert res_scalar.active_taxels == 24

        ts, tax, wr, met, names = _make_synthetic_episode(
            n_frames=130, fps=91.0, peak_fz=3.5, active_taxels=30, seed=9
        )
        ep_valid = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        res_ep = evaluate_bag_entry_guard(ep_valid)
        assert res_ep.accepted


# ---------------------------------------------------------------------------
# 3. Pure-NumPy TacNet91Hz Tests
# ---------------------------------------------------------------------------


def _reference_conv1d_loop(x: np.ndarray, w: np.ndarray, b: np.ndarray, padding: int) -> np.ndarray:
    """Independent nested-loop Conv1D reference implementation (float64 accumulation)."""
    c_out, c_in, k = w.shape
    l_in = x.shape[1]
    l_out = l_in + 2 * padding - k + 1
    out = np.zeros((c_out, l_out), dtype=np.float64)
    for oc in range(c_out):
        for t in range(l_out):
            acc = float(b[oc])
            for ic in range(c_in):
                for ki in range(k):
                    src_t = t + ki - padding
                    if 0 <= src_t < l_in:
                        acc += float(w[oc, ic, ki]) * float(x[ic, src_t])
            out[oc, t] = acc
    return out.astype(np.float32)


def _reference_tacnet_forward(
    model: TacNet91Hz, x_phys: np.ndarray, x_seq: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Completely independent reference forward pass using scalar loops."""
    xp = np.clip(
        (x_phys.astype(np.float64) - model.phys_mean.astype(np.float64)) / np.maximum(
            model.phys_std.astype(np.float64), 1e-6
        ),
        -8.0,
        8.0,
    )
    xs = np.clip(
        (x_seq.astype(np.float64) - model.seq_mean[:, None].astype(np.float64)) / np.maximum(
            model.seq_std[:, None].astype(np.float64), 1e-6
        ),
        -8.0,
        8.0,
    )

    h1 = np.maximum(_reference_conv1d_loop(xs, model.conv1_w, model.conv1_b, padding=2), 0.0)
    h2 = np.maximum(_reference_conv1d_loop(h1, model.conv2_w, model.conv2_b, padding=1), 0.0)

    seq_feat = np.concatenate([np.mean(h2, axis=1), np.max(h2, axis=1)], axis=0).astype(np.float64)
    phys_feat = np.maximum(model.phys_w.astype(np.float64) @ xp + model.phys_b.astype(np.float64), 0.0)
    fused = np.concatenate([seq_feat, phys_feat], axis=0)
    z = np.maximum(model.fuse_w.astype(np.float64) @ fused + model.fuse_b.astype(np.float64), 0.0)
    logits = model.head_w.astype(np.float64) @ z + model.head_b.astype(np.float64)

    temp = max(float(model.temperature[0]), 1e-3)
    scaled = logits / temp
    scaled = scaled - np.max(scaled)
    e = np.exp(scaled)
    probs = e / np.sum(e)
    return logits.astype(np.float32), probs.astype(np.float32), z.astype(np.float32)


class TestTacNet91Hz:
    def test_forward_pass_matches_independent_reference_loop(self):
        rng = np.random.default_rng(1234)
        n_c = 5
        weights = {
            "conv1_w": rng.normal(0.0, 0.2, size=(24, SEQ_CHANNELS, 5)).astype(np.float32),
            "conv1_b": rng.normal(0.0, 0.1, size=(24,)).astype(np.float32),
            "conv2_w": rng.normal(0.0, 0.2, size=(32, 24, 3)).astype(np.float32),
            "conv2_b": rng.normal(0.0, 0.1, size=(32,)).astype(np.float32),
            "phys_w": rng.normal(0.0, 0.2, size=(32, PHYS_FEATURE_DIM)).astype(np.float32),
            "phys_b": rng.normal(0.0, 0.1, size=(32,)).astype(np.float32),
            "fuse_w": rng.normal(0.0, 0.2, size=(EMBED_DIM, 96)).astype(np.float32),
            "fuse_b": rng.normal(0.0, 0.1, size=(EMBED_DIM,)).astype(np.float32),
            "head_w": rng.normal(0.0, 0.2, size=(n_c, EMBED_DIM)).astype(np.float32),
            "head_b": rng.normal(0.0, 0.1, size=(n_c,)).astype(np.float32),
            "phys_mean": rng.normal(0.0, 1.0, size=(PHYS_FEATURE_DIM,)).astype(np.float32),
            "phys_std": rng.uniform(0.5, 2.5, size=(PHYS_FEATURE_DIM,)).astype(np.float32),
            "seq_mean": rng.normal(0.0, 0.5, size=(SEQ_CHANNELS,)).astype(np.float32),
            "seq_std": rng.uniform(0.2, 1.5, size=(SEQ_CHANNELS,)).astype(np.float32),
            "temperature": np.array([1.35], dtype=np.float32),
            "class_centroids": rng.normal(0.0, 0.5, size=(n_c, EMBED_DIM)).astype(np.float32),
            "ood_inv_cov": np.eye(EMBED_DIM, dtype=np.float32),
            "ood_threshold": np.array([5.0], dtype=np.float32),
        }
        meta = {"schema": MODEL_SCHEMA, "model_generation": 1, "class_names": list(DEFAULT_MYSTERY_CLASSES)}
        model = TacNet91Hz(weights=weights, meta=meta)

        x_phys = rng.normal(0.0, 2.0, size=(PHYS_FEATURE_DIM,)).astype(np.float32)
        x_seq = rng.normal(0.0, 1.0, size=(SEQ_CHANNELS, SEQ_LEN)).astype(np.float32)

        logits, probs, z, ood_dist, is_ood = model.forward(x_phys, x_seq)
        ref_logits, ref_probs, ref_z = _reference_tacnet_forward(model, x_phys, x_seq)

        assert float(np.max(np.abs(logits - ref_logits))) < 1e-5
        assert float(np.max(np.abs(probs - ref_probs))) < 1e-5
        assert float(np.max(np.abs(z - ref_z))) < 1e-5
        assert np.isclose(float(np.sum(probs)), 1.0, atol=1e-5)
        assert np.isfinite(ood_dist)
        assert isinstance(is_ood, bool)

    def test_save_load_roundtrip(self, tmp_path: Path):
        model = TacNet91Hz.create_bootstrap_model()
        model.model_generation = 2
        model.total_episodes = 140
        model.holdout_accuracy = 0.94
        model.accuracy_history = [{"generation": 1, "holdout_accuracy": 0.89}, {"generation": 2, "holdout_accuracy": 0.94}]

        npz_path = tmp_path / "paper_bag_tacnet.npz"
        w_out, m_out = model.save(npz_path)
        assert w_out.exists()
        assert m_out.exists()

        with np.load(w_out) as data:
            assert set(REQUIRED_WEIGHT_KEYS).issubset(set(data.files))

        loaded = TacNet91Hz.load(w_out)
        assert loaded.schema == MODEL_SCHEMA
        assert loaded.model_generation == 2
        assert loaded.total_episodes == 140
        assert loaded.holdout_accuracy == pytest.approx(0.94)
        assert loaded.class_names == model.class_names

        ts, tax, wr, met, names = _make_synthetic_episode(loading_drops=3, seed=17)
        ep = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        p1 = model.predict(ep)
        p2 = loaded.predict(ep)
        assert p1.predicted_class == p2.predicted_class
        assert p1.confidence == pytest.approx(p2.confidence, abs=1e-6)
        np.testing.assert_allclose(p1.embedding, p2.embedding, atol=1e-6)

    def test_bootstrap_model_out_of_the_box(self):
        model = TacNet91Hz.create_bootstrap_model()
        assert model.model_generation == 0
        assert tuple(model.class_names) == DEFAULT_MYSTERY_CLASSES

        # Flaky croissant: loading crackle drops + rough dome
        ts_c, tax_c, wr_c, met_c, names_c = _make_synthetic_episode(
            compliance=68.0, loading_drops=4, taxel_roughness=0.75, peak_kpa_per_n=32.0, seed=1
        )
        pred_c = model.predict(extract_episode_tensors(ts_c, tax_c, wr_c, met_c, finger_names=names_c))
        assert pred_c.predicted_class == "flaky_croissant"
        assert pred_c.qa_status == "PASS"
        assert pred_c.source == "bootstrap"
        assert len(pred_c.spoken_text) > 10

        # Stale baguette: rigid low compliance, high kPa/N, zero crackle
        ts_s, tax_s, wr_s, met_s, names_s = _make_synthetic_episode(
            compliance=18.0, loading_drops=0, peak_kpa_per_n=120.0, active_taxels=18, seed=2
        )
        pred_s = model.predict(extract_episode_tensors(ts_s, tax_s, wr_s, met_s, finger_names=names_s))
        assert pred_s.predicted_class == "stale_baguette"
        assert pred_s.qa_status == "REJECT"

    def test_mahalanobis_ood_detection(self):
        model = TacNet91Hz.create_bootstrap_model()

        # Exact class centroid should have 0 Mahalanobis distance (in-distribution)
        d_in = model.mahalanobis_distance(model.class_centroids[0])
        assert d_in < 1e-4

        # Far-out synthetic embedding must exceed ood_threshold
        far_z = model.class_centroids[0] + 50.0
        d_out = model.mahalanobis_distance(far_z)
        assert d_out > float(model.ood_threshold[0])

        # Extreme out-of-distribution physics vector triggers is_ood in forward/predict
        extreme_phys = np.full((PHYS_FEATURE_DIM,), 5000.0, dtype=np.float32)
        extreme_seq = np.zeros((SEQ_CHANNELS, SEQ_LEN), dtype=np.float32)
        _, _, _, ood_dist, is_ood = model.forward(extreme_phys, extreme_seq)
        assert ood_dist > float(model.ood_threshold[0])
        assert is_ood is True

        ep_ood = EpisodeTensors(
            x_phys=extreme_phys,
            x_seq=extreme_seq,
            summary={"compliance_mm2_per_n": 0.0},
            finger_names=("Finger-0", "Finger-1"),
            n_frames=64,
            duration_s=1.0,
            peak_fz_n=4.0,
            active_taxels_peak=20,
        )
        pred_ood = model.predict(ep_ood)
        assert pred_ood.is_ood is True
        assert pred_ood.qa_status == "UNKNOWN"
        assert "Unknown" in pred_ood.spoken_text or "teach" in pred_ood.spoken_text.lower()


# ---------------------------------------------------------------------------
# 4. Tier-1 OnlineRecursiveAdapter Tests
# ---------------------------------------------------------------------------


class TestOnlineRecursiveAdapter:
    def _make_ep(self, **kwargs) -> EpisodeTensors:
        ts, tax, wr, met, names = _make_synthetic_episode(**kwargs)
        return extract_episode_tensors(ts, tax, wr, met, finger_names=names)

    def test_trust_tiers_gold_silver_correction_and_unverified_noop(self):
        backbone = TacNet91Hz.create_bootstrap_model()
        adapter = OnlineRecursiveAdapter(backbone)
        ep1 = self._make_ep(compliance=68.0, loading_drops=4, seed=10)
        ep2 = self._make_ep(compliance=20.0, loading_drops=0, peak_kpa_per_n=110.0, seed=11)
        ep3 = self._make_ep(compliance=90.0, loading_drops=0, peak_kpa_per_n=22.0, seed=12)

        pred_before = adapter.predict(ep1)

        # UNVERIFIED must NEVER mutate weights, samples, or telemetry
        ok_unv = adapter.update(ep1, "raw_dough", trust_tier="UNVERIFIED", was_correction=True)
        assert ok_unv is False
        assert adapter.online_updates == 0
        assert adapter.gold_updates == 0
        assert adapter.silver_updates == 0
        assert adapter.corrections == 0
        assert len(adapter._samples) == 0
        pred_after_unv = adapter.predict(ep1)
        assert pred_after_unv.probabilities == pred_before.probabilities

        # GOLD confirm -> weight = 1.0
        assert adapter.update(ep1, "flaky_croissant", trust_tier="GOLD", was_correction=False) is True
        assert adapter._samples[-1].weight == pytest.approx(1.0)
        assert adapter.online_updates == 1
        assert adapter.gold_updates == 1
        assert adapter.corrections == 0

        # GOLD correction -> weight = 2.0
        assert adapter.update(ep2, "stale_baguette", trust_tier="GOLD", was_correction=True) is True
        assert adapter._samples[-1].weight == pytest.approx(2.0)
        assert adapter.online_updates == 2
        assert adapter.gold_updates == 2
        assert adapter.corrections == 1

        # SILVER vision-teacher -> weight = 0.7
        assert adapter.update(ep3, "fresh_soft_bun", trust_tier="SILVER", was_correction=False) is True
        assert adapter._samples[-1].weight == pytest.approx(0.7)
        assert adapter.online_updates == 3
        assert adapter.silver_updates == 1
        assert adapter.corrections == 1

        tel = adapter.telemetry()
        assert tel["online_updates"] == 3
        assert tel["gold_updates"] == 2
        assert tel["silver_updates"] == 1
        assert tel["corrections"] == 1

    def test_three_touch_live_enrollment_classifies_fourth_touch(self):
        backbone = TacNet91Hz.create_bootstrap_model()
        adapter = OnlineRecursiveAdapter(backbone)

        # Distinct new material: crunchy pretzel (high shear, high stiffness, moderate crackle)
        enroll_eps = [
            self._make_ep(
                compliance=32.0,
                shear_mu=0.65,
                loading_drops=5,
                taxel_roughness=0.95,
                peak_kpa_per_n=85.0,
                seed=200 + i,
            )
            for i in range(3)
        ]
        info = adapter.enroll_new_class(
            "pretzel_twist",
            enroll_eps,
            display_name="Salted Pretzel Twist",
            qa_status="PASS",
        )
        assert info["label"] == "pretzel_twist"
        assert info["n_episodes"] == 3
        assert "pretzel_twist" in adapter.enrolled_classes
        assert "pretzel_twist" in adapter.class_names

        # 4th touch of the same newly enrolled material (slightly different seed/force)
        fourth_ep = self._make_ep(
            peak_fz=4.8,
            compliance=33.0,
            shear_mu=0.64,
            loading_drops=5,
            taxel_roughness=0.92,
            peak_kpa_per_n=84.0,
            seed=299,
        )
        pred = adapter.predict(fourth_ep)
        assert pred.predicted_class == "pretzel_twist"
        assert pred.display_name == "Salted Pretzel Twist"
        assert pred.source == "online_enrolled"
        assert pred.is_ood is False
        assert pred.probabilities["pretzel_twist"] > 0.5

    def test_undo_restores_prior_state_cleanly(self):
        backbone = TacNet91Hz.create_bootstrap_model()
        adapter = OnlineRecursiveAdapter(backbone)
        ep_base = self._make_ep(compliance=65.0, loading_drops=3, seed=30)

        assert adapter.undo() is False  # empty undo stack

        # First update
        adapter.update(ep_base, "flaky_croissant", trust_tier="GOLD", was_correction=False)
        pred_step1 = adapter.predict(ep_base)
        tel_step1 = adapter.telemetry()

        # Enroll a new class
        enroll_eps = [self._make_ep(compliance=30.0, shear_mu=0.7, seed=40 + i) for i in range(3)]
        adapter.enroll_new_class("mystery_waffle", enroll_eps)
        assert "mystery_waffle" in adapter.enrolled_classes
        assert adapter.online_updates == 4

        # Undo enrollment -> should cleanly return to step 1
        assert adapter.undo() is True
        assert "mystery_waffle" not in adapter.enrolled_classes
        assert "mystery_waffle" not in adapter.class_names
        assert adapter.telemetry() == tel_step1
        pred_after_undo = adapter.predict(ep_base)
        assert pred_after_undo.probabilities == pytest.approx(pred_step1.probabilities, abs=1e-6)

        # Undo step 1 -> clean initial state
        assert adapter.undo() is True
        assert adapter.online_updates == 0
        assert len(adapter._samples) == 0

    def test_save_and_load_state_roundtrip(self, tmp_path: Path):
        backbone = TacNet91Hz.create_bootstrap_model()
        adapter = OnlineRecursiveAdapter(backbone)
        ep_a = self._make_ep(compliance=70.0, loading_drops=4, seed=50)
        ep_b = self._make_ep(compliance=31.0, shear_mu=0.68, loading_drops=5, peak_kpa_per_n=88.0, seed=51)

        adapter.update(ep_a, "flaky_croissant", trust_tier="GOLD", was_correction=True)
        adapter.enroll_new_class(
            "sesame_bagel",
            [
                self._make_ep(compliance=30.0, shear_mu=0.66, loading_drops=5, peak_kpa_per_n=86.0, seed=60 + i)
                for i in range(3)
            ],
            display_name="Sesame Bagel",
        )
        pred_orig = adapter.predict(ep_b)
        tel_orig = adapter.telemetry()

        state_path = tmp_path / "online_state.npz"
        adapter.save_state(state_path)
        assert state_path.exists()

        restored = OnlineRecursiveAdapter(backbone)
        assert restored.load_state(state_path) is True
        assert restored.telemetry() == tel_orig
        assert restored.enrolled_classes == ["sesame_bagel"]

        pred_restored = restored.predict(ep_b)
        assert pred_restored.predicted_class == pred_orig.predicted_class
        assert pred_restored.confidence == pytest.approx(pred_orig.confidence, abs=1e-6)
        assert pred_restored.probabilities == pytest.approx(pred_orig.probabilities, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Tier-2 Colab Merger & Locked Benchmark Split Tests
# ---------------------------------------------------------------------------


class TestMergeAndExportColabBundle:
    def test_merge_dedup_skip_unverified_weights_and_locked_split(self, tmp_path: Path):
        # Dataset 1: 4 samples of flaky_croissant + 4 samples of stale_baguette + 1 UNVERIFIED
        ds1_specs = [
            {"label": "flaky_croissant", "sample_id": "crois_1", "trust_tier": "GOLD", "seed": 1},
            {"label": "flaky_croissant", "sample_id": "crois_2", "trust_tier": "GOLD", "seed": 2},
            {"label": "flaky_croissant", "sample_id": "crois_3", "trust_tier": "SILVER", "seed": 3},
            {"label": "flaky_croissant", "sample_id": "crois_4", "trust_tier": "GOLD", "seed": 4},
            {"label": "stale_baguette", "sample_id": "bag_1", "trust_tier": "GOLD", "seed": 5},
            {"label": "stale_baguette", "sample_id": "bag_2", "trust_tier": "GOLD", "seed": 6},
            {"label": "stale_baguette", "sample_id": "bag_3", "trust_tier": "GOLD", "seed": 7},
            {"label": "stale_baguette", "sample_id": "bag_4", "trust_tier": "GOLD", "seed": 8},
            {"label": "stale_baguette", "sample_id": "bag_unv", "trust_tier": "UNVERIFIED", "seed": 9},
        ]
        # Dataset 2: 1 exact duplicate of seed=1, 1 human correction (weight=2.0), 1 UNVERIFIED
        ds2_specs = [
            {"label": "flaky_croissant", "sample_id": "crois_1", "trust_tier": "GOLD", "seed": 1},  # dup!
            {
                "label": "flaky_croissant",
                "sample_id": "crois_5",
                "trust_tier": "GOLD",
                "was_correction": True,
                "seed": 10,
            },
            {"label": "flaky_croissant", "sample_id": "crois_unv", "trust_tier": "UNVERIFIED", "seed": 11},
        ]
        ds1 = _write_mock_dataset_dir(tmp_path / "ds1", ds1_specs)
        ds2 = _write_mock_dataset_dir(tmp_path / "ds2", ds2_specs)

        split_path = tmp_path / "benchmark_split.json"
        gen1_zip = tmp_path / "paper_bag_gen1.zip"

        summary1 = merge_and_export_colab_bundle(
            [ds1, ds2],
            gen1_zip,
            benchmark_split_path=split_path,
            test_fraction=0.25,
            seed=42,
        )

        # 8 valid from ds1 + 1 unique valid from ds2 = 9 episodes total
        assert summary1["total_episodes"] == 9
        assert summary1["skipped_unverified"] == 2
        assert summary1["skipped_duplicates"] == 1
        assert summary1["correction_count"] == 1
        assert gen1_zip.exists()
        assert split_path.exists()

        with zipfile.ZipFile(gen1_zip, "r") as zf:
            names = set(zf.namelist())
            assert "merged_manifest.json" in names
            assert "benchmark_split.json" in names
            manifest1 = json.loads(zf.read("merged_manifest.json").decode("utf-8"))
            split1 = json.loads(zf.read("benchmark_split.json").decode("utf-8"))

        assert manifest1["episode_count"] == 9
        assert manifest1["skipped_unverified"] == 2
        assert manifest1["skipped_duplicates"] == 1

        # Verify sample weights: correction=2.0, GOLD=1.0, SILVER=0.7
        by_sid = {ep["sample_id"]: ep for ep in manifest1["episodes"]}
        assert by_sid["crois_5"]["sample_weight"] == pytest.approx(2.0)
        assert by_sid["crois_5"]["was_correction"] is True
        assert by_sid["crois_1"]["sample_weight"] == pytest.approx(1.0)
        assert by_sid["crois_3"]["sample_weight"] == pytest.approx(0.7)
        assert "bag_unv" not in by_sid
        assert "crois_unv" not in by_sid

        # Gen 2 export: add Dataset 3 with brand new samples; locked Gen 1 assignments MUST NOT change!
        ds3_specs = [
            {"label": "flaky_croissant", "sample_id": "crois_6", "trust_tier": "GOLD", "seed": 20},
            {"label": "stale_baguette", "sample_id": "bag_5", "trust_tier": "GOLD", "was_correction": True, "seed": 21},
        ]
        ds3 = _write_mock_dataset_dir(tmp_path / "ds3", ds3_specs)
        gen2_zip = tmp_path / "paper_bag_gen2.zip"

        summary2 = merge_and_export_colab_bundle(
            [ds1, ds2, ds3],
            gen2_zip,
            benchmark_split_path=split_path,
            test_fraction=0.25,
            seed=42,
        )
        assert summary2["total_episodes"] == 11
        assert summary2["correction_count"] == 2

        split2 = json.loads(split_path.read_text(encoding="utf-8"))
        for sid, gen1_split in split1["sample_assignments"].items():
            assert split2["sample_assignments"][sid] == gen1_split, (
                f"Locked benchmark split mutated for {sid}: {gen1_split} -> {split2['sample_assignments'][sid]}"
            )
        assert "crois_6" in split2["sample_assignments"]
        assert "bag_5" in split2["sample_assignments"]


# ---------------------------------------------------------------------------
# 6. Challenge Runner Tests (Occlusion, SpeechAnnouncer, Rerun Blueprint)
# ---------------------------------------------------------------------------


class TestChallengeRunner:
    def test_detect_camera_occluded_dark_flat_vs_normal_frame(self):
        from paxini_grip.challenge_runner import annotate_camera_frame, detect_camera_occluded

        # Covered dark frame (lens taped over)
        dark_frame = np.full((240, 320, 3), 5, dtype=np.uint8)
        is_blind_dark, mean_dark, std_dark = detect_camera_occluded(dark_frame)
        assert is_blind_dark is True
        assert mean_dark < 18.0
        assert std_dark < 12.0

        # Flat grey frame (low contrast occlusion / translucent cover)
        flat_frame = np.full((240, 320, 3), 90, dtype=np.uint8)
        is_blind_flat, mean_flat, std_flat = detect_camera_occluded(flat_frame)
        assert is_blind_flat is True
        assert std_flat < 12.0

        # None / empty frame
        is_blind_none, _, _ = detect_camera_occluded(None)
        assert is_blind_none is True

        # Normal textured webcam frame (high luma & variance)
        rng = np.random.default_rng(77)
        normal_frame = rng.integers(30, 230, size=(240, 320, 3), dtype=np.uint8)
        is_blind_norm, mean_norm, std_norm = detect_camera_occluded(normal_frame)
        assert is_blind_norm is False
        assert mean_norm >= 18.0
        assert std_norm >= 12.0

        # Annotator runs cleanly in both blind and live modes without mutating input
        out_blind = annotate_camera_frame(dark_frame, is_blind=True, mean_luma=mean_dark, std_luma=std_dark)
        assert out_blind.shape == dark_frame.shape
        assert out_blind.dtype == np.uint8
        # Top banner painted bold red (BGR R channel == 215)
        assert int(out_blind[2, 2, 2]) == 215

        out_live = annotate_camera_frame(normal_frame, is_blind=False)
        assert out_live.shape == normal_frame.shape
        assert out_live.dtype == np.uint8

    def test_speech_announcer_safe_when_disabled(self):
        from paxini_grip.challenge_runner import SpeechAnnouncer

        ann = SpeechAnnouncer(enabled=False)
        assert ann.enabled is False
        assert ann.chimes_available is False
        assert ann.speech_available is False
        assert ann.chime("accept") is False
        assert ann.chime("unknown_cue") is False
        assert ann.speak("Fresh flaky croissant!") is False
        ann.stop_speech()
        ann.close()

    def test_build_challenge_and_collect_blueprints(self):
        from paxini_grip.challenge_runner import build_challenge_blueprint, build_collect_blueprint

        bp_default = build_challenge_blueprint()
        assert bp_default is not None

        four_fingers = [
            ("Thumb-Tip", "thumb_tip"),
            ("Index-Tip", "index_tip"),
            ("Ring-Tip", "ring_tip"),
            ("Little-Tip", "little_tip"),
        ]
        bp_4f = build_challenge_blueprint(four_fingers)
        assert bp_4f is not None

        bp_collect = build_collect_blueprint(four_fingers)
        assert bp_collect is not None

    def test_sanitize_saturated_fingers_immediate_clamp_and_latch(self):
        from paxini_grip.tactile_mapper import sanitize_saturated_fingers

        sat_streak: dict[str, int] = {}
        clean_streak: dict[str, int] = {}
        masked: set[str] = set()

        # Frame 1: single 25.5 N spike must be clamped immediately (zero 9-frame leak!)
        forces = {"Thumb-Tip": (0.1, 0.2, 2.0), "Index-Tip": (0.0, 0.0, 25.5)}
        dist = {"Thumb-Tip": [(0, 0, 5)] * 4, "Index-Tip": [(0, 0, 120)] * 4}
        newly = sanitize_saturated_fingers(
            forces, dist, sat_streak=sat_streak, clean_streak=clean_streak, masked_fingers=masked
        )
        assert newly == []
        assert forces["Index-Tip"] == (0.0, 0.0, 0.0)
        assert dist["Index-Tip"] == [(0, 0, 0)] * 4
        assert forces["Thumb-Tip"] == (0.1, 0.2, 2.0)

        # Frames 2..5: latches into masked_fingers on frame 5
        for _ in range(4):
            forces = {"Index-Tip": (0.0, 0.0, 25.5)}
            dist = {"Index-Tip": [(0, 0, 100)] * 2}
            newly = sanitize_saturated_fingers(
                forces, dist, sat_streak=sat_streak, clean_streak=clean_streak, masked_fingers=masked
            )
        assert newly == ["Index-Tip"]
        assert "Index-Tip" in masked

        # 29 clean frames must NOT unmask yet (prevents intermittent cable flapping)
        for _ in range(29):
            forces = {"Index-Tip": (0.0, 0.0, 1.5)}
            dist = {"Index-Tip": [(0, 0, 5)] * 2}
            sanitize_saturated_fingers(
                forces, dist, sat_streak=sat_streak, clean_streak=clean_streak, masked_fingers=masked
            )
            assert "Index-Tip" in masked
            assert forces["Index-Tip"] == (0.0, 0.0, 0.0)

        # 30th clean frame unmasks cleanly
        forces = {"Index-Tip": (0.0, 0.0, 1.5)}
        dist = {"Index-Tip": [(0, 0, 5)] * 2}
        sanitize_saturated_fingers(
            forces, dist, sat_streak=sat_streak, clean_streak=clean_streak, masked_fingers=masked
        )
        assert "Index-Tip" not in masked
        assert forces["Index-Tip"] == (0.0, 0.0, 1.5)

    def test_ambiguity_gate_multitouch_voter_and_jsonl_telemetry(self, tmp_path: Path):
        from paxini_grip.blind_classifier import BlindPrediction
        from paxini_grip.challenge_runner import (
            MultiTouchVoter,
            _append_challenge_telemetry_jsonl,
            assess_prediction_confidence,
        )

        def _mk_pred(cls: str, p_cro: float, p_bun: float, ood: bool = False) -> BlindPrediction:
            probs = {"flaky_croissant": p_cro, "fresh_soft_bun": p_bun, "fake_foam": max(0.0, 1.0 - p_cro - p_bun)}
            return BlindPrediction(
                predicted_class=cls,
                display_name=cls,
                confidence=probs[cls],
                probabilities=probs,
                qa_status="UNKNOWN" if ood else "PASS",
                ood_distance=12.0 if ood else 4.0,
                ood_threshold=10.0,
                is_ood=ood,
                embedding=np.ones((EMBED_DIM,), dtype=np.float32),
                summary={"compliance_mm2_per_n": 22.0, "peak_fz_n": 2.5},
                spoken_text="test",
                source="tacnet91",
            )

        # Ambiguous low-confidence & narrow-margin predictions flagged UNCERTAIN
        unc1, ru1, gap1 = assess_prediction_confidence(_mk_pred("fresh_soft_bun", 0.34, 0.36))
        assert unc1 is True and ru1 == "flaky_croissant" and gap1 == pytest.approx(2.0, abs=0.1)

        unc2, ru2, gap2 = assess_prediction_confidence(_mk_pred("flaky_croissant", 0.72, 0.20))
        assert unc2 is False and ru2 == "fresh_soft_bun" and gap2 == pytest.approx(52.0, abs=0.1)

        # OOD is handled directly as UNKNOWN (not uncertain)
        unc_ood, _, _ = assess_prediction_confidence(_mk_pred("fake_foam", 0.30, 0.30, ood=True))
        assert unc_ood is False

        # 3-touch voter averages 2 croissant + 1 noisy bun -> confident croissant consensus
        voter = MultiTouchVoter(required_votes=3)
        dmap = {"flaky_croissant": "Fresh Flaky Croissant", "fresh_soft_bun": "Fresh Soft Bun", "fake_foam": "Fake Foam"}
        qmap = {"flaky_croissant": "PASS", "fresh_soft_bun": "PASS", "fake_foam": "DECOY"}
        p1, d1, r1 = voter.push(_mk_pred("flaky_croissant", 0.75, 0.20), display_names=dmap, qa_status_map=qmap)
        assert p1 is None and (d1, r1) == (1, 3)
        p2, d2, r2 = voter.push(_mk_pred("fresh_soft_bun", 0.42, 0.48), display_names=dmap, qa_status_map=qmap)
        assert p2 is None and (d2, r2) == (2, 3)
        p3, d3, r3 = voter.push(_mk_pred("flaky_croissant", 0.78, 0.15), display_names=dmap, qa_status_map=qmap)
        assert p3 is not None and (d3, r3) == (3, 3)
        assert p3.predicted_class == "flaky_croissant"
        assert p3.confidence > 0.60
        assert "vote3" in p3.source

        # Structured JSONL telemetry log
        log_p = tmp_path / "challenge_test.jsonl"
        row = _append_challenge_telemetry_jsonl(
            log_p,
            session_s=42.5,
            pred=p3,
            is_uncertain=False,
            runner_up="fresh_soft_bun",
            gap_pp=35.0,
            finger_names=["Thumb-Tip", "Index-Tip"],
            ep_wrench=[[(0.1, 0.2, 2.4), (0.0, 0.0, 2.1)]],
            ep_metrics=[[(60.0, 40.0, 0.22), (55.0, 38.0, 0.18)]],
            sensor_faults=["Index-Tip"],
            vote_count=3,
        )
        assert log_p.exists()
        saved = json.loads(log_p.read_text(encoding="utf-8").strip())
        assert saved["decision"] == "flaky_croissant"
        assert saved["sensor_faults"] == ["Index-Tip"]
        assert saved["per_finger_peak_fz_n"]["Thumb-Tip"] == pytest.approx(2.4)
        assert saved["votes"] == 3 and row["session_s"] == 42.5


# ---------------------------------------------------------------------------
# 7. Colab Training Notebook & Operator Guide Verification
# ---------------------------------------------------------------------------


REPO_ROOT = Path(__file__).resolve().parents[1]


def _strip_colab_magics(src: str) -> str:
    """Replace leading IPython/Colab `%` or `!` magic lines with comments for ast.parse."""
    cleaned = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            cleaned.append("# " + line)
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


class TestColabNotebook:
    def test_notebook_valid_nbformat_ast_and_exact_weight_keys(self):
        nb_path = REPO_ROOT / "notebooks" / "train_paper_bag_tacnet.ipynb"
        assert nb_path.exists(), f"Missing notebook: {nb_path}"

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        assert isinstance(nb.get("cells"), list)
        assert len(nb["cells"]) >= 7

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 7

        found_required_keys: tuple[str, ...] | None = None
        found_export_keys: tuple[str, ...] | None = None
        found_model_schema: str | None = None

        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell.get("source", []))
            assert src.strip(), f"Code cell #{idx} is empty"
            clean_src = _strip_colab_magics(src)
            tree = ast.parse(clean_src, filename=f"train_paper_bag_tacnet.ipynb:cell_{idx}")

            # Inspect AST for REQUIRED_WEIGHT_KEYS, EXPORT_WEIGHTS, and MODEL_SCHEMA
            for node in ast.walk(tree):
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id == "REQUIRED_WEIGHT_KEYS" and isinstance(node.value, (ast.Tuple, ast.List)):
                        found_required_keys = tuple(
                            elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)
                        )
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "REQUIRED_WEIGHT_KEYS" and isinstance(node.value, (ast.Tuple, ast.List)):
                            found_required_keys = tuple(
                                elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)
                            )
                        elif isinstance(tgt, ast.Name) and tgt.id == "EXPORT_WEIGHTS" and isinstance(node.value, ast.Dict):
                            found_export_keys = tuple(
                                k.value for k in node.value.keys if isinstance(k, ast.Constant)
                            )
                        elif isinstance(tgt, ast.Name) and tgt.id == "MODEL_SCHEMA" and isinstance(node.value, ast.Constant):
                            found_model_schema = str(node.value.value)

        assert found_model_schema == MODEL_SCHEMA
        assert found_required_keys == REQUIRED_WEIGHT_KEYS, (
            f"Notebook REQUIRED_WEIGHT_KEYS mismatch: {found_required_keys} != {REQUIRED_WEIGHT_KEYS}"
        )
        assert found_export_keys == REQUIRED_WEIGHT_KEYS, (
            f"Notebook EXPORT_WEIGHTS keys mismatch: {found_export_keys} != {REQUIRED_WEIGHT_KEYS}"
        )

    def test_notebook_cell3_extractor_exact_parity_with_blind_classifier(self):
        """Execute Cell 3's extractor definitions and verify 0.0 max diff vs paxini_grip.blind_classifier."""
        nb_path = REPO_ROOT / "notebooks" / "train_paper_bag_tacnet.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        cell3_src = "".join(code_cells[2].get("source", []))

        marker = "# Extract all clean episodes"
        assert marker in cell3_src
        defs_src = cell3_src.split(marker, 1)[0]

        ns: dict = {"np": np}
        exec(compile(defs_src, "notebook_cell3_defs", "exec"), ns)
        nb_extract = ns["extract_episode_tensors"]

        for n_f, drops_load, drops_unload in ((2, 3, 0), (4, 0, 5)):
            ts, tax, wr, met, names = _make_synthetic_episode(
                n_fingers=n_f, loading_drops=drops_load, unloading_drops=drops_unload, seed=300 + n_f
            )
            ep_pkg = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
            ep_nb = nb_extract(ts, tax, wr, met, finger_names=names)
            np.testing.assert_array_equal(ep_pkg.x_phys, ep_nb.x_phys)
            np.testing.assert_array_equal(ep_pkg.x_seq, ep_nb.x_seq)
            assert ep_pkg.summary == ep_nb.summary

    def test_operator_guide_exists_and_documents_cli(self):
        guide_path = REPO_ROOT / "docs" / "paper_bag_challenge_guide.md"
        assert guide_path.exists()
        txt = guide_path.read_text(encoding="utf-8")
        for cmd in ("collect-bag", "export-colab", "challenge"):
            assert cmd in txt, f"Operator guide missing command documentation: {cmd}"


# ---------------------------------------------------------------------------
# 8. Gen-4 Active Tactile Exploration, Slide Guard, Frozen Eval & A-E Matrix
# ---------------------------------------------------------------------------


class TestGen4ActiveExploration:
    def test_exploration_plans_cover_core_objects_and_surface_slides(self):
        from paxini_grip.blind_classifier import get_exploration_plan

        for obj in ("baguette", "toast", "croissant", "pretzel"):
            plan = get_exploration_plan(obj)
            assert len(plan) >= 4
            actions = [act for _, act, _ in plan]
            assert "squeeze" in actions and "slide" in actions
        # Generic fallback for novel objects
        generic = get_exploration_plan("mystery_widget")
        assert len(generic) >= 3 and any(act == "slide" for _, act, _ in generic)

    def test_slide_aware_bag_entry_guard_and_4f_kinematics(self):
        from paxini_grip.blind_classifier import evaluate_bag_entry_guard

        # Build a gentle surface-slide episode (Fz ~ 0.60 N, Fxy ~ 0.45 N)
        t_len = 80
        ts = np.linspace(0.0, 0.9, t_len, dtype=np.float64)
        env = np.sin(np.linspace(0.0, np.pi, t_len))
        wr = np.zeros((t_len, 4, 3), dtype=np.float32)
        tax = np.zeros((t_len, 4, 85, 3), dtype=np.float32)
        met = np.zeros((t_len, 4, 3), dtype=np.float32)
        # Stagger finger contact onset across the 4 fingers to exercise finger_onset_lag_s
        for fi, shift in enumerate((0, 6, 12, 18)):
            e_f = np.roll(env, shift)
            e_f[:shift] = 0.0
            wr[:, fi, 2] = (0.60 + 0.05 * fi) * e_f
            wr[:, fi, 0] = (0.45 + 0.04 * fi) * e_f
            met[:, fi, 0] = (30.0 + 6.0 * fi) * e_f
            met[:, fi, 1] = 18.0 * e_f
            met[:, fi, 2] = (0.45 + 0.04 * fi) * e_f
            tax[:, fi, :10, 2] = np.round(4.0 * e_f)[:, None]

        ep_slide = extract_episode_tensors(ts, tax, wr, met, finger_names=["Thumb", "Index", "Middle", "Little"])
        # Slide guard accepts gentle normal force + real tangential shear
        g_slide = evaluate_bag_entry_guard(ep_slide, action_type="slide")
        assert g_slide.accepted is True
        # Squeeze guard rejects the same gentle 0.60 N touch (< 0.85 N default squeeze minimum)
        g_squeeze = evaluate_bag_entry_guard(ep_slide, action_type="squeeze")
        assert g_squeeze.accepted is False

        # Low-shear gentle brush is rejected even under slide mode
        wr_weak = wr.copy()
        wr_weak[:, :, 0] *= 0.08
        met_weak = met.copy()
        met_weak[:, :, 2] *= 0.08
        ep_brush = extract_episode_tensors(ts, tax, wr_weak, met_weak)
        assert evaluate_bag_entry_guard(ep_brush, action_type="slide").accepted is False

        # 4-finger kinematic summaries are finite and non-zero for staggered 4F press
        assert ep_slide.summary["peak_fxy_n"] > 0.40
        assert ep_slide.summary["finger_onset_lag_s"] > 0.05
        assert ep_slide.summary["finger_area_cv"] > 0.0
        assert ep_slide.summary["finger_shear_cv"] > 0.0

    def test_active_exploration_adaptive_slide_and_atomic_update(self):
        from paxini_grip.blind_classifier import (
            ActiveExplorationSession,
            BlindPrediction,
            OnlineRecursiveAdapter,
            TacNet91Hz,
        )

        def _mk_pred(cls: str, p_a: float, p_b: float, ood_d: float = 3.0) -> BlindPrediction:
            probs = {
                "flaky_croissant": p_a,
                "fresh_soft_bun": p_b,
                "fake_foam": max(0.0, 1.0 - p_a - p_b),
            }
            return BlindPrediction(
                predicted_class=cls,
                display_name=cls,
                confidence=probs[cls],
                probabilities=probs,
                qa_status="PASS",
                ood_distance=ood_d,
                ood_threshold=10.0,
                is_ood=False,
                embedding=np.ones((EMBED_DIM,), dtype=np.float32),
                summary={"compliance_mm2_per_n": 24.0, "peak_fz_n": 2.4},
                spoken_text="test",
                source="tacnet91",
            )

        ts, tax, wr, met, names = _make_synthetic_episode(n_fingers=4, loading_drops=2, seed=401)
        ep = extract_episode_tensors(ts, tax, wr, met, finger_names=names)

        # Low-confidence after min_touches=2 triggers adaptive surface-slide request
        sess = ActiveExplorationSession(min_touches=2, max_touches=4, min_confidence=0.60, min_margin_pp=15.0)
        st1 = sess.add_observation(ep, _mk_pred("flaky_croissant", 0.46, 0.44), timestamp_s=1.0, action_type="squeeze")
        assert st1.is_complete is False and st1.needs_more_exploration is False
        st2 = sess.add_observation(ep, _mk_pred("fresh_soft_bun", 0.45, 0.47), timestamp_s=2.2, action_type="squeeze")
        assert st2.is_complete is False
        assert st2.needs_more_exploration is True
        assert st2.next_action == "slide"
        # Adding a high-confidence slide resolves exploration immediately
        st3 = sess.add_observation(ep, _mk_pred("flaky_croissant", 0.92, 0.05), timestamp_s=3.5, action_type="slide")
        assert st3.is_complete is True
        assert st3.used_retry is True
        assert st3.fused_prediction.predicted_class == "flaky_croissant"
        assert st3.fused_prediction.confidence > 0.60

        # Atomic multi-touch update_exploration + single undo() reverts all touches at once
        backbone = TacNet91Hz.create_bootstrap_model()
        adapter = OnlineRecursiveAdapter(backbone)
        assert adapter.online_updates == 0
        n_upd = adapter.update_exploration([ep, ep, ep], "flaky_croissant", trust_tier="GOLD", was_correction=True)
        assert n_upd == 3
        assert adapter.online_updates == 3
        assert adapter.undo() is True
        assert adapter.online_updates == 0

    def test_evaluation_tracker_and_gen4_manifest_and_matrix(self, tmp_path: Path):
        from paxini_grip.blind_classifier import (
            EvaluationSessionTracker,
            TacNet91Hz,
            merge_and_export_colab_bundle,
        )
        from paxini_grip.dataset_recorder import VisuoTactileDatasetRecorder
        from scripts.eval_gen4_matrix import format_matrix_markdown, run_gen4_validation_matrix

        # 1. EvaluationSessionTracker exact metrics
        tr = EvaluationSessionTracker()
        tr.record(true_label="croissant", predicted_label="croissant", confidence=0.85, recognition_time_s=2.0, n_touches=3, used_retry=False)
        tr.record(true_label="croissant", predicted_label="toast", confidence=0.52, recognition_time_s=4.0, n_touches=4, used_retry=True)
        tr.record(true_label="toast", predicted_label="toast", confidence=0.90, recognition_time_s=2.0, n_touches=3, used_retry=False)
        tr.record(true_label="toast", predicted_label="toast", confidence=0.40, recognition_time_s=3.0, n_touches=3, used_retry=False, is_ood=True)
        sm = tr.summary()
        assert sm["n_trials"] == 4
        assert sm["correct"] == 2
        assert sm["accuracy"] == pytest.approx(0.50)
        assert sm["mean_touches"] == pytest.approx(3.25)
        assert sm["mean_recognition_time_s"] == pytest.approx(2.75)
        assert sm["retry_rate"] == pytest.approx(0.25)

        # 2. Dataset recorder -> Colab bundle preserves Gen-4 exploration metadata & runs A-E matrix
        ds_dir = tmp_path / "gen4_ds"
        rec = VisuoTactileDatasetRecorder(
            ds_dir,
            task="gen4_active_exploration",
            finger_names=("Thumb-Tip", "Index-Tip", "Middle-Tip", "Little-Tip"),
        )
        for cls_i, cls_name in enumerate(("flaky_croissant", "fake_foam")):
            for spec_i, sid in enumerate((f"{cls_name}_A", f"{cls_name}_B")):
                for step_i in range(1, 4):
                    ts, tax, wr, met, names = _make_synthetic_episode(
                        n_fingers=4,
                        loading_drops=(3 if cls_name == "flaky_croissant" else 0),
                        seed=500 + cls_i * 50 + spec_i * 10 + step_i,
                    )
                    rec.save_episode(
                        timestamps_s=ts,
                        taxels_seq=tax,
                        wrench_seq=wr,
                        metrics_seq=met,
                        metadata={
                            "object_label": cls_name,
                            "qa_code": "PASS" if cls_name == "flaky_croissant" else "DECOY",
                            "sample_id": sid,
                            "trust_tier": "GOLD",
                            "exploration_id": f"{sid}_exp01",
                            "step_index": step_i,
                            "region": "outer_crust" if step_i < 3 else "surface_slide",
                            "action_type": "squeeze" if step_i < 3 else "slide",
                            "operator_id": f"op_{spec_i + 1}",
                        },
                    )

        zip_out = tmp_path / "gen4_bundle.zip"
        merge_and_export_colab_bundle([ds_dir], zip_out, test_fraction=0.5, seed=7)

        import zipfile as _zf

        with _zf.ZipFile(zip_out, "r") as zf:
            manifest = json.loads(zf.read("merged_manifest.json"))
        eps = manifest["episodes"]
        assert len(eps) == 12
        assert all(e["exploration_id"].endswith("_exp01") for e in eps)
        assert any(e["action_type"] == "slide" for e in eps)
        assert {e["operator_id"] for e in eps} == {"op_1", "op_2"}

        # 3. Run Gen-4 A-E Validation Matrix end-to-end on the synthetic 4F exploration bundle
        model_p = tmp_path / "boot_tacnet.npz"
        TacNet91Hz.create_bootstrap_model().save(model_p)
        report = run_gen4_validation_matrix(model_p, zip_out, split="test", min_touches=2, max_touches=3)
        assert report["audit"]["specimen_leakage_count"] == 0
        assert report["audit"]["n_native_4f_episodes"] == report["audit"]["n_episodes"]
        assert [row["experiment"] for row in report["experiments"]] == ["A", "B", "C", "D", "E"]
        md = format_matrix_markdown(report)
        assert "## Paxini Gen-4 Validation Matrix" in md
        assert "| **E** | 4 |" in md

    def test_opposing_pinch_guard_and_vlm_tactile_fusion(self):
        from paxini_grip.blind_classifier import (
            BlindPrediction,
            evaluate_bag_entry_guard,
            fuse_vision_tactile_prediction,
        )

        # 1. Single-finger accidental tap rejected when min_active_fingers=2 (--pinch)
        ts, tax, wr, met, names = _make_synthetic_episode(n_fingers=2, seed=601)
        wr_one = wr.copy()
        wr_one[:, 0, :] = 0.0
        tax_one = tax.copy()
        tax_one[:, 0, :, :] = 0.0
        met_one = met.copy()
        met_one[:, 0, :] = 0.0
        ep_one = extract_episode_tensors(ts, tax_one, wr_one, met_one, finger_names=names)
        assert evaluate_bag_entry_guard(ep_one, min_active_fingers=1).accepted is True
        g_pinch = evaluate_bag_entry_guard(ep_one, min_active_fingers=2)
        assert g_pinch.accepted is False and "opposing fingers" in g_pinch.reason

        # Both fingers pinching passes cleanly
        ep_both = extract_episode_tensors(ts, tax, wr, met, finger_names=names)
        assert evaluate_bag_entry_guard(ep_both, min_active_fingers=2).accepted is True

        def _mk_bin(p_bread: float, ood: bool = False) -> BlindPrediction:
            p_nb = 1.0 - p_bread
            cls = "fresh_soft_bread" if p_bread >= p_nb else "non_bread"
            return BlindPrediction(
                predicted_class=cls,
                display_name="Fresh Soft Bread" if cls == "fresh_soft_bread" else "Non-Bread (Reject)",
                confidence=max(p_bread, p_nb),
                probabilities={"fresh_soft_bread": p_bread, "non_bread": p_nb},
                qa_status="UNKNOWN" if ood else ("PASS" if cls == "fresh_soft_bread" else "REJECT"),
                ood_distance=11.0 if ood else 4.0,
                ood_threshold=10.0,
                is_ood=ood,
                embedding=np.ones((EMBED_DIM,), dtype=np.float32),
                summary={"compliance_mm2_per_n": 32.0, "springback_pct": 55.0},
                spoken_text="test",
                source="tacnet91",
            )

        # 2. Blindfold mode (vision_has_bread=None) -> 0% vision weight
        p_raw = _mk_bin(0.62)
        p_blind, b_blind, fooled_blind = fuse_vision_tactile_prediction(p_raw, vision_has_bread=None)
        assert p_blind is p_raw and b_blind == "" and fooled_blind is False

        # 3. Camera Fooled: Gemini sees "Soft Roll", PaXini feels 80% non_bread -> tactile OVERRIDES!
        p_decoy, b_decoy, fooled = fuse_vision_tactile_prediction(
            _mk_bin(0.20),
            vision_has_bread=True,
            vision_bread_type="Soft Roll",
            vision_confidence=0.90,
            matched_vision_class="fresh_soft_bread",
        )
        assert fooled is True
        assert p_decoy.predicted_class == "non_bread"
        assert "CAMERA FOOLED" in b_decoy

        # 4. Agreement / borderline rescue: Gemini sees Soft Roll + PaXini borderline -> Fresh Soft Bread
        p_ok, b_ok, fooled_ok = fuse_vision_tactile_prediction(
            _mk_bin(0.55),
            vision_has_bread=True,
            vision_bread_type="Soft Roll",
            vision_confidence=0.90,
            matched_vision_class="fresh_soft_bread",
        )
        assert fooled_ok is False
        assert p_ok.predicted_class == "fresh_soft_bread"
        assert p_ok.confidence > 0.62 and "fused" in b_ok

        # 5. Obvious non-bread: Gemini sees No Bread + PaXini borderline -> cleanly rejects as non_bread
        p_nb, b_nb, _ = fuse_vision_tactile_prediction(
            _mk_bin(0.52),
            vision_has_bread=False,
            vision_confidence=0.90,
        )
        assert p_nb.predicted_class == "non_bread"
        assert "No Bread" in b_nb




