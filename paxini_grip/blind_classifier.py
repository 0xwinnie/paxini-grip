"""Blindfolded Tactile Material Classifier & Two-Tier Recursive Improvement Engine.

Pure-NumPy 91 Hz tactile perception stack designed for the Paper-Bag Challenge and
industrial crusty-bread QA using Paxini GEN4 distributed 3-axis fingertips (2 or 4
fingers x 85 taxels):

  1. Shared Deterministic Extractor (`extract_episode_tensors`, `extract_episode_from_npz`):
     - `x_phys`: 28 scale-invariant physical features (Yuan 5-stage loading compliance,
       loading-phase-only 91 Hz micro-fracture drops via `paxini_grip.features.count_drops`,
       15-45 Hz loading crackle FFT bandpower, hysteresis/spring-back, stress relaxation,
       tangential shear ratio & stick-slip reversals, 85-taxel spatial roughness/CV,
       multi-finger balance).
     - `x_seq`: `(6, 64)` peak-normalized contact waveforms.
  2. Bag-Entry Guard (`evaluate_bag_entry_guard`): rejects brief paper-bag wall brushes.
  3. Pure-NumPy `TacNet91Hz` (< 2 ms CPU forward pass, exact PyTorch Conv1d/Linear parity,
     temperature scaling, Mahalanobis OOD detector, and physics-calibrated bootstrap fallback).
  4. Tier-1 Online Recursive Adapter (`OnlineRecursiveAdapter`): < 5 ms live prototype +
     regularized Ridge updates with explicit trust tiers (`GOLD`, `SILVER`, `UNVERIFIED`),
     3-touch live class enrollment, undo stack, and `.npz` persistence.
  5. Tier-2 Colab Dataset Merger & Exporter (`merge_and_export_colab_bundle`): deduplicates
     by raw tactile sha256, skips `UNVERIFIED`, applies correction weights (`2.0`), and
     maintains a sample-grouped locked `benchmark_split.json` across Gen 1 -> Gen N.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

from .config import FINGERTIP_AREA_M2, FORCE_LSB_N
from .dataset_recorder import load_dataset_manifest
from .features import count_drops

# ---------------------------------------------------------------------------
# 1. Default Mystery Classes, Dimensions & Metadata Constants
# ---------------------------------------------------------------------------

MODEL_SCHEMA = "paxini_tacnet91_v1"
BENCHMARK_SPLIT_SCHEMA = "paxini_benchmark_split_v1"
ONLINE_STATE_SCHEMA = "paxini_online_adapter_v1"

PHYS_FEATURE_DIM = 28
SEQ_CHANNELS = 6
SEQ_LEN = 64
EMBED_DIM = 32

DEFAULT_MYSTERY_CLASSES: Tuple[str, ...] = (
    "flaky_croissant",
    "raw_dough",
    "stale_baguette",
    "fresh_soft_bun",
    "fake_foam",
)

DEFAULT_DISPLAY_NAMES: Dict[str, str] = {
    "flaky_croissant": "Fresh Flaky Croissant",
    "raw_dough": "Raw Unbaked Dough",
    "stale_baguette": "Stale Hard Baguette",
    "fresh_soft_bun": "Fresh Soft Bun",
    "fake_foam": "Fake Foam Decoy",
    "pretzel": "Pretzel",
    "water_bottle": "Water Bottle",
    "baguette": "Artisan Baguette",
    "toast": "Sliced Toast",
    "croissant": "Flaky Croissant",
    "human_hand": "Human Hand (Non-Bread)",
}

DEFAULT_QA_STATUS_MAP: Dict[str, str] = {
    "flaky_croissant": "PASS",
    "raw_dough": "WARN",
    "stale_baguette": "REJECT",
    "fresh_soft_bun": "PASS",
    "fake_foam": "DECOY",
    "pretzel": "PASS",
    "water_bottle": "NON-BREAD",
    "baguette": "PASS",
    "toast": "PASS",
    "croissant": "PASS",
    "human_hand": "NON-BREAD",
}

DEFAULT_SPOKEN_TEMPLATES: Dict[str, str] = {
    "flaky_croissant": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "{crackle_drops:.0f} loading crackle drops and {compliance:.0f} compliance."
    ),
    "raw_dough": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "plastic dough feel, only {springback:.0f} percent spring-back."
    ),
    "stale_baguette": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "rigid crust, {compliance:.0f} compliance, zero micro-fractures."
    ),
    "fresh_soft_bun": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "soft {compliance:.0f} compliance and {springback:.0f} percent spring-back."
    ),
    "fake_foam": (
        "Decoy detected! {display_name}! {confidence_pct:.0f} percent sure — "
        "synthetic {springback:.0f} percent bounce with zero crust crackle."
    ),
    "pretzel": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "chewy lye crust, {compliance:.0f} compliance and {springback:.0f} percent spring-back."
    ),
    "water_bottle": (
        "Non-bread object detected! {display_name}! {confidence_pct:.0f} percent sure — "
        "rigid smooth shell, {compliance:.0f} compliance, zero bread texture."
    ),
    "baguette": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "crisp scored crust, {compliance:.0f} compliance and {crackle_drops:.0f} crust drops."
    ),
    "toast": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "rectangular crust edges with soft {compliance:.0f} center compliance."
    ),
    "croissant": (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "curved flaky layers, {crackle_drops:.0f} crackle drops and {compliance:.0f} compliance."
    ),
    "human_hand": (
        "Non-bread detected! {display_name}! {confidence_pct:.0f} percent sure — "
        "bare skin contact rejected."
    ),
}

# Gen-4 Active Tactile Exploration region + action plans (object-level multi-point + slide)
GEN4_OBJECT_EXPLORATION_PLANS: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
    "baguette": (
        ("crust_center", "squeeze", "Squeeze center crust firmly (1.5–4 N) to feel shell resistance"),
        ("scoring_surface", "slide", "Slide gently along the scored top crust to feel rough texture"),
        ("crust_edge", "squeeze", "Pinch the tapered end/edge to capture elongated geometry"),
        ("side_crust", "squeeze", "Squeeze a fresh side region to confirm crust/crumb contrast"),
    ),
    "toast": (
        ("soft_center", "squeeze", "Squeeze the soft center crumb (1.2–3 N) to feel airy elasticity"),
        ("crust_edge", "squeeze", "Pinch a rectangular crust edge to feel the firmer border"),
        ("crumb_surface", "slide", "Slide across the cut face to sense porous crumb texture"),
        ("corner_edge", "squeeze", "Pinch a corner to confirm rectangular structure"),
    ),
    "croissant": (
        ("flaky_top", "squeeze", "Squeeze the curved flaky top gently (1.5–3.5 N) on a fresh spot"),
        ("flaky_surface", "slide", "Slide lightly across the pastry shell to sense crisp flaky layers"),
        ("curved_end", "squeeze", "Pinch a curved tapered tip to capture arched geometry"),
        ("center_body", "squeeze", "Squeeze a fresh center spot to verify airy collapse & crackle"),
    ),
    "flaky_croissant": (
        ("flaky_top", "squeeze", "Squeeze the curved flaky top gently (1.5–3.5 N) on a fresh spot"),
        ("flaky_surface", "slide", "Slide lightly across the pastry shell to sense crisp flaky layers"),
        ("curved_end", "squeeze", "Pinch a curved tapered tip to capture arched geometry"),
        ("center_body", "squeeze", "Squeeze a fresh center spot to verify airy collapse & crackle"),
    ),
    "pretzel": (
        ("knot_center", "squeeze", "Squeeze the firm central knot (1.5–4 N)"),
        ("lye_surface", "slide", "Slide across the smooth/salted lye crust to sense tangential friction"),
        ("twisted_arm", "squeeze", "Pinch a twisted arm/loop edge to capture hollow opening geometry"),
        ("opposite_arm", "squeeze", "Squeeze the opposite loop to verify firm chewy rebound"),
    ),
    "default": (
        ("center_surface", "squeeze", "Squeeze the main body gently (1.5–3.5 N) on a fresh spot"),
        ("outer_edge", "squeeze", "Pinch an outer edge or boundary to sense shape & crust contrast"),
        ("texture_surface", "slide", "Slide gently across the surface (0.5–1.5 N) to feel friction & texture"),
        ("second_region", "squeeze", "Squeeze a different uncrushed region to confirm material consistency"),
    ),
}


def get_exploration_plan(label: Optional[str] = None) -> Tuple[Tuple[str, str, str], ...]:
    """Return the ``(region, action_type, instruction)`` exploration checklist for an object class."""
    if label:
        slug = _sanitize_slug(label)
        if slug in GEN4_OBJECT_EXPLORATION_PLANS:
            return GEN4_OBJECT_EXPLORATION_PLANS[slug]
    return GEN4_OBJECT_EXPLORATION_PLANS["default"]

PHYS_FEATURE_NAMES: Tuple[str, ...] = (
    "early_compliance_mm2_per_n",       # 0
    "peak_compliance_mm2_per_n",        # 1
    "yuan_comp_ratio_20",               # 2
    "yuan_comp_ratio_40",               # 3
    "yuan_comp_ratio_60",               # 4
    "yuan_comp_ratio_80",               # 5
    "yuan_comp_ratio_100",              # 6
    "crackle_drops_mean",               # 7
    "crackle_drops_max",                # 8
    "crackle_fft_bandpower_15_45hz",    # 9
    "hysteresis_pct",                   # 10
    "springback_pct",                   # 11
    "relax_pct",                        # 12
    "shear_ratio_mu_mean",              # 13
    "shear_ratio_mu_max",               # 14
    "shear_ratio_mu_std",               # 15
    "shear_sign_reversal_rate",         # 16
    "taxel_cv_mean",                    # 17
    "spatial_roughness_mean",           # 18
    "peak_kpa_per_n",                   # 19
    "active_taxel_frac_peak",           # 20
    "rise_time_s",                      # 21
    "duration_s",                       # 22
    "rise_to_dur_ratio",                # 23
    "active_finger_count",              # 24
    "finger_compliance_cv",             # 25
    "finger_force_cv",                  # 26
    "fz_slope_norm",                    # 27
)

SEQ_CHANNEL_NAMES: Tuple[str, ...] = (
    "fz_norm",
    "dfz_norm",
    "shear_ratio",
    "area_norm",
    "kpa_norm",
    "taxel_cv_t",
)

REQUIRED_WEIGHT_KEYS: Tuple[str, ...] = (
    "conv1_w",
    "conv1_b",
    "conv2_w",
    "conv2_b",
    "phys_w",
    "phys_b",
    "fuse_w",
    "fuse_b",
    "head_w",
    "head_b",
    "phys_mean",
    "phys_std",
    "seq_mean",
    "seq_std",
    "temperature",
    "class_centroids",
    "ood_inv_cov",
    "ood_threshold",
)

VALID_TRUST_TIERS = ("GOLD", "SILVER", "UNVERIFIED")


# ---------------------------------------------------------------------------
# Internal Numeric Utilities
# ---------------------------------------------------------------------------


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if len(y) < 2 or len(x) < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.size == 0:
        return np.zeros((0,), dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(np.clip(x, -60.0, 0.0))
    s = float(np.sum(e))
    if not math.isfinite(s) or s <= 0.0:
        return np.full_like(x, 1.0 / len(x))
    return e / s


def _sanitize_slug(label: str) -> str:
    raw = str(label or "").strip().lower()
    slug = "".join(ch if ch.isalnum() else "_" for ch in raw).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "mystery_object"


def _default_display_name(label: str) -> str:
    if label in DEFAULT_DISPLAY_NAMES:
        return DEFAULT_DISPLAY_NAMES[label]
    return " ".join(part.capitalize() for part in _sanitize_slug(label).split("_"))


def _default_spoken_template(label: str) -> str:
    if label in DEFAULT_SPOKEN_TEMPLATES:
        return DEFAULT_SPOKEN_TEMPLATES[label]
    return (
        "{display_name}! {confidence_pct:.0f} percent sure — "
        "{compliance:.0f} compliance and {springback:.0f} percent spring-back."
    )


def format_spoken_reveal(
    template: str,
    *,
    display_name: str,
    confidence: float,
    summary: Dict[str, float],
    is_ood: bool = False,
) -> str:
    """Safely render a concise spoken reveal line from a template and tactile summary."""
    conf_pct = float(np.clip(confidence * 100.0, 0.0, 100.0))
    ctx = {
        "display_name": display_name,
        "confidence_pct": conf_pct,
        "confidence": float(confidence),
        "compliance": float(summary.get("compliance_mm2_per_n", 0.0)),
        "crackle_drops": float(summary.get("crackle_drops", 0.0)),
        "crackle_fft_power": float(summary.get("crackle_fft_power", 0.0)),
        "hysteresis": float(summary.get("hysteresis_pct", 0.0)),
        "springback": float(summary.get("springback_pct", 0.0)),
        "relax": float(summary.get("relax_pct", 0.0)),
        "shear_mu": float(summary.get("shear_ratio_mu", 0.0)),
        "taxel_cv": float(summary.get("taxel_cv", 0.0)),
        "peak_kpa_per_n": float(summary.get("peak_kpa_per_n", 0.0)),
        "peak_fz_n": float(summary.get("peak_fz_n", 0.0)),
        "duration_s": float(summary.get("duration_s", 0.0)),
    }
    if is_ood:
        return (
            f"Unknown mystery material! Closest match is {display_name} "
            f"at {conf_pct:.0f} percent — press N to teach me in 3 touches."
        )
    try:
        return template.format(**ctx)
    except Exception:
        return f"{display_name}! {conf_pct:.0f} percent sure."


def _resample_1d(arr: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    vals = np.asarray(arr, dtype=np.float64)
    if vals.size == 0:
        return np.zeros((target_len,), dtype=np.float32)
    if vals.size == 1:
        return np.full((target_len,), float(vals[0]), dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, vals.size)
    dst_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(dst_x, src_x, vals).astype(np.float32)


def _conv1d_numpy(x: np.ndarray, w: np.ndarray, b: np.ndarray, padding: int) -> np.ndarray:
    """Exact PyTorch ``nn.Conv1d`` parity in pure NumPy.

    Args:
        x: Input tensor of shape ``(C_in, L)``.
        w: Weight tensor of shape ``(C_out, C_in, K)``.
        b: Bias vector of shape ``(C_out,)``.
        padding: Zero-padding applied to both ends of the time axis.
    """
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(w, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    if padding > 0:
        x_pad = np.pad(x32, ((0, 0), (padding, padding)), mode="constant", constant_values=0.0)
    else:
        x_pad = x32
    c_out, c_in, k = w32.shape
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=k, axis=1)
    l_out = windows.shape[1]
    col = np.transpose(windows, (0, 2, 1)).reshape(c_in * k, l_out)
    out = w32.reshape(c_out, c_in * k) @ col + b32[:, None]
    return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 2. Shared Deterministic Extractor
# ---------------------------------------------------------------------------


@dataclass
class EpisodeTensors:
    """Deterministic physical feature vector + normalized 6x64 temporal tensor for one grasp."""

    x_phys: np.ndarray              # (28,) float32
    x_seq: np.ndarray               # (6, 64) float32
    summary: Dict[str, float]
    finger_names: Tuple[str, ...]
    n_frames: int
    duration_s: float
    peak_fz_n: float
    active_taxels_peak: int


def _fallback_metrics_from_raw(
    taxels: np.ndarray,
    wrench: np.ndarray,
) -> np.ndarray:
    """Synthesize `(T, F, 3)` `(area_mm2, peak_kpa, shear_n)` when metrics_seq is omitted."""
    t_len, n_f, n_tax, _ = taxels.shape
    n_tax_safe = max(1, n_tax)
    area_per_taxel_mm2 = (FINGERTIP_AREA_M2 * 1e6) / n_tax_safe
    area_per_taxel_m2 = FINGERTIP_AREA_M2 / n_tax_safe

    fz_tax_n = np.clip(taxels[:, :, :, 2], 0.0, None) * FORCE_LSB_N
    active_counts = np.sum(fz_tax_n > 0.0, axis=2)
    area_mm2 = active_counts.astype(np.float64) * area_per_taxel_mm2
    peak_kpa = (np.max(fz_tax_n, axis=2) / max(area_per_taxel_m2, 1e-12)) / 1000.0
    shear_n = np.hypot(wrench[:, :, 0], wrench[:, :, 1])
    return np.stack([area_mm2, peak_kpa, shear_n], axis=-1)


def _compute_loading_crackle_fft_bandpower(
    load_t: np.ndarray,
    load_fz: np.ndarray,
    peak_fz: float,
) -> float:
    """Normalized 15-45 Hz spectral bandpower of d(fz_norm)/dt strictly on loading phase."""
    n = len(load_fz)
    if n < 8 or peak_fz <= 1e-6:
        return 0.0
    dur = float(load_t[-1] - load_t[0])
    if dur <= 1e-3:
        return 0.0
    dts = np.diff(load_t)
    pos_dts = dts[dts > 1e-5]
    dt_med = float(np.median(pos_dts)) if pos_dts.size > 0 else dur / max(1, n - 1)
    if dt_med <= 1e-5:
        return 0.0
    fs = float(np.clip(1.0 / dt_med, 10.0, 250.0))

    # Resample loading curve onto a uniform time grid at fs for clean FFT frequency bins
    n_uni = max(8, int(round(dur * fs)) + 1)
    t_uni = np.linspace(float(load_t[0]), float(load_t[-1]), n_uni)
    fz_norm = np.interp(t_uni, load_t, load_fz / peak_fz)
    dfz = np.diff(fz_norm) * fs
    if dfz.size < 4:
        return 0.0
    dfz = dfz - float(np.mean(dfz))
    win = np.hanning(dfz.size)
    spec = np.fft.rfft(dfz * win)
    psd = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(dfz.size, d=1.0 / fs)
    total_power = float(np.sum(psd[freqs > 0.0]))
    if total_power <= 1e-12:
        return 0.0
    band_mask = (freqs >= 15.0) & (freqs <= 45.0)
    band_power = float(np.sum(psd[band_mask]))
    return float(np.clip(band_power / total_power, 0.0, 1.0))


def _compute_taxel_spatial_stats(
    taxels_fz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame spatial CV and neighbor roughness across active dome taxels.

    Args:
        taxels_fz: Shape ``(T_seg, F_act, N_tax)`` non-negative normal taxel values.

    Returns:
        ``(cv_t, rough_t)`` each of shape ``(T_seg,)``.
    """
    t_seg, f_act, _ = taxels_fz.shape
    cv_t = np.zeros((t_seg,), dtype=np.float64)
    rough_t = np.zeros((t_seg,), dtype=np.float64)
    for ti in range(t_seg):
        cvs: List[float] = []
        roughs: List[float] = []
        for fi in range(f_act):
            row = taxels_fz[ti, fi]
            act = row[row > 0.0]
            if act.size >= 2:
                m = float(np.mean(act))
                if m > 1e-9:
                    cvs.append(float(np.std(act) / m))
                    if act.size >= 3:
                        roughs.append(float(np.std(np.diff(act)) / m))
                    else:
                        roughs.append(float(abs(act[1] - act[0]) / m))
        if cvs:
            cv_t[ti] = float(np.clip(np.mean(cvs), 0.0, 5.0))
        if roughs:
            rough_t[ti] = float(np.clip(np.mean(roughs), 0.0, 5.0))
    return cv_t, rough_t


def _empty_episode_tensors(finger_names: Tuple[str, ...]) -> EpisodeTensors:
    x_phys = np.zeros((PHYS_FEATURE_DIM,), dtype=np.float32)
    x_seq = np.zeros((SEQ_CHANNELS, SEQ_LEN), dtype=np.float32)
    summary = {
        "compliance_mm2_per_n": 0.0,
        "crackle_drops": 0.0,
        "crackle_fft_power": 0.0,
        "hysteresis_pct": 0.0,
        "springback_pct": 0.0,
        "relax_pct": 0.0,
        "shear_ratio_mu": 0.0,
        "taxel_cv": 0.0,
        "peak_kpa_per_n": 0.0,
        "peak_fz_n": 0.0,
        "peak_fxy_n": 0.0,
        "duration_s": 0.0,
        "active_fingers": 0.0,
        "finger_onset_lag_s": 0.0,
        "finger_area_cv": 0.0,
        "finger_shear_cv": 0.0,
    }
    return EpisodeTensors(
        x_phys=x_phys,
        x_seq=x_seq,
        summary=summary,
        finger_names=finger_names,
        n_frames=0,
        duration_s=0.0,
        peak_fz_n=0.0,
        active_taxels_peak=0,
    )


def extract_episode_tensors(
    timestamps_s: Sequence[float] | np.ndarray,
    taxels_seq: Sequence[Any] | np.ndarray,
    wrench_seq: Sequence[Any] | np.ndarray,
    metrics_seq: Optional[Sequence[Any] | np.ndarray] = None,
    finger_names: Optional[Sequence[str]] = None,
    *,
    contact_threshold_n: float = 0.20,
) -> EpisodeTensors:
    """Deterministically extract `(28,)` physics features and `(6, 64)` sequence tensors.

    Handles 2-finger or 4-finger (or arbitrary `F >= 1`) inputs, sanitizes any NaN/Inf,
    enforces scale invariance across light vs. firm squeezes, and runs `count_drops`
    STRICTLY on the loading phase `0..argmax(fz)`.
    """
    ts_raw = np.nan_to_num(np.asarray(timestamps_s, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tax_raw = np.nan_to_num(np.asarray(taxels_seq, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wr_raw = np.nan_to_num(np.asarray(wrench_seq, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    if ts_raw.ndim != 1 or wr_raw.ndim != 3 or tax_raw.ndim != 4:
        f_names = tuple(finger_names) if finger_names else ()
        return _empty_episode_tensors(f_names)

    t_len = min(ts_raw.shape[0], wr_raw.shape[0], tax_raw.shape[0])
    n_f = min(wr_raw.shape[1], tax_raw.shape[1])
    if metrics_seq is not None:
        met_raw = np.nan_to_num(np.asarray(metrics_seq, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if met_raw.ndim == 3:
            t_len = min(t_len, met_raw.shape[0])
            n_f = min(n_f, met_raw.shape[1])
        else:
            met_raw = None
    else:
        met_raw = None

    if finger_names is not None and len(finger_names) >= n_f:
        f_names = tuple(str(x) for x in finger_names[:n_f])
    else:
        f_names = tuple(f"Finger-{i}" for i in range(n_f))

    if t_len == 0 or n_f == 0 or tax_raw.shape[2] == 0:
        return _empty_episode_tensors(f_names)

    ts = ts_raw[:t_len] - ts_raw[0]
    ts = np.maximum.accumulate(np.clip(ts, 0.0, None))
    tax = tax_raw[:t_len, :n_f, :, :3]
    wr = wr_raw[:t_len, :n_f, :3]
    if met_raw is None:
        met = _fallback_metrics_from_raw(tax, wr)
    else:
        met = met_raw[:t_len, :n_f, :3]

    n_taxels = tax.shape[2]
    fz_all = np.clip(wr[:, :, 2], 0.0, None)
    fx_all = wr[:, :, 0]
    fy_all = wr[:, :, 1]
    area_all = np.clip(met[:, :, 0], 0.0, None)
    kpa_all = np.clip(met[:, :, 1], 0.0, None)
    shear_from_wr = np.hypot(fx_all, fy_all)
    shear_met = np.clip(met[:, :, 2], 0.0, None)
    shear_all = shear_met if float(np.max(shear_met)) > 1e-6 else shear_from_wr
    tax_fz_all = np.clip(tax[:, :, :, 2], 0.0, None)

    # Identify active fingers (at least 15% of strongest finger's peak Fz)
    per_finger_peak = np.max(fz_all, axis=0)  # (F,)
    global_finger_peak = float(np.max(per_finger_peak)) if per_finger_peak.size else 0.0
    if global_finger_peak <= 1e-6:
        return _empty_episode_tensors(f_names)

    active_finger_thr = max(0.15 * global_finger_peak, min(0.15, 0.25 * global_finger_peak))
    active_f_idx = np.flatnonzero(per_finger_peak >= active_finger_thr)
    if active_f_idx.size == 0:
        active_f_idx = np.array([int(np.argmax(per_finger_peak))], dtype=np.int64)
    n_active_fingers = int(active_f_idx.size)

    # Scale-invariant contact segmentation on active-finger mean Fz (8% peak contour,
    # floored at a tiny noise threshold so light and firm squeezes align identically)
    fz_mean_full = np.mean(fz_all[:, active_f_idx], axis=1)
    peak_fz_full = float(np.max(fz_mean_full))
    seg_thr = max(0.08 * peak_fz_full, min(contact_threshold_n, 0.08 * peak_fz_full))
    seg_thr = max(seg_thr, 0.04)
    in_contact = np.flatnonzero(fz_mean_full >= seg_thr)
    if in_contact.size >= 2:
        c_start = int(in_contact[0])
        c_end = int(in_contact[-1])
    else:
        c_start = 0
        c_end = t_len - 1

    # Slice contact segment
    t_seg = ts[c_start : c_end + 1] - ts[c_start]
    fz_seg_f = fz_all[c_start : c_end + 1, :][:, active_f_idx]      # (T_seg, F_act)
    fx_seg_f = fx_all[c_start : c_end + 1, :][:, active_f_idx]
    fy_seg_f = fy_all[c_start : c_end + 1, :][:, active_f_idx]
    area_seg_f = area_all[c_start : c_end + 1, :][:, active_f_idx]
    kpa_seg_f = kpa_all[c_start : c_end + 1, :][:, active_f_idx]
    shear_seg_f = shear_all[c_start : c_end + 1, :][:, active_f_idx]
    tax_fz_seg_f = tax_fz_all[c_start : c_end + 1, :, :][:, active_f_idx, :]  # (T_seg, F_act, N_tax)

    fz_agg = np.mean(fz_seg_f, axis=1)
    fx_agg = np.mean(fx_seg_f, axis=1)
    fy_agg = np.mean(fy_seg_f, axis=1)
    area_agg = np.mean(area_seg_f, axis=1)
    kpa_agg = np.mean(kpa_seg_f, axis=1)
    shear_agg = np.mean(shear_seg_f, axis=1)

    peak_idx = int(np.argmax(fz_agg))
    peak_fz = float(fz_agg[peak_idx])
    peak_fz_max_finger = float(np.max(fz_seg_f))
    duration_s = float(t_seg[-1] - t_seg[0]) if t_seg.size >= 2 else 0.0
    rise_time_s = float(t_seg[peak_idx] - t_seg[0]) if t_seg.size >= 2 else 0.0
    rise_to_dur_ratio = float(np.clip(rise_time_s / max(duration_s, 1e-4), 0.0, 1.0)) if duration_s > 1e-4 else 0.0

    # Active taxel count at peak (max across active fingers, and mean fraction)
    active_tax_counts_peak = np.sum(tax_fz_seg_f[peak_idx] > 0.0, axis=1)  # (F_act,)
    active_taxels_peak = int(np.max(active_tax_counts_peak)) if active_tax_counts_peak.size else 0
    active_taxel_frac_peak = float(np.clip(np.mean(active_tax_counts_peak) / max(1, n_taxels), 0.0, 1.0))

    # Loading phase slices (STRICTLY 0..peak_idx)
    load_t = t_seg[: peak_idx + 1]
    load_fz = fz_agg[: peak_idx + 1]
    load_area = area_agg[: peak_idx + 1]

    # 0: early_compliance_mm2_per_n (0.25..1.25N loading window; scale-invariant fallback)
    early_mask = (load_fz >= 0.25) & (load_fz <= 1.25)
    if not np.any(early_mask) and peak_fz > 1e-6:
        early_mask = (load_fz >= 0.15 * peak_fz) & (load_fz <= 0.45 * peak_fz)
    if np.any(early_mask):
        early_comp = float(
            np.clip(
                np.median(load_area[early_mask] / np.maximum(load_fz[early_mask], 1e-3)),
                0.0,
                300.0,
            )
        )
    else:
        early_comp = float(np.clip(area_agg[peak_idx] / max(peak_fz, 1e-3), 0.0, 300.0))

    # 1: peak_compliance_mm2_per_n
    peak_comp = float(np.clip(area_agg[peak_idx] / max(peak_fz, 1e-3), 0.0, 300.0))

    # 2..6: Yuan 5-stage normalized loading compliance ratios at 20/40/60/80/100% peak Fz
    yuan_ratios = np.zeros((5,), dtype=np.float64)
    if peak_fz > 1e-6 and load_fz.size >= 2:
        mono_fz = np.maximum.accumulate(np.clip(load_fz, 0.0, peak_fz))
        f_norm_load = mono_fz / peak_fz
        raw_yuan = np.zeros((5,), dtype=np.float64)
        for qi, q in enumerate((0.20, 0.40, 0.60, 0.80, 1.00)):
            area_q = float(np.interp(q, f_norm_load, load_area))
            fz_q = max(1e-3, q * peak_fz)
            raw_yuan[qi] = float(np.clip(area_q / fz_q, 0.0, 300.0))
        yuan_mean = float(np.mean(raw_yuan))
        if yuan_mean > 1e-6:
            yuan_ratios = np.clip(raw_yuan / yuan_mean, 0.0, 5.0)
        else:
            yuan_ratios = np.ones((5,), dtype=np.float64)
    elif peak_fz > 1e-6:
        yuan_ratios = np.ones((5,), dtype=np.float64)

    # 7 & 8: crackle_drops_mean & crackle_drops_max
    # MANDATORY RULE: count_drops runs STRICTLY on loading phase 0..argmax(fz) — NEVER unloading!
    drop_counts: List[float] = []
    for fi in range(n_active_fingers):
        f_sig = fz_seg_f[:, fi]
        f_peak_idx = int(np.argmax(f_sig))
        end_idx = min(f_peak_idx, peak_idx)
        load_sig = f_sig[: end_idx + 1]
        f_peak_val = float(load_sig[-1]) if load_sig.size else 0.0
        # Relative threshold (6% of finger peak, min 0.08N > 1 LSB) rejects hand tremor on foam/buns
        # while catching real flaky crust micro-fractures and preserving scale invariance
        thr = max(0.08, 0.06 * max(f_peak_val, float(np.max(load_sig)) if load_sig.size else 0.0))
        if load_sig.size >= 3 and f_peak_val > 0.1:
            drops = count_drops(load_sig, thr)
            drop_counts.append(float(len(drops)))
        else:
            drop_counts.append(0.0)
    crackle_drops_mean = float(np.mean(drop_counts)) if drop_counts else 0.0
    crackle_drops_max = float(np.max(drop_counts)) if drop_counts else 0.0

    # 9: crackle_fft_bandpower_15_45hz (strictly loading phase 0..peak_idx)
    crackle_fft_power = _compute_loading_crackle_fft_bandpower(load_t, load_fz, peak_fz)

    # 10 & 11: hysteresis_pct & springback_pct
    hysteresis_pct = 0.0
    unload_fz = fz_agg[peak_idx:]
    unload_area = area_agg[peak_idx:]
    max_area = float(np.max(area_agg)) if area_agg.size else 0.0
    if load_fz.size >= 2 and unload_fz.size >= 2 and peak_fz > 1e-6:
        lf_n = load_fz / peak_fz
        uf_n = unload_fz / peak_fz
        if max_area > 1e-6:
            la_n = load_area / max_area
            ua_n = unload_area / max_area
            a_load = abs(_trapz(lf_n, la_n))
            a_unload = abs(_trapz(uf_n, ua_n))
        else:
            a_load = 0.0
            a_unload = 0.0
        if max(a_load, a_unload) > 1e-5:
            # Symmetric loop dissipation captures viscoelastic hysteresis even when bread wraps
            # around the fingertip during unloading (a_unload > a_load) instead of clamping to 0%
            hysteresis_pct = float(
                np.clip(100.0 * abs(a_load - a_unload) / max(a_load, a_unload), 0.0, 100.0)
            )
        else:
            # Fallback to normalized-time work ratio when contact area is flat
            a_l_t = abs(_trapz(lf_n, np.linspace(0.0, 1.0, lf_n.size)))
            a_u_t = abs(_trapz(uf_n, np.linspace(0.0, 1.0, uf_n.size)))
            if max(a_l_t, a_u_t) > 1e-5:
                hysteresis_pct = float(
                    np.clip(100.0 * abs(a_l_t - a_u_t) / max(a_l_t, a_u_t), 0.0, 100.0)
                )
    springback_pct = float(np.clip(100.0 - hysteresis_pct, 0.0, 100.0))

    # 12: relax_pct (force decay % in plateau/early post-peak window)
    relax_pct = 0.0
    if unload_fz.size >= 3 and peak_fz > 1e-6:
        post_t = t_seg[peak_idx:] - t_seg[peak_idx]
        post_dur = float(post_t[-1]) if post_t.size >= 2 else 0.0
        plat_t_max = min(0.35, max(0.05, 0.35 * post_dur))
        plat_mask = (post_t <= plat_t_max) & (unload_fz >= 0.40 * peak_fz)
        if int(np.sum(plat_mask)) >= 2:
            plat_fz = unload_fz[plat_mask]
        else:
            k_end = max(2, min(unload_fz.size, unload_fz.size // 4))
            plat_fz = unload_fz[:k_end]
        f_end = float(np.mean(plat_fz[-2:])) if plat_fz.size >= 2 else float(plat_fz[-1])
        relax_pct = float(np.clip(100.0 * (peak_fz - f_end) / peak_fz, 0.0, 100.0))

    # 13..16: Tangential shear ratios & stick-slip sign reversals during active load
    active_load_mask = fz_agg >= max(0.25 * peak_fz, 1e-3)
    if not np.any(active_load_mask):
        active_load_mask = fz_agg > 1e-6
    mu_floor = max(0.05 * peak_fz, 1e-3)
    if np.any(active_load_mask):
        mu_act = np.clip(shear_agg[active_load_mask] / np.maximum(fz_agg[active_load_mask], mu_floor), 0.0, 5.0)
        shear_mu_mean = float(np.mean(mu_act))
        shear_mu_max = float(np.max(mu_act))
        shear_mu_std = float(np.std(mu_act))

        fx_act = fx_agg[active_load_mask]
        fy_act = fy_agg[active_load_mask]
        if fx_act.size >= 3:
            dfx = np.diff(fx_act)
            dfy = np.diff(fy_act)
            deadband = 0.005 * peak_fz
            rev_x = np.sum((dfx[:-1] * dfx[1:] < 0.0) & (np.abs(dfx[:-1]) > deadband) & (np.abs(dfx[1:]) > deadband))
            rev_y = np.sum((dfy[:-1] * dfy[1:] < 0.0) & (np.abs(dfy[:-1]) > deadband) & (np.abs(dfy[1:]) > deadband))
            shear_rev_rate = float(np.clip((rev_x + rev_y) / max(1, 2 * (fx_act.size - 2)), 0.0, 1.0))
        else:
            shear_rev_rate = 0.0
    else:
        shear_mu_mean = 0.0
        shear_mu_max = 0.0
        shear_mu_std = 0.0
        shear_rev_rate = 0.0

    # 17 & 18: 85-taxel spatial CV & spatial roughness
    taxel_cv_t, taxel_rough_t = _compute_taxel_spatial_stats(tax_fz_seg_f)
    if np.any(active_load_mask):
        taxel_cv_mean = float(np.mean(taxel_cv_t[active_load_mask]))
        spatial_roughness_mean = float(np.mean(taxel_rough_t[active_load_mask]))
    else:
        taxel_cv_mean = float(np.mean(taxel_cv_t)) if taxel_cv_t.size else 0.0
        spatial_roughness_mean = float(np.mean(taxel_rough_t)) if taxel_rough_t.size else 0.0

    # 19: peak_kpa_per_n
    peak_kpa_per_n = float(np.clip(kpa_agg[peak_idx] / max(peak_fz, 1e-3), 0.0, 500.0))

    # 25 & 26: multi-finger compliance CV & force CV
    if n_active_fingers >= 2:
        f_peaks = np.max(fz_seg_f, axis=0)
        f_peak_idxs = np.argmax(fz_seg_f, axis=0)
        f_comps = np.array(
            [
                float(np.clip(area_seg_f[f_peak_idxs[i], i] / max(f_peaks[i], 1e-3), 0.0, 300.0))
                for i in range(n_active_fingers)
            ],
            dtype=np.float64,
        )
        finger_force_cv = float(np.std(f_peaks) / np.mean(f_peaks)) if float(np.mean(f_peaks)) > 1e-6 else 0.0
        finger_comp_cv = float(np.std(f_comps) / np.mean(f_comps)) if float(np.mean(f_comps)) > 1e-6 else 0.0
        finger_force_cv = float(np.clip(finger_force_cv, 0.0, 5.0))
        finger_comp_cv = float(np.clip(finger_comp_cv, 0.0, 5.0))
    else:
        finger_force_cv = 0.0
        finger_comp_cv = 0.0

    # 27: fz_slope_norm (scale-invariant loading stiffness rate in s^-1 over 20..80% rise)
    fz_slope_norm = 0.0
    if load_fz.size >= 2 and peak_fz > 1e-6:
        mono_fz = np.maximum.accumulate(np.clip(load_fz, 0.0, peak_fz)) / peak_fz
        t20 = float(np.interp(0.20, mono_fz, load_t))
        t80 = float(np.interp(0.80, mono_fz, load_t))
        dt_20_80 = t80 - t20
        if dt_20_80 > 1e-3:
            fz_slope_norm = float(np.clip(0.60 / dt_20_80, 0.0, 50.0))
        elif rise_time_s > 1e-3:
            fz_slope_norm = float(np.clip(1.0 / rise_time_s, 0.0, 50.0))

    x_phys = np.array(
        [
            early_comp,                 # 0
            peak_comp,                  # 1
            float(yuan_ratios[0]),      # 2
            float(yuan_ratios[1]),      # 3
            float(yuan_ratios[2]),      # 4
            float(yuan_ratios[3]),      # 5
            float(yuan_ratios[4]),      # 6
            crackle_drops_mean,         # 7
            crackle_drops_max,          # 8
            crackle_fft_power,          # 9
            hysteresis_pct,             # 10
            springback_pct,             # 11
            relax_pct,                  # 12
            shear_mu_mean,              # 13
            shear_mu_max,               # 14
            shear_mu_std,               # 15
            shear_rev_rate,             # 16
            taxel_cv_mean,              # 17
            spatial_roughness_mean,     # 18
            peak_kpa_per_n,             # 19
            active_taxel_frac_peak,     # 20
            rise_time_s,                # 21
            duration_s,                 # 22
            rise_to_dur_ratio,          # 23
            float(n_active_fingers),    # 24
            finger_comp_cv,             # 25
            finger_force_cv,            # 26
            fz_slope_norm,              # 27
        ],
        dtype=np.float32,
    )
    x_phys = np.nan_to_num(x_phys, nan=0.0, posinf=0.0, neginf=0.0)

    # Build (6, 64) peak-normalized temporal sequence
    fz_norm_t = np.clip(fz_agg / max(peak_fz, 1e-6), 0.0, 1.0)
    if fz_norm_t.size >= 2:
        dfz_raw = np.gradient(fz_norm_t)
        dfz_scale = max(float(np.max(np.abs(dfz_raw))), 1e-6)
        dfz_norm_t = np.clip(dfz_raw / dfz_scale, -1.0, 1.0)
    else:
        dfz_norm_t = np.zeros_like(fz_norm_t)
    shear_ratio_t = np.clip(shear_agg / np.maximum(fz_agg, mu_floor), 0.0, 5.0)
    area_norm_t = np.clip(area_agg / max(max_area, 1e-6), 0.0, 1.0)
    max_kpa = float(np.max(kpa_agg)) if kpa_agg.size else 0.0
    kpa_norm_t = np.clip(kpa_agg / max(max_kpa, 1e-6), 0.0, 1.0)

    x_seq = np.stack(
        [
            _resample_1d(fz_norm_t, SEQ_LEN),
            _resample_1d(dfz_norm_t, SEQ_LEN),
            _resample_1d(shear_ratio_t, SEQ_LEN),
            _resample_1d(area_norm_t, SEQ_LEN),
            _resample_1d(kpa_norm_t, SEQ_LEN),
            _resample_1d(taxel_cv_t, SEQ_LEN),
        ],
        axis=0,
    ).astype(np.float32)
    x_seq = np.nan_to_num(x_seq, nan=0.0, posinf=0.0, neginf=0.0)

    # Multi-finger spatial & timing kinematics (Gen-4 4-finger vs 2-finger analysis;
    # kept in `summary` so 28-dim x_phys retains exact bit-parity with TacNet91Hz checkpoints)
    peak_fxy_max_finger = float(np.max(shear_seg_f)) if shear_seg_f.size else 0.0
    finger_onset_lag_s = 0.0
    finger_area_cv = 0.0
    finger_shear_cv = 0.0
    if n_active_fingers >= 2 and t_seg.size >= 2:
        onset_times: List[float] = []
        f_areas_pk: List[float] = []
        f_shears_pk: List[float] = []
        for fi in range(n_active_fingers):
            f_col = fz_seg_f[:, fi]
            f_pk = float(np.max(f_col))
            if f_pk > 1e-6:
                hit = np.flatnonzero(f_col >= 0.20 * f_pk)
                if hit.size > 0:
                    onset_times.append(float(t_seg[int(hit[0])]))
            f_areas_pk.append(float(np.max(area_seg_f[:, fi])))
            f_shears_pk.append(float(np.max(shear_seg_f[:, fi])))
        if len(onset_times) >= 2:
            finger_onset_lag_s = float(np.clip(max(onset_times) - min(onset_times), 0.0, 5.0))
        a_mean = float(np.mean(f_areas_pk))
        if a_mean > 1e-6:
            finger_area_cv = float(np.clip(np.std(f_areas_pk) / a_mean, 0.0, 5.0))
        s_mean = float(np.mean(f_shears_pk))
        if s_mean > 1e-6:
            finger_shear_cv = float(np.clip(np.std(f_shears_pk) / s_mean, 0.0, 5.0))

    summary = {
        "compliance_mm2_per_n": round(peak_comp if peak_comp > 0.0 else early_comp, 2),
        "crackle_drops": round(crackle_drops_mean, 2),
        "crackle_fft_power": round(crackle_fft_power, 4),
        "hysteresis_pct": round(hysteresis_pct, 1),
        "springback_pct": round(springback_pct, 1),
        "relax_pct": round(relax_pct, 1),
        "shear_ratio_mu": round(shear_mu_mean, 3),
        "taxel_cv": round(taxel_cv_mean, 3),
        "peak_kpa_per_n": round(peak_kpa_per_n, 2),
        "peak_fz_n": round(peak_fz_max_finger, 3),
        "peak_fxy_n": round(peak_fxy_max_finger, 3),
        "duration_s": round(duration_s, 3),
        "active_fingers": float(n_active_fingers),
        "finger_onset_lag_s": round(finger_onset_lag_s, 4),
        "finger_area_cv": round(finger_area_cv, 3),
        "finger_shear_cv": round(finger_shear_cv, 3),
    }

    return EpisodeTensors(
        x_phys=x_phys,
        x_seq=x_seq,
        summary=summary,
        finger_names=f_names,
        n_frames=t_len,
        duration_s=duration_s,
        peak_fz_n=peak_fz_max_finger,
        active_taxels_peak=active_taxels_peak,
    )


def extract_episode_from_npz(npz_path: Path | str) -> EpisodeTensors:
    """Load a recorded visuo-tactile `.npz` episode and extract deterministic tensors."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Episode .npz not found: {path}")

    finger_names: Optional[List[str]] = None
    meta_path = path.with_name(f"{path.stem}_meta.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("finger_names"), list):
                finger_names = [str(x) for x in meta["finger_names"]]
        except Exception:
            pass

    with np.load(path) as data:
        ts = np.array(data["timestamps_s"])
        tax = np.array(data["tactile_taxels"])
        wr = np.array(data["resultant_wrench"])
        met = np.array(data["contact_metrics"]) if "contact_metrics" in data.files else None

    return extract_episode_tensors(ts, tax, wr, met, finger_names=finger_names)


# ---------------------------------------------------------------------------
# 3. Bag-Entry Guard
# ---------------------------------------------------------------------------


@dataclass
class BagGuardResult:
    """Gate decision rejecting accidental paper-bag wall brushes."""

    accepted: bool
    reason: str
    duration_s: float
    peak_fz_n: float
    active_taxels: int


def evaluate_bag_entry_guard(
    episode: EpisodeTensors | float | int | None = None,
    peak_fz_n: Optional[float] = None,
    active_taxels: Optional[int] = None,
    *,
    duration_s: Optional[float] = None,
    min_duration_s: float = 0.45,
    min_peak_fz_n: float = 1.0,
    min_active_taxels: int = 4,
    min_active_fingers: int = 1,
    action_type: str = "squeeze",
    peak_fxy_n: Optional[float] = None,
    min_slide_fz_n: float = 0.45,
    min_slide_fxy_n: float = 0.30,
) -> BagGuardResult:
    """Reject accidental brushes / 1-finger idle taps before classification or recording.

    Supports both deliberate squeezes (``action_type="squeeze"``, default) and Gen-4
    surface-sliding explorations (``action_type="slide"``, which allows lighter normal
    force paired with genuine tangential shear ``peak_fxy_n >= min_slide_fxy_n``).
    When ``min_active_fingers >= 2`` (``--pinch``), rejects single-finger accidental taps.
    """
    active_fingers = 1
    if isinstance(episode, EpisodeTensors):
        dur = float(episode.duration_s if duration_s is None else duration_s)
        fz = float(episode.peak_fz_n if peak_fz_n is None else peak_fz_n)
        tax = int(episode.active_taxels_peak if active_taxels is None else active_taxels)
        fxy = float(episode.summary.get("peak_fxy_n", 0.0) if peak_fxy_n is None else peak_fxy_n)
        active_fingers = int(round(float(episode.summary.get("active_fingers", 1.0))))
    else:
        dur = float(
            duration_s
            if duration_s is not None
            else (episode if isinstance(episode, (int, float)) else 0.0)
        )
        fz = float(peak_fz_n if peak_fz_n is not None else 0.0)
        tax = int(active_taxels if active_taxels is not None else 0)
        fxy = float(peak_fxy_n if peak_fxy_n is not None else 0.0)

    if not math.isfinite(dur):
        dur = 0.0
    if not math.isfinite(fz):
        fz = 0.0
    if not math.isfinite(fxy):
        fxy = 0.0

    act = str(action_type or "squeeze").strip().lower()
    reasons: List[str] = []
    if dur < min_duration_s:
        reasons.append(f"contact too brief ({dur:.2f}s < {min_duration_s:.2f}s — likely brief brush)")
    if int(min_active_fingers) >= 2 and active_fingers < int(min_active_fingers) and act != "slide":
        reasons.append(
            f"only {active_fingers}/{int(min_active_fingers)} opposing fingers in contact — pinch with both fingertips"
        )

    if act == "slide":
        slide_tax_min = min(2, int(min_active_taxels))
        if fz < min_slide_fz_n:
            reasons.append(f"slide normal force too light ({fz:.2f}N < {min_slide_fz_n:.2f}N)")
        if fxy < min_slide_fxy_n and fz < min_peak_fz_n:
            reasons.append(
                f"slide tangential shear too low ({fxy:.2f}N < {min_slide_fxy_n:.2f}N — slide gently across surface)"
            )
        if tax < slide_tax_min:
            reasons.append(f"contact patch too narrow ({tax} < {slide_tax_min} active taxels)")
    else:
        if fz < min_peak_fz_n:
            reasons.append(f"peak force too light ({fz:.2f}N < {min_peak_fz_n:.2f}N — likely bag-wall brush)")
        if tax < min_active_taxels:
            reasons.append(f"contact patch too narrow ({tax} < {min_active_taxels} active taxels)")

    if reasons:
        return BagGuardResult(
            accepted=False,
            reason="; ".join(reasons),
            duration_s=dur,
            peak_fz_n=fz,
            active_taxels=tax,
        )
    return BagGuardResult(
        accepted=True,
        reason="valid surface slide" if act == "slide" else "valid deliberate grasp",
        duration_s=dur,
        peak_fz_n=fz,
        active_taxels=tax,
    )


# ---------------------------------------------------------------------------
# 4. Pure-NumPy TacNet91Hz Model
# ---------------------------------------------------------------------------


@dataclass
class BlindPrediction:
    """Structured tactile inference result for Rerun UI, TTS announcer, and telemetry."""

    predicted_class: str
    display_name: str
    confidence: float
    probabilities: Dict[str, float]
    is_ood: bool
    ood_distance: float
    ood_threshold: float
    qa_status: str
    spoken_text: str
    embedding: np.ndarray
    summary: Dict[str, float]
    source: str = "tacnet91"


def _resolve_meta_path(npz_path: Path, meta_path: Optional[Path | str] = None) -> Path:
    if meta_path is not None:
        return Path(meta_path)
    return npz_path.with_name(f"{npz_path.stem}_meta.json")


class TacNet91Hz:
    """Pure-NumPy two-branch tactile classifier with exact PyTorch parity (< 2 ms CPU).

    Architecture:
      - Sequence branch: Conv1d(6 -> 24, k=5, pad=2) + ReLU -> Conv1d(24 -> 32, k=3, pad=1) + ReLU
        -> concat(GlobalAvgPool, GlobalMaxPool) -> 64
      - Physics branch:  Linear(28 -> 32) + ReLU -> 32
      - Fusion head:     Linear(96 -> 32) + ReLU -> embedding z (32,) -> Linear(32 -> C)
      - Calibration:     temperature-scaled softmax + Mahalanobis OOD detector on z.
    """

    def __init__(
        self,
        weights: Dict[str, np.ndarray],
        meta: Dict[str, Any],
    ):
        missing = [k for k in REQUIRED_WEIGHT_KEYS if k not in weights]
        if missing:
            raise ValueError(f"TacNet91Hz missing required weight keys: {missing}")

        self.conv1_w = np.asarray(weights["conv1_w"], dtype=np.float32)
        self.conv1_b = np.asarray(weights["conv1_b"], dtype=np.float32)
        self.conv2_w = np.asarray(weights["conv2_w"], dtype=np.float32)
        self.conv2_b = np.asarray(weights["conv2_b"], dtype=np.float32)
        self.phys_w = np.asarray(weights["phys_w"], dtype=np.float32)
        self.phys_b = np.asarray(weights["phys_b"], dtype=np.float32)
        self.fuse_w = np.asarray(weights["fuse_w"], dtype=np.float32)
        self.fuse_b = np.asarray(weights["fuse_b"], dtype=np.float32)
        self.head_w = np.asarray(weights["head_w"], dtype=np.float32)
        self.head_b = np.asarray(weights["head_b"], dtype=np.float32)
        self.phys_mean = np.asarray(weights["phys_mean"], dtype=np.float32).reshape(PHYS_FEATURE_DIM)
        self.phys_std = np.asarray(weights["phys_std"], dtype=np.float32).reshape(PHYS_FEATURE_DIM)
        self.seq_mean = np.asarray(weights["seq_mean"], dtype=np.float32).reshape(SEQ_CHANNELS)
        self.seq_std = np.asarray(weights["seq_std"], dtype=np.float32).reshape(SEQ_CHANNELS)
        self.temperature = np.asarray(weights["temperature"], dtype=np.float32).reshape(1)
        self.class_centroids = np.asarray(weights["class_centroids"], dtype=np.float32)
        self.ood_inv_cov = np.asarray(weights["ood_inv_cov"], dtype=np.float32)
        self.ood_threshold = np.asarray(weights["ood_threshold"], dtype=np.float32).reshape(1)

        n_classes = int(self.head_w.shape[0])
        self._validate_shapes(n_classes)

        self.schema = str(meta.get("schema", MODEL_SCHEMA))
        self.model_generation = int(meta.get("model_generation", 0))
        raw_classes = meta.get("class_names")
        if isinstance(raw_classes, list) and len(raw_classes) == n_classes:
            self.class_names: List[str] = [str(c) for c in raw_classes]
        elif n_classes == len(DEFAULT_MYSTERY_CLASSES):
            self.class_names = list(DEFAULT_MYSTERY_CLASSES)
        else:
            self.class_names = [f"class_{i}" for i in range(n_classes)]

        self.display_names: Dict[str, str] = {
            c: str(meta.get("display_names", {}).get(c, _default_display_name(c)))
            for c in self.class_names
        }
        self.qa_status_map: Dict[str, str] = {
            c: str(meta.get("qa_status_map", {}).get(c, DEFAULT_QA_STATUS_MAP.get(c, "PASS")))
            for c in self.class_names
        }
        self.spoken_templates: Dict[str, str] = {
            c: str(meta.get("spoken_templates", {}).get(c, _default_spoken_template(c)))
            for c in self.class_names
        }
        self.total_episodes = int(meta.get("total_episodes", 0))
        ho = meta.get("holdout_accuracy")
        self.holdout_accuracy: Optional[float] = float(ho) if ho is not None else None
        self.accuracy_history: List[Dict[str, Any]] = list(meta.get("accuracy_history", []))
        self.ablation: Dict[str, Any] = dict(meta.get("ablation", {}))

    def _validate_shapes(self, n_classes: int) -> None:
        expected = {
            "conv1_w": (24, SEQ_CHANNELS, 5),
            "conv1_b": (24,),
            "conv2_w": (32, 24, 3),
            "conv2_b": (32,),
            "phys_w": (32, PHYS_FEATURE_DIM),
            "phys_b": (32,),
            "fuse_w": (EMBED_DIM, 96),
            "fuse_b": (EMBED_DIM,),
            "head_w": (n_classes, EMBED_DIM),
            "head_b": (n_classes,),
            "class_centroids": (n_classes, EMBED_DIM),
            "ood_inv_cov": (EMBED_DIM, EMBED_DIM),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"Weight '{name}' has shape {actual}, expected {shape}")

    def standardize_phys(self, x_phys: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(x_phys, dtype=np.float32).reshape(PHYS_FEATURE_DIM), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((x - self.phys_mean) / np.maximum(self.phys_std, 1e-6), -8.0, 8.0).astype(np.float32)

    def standardize_seq(self, x_seq: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(x_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if x.shape != (SEQ_CHANNELS, SEQ_LEN):
            raise ValueError(f"Expected x_seq shape {(SEQ_CHANNELS, SEQ_LEN)}, got {x.shape}")
        return np.clip((x - self.seq_mean[:, None]) / np.maximum(self.seq_std[:, None], 1e-6), -8.0, 8.0).astype(np.float32)

    def forward(
        self,
        x_phys: np.ndarray,
        x_seq: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        """Run exact pure-NumPy forward pass.

        Returns:
            ``(logits, probs, embedding_z, ood_distance, is_ood)``.
        """
        xp = self.standardize_phys(x_phys)
        xs = self.standardize_seq(x_seq)

        # Sequence branch
        h1 = np.maximum(_conv1d_numpy(xs, self.conv1_w, self.conv1_b, padding=2), 0.0)
        h2 = np.maximum(_conv1d_numpy(h1, self.conv2_w, self.conv2_b, padding=1), 0.0)
        seq_feat = np.concatenate([h2.mean(axis=1), h2.max(axis=1)], axis=0)  # (64,)

        # Physics branch
        phys_feat = np.maximum(self.phys_w @ xp + self.phys_b, 0.0)  # (32,)

        # Fusion -> 32-dim embedding z
        fused = np.concatenate([seq_feat, phys_feat], axis=0)  # (96,)
        z = np.maximum(self.fuse_w @ fused + self.fuse_b, 0.0).astype(np.float32)  # (32,)

        # Classification logits & temperature-scaled probabilities
        logits = (self.head_w @ z + self.head_b).astype(np.float32)
        temp = float(max(self.temperature[0], 1e-3))
        probs = _softmax(logits.astype(np.float64) / temp).astype(np.float32)

        # Mahalanobis OOD distance
        ood_dist = self.mahalanobis_distance(z)
        is_ood = ood_dist > float(self.ood_threshold[0])
        return logits, probs, z, ood_dist, is_ood

    def mahalanobis_distance(self, z: np.ndarray, centroids: Optional[np.ndarray] = None) -> float:
        """Compute ``sqrt(min_c (z - mu_c)^T inv_cov (z - mu_c))``."""
        z64 = np.asarray(z, dtype=np.float64).reshape(EMBED_DIM)
        mus = self.class_centroids if centroids is None else np.asarray(centroids, dtype=np.float64)
        inv_cov = np.asarray(self.ood_inv_cov, dtype=np.float64)
        diffs = z64[None, :] - mus.astype(np.float64)  # (C, 32)
        proj = diffs @ inv_cov  # (C, 32)
        d2 = np.sum(proj * diffs, axis=1)
        min_d2 = float(np.min(np.maximum(d2, 0.0))) if d2.size else 0.0
        return math.sqrt(min_d2)

    def predict(self, ep: EpisodeTensors) -> BlindPrediction:
        """Classify one extracted tactile episode."""
        _, probs, z, ood_dist, is_ood = self.forward(ep.x_phys, ep.x_seq)
        best_idx = int(np.argmax(probs))
        best_cls = self.class_names[best_idx]
        conf = float(probs[best_idx])
        display = self.display_names.get(best_cls, _default_display_name(best_cls))
        qa = "UNKNOWN" if is_ood else self.qa_status_map.get(best_cls, "PASS")
        tmpl = self.spoken_templates.get(best_cls, _default_spoken_template(best_cls))
        spoken = format_spoken_reveal(
            tmpl,
            display_name=display,
            confidence=conf,
            summary=ep.summary,
            is_ood=is_ood,
        )
        prob_map = {c: float(probs[i]) for i, c in enumerate(self.class_names)}
        source = "bootstrap" if self.model_generation == 0 else "tacnet91"
        return BlindPrediction(
            predicted_class=best_cls,
            display_name=display,
            confidence=conf,
            probabilities=prob_map,
            is_ood=is_ood,
            ood_distance=ood_dist,
            ood_threshold=float(self.ood_threshold[0]),
            qa_status=qa,
            spoken_text=spoken,
            embedding=z,
            summary=dict(ep.summary),
            source=source,
        )

    def weight_dict(self) -> Dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in REQUIRED_WEIGHT_KEYS}

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "schema": MODEL_SCHEMA,
            "model_generation": self.model_generation,
            "class_names": list(self.class_names),
            "display_names": dict(self.display_names),
            "qa_status_map": dict(self.qa_status_map),
            "spoken_templates": dict(self.spoken_templates),
            "total_episodes": self.total_episodes,
            "holdout_accuracy": self.holdout_accuracy,
            "accuracy_history": list(self.accuracy_history),
            "ablation": dict(self.ablation),
        }

    def save(self, npz_path: Path | str, meta_path: Optional[Path | str] = None) -> Tuple[Path, Path]:
        """Persist weights to `.npz` and metadata to sibling `_meta.json`."""
        w_path = Path(npz_path)
        m_path = _resolve_meta_path(w_path, meta_path)
        w_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(w_path, **self.weight_dict())
        m_path.write_text(json.dumps(self.metadata_dict(), indent=2), encoding="utf-8")
        return w_path, m_path

    @classmethod
    def load(cls, npz_path: Path | str, meta_path: Optional[Path | str] = None) -> "TacNet91Hz":
        """Load weights `.npz` and metadata JSON."""
        w_path = Path(npz_path)
        if not w_path.exists():
            raise FileNotFoundError(f"TacNet91Hz weights not found: {w_path}")
        m_path = _resolve_meta_path(w_path, meta_path)
        if not m_path.exists():
            alt = w_path.with_suffix(".json")
            if alt.exists():
                m_path = alt
        meta: Dict[str, Any] = {}
        if m_path.exists():
            meta = json.loads(m_path.read_text(encoding="utf-8"))
        with np.load(w_path) as data:
            weights = {k: np.array(data[k]) for k in data.files}
        return cls(weights=weights, meta=meta)

    @classmethod
    def create_bootstrap_model(cls) -> "TacNet91Hz":
        """Create a physics-prior calibrated `TacNet91Hz` so the CLI works before Colab training."""
        # Realistic physical scales for the 28 features
        phys_mean = np.array(
            [
                65.0,  # 0: early_compliance
                60.0,  # 1: peak_compliance
                1.10,  # 2: yuan 20
                1.05,  # 3: yuan 40
                1.00,  # 4: yuan 60
                0.95,  # 5: yuan 80
                0.90,  # 6: yuan 100
                0.80,  # 7: crackle_drops_mean
                1.20,  # 8: crackle_drops_max
                0.10,  # 9: crackle_fft_bandpower_15_45hz
                30.0,  # 10: hysteresis_pct
                70.0,  # 11: springback_pct
                16.0,  # 12: relax_pct
                0.18,  # 13: shear_ratio_mu_mean
                0.30,  # 14: shear_ratio_mu_max
                0.06,  # 15: shear_ratio_mu_std
                0.12,  # 16: shear_sign_reversal_rate
                0.50,  # 17: taxel_cv_mean
                0.35,  # 18: spatial_roughness_mean
                45.0,  # 19: peak_kpa_per_n
                0.45,  # 20: active_taxel_frac_peak
                0.55,  # 21: rise_time_s
                1.15,  # 22: duration_s
                0.48,  # 23: rise_to_dur_ratio
                2.50,  # 24: active_finger_count
                0.18,  # 25: finger_compliance_cv
                0.18,  # 26: finger_force_cv
                1.80,  # 27: fz_slope_norm
            ],
            dtype=np.float32,
        )
        phys_std = np.array(
            [
                32.0, 30.0, 0.25, 0.20, 0.15, 0.15, 0.20,
                1.40, 1.80, 0.12, 24.0, 24.0, 12.0,
                0.12, 0.18, 0.06, 0.12, 0.25, 0.22,
                32.0, 0.22, 0.30, 0.50, 0.15, 1.00,
                0.15, 0.15, 1.40,
            ],
            dtype=np.float32,
        )

        seq_mean = np.array([0.45, 0.0, 0.18, 0.55, 0.45, 0.50], dtype=np.float32)
        seq_std = np.array([0.32, 0.25, 0.16, 0.32, 0.32, 0.28], dtype=np.float32)

        # Deterministic temporal filters (smooth slope, high-freq crackle, shear, asymmetry)
        rng = np.random.default_rng(2026)
        conv1_w = (rng.normal(0.0, 0.04, size=(24, SEQ_CHANNELS, 5))).astype(np.float32)
        conv1_b = np.full((24,), 0.2, dtype=np.float32)
        # Explicit crackle / dfz / shear temporal kernels on first 4 channels
        conv1_w[0, 1, :] = np.array([-0.15, 0.35, -0.40, 0.35, -0.15], dtype=np.float32)
        conv1_w[1, 0, :] = np.array([-0.20, -0.10, 0.0, 0.10, 0.20], dtype=np.float32)
        conv1_w[2, 2, :] = np.array([0.10, 0.10, 0.10, 0.10, 0.10], dtype=np.float32)
        conv1_w[3, 5, :] = np.array([0.10, 0.10, 0.10, 0.10, 0.10], dtype=np.float32)

        conv2_w = (rng.normal(0.0, 0.04, size=(32, 24, 3))).astype(np.float32)
        conv2_b = np.full((32,), 0.15, dtype=np.float32)

        # Physics branch: linear-in-ReLU projection of key discriminative features
        phys_w = np.zeros((32, PHYS_FEATURE_DIM), dtype=np.float32)
        # Feature salience weights (emphasizing compliance, crackle, hysteresis/springback,
        # shear, taxel roughness, peak kPa/N)
        salience = np.array(
            [
                0.45, 0.55, 0.20, 0.15, 0.10, 0.15, 0.20,
                0.85, 0.70, 0.75, 0.70, 0.70, 0.55,
                0.45, 0.35, 0.25, 0.50, 0.55, 0.60,
                0.70, 0.35, 0.15, 0.10, 0.15, 0.05,
                0.15, 0.15, 0.35,
            ],
            dtype=np.float32,
        )
        for i in range(PHYS_FEATURE_DIM):
            phys_w[i, i] = salience[i]
        # 4 composite physics axes in rows 28..31
        phys_w[28, [7, 8, 9, 16]] = np.array([0.45, 0.35, 0.45, 0.25], dtype=np.float32)      # crispness
        phys_w[29, [10, 12, 13]] = np.array([0.50, 0.45, 0.30], dtype=np.float32)             # dough plasticity
        phys_w[30, [1, 19, 27]] = np.array([-0.55, 0.55, 0.30], dtype=np.float32)             # stale rigidity
        phys_w[31, [11, 17, 18, 12]] = np.array([0.45, -0.45, -0.45, -0.35], dtype=np.float32)  # synthetic foam bounce
        phys_b = np.full((32,), 2.5, dtype=np.float32)

        # Fusion layer: blend small sequence contribution + direct physics representation
        fuse_w = np.zeros((EMBED_DIM, 96), dtype=np.float32)
        fuse_w[:, :64] = rng.normal(0.0, 0.015, size=(EMBED_DIM, 64)).astype(np.float32)
        fuse_w[:, 64:] = np.eye(EMBED_DIM, dtype=np.float32)
        fuse_b = np.zeros((EMBED_DIM,), dtype=np.float32)

        # Physics-calibrated prototype descriptors for the 5 default mystery classes
        proto_phys = np.array(
            [
                # flaky_croissant: crisp crackle, high FFT, moderate-high compliance, rough flaky dome
                [
                    72.0, 66.0, 1.20, 1.10, 1.00, 0.90, 0.80,
                    3.20, 4.00, 0.30, 28.0, 72.0, 14.0,
                    0.20, 0.36, 0.09, 0.26, 0.72, 0.62,
                    34.0, 0.52, 0.55, 1.15, 0.48, 2.5, 0.22, 0.20, 1.9,
                ],
                # raw_dough: high compliance, zero crackle, high hysteresis/low springback, high relax & sticky shear
                [
                    86.0, 80.0, 1.05, 1.02, 1.00, 0.98, 0.95,
                    0.00, 0.00, 0.04, 72.0, 28.0, 36.0,
                    0.34, 0.52, 0.08, 0.08, 0.40, 0.24,
                    22.0, 0.62, 0.65, 1.35, 0.48, 2.5, 0.16, 0.16, 1.2,
                ],
                # stale_baguette: very low compliance, zero crackle, huge peak kPa/N, rigid/fast slope
                [
                    20.0, 18.0, 1.08, 1.04, 1.00, 0.96, 0.92,
                    0.00, 0.00, 0.05, 22.0, 78.0, 8.0,
                    0.14, 0.24, 0.04, 0.06, 0.60, 0.42,
                    112.0, 0.22, 0.35, 0.90, 0.39, 2.5, 0.20, 0.22, 3.6,
                ],
                # fresh_soft_bun: cloud-soft high compliance, low hysteresis/high springback, zero crackle, gentle shear
                [
                    98.0, 92.0, 1.16, 1.08, 1.00, 0.92, 0.84,
                    0.10, 0.20, 0.05, 16.0, 84.0, 11.0,
                    0.13, 0.22, 0.04, 0.07, 0.46, 0.30,
                    20.0, 0.68, 0.60, 1.25, 0.48, 2.5, 0.14, 0.14, 1.3,
                ],
                # fake_foam: high bounce (93% springback), zero crackle, ultra-low relax, ultra-smooth uniform taxels
                [
                    76.0, 74.0, 1.02, 1.01, 1.00, 0.99, 0.98,
                    0.00, 0.00, 0.02, 7.0, 93.0, 3.0,
                    0.10, 0.16, 0.02, 0.03, 0.20, 0.10,
                    28.0, 0.56, 0.50, 1.05, 0.48, 2.5, 0.08, 0.08, 1.7,
                ],
            ],
            dtype=np.float32,
        )

        # Build canonical neutral sequence for prototype centroid computation
        t_grid = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
        bell = np.sin(np.pi * t_grid).astype(np.float32)
        dfz_bell = np.gradient(bell).astype(np.float32)
        dfz_bell /= max(float(np.max(np.abs(dfz_bell))), 1e-6)
        base_seq = np.stack(
            [
                bell,
                dfz_bell,
                np.full(SEQ_LEN, 0.18, dtype=np.float32),
                bell,
                bell,
                np.full(SEQ_LEN, 0.50, dtype=np.float32),
            ],
            axis=0,
        )

        # Compute exact class centroids through the network layers
        n_c = len(DEFAULT_MYSTERY_CLASSES)
        centroids = np.zeros((n_c, EMBED_DIM), dtype=np.float32)
        xs = (base_seq - seq_mean[:, None]) / np.maximum(seq_std[:, None], 1e-6)
        h1 = np.maximum(_conv1d_numpy(xs, conv1_w, conv1_b, padding=2), 0.0)
        h2 = np.maximum(_conv1d_numpy(h1, conv2_w, conv2_b, padding=1), 0.0)
        seq_feat = np.concatenate([h2.mean(axis=1), h2.max(axis=1)], axis=0)
        for ci in range(n_c):
            xp = (proto_phys[ci] - phys_mean) / np.maximum(phys_std, 1e-6)
            pf = np.maximum(phys_w @ xp + phys_b, 0.0)
            fused = np.concatenate([seq_feat, pf], axis=0)
            centroids[ci] = np.maximum(fuse_w @ fused + fuse_b, 0.0)

        # Gaussian linear discriminant head derived directly from centroids
        scale_sq = 1.6
        head_w = (centroids / scale_sq).astype(np.float32)
        head_b = (-0.5 * np.sum(centroids ** 2, axis=1) / scale_sq).astype(np.float32)

        ood_inv_cov = (np.eye(EMBED_DIM, dtype=np.float32) / 0.85).astype(np.float32)
        ood_threshold = np.array([5.8], dtype=np.float32)
        temperature = np.array([1.0], dtype=np.float32)

        weights = {
            "conv1_w": conv1_w,
            "conv1_b": conv1_b,
            "conv2_w": conv2_w,
            "conv2_b": conv2_b,
            "phys_w": phys_w,
            "phys_b": phys_b,
            "fuse_w": fuse_w,
            "fuse_b": fuse_b,
            "head_w": head_w,
            "head_b": head_b,
            "phys_mean": phys_mean,
            "phys_std": phys_std,
            "seq_mean": seq_mean,
            "seq_std": seq_std,
            "temperature": temperature,
            "class_centroids": centroids,
            "ood_inv_cov": ood_inv_cov,
            "ood_threshold": ood_threshold,
        }
        meta = {
            "schema": MODEL_SCHEMA,
            "model_generation": 0,
            "class_names": list(DEFAULT_MYSTERY_CLASSES),
            "display_names": dict(DEFAULT_DISPLAY_NAMES),
            "qa_status_map": dict(DEFAULT_QA_STATUS_MAP),
            "spoken_templates": dict(DEFAULT_SPOKEN_TEMPLATES),
            "total_episodes": 0,
            "holdout_accuracy": None,
            "accuracy_history": [],
            "ablation": {},
        }
        return cls(weights=weights, meta=meta)


# ---------------------------------------------------------------------------
# 5. Tier-1 Recursive Learning (`OnlineRecursiveAdapter`)
# ---------------------------------------------------------------------------


@dataclass
class _OnlineSample:
    phi: np.ndarray        # (60,) float32 = [z (32,), clip(x_phys_scaled, -6, 6) (28,)]
    z: np.ndarray          # (32,) float32
    label: str
    weight: float
    trust_tier: str
    was_correction: bool


@dataclass
class _AdapterSnapshot:
    samples: List[_OnlineSample]
    enrolled_classes: List[str]
    display_names: Dict[str, str]
    qa_status_map: Dict[str, str]
    spoken_templates: Dict[str, str]
    online_updates: int
    gold_updates: int
    silver_updates: int
    corrections: int


_NON_BREAD_CLASS_SLUGS = frozenset({"non_bread", "fake_foam", "water_bottle", "human_hand"})


def fuse_vision_tactile_prediction(
    pred: BlindPrediction,
    *,
    vision_has_bread: Optional[bool],
    vision_bread_type: str = "",
    vision_confidence: float = 0.0,
    matched_vision_class: Optional[str] = None,
    display_names: Optional[Dict[str, str]] = None,
    qa_status_map: Optional[Dict[str, str]] = None,
    spoken_templates: Optional[Dict[str, str]] = None,
    tactile_decoy_override_conf: float = 0.62,
    vlm_prior_weight: float = 0.25,
) -> Tuple[BlindPrediction, str, bool]:
    """Open-air Gemini VLM + PaXini GEN4 tactile fusion with tactile decoy override.

    Design rules:
    1. When ``vision_has_bread is None`` (blindfold / no webcam / stale frame): 0% vision weight.
    2. **Tactile always wins on decoys:** if Gemini sees bread (`has_bread=True`), yet PaXini
       strongly feels a non-bread/decoy (`>= tactile_decoy_override_conf`), PaXini overrides
       the fooled camera and sets ``camera_fooled=True``.
    3. **Obvious non-bread rejection:** when Gemini sees `has_bread=False` (empty bowl, mouse,
       bottle, hand), boosts non-bread class probability (never silently overriding an >=88%
       tactile bread call).
    4. **Open-air bread confirmation:** when Gemini sees real bread and PaXini agrees or is
       borderline (`< tactile_decoy_override_conf` on non-bread), fuses both probabilities cleanly.
    """
    if vision_has_bread is None or not pred.probabilities:
        return pred, "", False

    d_names = display_names or DEFAULT_DISPLAY_NAMES
    q_map = qa_status_map or DEFAULT_QA_STATUS_MAP
    s_tmpls = spoken_templates or DEFAULT_SPOKEN_TEMPLATES

    cls_names = list(pred.probabilities.keys())
    non_bread_classes = [c for c in cls_names if c in _NON_BREAD_CLASS_SLUGS]
    bread_classes = [c for c in cls_names if c not in _NON_BREAD_CLASS_SLUGS]
    if not non_bread_classes or not bread_classes:
        return pred, "", False

    t_probs = np.array([max(0.0, float(pred.probabilities[c])) for c in cls_names], dtype=np.float64)
    t_sum = float(np.sum(t_probs))
    if t_sum > 1e-9:
        t_probs /= t_sum
    else:
        t_probs = np.full((len(cls_names),), 1.0 / len(cls_names), dtype=np.float64)

    v_conf = float(np.clip(vision_confidence, 0.0, 1.0))
    w_vlm = float(np.clip(vlm_prior_weight, 0.05, 0.45)) * max(0.45, v_conf)
    nb_prob_tactile = float(sum(t_probs[cls_names.index(c)] for c in non_bread_classes))
    bread_prob_tactile = float(sum(t_probs[cls_names.index(c)] for c in bread_classes))

    # Case A: Gemini sees BREAD on camera
    if vision_has_bread:
        # Tactile decoy override: NEVER let a fooled camera override strong PaXini non-bread/decoy feel!
        if (not pred.is_ood) and (pred.predicted_class in _NON_BREAD_CLASS_SLUGS) and (nb_prob_tactile >= tactile_decoy_override_conf):
            vis_lbl = vision_bread_type or "bread"
            banner = (
                f"🚨 **CAMERA FOOLED!** Gemini saw `{vis_lbl}`, "
                f"but PaXini GEN4 caught **{pred.display_name}** (`{pred.confidence * 100:.0f}%`) by touch!"
            )
            overridden = BlindPrediction(
                predicted_class=pred.predicted_class,
                display_name=pred.display_name,
                confidence=pred.confidence,
                probabilities=dict(pred.probabilities),
                qa_status=pred.qa_status,
                ood_distance=pred.ood_distance,
                ood_threshold=pred.ood_threshold,
                is_ood=pred.is_ood,
                embedding=pred.embedding,
                summary=dict(pred.summary),
                spoken_text=f"Camera fooled! Looks like {vis_lbl}, but touch says {pred.display_name}.",
                source=f"{pred.source}+vlm_override",
            )
            return overridden, banner, True

        # Vision + Tactile agree on bread (or rescue a borderline open-air bread squeeze)
        v_prior = np.zeros_like(t_probs)
        if matched_vision_class and matched_vision_class in cls_names and matched_vision_class in bread_classes:
            v_prior[cls_names.index(matched_vision_class)] = 1.0
        else:
            for c in bread_classes:
                v_prior[cls_names.index(c)] = 1.0 / len(bread_classes)

        fused_p = (1.0 - w_vlm) * t_probs + w_vlm * v_prior
        fused_p /= max(float(np.sum(fused_p)), 1e-9)
        best_i = int(np.argmax(fused_p))
        best_cls = cls_names[best_i]
        best_conf = float(fused_p[best_i])
        disp = d_names.get(best_cls, _default_display_name(best_cls))
        # Clear mild borderline OOD when both vision and tactile point to bread
        clear_ood = pred.is_ood and (best_cls in bread_classes) and (pred.ood_distance <= 1.25 * pred.ood_threshold)
        eff_ood = False if clear_ood else pred.is_ood
        qa = "UNKNOWN" if eff_ood else q_map.get(best_cls, "PASS")
        tmpl = s_tmpls.get(best_cls, _default_spoken_template(best_cls))
        spoken = format_spoken_reveal(tmpl, display_name=disp, confidence=best_conf, summary=pred.summary, is_ood=eff_ood)
        vis_lbl = vision_bread_type or "Bread"
        banner = f"✅ **Gemini (`{vis_lbl}`) + PaXini GEN4** fused → **{disp}** (`{best_conf * 100:.0f}%`)"
        return (
            BlindPrediction(
                predicted_class=best_cls,
                display_name=disp,
                confidence=best_conf,
                probabilities={c: float(p) for c, p in zip(cls_names, fused_p)},
                qa_status=qa,
                ood_distance=pred.ood_distance,
                ood_threshold=pred.ood_threshold,
                is_ood=eff_ood,
                embedding=pred.embedding,
                summary=dict(pred.summary),
                spoken_text=spoken,
                source=f"{pred.source}+vlm",
            ),
            banner,
            False,
        )

    # Case B: Gemini sees NO BREAD on camera (hand, mouse, bottle, bowl, desk)
    if (not pred.is_ood) and (pred.predicted_class in bread_classes) and (bread_prob_tactile >= 0.88):
        # Touch is extremely confident it's bread (e.g. bread held slightly outside camera frame)
        banner = (
            f"👁️ Camera sees `No Bread` (off-frame?), but PaXini GEN4 strongly feels "
            f"**{pred.display_name}** (`{pred.confidence * 100:.0f}%`)."
        )
        return pred, banner, False

    v_prior = np.zeros_like(t_probs)
    if "non_bread" in cls_names:
        v_prior[cls_names.index("non_bread")] = 1.0
    else:
        for c in non_bread_classes:
            v_prior[cls_names.index(c)] = 1.0 / len(non_bread_classes)

    # Slightly stronger non-bread rejection prior when camera clearly sees no bread
    w_nb = min(0.45, w_vlm + 0.12)
    fused_p = (1.0 - w_nb) * t_probs + w_nb * v_prior
    fused_p /= max(float(np.sum(fused_p)), 1e-9)
    best_i = int(np.argmax(fused_p))
    best_cls = cls_names[best_i]
    best_conf = float(fused_p[best_i])
    disp = d_names.get(best_cls, _default_display_name(best_cls))
    eff_ood = False if (best_cls in non_bread_classes and pred.is_ood) else pred.is_ood
    qa = "UNKNOWN" if eff_ood else q_map.get(best_cls, "REJECT")
    tmpl = s_tmpls.get(best_cls, _default_spoken_template(best_cls))
    spoken = format_spoken_reveal(tmpl, display_name=disp, confidence=best_conf, summary=pred.summary, is_ood=eff_ood)
    banner = f"👁️ **Gemini (`No Bread`) + PaXini GEN4** → **{disp}** (`{best_conf * 100:.0f}%`)"
    return (
        BlindPrediction(
            predicted_class=best_cls,
            display_name=disp,
            confidence=best_conf,
            probabilities={c: float(p) for c, p in zip(cls_names, fused_p)},
            qa_status=qa,
            ood_distance=pred.ood_distance,
            ood_threshold=pred.ood_threshold,
            is_ood=eff_ood,
            embedding=pred.embedding,
            summary=dict(pred.summary),
            spoken_text=spoken,
            source=f"{pred.source}+vlm_guard",
        ),
        banner,
        False,
    )


class OnlineRecursiveAdapter:
    """Tier-1 live recursive learning head wrapping `TacNet91Hz` (< 5 ms updates).

    Blends frozen backbone probabilities (0.6) with an online prototype + regularized
    Ridge head (0.4) over ``[z, x_phys_scaled]`` (60 dims), with seamless support for
    newly enrolled on-stage classes, explicit trust tiers (`GOLD`, `SILVER`, `UNVERIFIED`),
    and clean undo/persistence.
    """

    BACKBONE_BLEND_WEIGHT = 0.6
    ONLINE_BLEND_WEIGHT = 0.4
    RIDGE_LAMBDA = 1.0
    MAX_UNDO_STACK = 64

    def __init__(self, backbone: TacNet91Hz):
        self.backbone = backbone
        self.base_classes: List[str] = list(backbone.class_names)
        self.enrolled_classes: List[str] = []
        self.display_names: Dict[str, str] = dict(backbone.display_names)
        self.qa_status_map: Dict[str, str] = dict(backbone.qa_status_map)
        self.spoken_templates: Dict[str, str] = dict(backbone.spoken_templates)

        self._samples: List[_OnlineSample] = []
        self._undo_stack: List[_AdapterSnapshot] = []

        self.online_updates = 0
        self.gold_updates = 0
        self.silver_updates = 0
        self.corrections = 0

        # Fitted online parameters (refit in < 1 ms on every update)
        self._prototypes_phi: Dict[str, np.ndarray] = {}
        self._prototypes_z: Dict[str, np.ndarray] = {}
        self._proto_weights: Dict[str, float] = {}
        self._ridge_w: Optional[np.ndarray] = None  # (60, K)
        self._ridge_b: Optional[np.ndarray] = None  # (K,)
        self._ridge_classes: List[str] = []

    @property
    def class_names(self) -> List[str]:
        return list(self.base_classes) + list(self.enrolled_classes)

    def _joint_feature(self, z: np.ndarray, x_phys: np.ndarray) -> np.ndarray:
        xp_scaled = np.clip(self.backbone.standardize_phys(x_phys), -6.0, 6.0).astype(np.float32)
        return np.concatenate([np.asarray(z, dtype=np.float32).reshape(EMBED_DIM), xp_scaled], axis=0)

    def _push_undo_snapshot(self) -> None:
        snap = _AdapterSnapshot(
            samples=[
                _OnlineSample(
                    phi=s.phi.copy(),
                    z=s.z.copy(),
                    label=s.label,
                    weight=s.weight,
                    trust_tier=s.trust_tier,
                    was_correction=s.was_correction,
                )
                for s in self._samples
            ],
            enrolled_classes=list(self.enrolled_classes),
            display_names=dict(self.display_names),
            qa_status_map=dict(self.qa_status_map),
            spoken_templates=dict(self.spoken_templates),
            online_updates=self.online_updates,
            gold_updates=self.gold_updates,
            silver_updates=self.silver_updates,
            corrections=self.corrections,
        )
        self._undo_stack.append(snap)
        if len(self._undo_stack) > self.MAX_UNDO_STACK:
            self._undo_stack.pop(0)

    def _refit_online_head(self) -> None:
        self._prototypes_phi.clear()
        self._prototypes_z.clear()
        self._proto_weights.clear()
        self._ridge_w = None
        self._ridge_b = None
        self._ridge_classes = []

        if not self._samples:
            return

        # Weighted prototypes per observed class
        by_cls_phi: Dict[str, List[Tuple[np.ndarray, float]]] = {}
        by_cls_z: Dict[str, List[Tuple[np.ndarray, float]]] = {}
        for s in self._samples:
            by_cls_phi.setdefault(s.label, []).append((s.phi, s.weight))
            by_cls_z.setdefault(s.label, []).append((s.z, s.weight))

        for label, items in by_cls_phi.items():
            ws = np.array([w for _, w in items], dtype=np.float64)
            w_sum = float(np.sum(ws))
            if w_sum <= 0.0:
                continue
            phis = np.stack([p.astype(np.float64) for p, _ in items], axis=0)
            zs = np.stack([z.astype(np.float64) for z, _ in by_cls_z[label]], axis=0)
            self._prototypes_phi[label] = (np.sum(phis * ws[:, None], axis=0) / w_sum).astype(np.float32)
            self._prototypes_z[label] = (np.sum(zs * ws[:, None], axis=0) / w_sum).astype(np.float32)
            self._proto_weights[label] = w_sum

        # Regularized weighted Ridge classifier across all active classes
        all_cls = self.class_names
        cls_to_idx = {c: i for i, c in enumerate(all_cls)}
        k_cls = len(all_cls)
        d_phi = EMBED_DIM + PHYS_FEATURE_DIM

        # Build design matrix with bias column + weak base-centroid prior anchors
        rows_x: List[np.ndarray] = []
        rows_y: List[np.ndarray] = []
        rows_w: List[float] = []

        for s in self._samples:
            idx = cls_to_idx.get(s.label)
            if idx is None:
                continue
            rows_x.append(s.phi.astype(np.float64))
            y_vec = np.zeros((k_cls,), dtype=np.float64)
            y_vec[idx] = 1.0
            rows_y.append(y_vec)
            rows_w.append(float(s.weight))

        # Add gentle prior anchors for base classes that lack online samples yet
        # so the Ridge system is always multi-class and well-conditioned
        observed_labels = set(by_cls_phi.keys())
        if len(observed_labels) < k_cls:
            for bi, bcls in enumerate(self.base_classes):
                if bcls not in observed_labels:
                    prior_phi = np.zeros((d_phi,), dtype=np.float64)
                    prior_phi[:EMBED_DIM] = self.backbone.class_centroids[bi].astype(np.float64)
                    rows_x.append(prior_phi)
                    y_vec = np.zeros((k_cls,), dtype=np.float64)
                    y_vec[cls_to_idx[bcls]] = 1.0
                    rows_y.append(y_vec)
                    rows_w.append(0.35)

        if len(rows_x) >= 2:
            X = np.stack(rows_x, axis=0)  # (N, 60)
            X_aug = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)  # (N, 61)
            Y = np.stack(rows_y, axis=0)  # (N, K)
            W = np.asarray(rows_w, dtype=np.float64)
            Xw = X_aug * W[:, None]
            reg = np.eye(d_phi + 1, dtype=np.float64) * self.RIDGE_LAMBDA
            reg[-1, -1] = 1e-3  # do not heavily regularize bias
            lhs = Xw.T @ X_aug + reg
            rhs = Xw.T @ Y
            try:
                theta = np.linalg.solve(lhs, rhs)  # (61, K)
                self._ridge_w = theta[:d_phi, :].astype(np.float32)
                self._ridge_b = theta[d_phi, :].astype(np.float32)
                self._ridge_classes = list(all_cls)
            except np.linalg.LinAlgError:
                self._ridge_w = None
                self._ridge_b = None
                self._ridge_classes = []

    def _online_probabilities(self, phi: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Compute calibrated online probabilities across `base_classes + enrolled_classes`."""
        all_cls = self.class_names
        k_cls = len(all_cls)
        phi64 = phi.astype(np.float64)
        z64 = z.astype(np.float64)

        # Prototype Gaussian log-likelihood scores across all classes
        proto_scores = np.full((k_cls,), -12.0, dtype=np.float64)
        d_phi_scale = float(EMBED_DIM + PHYS_FEATURE_DIM)
        d_z_scale = float(EMBED_DIM)
        tau_sq = 0.35  # sharp separation in normalized squared distance

        base_idx_map = {c: i for i, c in enumerate(self.base_classes)}
        for i, cls_name in enumerate(all_cls):
            if cls_name in self._prototypes_phi:
                mu_phi = self._prototypes_phi[cls_name].astype(np.float64)
                d2_norm = float(np.sum((phi64 - mu_phi) ** 2)) / d_phi_scale
                # Slight prior bonus proportional to accumulated evidence weight
                w_bonus = 0.12 * math.log1p(min(self._proto_weights.get(cls_name, 0.0), 12.0))
                proto_scores[i] = -0.5 * d2_norm / tau_sq + w_bonus
            elif cls_name in base_idx_map:
                mu_z = self.backbone.class_centroids[base_idx_map[cls_name]].astype(np.float64)
                d2_norm = float(np.sum((z64 - mu_z) ** 2)) / d_z_scale
                proto_scores[i] = -0.5 * d2_norm / tau_sq

        if self._ridge_w is not None and self._ridge_b is not None and self._ridge_classes == all_cls:
            ridge_scores = (phi64 @ self._ridge_w.astype(np.float64) + self._ridge_b.astype(np.float64)) * 3.0
            combined_logits = 0.55 * proto_scores + 0.45 * ridge_scores
        else:
            combined_logits = proto_scores

        return _softmax(combined_logits)

    def predict(self, ep: EpisodeTensors) -> BlindPrediction:
        """Predict class using frozen `TacNet91Hz` blended with Tier-1 online head."""
        _, p_base, z, ood_dist_base, _ = self.backbone.forward(ep.x_phys, ep.x_seq)

        # No online updates yet -> pure backbone output
        if not self._samples:
            return self.backbone.predict(ep)

        all_cls = self.class_names
        n_base = len(self.base_classes)
        phi = self._joint_feature(z, ep.x_phys)
        p_online = self._online_probabilities(phi, z)

        p_base_ext = np.zeros((len(all_cls),), dtype=np.float64)
        p_base_ext[:n_base] = p_base.astype(np.float64)

        # Standard 0.6 backbone + 0.4 online blend for base classes; smoothly yield
        # backbone share when an enrolled (post-training) class matches strongly.
        enrolled_mass = float(np.sum(p_online[n_base:])) if len(all_cls) > n_base else 0.0
        w_base = self.BACKBONE_BLEND_WEIGHT * max(0.0, 1.0 - enrolled_mass)
        w_online = 1.0 - w_base
        probs = w_base * p_base_ext + w_online * p_online
        p_sum = float(np.sum(probs))
        if p_sum > 0.0:
            probs = probs / p_sum

        # Check OOD against BOTH base centroids and enrolled prototypes
        ood_dist = ood_dist_base
        if self.enrolled_classes:
            enr_zs = [self._prototypes_z[c] for c in self.enrolled_classes if c in self._prototypes_z]
            if enr_zs:
                d_enr = self.backbone.mahalanobis_distance(z, centroids=np.stack(enr_zs, axis=0))
                ood_dist = min(ood_dist, d_enr)
        ood_thr = float(self.backbone.ood_threshold[0])
        is_ood = ood_dist > ood_thr

        best_idx = int(np.argmax(probs))
        best_cls = all_cls[best_idx]
        conf = float(probs[best_idx])
        display = self.display_names.get(best_cls, _default_display_name(best_cls))
        qa = "UNKNOWN" if is_ood else self.qa_status_map.get(best_cls, "PASS")
        tmpl = self.spoken_templates.get(best_cls, _default_spoken_template(best_cls))
        spoken = format_spoken_reveal(
            tmpl,
            display_name=display,
            confidence=conf,
            summary=ep.summary,
            is_ood=is_ood,
        )
        source = "online_enrolled" if best_cls in self.enrolled_classes else "tacnet91+online"
        return BlindPrediction(
            predicted_class=best_cls,
            display_name=display,
            confidence=conf,
            probabilities={c: float(probs[i]) for i, c in enumerate(all_cls)},
            is_ood=is_ood,
            ood_distance=ood_dist,
            ood_threshold=ood_thr,
            qa_status=qa,
            spoken_text=spoken,
            embedding=z,
            summary=dict(ep.summary),
            source=source,
        )

    def update(
        self,
        ep: EpisodeTensors,
        true_label: str,
        trust_tier: str = "GOLD",
        was_correction: bool = False,
    ) -> bool:
        """Apply a single Tier-1 online update (< 5 ms).

        Trust tiers:
          - ``GOLD``: ``weight=2.0`` if ``was_correction=True`` else ``1.0``
          - ``SILVER``: ``weight=0.7`` (cross-modal vision-teacher agreement)
          - ``UNVERIFIED``: strictly ignored (never mutates weights or telemetry).
        """
        tier = str(trust_tier or "").strip().upper()
        if tier == "UNVERIFIED" or tier not in ("GOLD", "SILVER"):
            return False

        label = _sanitize_slug(true_label)
        weight = 2.0 if (tier == "GOLD" and was_correction) else (1.0 if tier == "GOLD" else 0.7)

        _, _, z, _, _ = self.backbone.forward(ep.x_phys, ep.x_seq)
        phi = self._joint_feature(z, ep.x_phys)

        self._push_undo_snapshot()

        if label not in self.base_classes and label not in self.enrolled_classes:
            self.enrolled_classes.append(label)
            self.display_names.setdefault(label, _default_display_name(label))
            self.qa_status_map.setdefault(label, "PASS")
            self.spoken_templates.setdefault(label, _default_spoken_template(label))

        self._samples.append(
            _OnlineSample(
                phi=phi,
                z=z.copy(),
                label=label,
                weight=weight,
                trust_tier=tier,
                was_correction=bool(was_correction),
            )
        )
        self.online_updates += 1
        if tier == "GOLD":
            self.gold_updates += 1
        else:
            self.silver_updates += 1
        if was_correction:
            self.corrections += 1

        self._refit_online_head()
        return True

    def update_exploration(
        self,
        episodes: Sequence[EpisodeTensors],
        true_label: str,
        *,
        trust_tier: str = "GOLD",
        was_correction: bool = False,
    ) -> int:
        """Apply one atomic, undoable Tier-1 update across ALL touches in an exploration sequence."""
        tier = str(trust_tier or "").strip().upper()
        if not episodes or tier == "UNVERIFIED" or tier not in ("GOLD", "SILVER"):
            return 0

        label = _sanitize_slug(true_label)
        weight = 2.0 if (tier == "GOLD" and was_correction) else (1.0 if tier == "GOLD" else 0.7)

        new_samples: List[_OnlineSample] = []
        for ep in episodes:
            _, _, z, _, _ = self.backbone.forward(ep.x_phys, ep.x_seq)
            phi = self._joint_feature(z, ep.x_phys)
            new_samples.append(
                _OnlineSample(
                    phi=phi,
                    z=z.copy(),
                    label=label,
                    weight=weight,
                    trust_tier=tier,
                    was_correction=bool(was_correction),
                )
            )

        self._push_undo_snapshot()

        if label not in self.base_classes and label not in self.enrolled_classes:
            self.enrolled_classes.append(label)
            self.display_names.setdefault(label, _default_display_name(label))
            self.qa_status_map.setdefault(label, DEFAULT_QA_STATUS_MAP.get(label, "PASS"))
            self.spoken_templates.setdefault(label, _default_spoken_template(label))

        self._samples.extend(new_samples)
        n_added = len(new_samples)
        self.online_updates += n_added
        if tier == "GOLD":
            self.gold_updates += n_added
        else:
            self.silver_updates += n_added
        if was_correction:
            self.corrections += n_added

        self._refit_online_head()
        return n_added

    def enroll_new_class(
        self,
        label: str,
        episodes: Sequence[EpisodeTensors],
        display_name: Optional[str] = None,
        spoken_template: Optional[str] = None,
        qa_status: str = "PASS",
    ) -> Dict[str, object]:
        """Live 3-touch (or N-touch) enrollment of a brand-new mystery material on stage."""
        if not episodes:
            raise ValueError("enroll_new_class requires at least one tactile episode")
        slug = _sanitize_slug(label)
        disp = str(display_name).strip() if display_name else _default_display_name(slug)
        tmpl = str(spoken_template).strip() if spoken_template else _default_spoken_template(slug)
        qa = str(qa_status or "PASS").strip().upper()

        # Precompute embeddings before mutating state
        new_samples: List[_OnlineSample] = []
        for ep in episodes:
            _, _, z, _, _ = self.backbone.forward(ep.x_phys, ep.x_seq)
            phi = self._joint_feature(z, ep.x_phys)
            new_samples.append(
                _OnlineSample(
                    phi=phi,
                    z=z.copy(),
                    label=slug,
                    weight=1.0,
                    trust_tier="GOLD",
                    was_correction=False,
                )
            )

        self._push_undo_snapshot()

        if slug not in self.base_classes and slug not in self.enrolled_classes:
            self.enrolled_classes.append(slug)
        self.display_names[slug] = disp
        self.qa_status_map[slug] = qa
        self.spoken_templates[slug] = tmpl

        self._samples.extend(new_samples)
        self.online_updates += len(new_samples)
        self.gold_updates += len(new_samples)
        self._refit_online_head()

        return {
            "label": slug,
            "display_name": disp,
            "qa_status": qa,
            "n_episodes": len(new_samples),
            "enrolled_classes": list(self.enrolled_classes),
        }

    def undo(self) -> bool:
        """Revert the most recent online update or class enrollment."""
        if not self._undo_stack:
            return False
        snap = self._undo_stack.pop()
        self._samples = snap.samples
        self.enrolled_classes = snap.enrolled_classes
        self.display_names = snap.display_names
        self.qa_status_map = snap.qa_status_map
        self.spoken_templates = snap.spoken_templates
        self.online_updates = snap.online_updates
        self.gold_updates = snap.gold_updates
        self.silver_updates = snap.silver_updates
        self.corrections = snap.corrections
        self._refit_online_head()
        return True

    def reset_online(self) -> None:
        """Clear all Tier-1 online updates and enrolled classes."""
        self._samples.clear()
        self._undo_stack.clear()
        self.enrolled_classes = []
        self.display_names = dict(self.backbone.display_names)
        self.qa_status_map = dict(self.backbone.qa_status_map)
        self.spoken_templates = dict(self.backbone.spoken_templates)
        self.online_updates = 0
        self.gold_updates = 0
        self.silver_updates = 0
        self.corrections = 0
        self._refit_online_head()

    def save_state(self, path: Path | str) -> Path:
        """Persist Tier-1 online memory and enrolled classes to `.npz`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        d_phi = EMBED_DIM + PHYS_FEATURE_DIM
        if self._samples:
            phis = np.stack([s.phi for s in self._samples], axis=0).astype(np.float32)
            zs = np.stack([s.z for s in self._samples], axis=0).astype(np.float32)
        else:
            phis = np.zeros((0, d_phi), dtype=np.float32)
            zs = np.zeros((0, EMBED_DIM), dtype=np.float32)

        meta_payload = {
            "schema": ONLINE_STATE_SCHEMA,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "base_classes": list(self.base_classes),
            "enrolled_classes": list(self.enrolled_classes),
            "display_names": dict(self.display_names),
            "qa_status_map": dict(self.qa_status_map),
            "spoken_templates": dict(self.spoken_templates),
            "online_updates": self.online_updates,
            "gold_updates": self.gold_updates,
            "silver_updates": self.silver_updates,
            "corrections": self.corrections,
            "sample_meta": [
                {
                    "label": s.label,
                    "weight": s.weight,
                    "trust_tier": s.trust_tier,
                    "was_correction": s.was_correction,
                }
                for s in self._samples
            ],
        }
        np.savez_compressed(
            out,
            sample_phis=phis,
            sample_zs=zs,
            state_json=np.array(json.dumps(meta_payload), dtype=np.str_),
        )
        return out

    def load_state(self, path: Path | str) -> bool:
        """Restore Tier-1 online memory and enrolled classes from `.npz`."""
        p = Path(path)
        if not p.exists():
            return False
        with np.load(p, allow_pickle=False) as data:
            phis = np.array(data["sample_phis"], dtype=np.float32)
            zs = np.array(data["sample_zs"], dtype=np.float32)
            meta = json.loads(str(data["state_json"].item()))

        self._undo_stack.clear()
        self.enrolled_classes = [
            str(c) for c in meta.get("enrolled_classes", []) if str(c) not in self.base_classes
        ]
        self.display_names = dict(self.backbone.display_names)
        self.display_names.update({str(k): str(v) for k, v in meta.get("display_names", {}).items()})
        self.qa_status_map = dict(self.backbone.qa_status_map)
        self.qa_status_map.update({str(k): str(v) for k, v in meta.get("qa_status_map", {}).items()})
        self.spoken_templates = dict(self.backbone.spoken_templates)
        self.spoken_templates.update({str(k): str(v) for k, v in meta.get("spoken_templates", {}).items()})

        self.online_updates = int(meta.get("online_updates", 0))
        self.gold_updates = int(meta.get("gold_updates", 0))
        self.silver_updates = int(meta.get("silver_updates", 0))
        self.corrections = int(meta.get("corrections", 0))

        sample_meta = list(meta.get("sample_meta", []))
        self._samples = []
        n = min(len(sample_meta), phis.shape[0], zs.shape[0])
        for i in range(n):
            sm = sample_meta[i]
            self._samples.append(
                _OnlineSample(
                    phi=phis[i].copy(),
                    z=zs[i].copy(),
                    label=str(sm["label"]),
                    weight=float(sm["weight"]),
                    trust_tier=str(sm.get("trust_tier", "GOLD")),
                    was_correction=bool(sm.get("was_correction", False)),
                )
            )
        self._refit_online_head()
        return True

    def telemetry(self) -> Dict[str, object]:
        """Return structured live recursive-learning telemetry for Rerun UI & logs."""
        return {
            "model_generation": self.backbone.model_generation,
            "online_updates": self.online_updates,
            "gold_updates": self.gold_updates,
            "silver_updates": self.silver_updates,
            "corrections": self.corrections,
            "base_classes": list(self.base_classes),
            "enrolled_classes": list(self.enrolled_classes),
            "accuracy_history": copy.deepcopy(self.backbone.accuracy_history),
            "total_learned_episodes": int(self.backbone.total_episodes + self.online_updates),
        }


# ---------------------------------------------------------------------------
# 5b. Gen-4 Active Tactile Exploration Aggregator & Frozen Evaluation Tracker
# ---------------------------------------------------------------------------


@dataclass
class ExplorationObservation:
    """One touchpoint (squeeze or surface slide) within an object-level exploration."""

    step_index: int
    region: str
    action_type: str
    timestamp_s: float
    tensors: EpisodeTensors
    prediction: BlindPrediction


@dataclass
class ExplorationStatus:
    """Real-time state returned after each touch in an active exploration sequence."""

    exploration_id: str
    n_touches: int
    min_touches: int
    max_touches: int
    is_complete: bool
    needs_more_exploration: bool
    next_region: str
    next_action: str
    next_prompt: str
    fused_prediction: BlindPrediction
    runner_up: str
    gap_pp: float
    elapsed_s: float
    used_retry: bool


class ActiveExplorationSession:
    """Object-level multi-point + surface-slide active tactile exploration engine (Gen 4).

    Combines multiple tactile observations (squeezes + surface slides across distinct regions)
    using entropy/OOD-aware probability fusion, and actively requests additional targeted
    touches when confidence or top-2 margin is still low.
    """

    def __init__(
        self,
        *,
        min_touches: int = 3,
        max_touches: int = 5,
        min_confidence: float = 0.55,
        min_margin_pp: float = 12.0,
        plan: Optional[Sequence[Tuple[str, str, str]]] = None,
    ):
        self.min_touches = max(1, int(min_touches))
        self.max_touches = max(self.min_touches, int(max_touches))
        self.min_confidence = float(min_confidence)
        self.min_margin_pp = float(min_margin_pp)
        self.plan: Tuple[Tuple[str, str, str], ...] = tuple(plan) if plan else get_exploration_plan()
        self._seq_counter = 0
        self.exploration_id: str = ""
        self.observations: List[ExplorationObservation] = []
        self._start_t: Optional[float] = None
        self.start_new()

    def start_new(self, exploration_id: Optional[str] = None) -> str:
        """Reset buffers and begin a fresh object-level exploration sequence."""
        self._seq_counter += 1
        self.exploration_id = exploration_id or f"exp_{self._seq_counter:03d}"
        self.observations = []
        self._start_t = None
        return self.exploration_id

    def planned_step(self, index: Optional[int] = None) -> Tuple[str, str, str]:
        """Return ``(region, action_type, instruction)`` for the current or given step index."""
        idx = len(self.observations) if index is None else int(index)
        if idx < len(self.plan):
            return self.plan[idx]
        has_slide = any(o.action_type == "slide" for o in self.observations)
        if not has_slide:
            return ("surface_slide", "slide", "Slide gently across the outer crust/surface to resolve texture")
        return (f"extra_region_{idx + 1}", "squeeze", "Squeeze a fresh uncrushed edge/region to confirm")

    def _fuse(
        self,
        display_names: Dict[str, str],
        qa_status_map: Dict[str, str],
    ) -> Tuple[BlindPrediction, str, float]:
        obs = self.observations
        cls_keys = list(obs[-1].prediction.probabilities.keys())
        k_cls = max(1, len(cls_keys))
        max_ent = math.log(max(2, k_cls))

        # Weight each touch by normalized certainty (1 - H/H_max) * in-distribution factor
        weights: List[float] = []
        for o in obs:
            p_arr = np.clip(np.array([float(o.prediction.probabilities.get(c, 0.0)) for c in cls_keys]), 1e-9, 1.0)
            p_arr = p_arr / p_arr.sum()
            ent = float(-np.sum(p_arr * np.log(p_arr)))
            certainty = max(0.15, 1.0 - ent / max_ent)
            ood_factor = 0.45 if o.prediction.is_ood else 1.0
            # Slightly boost slide observations when they bring strong shear texture contrast
            slide_factor = 1.15 if o.action_type == "slide" else 1.0
            weights.append(certainty * ood_factor * slide_factor)

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / max(float(w_arr.sum()), 1e-9)

        fused_probs: Dict[str, float] = {}
        for c in cls_keys:
            fused_probs[c] = float(
                sum(w_arr[i] * float(obs[i].prediction.probabilities.get(c, 0.0)) for i in range(len(obs)))
            )
        p_sum = sum(fused_probs.values())
        if p_sum > 1e-9:
            fused_probs = {c: v / p_sum for c, v in fused_probs.items()}

        ranked = sorted(fused_probs.items(), key=lambda kv: kv[1], reverse=True)
        best_cls, best_conf = ranked[0][0], float(ranked[0][1])
        runner_up = ranked[1][0] if len(ranked) >= 2 else ""
        gap_pp = max(0.0, (best_conf - (float(ranked[1][1]) if len(ranked) >= 2 else 0.0)) * 100.0)

        mean_ood = float(np.average([float(o.prediction.ood_distance) for o in obs], weights=w_arr))
        ood_thr = float(obs[-1].prediction.ood_threshold)
        ood_votes = sum(1 for o in obs if o.prediction.is_ood)
        is_ood = (ood_votes > len(obs) / 2.0) or (mean_ood > ood_thr)
        qa = "UNKNOWN" if is_ood else qa_status_map.get(best_cls, DEFAULT_QA_STATUS_MAP.get(best_cls, "PASS"))
        disp = display_names.get(best_cls, _default_display_name(best_cls))

        merged_summary: Dict[str, float] = {}
        for k in obs[-1].prediction.summary:
            merged_summary[k] = float(
                np.average([float(o.prediction.summary.get(k, 0.0)) for o in obs], weights=w_arr)
            )
        # Preserve multi-region compliance spread across the explored object
        comps = [float(o.prediction.summary.get("compliance_mm2_per_n", 0.0)) for o in obs]
        merged_summary["exploration_touches"] = float(len(obs))
        merged_summary["exploration_comp_std"] = round(float(np.std(comps)) if len(comps) >= 2 else 0.0, 2)

        emb = np.average(np.stack([o.prediction.embedding for o in obs], axis=0), axis=0, weights=w_arr).astype(np.float32)
        spoken = (
            f"Unknown mystery material after {len(obs)} touches! Closest match is {disp} at {best_conf * 100:.0f} percent."
            if is_ood
            else f"{disp}! {best_conf * 100:.0f} percent sure after {len(obs)} exploration touches."
        )
        fused = BlindPrediction(
            predicted_class=best_cls,
            display_name=disp,
            confidence=best_conf,
            probabilities=fused_probs,
            qa_status=qa,
            ood_distance=mean_ood,
            ood_threshold=ood_thr,
            is_ood=is_ood,
            embedding=emb,
            summary=merged_summary,
            spoken_text=spoken,
            source=f"{obs[-1].prediction.source}+explore{len(obs)}",
        )
        return fused, runner_up, gap_pp

    def add_observation(
        self,
        tensors: EpisodeTensors,
        prediction: BlindPrediction,
        *,
        timestamp_s: float = 0.0,
        region: Optional[str] = None,
        action_type: Optional[str] = None,
        display_names: Optional[Dict[str, str]] = None,
        qa_status_map: Optional[Dict[str, str]] = None,
    ) -> ExplorationStatus:
        """Record one touchpoint, fuse evidence, and decide whether to explore more or finalize."""
        if self._start_t is None:
            self._start_t = float(timestamp_s)

        planned_reg, planned_act, _ = self.planned_step()
        reg = region or planned_reg
        act = action_type or planned_act
        step_idx = len(self.observations) + 1
        self.observations.append(
            ExplorationObservation(
                step_index=step_idx,
                region=reg,
                action_type=act,
                timestamp_s=float(timestamp_s),
                tensors=tensors,
                prediction=prediction,
            )
        )

        d_names = display_names or DEFAULT_DISPLAY_NAMES
        q_map = qa_status_map or DEFAULT_QA_STATUS_MAP
        fused, runner_up, gap_pp = self._fuse(d_names, q_map)

        n_done = len(self.observations)
        low_conf = (not fused.is_ood) and (fused.confidence < self.min_confidence or gap_pp < self.min_margin_pp)
        if n_done < self.min_touches:
            is_complete = False
            needs_more = False
            n_reg, n_act, n_instr = self.planned_step(n_done)
            prompt = f"Touch {n_done}/{self.min_touches} done — next [{n_reg} · {n_act.upper()}]: {n_instr}"
        elif low_conf and n_done < self.max_touches:
            is_complete = False
            needs_more = True
            has_slide = any(o.action_type == "slide" for o in self.observations)
            n_reg = "surface_slide" if not has_slide else f"fresh_edge_{n_done + 1}"
            n_act = "slide" if not has_slide else "squeeze"
            ru_disp = d_names.get(runner_up, runner_up) if runner_up else "another class"
            if not has_slide:
                prompt = (
                    f"Low confidence ({fused.confidence * 100:.0f}%, {fused.display_name} vs {ru_disp}) — "
                    "please SLIDE across the outer surface for texture!"
                )
            else:
                prompt = (
                    f"Still close ({fused.confidence * 100:.0f}%, margin {gap_pp:.0f} pp vs {ru_disp}) — "
                    "touch one more fresh edge/region!"
                )
        else:
            is_complete = True
            needs_more = False
            n_reg, n_act = "complete", "done"
            prompt = f"Exploration complete ({n_done} touches): {fused.display_name} ({fused.confidence * 100:.1f}%)"

        elapsed_s = max(0.0, float(timestamp_s) - float(self._start_t))
        return ExplorationStatus(
            exploration_id=self.exploration_id,
            n_touches=n_done,
            min_touches=self.min_touches,
            max_touches=self.max_touches,
            is_complete=is_complete,
            needs_more_exploration=needs_more,
            next_region=n_reg,
            next_action=n_act,
            next_prompt=prompt,
            fused_prediction=fused,
            runner_up=runner_up,
            gap_pp=gap_pp,
            elapsed_s=elapsed_s,
            used_retry=(n_done > self.min_touches),
        )


class EvaluationSessionTracker:
    """Frozen-model evaluation scoreboard (Accuracy, Macro-F1, time, retry rate)."""

    def __init__(self) -> None:
        self.records: List[Dict[str, object]] = []

    def record(
        self,
        *,
        true_label: str,
        predicted_label: str,
        confidence: float,
        recognition_time_s: float,
        n_touches: int,
        used_retry: bool,
        is_uncertain: bool = False,
        is_ood: bool = False,
        exploration_id: str = "",
    ) -> Dict[str, object]:
        t_slug = _sanitize_slug(true_label)
        p_slug = _sanitize_slug(predicted_label)
        row: Dict[str, object] = {
            "exploration_id": exploration_id,
            "true_label": t_slug,
            "predicted_label": p_slug,
            "correct": bool(t_slug == p_slug and not is_ood),
            "confidence": round(float(confidence), 4),
            "recognition_time_s": round(float(recognition_time_s), 3),
            "n_touches": int(n_touches),
            "used_retry": bool(used_retry or is_uncertain),
            "is_uncertain": bool(is_uncertain),
            "is_ood": bool(is_ood),
        }
        self.records.append(row)
        return row

    def summary(self) -> Dict[str, object]:
        n = len(self.records)
        if n == 0:
            return {
                "n_trials": 0,
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "mean_recognition_time_s": 0.0,
                "mean_touches": 0.0,
                "retry_rate": 0.0,
                "per_class": {},
            }
        n_ok = sum(1 for r in self.records if r["correct"])
        classes = sorted({str(r["true_label"]) for r in self.records})
        f1s: List[float] = []
        per_class: Dict[str, Dict[str, object]] = {}
        for cls in classes:
            tp = sum(1 for r in self.records if r["true_label"] == cls and r["predicted_label"] == cls and not r["is_ood"])
            fp = sum(1 for r in self.records if r["true_label"] != cls and r["predicted_label"] == cls and not r["is_ood"])
            fn = sum(1 for r in self.records if r["true_label"] == cls and (r["predicted_label"] != cls or r["is_ood"]))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            per_class[cls] = {"correct": tp, "total": tp + fn, "recall": round(rec, 4), "f1": round(f1, 4)}
        return {
            "n_trials": n,
            "correct": n_ok,
            "accuracy": round(n_ok / n, 4),
            "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
            "mean_recognition_time_s": round(float(np.mean([float(r["recognition_time_s"]) for r in self.records])), 3),
            "mean_touches": round(float(np.mean([int(r["n_touches"]) for r in self.records])), 2),
            "retry_rate": round(sum(1 for r in self.records if r["used_retry"]) / n, 4),
            "per_class": per_class,
        }


# ---------------------------------------------------------------------------
# 6. Tier-2 Colab Export & Locked Benchmark Merger
# ---------------------------------------------------------------------------


def _episode_content_sha256(npz_path: Path) -> str:
    """Deterministic content digest of raw tactile taxels + resultant wrench."""
    h = hashlib.sha256()
    with np.load(npz_path) as data:
        if "tactile_taxels" in data.files:
            h.update(np.ascontiguousarray(data["tactile_taxels"]).tobytes())
        if "resultant_wrench" in data.files:
            h.update(np.ascontiguousarray(data["resultant_wrench"]).tobytes())
    return h.hexdigest()


def _discover_dataset_episodes(root_dir: Path) -> List[Tuple[Path, Optional[Path], Dict[str, Any]]]:
    """Read episode records from `manifest.json` (with fallback scan of `episodes/*.npz`)."""
    out: List[Tuple[Path, Optional[Path], Dict[str, Any]]] = []
    manifest_path = root_dir / "manifest.json"
    if manifest_path.exists():
        manifest = load_dataset_manifest(root_dir)
        for entry in list(manifest.get("episodes", [])):
            npz_rel = entry.get("npz_file")
            if not npz_rel:
                continue
            npz_path = root_dir / str(npz_rel)
            if not npz_path.exists():
                continue
            meta_rel = entry.get("meta_file")
            meta_path = (root_dir / str(meta_rel)) if meta_rel else npz_path.with_name(f"{npz_path.stem}_meta.json")
            meta: Dict[str, Any] = dict(entry)
            if meta_path.exists():
                try:
                    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_meta, dict):
                        meta.update(loaded_meta)
                except Exception:
                    pass
            out.append((npz_path, meta_path if meta_path.exists() else None, meta))
        return out

    ep_dir = root_dir / "episodes"
    if ep_dir.exists():
        for npz_path in sorted(ep_dir.glob("*.npz")):
            meta_path = npz_path.with_name(f"{npz_path.stem}_meta.json")
            meta = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            out.append((npz_path, meta_path if meta_path.exists() else None, meta))
    return out


def merge_and_export_colab_bundle(
    dataset_dirs: Sequence[Path | str],
    out_zip: Path | str,
    benchmark_split_path: Optional[Path | str] = None,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> Dict[str, object]:
    """Merge datasets, deduplicate, apply trust weights, lock `sample_id` benchmark split, and zip for Colab.

    - Skips any episode with ``trust_tier == "UNVERIFIED"`` (or unrecognized tier).
    - Deduplicates episodes by sha256 of ``tactile_taxels`` + ``resultant_wrench``.
    - Assigns ``sample_weight``: ``2.0`` if ``was_correction``, ``1.0`` for ``GOLD``, ``0.7`` for ``SILVER``.
    - Preserves existing ``sample_id -> train|test`` assignments from ``benchmark_split_path`` so
      Gen 1 -> Gen 2 -> Gen 3 holdout comparisons are strictly apples-to-apples.
    """
    dirs = [Path(d) for d in dataset_dirs]
    existing_dirs = [d for d in dirs if d.exists()]
    if not existing_dirs:
        raise FileNotFoundError(f"None of the dataset directories exist: {[str(d) for d in dirs]}")

    # Load existing locked benchmark split if present
    split_path = Path(benchmark_split_path) if benchmark_split_path is not None else None
    locked_assignments: Dict[str, str] = {}
    if split_path is not None and split_path.exists():
        try:
            raw_split = json.loads(split_path.read_text(encoding="utf-8"))
            sa = raw_split.get("sample_assignments", {})
            if isinstance(sa, dict):
                locked_assignments = {
                    str(k): str(v) for k, v in sa.items() if str(v) in ("train", "test")
                }
            if "seed" in raw_split:
                seed = int(raw_split["seed"])
            if "test_fraction" in raw_split:
                test_fraction = float(raw_split["test_fraction"])
        except Exception:
            locked_assignments = {}

    seen_hashes: set[str] = set()
    skipped_unverified = 0
    skipped_duplicates = 0

    candidates: List[Dict[str, Any]] = []
    for d in existing_dirs:
        for npz_path, _meta_path, meta in _discover_dataset_episodes(d):
            trust_tier = str(meta.get("trust_tier", "GOLD")).strip().upper()
            if trust_tier == "UNVERIFIED" or trust_tier not in ("GOLD", "SILVER"):
                skipped_unverified += 1
                continue

            digest = _episode_content_sha256(npz_path)
            if digest in seen_hashes:
                skipped_duplicates += 1
                continue
            seen_hashes.add(digest)

            was_correction = bool(meta.get("was_correction", False))
            if was_correction:
                sample_weight = 2.0
            elif trust_tier == "GOLD":
                sample_weight = 1.0
            else:
                sample_weight = 0.7

            raw_label = str(meta.get("object_label") or meta.get("label") or "unknown").strip()
            label = _sanitize_slug(raw_label)
            src_ep_id = str(meta.get("episode_id") or npz_path.stem)
            sample_id = str(meta.get("sample_id") or f"{label}_{src_ep_id}").strip()

            candidates.append(
                {
                    "npz_path": npz_path,
                    "source_dir": d,
                    "source_dataset": d.name,
                    "source_episode_id": src_ep_id,
                    "meta": meta,
                    "label": label,
                    "sample_id": sample_id,
                    "trust_tier": trust_tier,
                    "was_correction": was_correction,
                    "sample_weight": sample_weight,
                    "content_sha256": digest,
                }
            )

    # Group sample_ids by label and assign any new sample_ids deterministically
    label_to_sids: Dict[str, List[str]] = {}
    for c in candidates:
        sids = label_to_sids.setdefault(c["label"], [])
        if c["sample_id"] not in sids:
            sids.append(c["sample_id"])

    rng = random.Random(int(seed))
    tf = float(np.clip(test_fraction, 0.0, 0.5))
    assignments: Dict[str, str] = dict(locked_assignments)

    for label in sorted(label_to_sids.keys()):
        all_sids = sorted(label_to_sids[label])
        existing_test = [s for s in all_sids if assignments.get(s) == "test"]
        new_sids = [s for s in all_sids if s not in assignments]
        if not new_sids:
            continue
        if len(all_sids) < 2 or tf <= 0.0:
            for s in new_sids:
                assignments[s] = "train"
            continue

        desired_test = max(1, int(round(len(all_sids) * tf)))
        desired_test = min(desired_test, len(all_sids) - 1)
        need_test = max(0, desired_test - len(existing_test))

        shuffled = list(new_sids)
        rng.shuffle(shuffled)
        for idx, sid in enumerate(shuffled):
            assignments[sid] = "test" if idx < need_test else "train"

    # Build merged manifest entries & write zip bundle
    out_zip_path = Path(out_zip)
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)

    merged_episodes: List[Dict[str, Any]] = []
    train_ep_ids: List[str] = []
    test_ep_ids: List[str] = []
    class_counts: Dict[str, int] = {}
    tier_counts: Dict[str, int] = {"GOLD": 0, "SILVER": 0}
    correction_count = 0

    with zipfile.ZipFile(out_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, item in enumerate(candidates, start=1):
            ep_id = f"ep_{i:04d}"
            split_name = assignments.get(item["sample_id"], "train")
            if split_name == "test":
                test_ep_ids.append(ep_id)
            else:
                train_ep_ids.append(ep_id)

            lbl = item["label"]
            class_counts[lbl] = class_counts.get(lbl, 0) + 1
            tier_counts[item["trust_tier"]] = tier_counts.get(item["trust_tier"], 0) + 1
            if item["was_correction"]:
                correction_count += 1

            npz_arc = f"episodes/{ep_id}.npz"
            meta_arc = f"episodes/{ep_id}_meta.json"
            peak_kf_arc: Optional[str] = None
            kfs_meta = item["meta"].get("keyframes")
            if isinstance(kfs_meta, dict):
                for kf_tag in ("peak", "start", "release"):
                    rel_kf = kfs_meta.get(kf_tag)
                    if rel_kf:
                        kf_disk = Path(item["source_dir"]) / str(rel_kf)
                        if kf_disk.exists() and kf_disk.is_file():
                            peak_kf_arc = f"episodes/{ep_id}_peak.jpg"
                            zf.write(kf_disk, arcname=peak_kf_arc)
                            break

            merged_meta = dict(item["meta"])
            merged_meta.update(
                {
                    "episode_id": ep_id,
                    "source_dataset": item["source_dataset"],
                    "source_episode_id": item["source_episode_id"],
                    "object_label": lbl,
                    "sample_id": item["sample_id"],
                    "trust_tier": item["trust_tier"],
                    "was_correction": item["was_correction"],
                    "sample_weight": item["sample_weight"],
                    "split": split_name,
                    "content_sha256": item["content_sha256"],
                    "npz_file": npz_arc,
                    "meta_file": meta_arc,
                    "peak_keyframe": peak_kf_arc,
                }
            )

            zf.write(item["npz_path"], arcname=npz_arc)
            zf.writestr(meta_arc, json.dumps(merged_meta, indent=2, default=str))

            merged_episodes.append(
                {
                    "episode_id": ep_id,
                    "source_dataset": item["source_dataset"],
                    "source_episode_id": item["source_episode_id"],
                    "object_label": lbl,
                    "sample_id": item["sample_id"],
                    "trust_tier": item["trust_tier"],
                    "was_correction": item["was_correction"],
                    "sample_weight": item["sample_weight"],
                    "split": split_name,
                    "content_sha256": item["content_sha256"],
                    "n_frames": int(merged_meta.get("n_frames", 0)),
                    "duration_s": float(merged_meta.get("duration_s", 0.0) or 0.0),
                    "finger_names": list(merged_meta.get("finger_names", [])),
                    "npz_file": npz_arc,
                    "meta_file": meta_arc,
                    "peak_keyframe": peak_kf_arc,
                    "vision_label": str(merged_meta.get("vision_label") or ""),
                    "exploration_id": str(merged_meta.get("exploration_id") or ""),
                    "step_index": int(merged_meta.get("step_index") or 0),
                    "region": str(merged_meta.get("region") or ""),
                    "action_type": str(merged_meta.get("action_type") or "squeeze"),
                    "operator_id": str(merged_meta.get("operator_id") or ""),
                }
            )

        benchmark_split_obj = {
            "schema": BENCHMARK_SPLIT_SCHEMA,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": int(seed),
            "test_fraction": tf,
            "sample_assignments": dict(sorted(assignments.items())),
            "train_sample_ids": sorted(s for s, sp in assignments.items() if sp == "train"),
            "test_sample_ids": sorted(s for s, sp in assignments.items() if sp == "test"),
            "train_episode_ids": train_ep_ids,
            "test_episode_ids": test_ep_ids,
        }

        merged_manifest_obj = {
            "schema": "paxini_paper_bag_bundle_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_dirs": [str(d) for d in existing_dirs],
            "episode_count": len(merged_episodes),
            "train_episodes": len(train_ep_ids),
            "test_episodes": len(test_ep_ids),
            "skipped_unverified": skipped_unverified,
            "skipped_duplicates": skipped_duplicates,
            "class_counts": dict(sorted(class_counts.items())),
            "trust_tier_counts": tier_counts,
            "correction_count": correction_count,
            "episodes": merged_episodes,
        }

        zf.writestr("merged_manifest.json", json.dumps(merged_manifest_obj, indent=2, default=str))
        zf.writestr("benchmark_split.json", json.dumps(benchmark_split_obj, indent=2, default=str))

    if split_path is not None:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(benchmark_split_obj, indent=2, default=str), encoding="utf-8")

    return {
        "out_zip": str(out_zip_path),
        "benchmark_split_path": str(split_path) if split_path is not None else None,
        "total_episodes": len(merged_episodes),
        "train_episodes": len(train_ep_ids),
        "test_episodes": len(test_ep_ids),
        "skipped_unverified": skipped_unverified,
        "skipped_duplicates": skipped_duplicates,
        "class_counts": dict(sorted(class_counts.items())),
        "trust_tier_counts": tier_counts,
        "correction_count": correction_count,
        "source_dirs": [str(d) for d in existing_dirs],
    }
