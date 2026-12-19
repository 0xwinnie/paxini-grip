"""Pure-touch 2-Stage Column-Carving 3D Bread Voxel Map & Open-Set Bread Gate.

Stage 1 — Open-Set Bread Gate ("Is this actually bread?"):
  Evaluates every touch BEFORE carving the 3D voxel map or running QA:
  - Physics sanity gates reject brief taps (<0.22 s), rigid surfaces (desk/phone/metal),
    and low-hysteresis elastic pokes (human finger / rubber).
  - When calibrated on real hardware (`paxini-grip calibrate-gate` -> `data/bread_gate.json`),
    uses **pooled-variance, Fisher-weighted distance** (robust median + MAD statistics) so
    features that genuinely separate bread from finger/desk (e.g. hysteresis %, compliance
    mm²/N, 85-taxel CV) dominate and variable human squeeze strength never biases the gate.

Stage 2 — Column-Carving 3D Bread Voxel Map & Online Bread-Type / QA Classifier:
  Inspired by DimensionalOS's column-carving voxel map strategy:
  - Uses scale-invariant compliance (Area mm² / Force N), relative-threshold loading-phase
    91 Hz crust crackle drops (0..argmax(Fz)), loading/unloading hysteresis %, steady-hold
    relaxation %, shear ratio μ, and 85-taxel CV.
  - Accumulates carved evidence to converge on Bread Type + Whole-Loaf QA + Defect Location.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import count_drops


def is_fingertip_contact(
    fz: float,
    points: Sequence[Tuple[int, int, int]],
    *,
    threshold_n: float = 0.35,
    threshold_lsb: int = 3,
    holding: bool = False,
    relaxed: bool = False,
) -> bool:
    """Canonical GEN4 85-taxel fingertip contact detector (single source of truth).

    Strict mode (default, ``relaxed=False``):
      - Requires ``fz >= threshold_n`` so single-taxel electrical spikes at 0 N never trigger.
      - Requires at least 2 active taxels (``z >= threshold_lsb``) and a local onset peak
        ``max(z) >= threshold_lsb + 1`` (or ``>= threshold_lsb`` while ``holding=True``) so
        residual glove-strap tension or broad offsets never create phantom grasps.

    Relaxed mode (``relaxed=True``):
      - Used for bag-wall grazing, live paper-bag inference, or light visualization where
        ``fz >= threshold_n`` paired with ``hot >= 1``, ``n_any >= 4``, or ``fz >= 0.70``
        counts as contact.
    """
    if fz < threshold_n:
        return False
    z = [int(p[2]) for p in points]
    hot = sum(1 for v in z if v >= threshold_lsb)
    if relaxed:
        return hot >= 1 or sum(1 for v in z if v >= 1) >= 4 or fz >= 0.70
    return hot >= 2 and max(z, default=0) >= threshold_lsb + (0 if holding else 1)

STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "unexplored": (58, 68, 82),
    "fresh_crispy": (46, 204, 113),      # emerald green: crisp crackle + airy spring
    "fresh_soft": (56, 189, 248),        # cyan: soft airy bun/crumb
    "stale_hard": (239, 68, 68),         # coral red: hardened / leathery crust
    "underbaked_gummy": (245, 158, 11),  # amber: gummy / high-shear / stays dented
    "hollow_void": (139, 92, 246),       # violet: local hollow cavity / collapse
}

# Scale-invariant bread prototypes (rely on compliance mm²/N, crackle drops, shear μ, hysteresis %
# rather than raw squeeze force which varies wildly from person to person on a handheld glove).
DEFAULT_BREAD_PROFILES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "Crusty Baguette / Bánh Mì": {
        "compliance_mm2_per_n": (45.0, 20.0),
        "crackle_drops": (3.5, 2.0),
        "shear_ratio_mu": (0.45, 0.25),
        "hysteresis_pct": (24.0, 12.0),
    },
    "Soft Milk Bun / Brioche": {
        "compliance_mm2_per_n": (95.0, 32.0),
        "crackle_drops": (0.2, 0.6),
        "shear_ratio_mu": (0.25, 0.18),
        "hysteresis_pct": (22.0, 12.0),
    },
    "Dense Sourdough / Rustic": {
        "compliance_mm2_per_n": (26.0, 12.0),
        "crackle_drops": (1.2, 1.0),
        "shear_ratio_mu": (0.65, 0.28),
        "hysteresis_pct": (20.0, 12.0),
    },
    "Flaky Pastry / Croissant": {
        "compliance_mm2_per_n": (75.0, 28.0),
        "crackle_drops": (5.0, 2.5),
        "shear_ratio_mu": (0.30, 0.20),
        "hysteresis_pct": (38.0, 14.0),
    },
}

# Features used by the Stage-1 Open-Set Bread Gate (intentionally focused on scale-invariant
# material physics so squeezing lightly or hard still classifies reliably!)
GATE_FEATURE_KEYS: Tuple[str, ...] = (
    "compliance_mm2_per_n",
    "hysteresis_pct",
    "taxel_cv",
    "crackle_drops",
    "shear_ratio_mu",
    "spatial_roughness",
    "relax_pct",
    "rise_time_s",
)

GATE_MIN_STD: Dict[str, float] = {
    "compliance_mm2_per_n": 10.0,
    "hysteresis_pct": 5.0,
    "taxel_cv": 0.06,
    "crackle_drops": 0.8,
    "shear_ratio_mu": 0.10,
    "spatial_roughness": 0.25,
    "relax_pct": 5.0,
    "rise_time_s": 0.08,
}


@dataclass
class FingerTouchFeatures:
    """Scale-invariant tactile summary of one fingertip's contact episode."""

    finger_name: str
    peak_fz_n: float
    peak_kpa: float
    contact_area_mm2: float
    compliance_mm2_per_n: float
    crackle_drops: float
    shear_ratio_mu: float
    relax_pct: float = float("nan")
    taxel_cv: float = float("nan")
    hysteresis_pct: float = float("nan")
    contact_duration_s: float = float("nan")
    rise_time_s: float = float("nan")
    spatial_roughness: float = float("nan")
    mean_fx_n: float = 0.0
    mean_fy_n: float = 0.0
    springback_pct: float = float("nan")
    std_compliance_mm2_per_n: float = float("nan")   # AACC standardized 0.6-2.5 N loading-window compliance
    std_kpa: float = float("nan")                    # Standardized 0.6-2.5 N loading-window peak kPa
    early_compliance_mm2_per_n: float = float("nan") # Yuan Stage-1 initial loading compliance (0-35% ramp)

    def to_dict(self) -> Dict[str, float]:
        return {
            "peak_fz_n": self.peak_fz_n,
            "peak_kpa": self.peak_kpa,
            "contact_area_mm2": self.contact_area_mm2,
            "compliance_mm2_per_n": self.compliance_mm2_per_n,
            "std_compliance_mm2_per_n": self.std_compliance_mm2_per_n,
            "std_kpa": self.std_kpa,
            "early_compliance_mm2_per_n": self.early_compliance_mm2_per_n,
            "crackle_drops": self.crackle_drops,
            "shear_ratio_mu": self.shear_ratio_mu,
            "relax_pct": self.relax_pct,
            "taxel_cv": self.taxel_cv,
            "hysteresis_pct": self.hysteresis_pct,
            "springback_pct": self.springback_pct,
            "contact_duration_s": self.contact_duration_s,
            "rise_time_s": self.rise_time_s,
            "spatial_roughness": self.spatial_roughness,
        }


@dataclass
class BreadGateResult:
    """Output of Stage-1 open-set Bread vs. Not-Bread detection."""

    is_bread: bool
    bread_prob: float        # 0.0 .. 1.0
    category: str            # "Bread" or rejection class ("Finger / Non-Bread", "Rigid Surface", etc.)
    reason: str
    d_bread: float = float("nan")
    d_nonbread: float = float("nan")
    calibrated: bool = False


@dataclass
class BreadGate:
    """Stage-1 open-set detector that filters out non-bread touches before mapping/QA.

    Uses **pooled-variance, Fisher-weighted distance** when calibrated on real hardware
    so high-variance features never hide strong separators (like hysteresis %, compliance
    mm²/N, and 85-taxel CV).
    """

    enabled: bool = True
    max_bread_z: float = 2.8
    min_bread_prob: float = 0.55
    bread_stats: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    nonbread_stats: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)

    @property
    def is_calibrated(self) -> bool:
        return bool(self.bread_stats)

    @staticmethod
    def _rms_z_distance(obs: Dict[str, float], stats: Dict[str, Tuple[float, float]]) -> float:
        zs: List[float] = []
        for k, (mu, sd) in stats.items():
            if k not in GATE_FEATURE_KEYS:
                continue
            v = obs.get(k, float("nan"))
            if math.isfinite(v):
                zs.append(abs(v - mu) / max(sd, GATE_MIN_STD.get(k, 1e-3)))
        if not zs:
            return float("nan")
        return float(math.sqrt(float(np.mean(np.square(zs)))))

    @staticmethod
    def _pooled_fisher_distances(
        obs: Dict[str, float],
        bread_stats: Dict[str, Tuple[float, float]],
        nb_stats: Dict[str, Tuple[float, float]],
    ) -> Tuple[float, float, List[str]]:
        """Compare observation against Bread vs Non-Bread using shared pooled variance
        and Fisher separability weights w_k = ((mu_b - mu_nb) / sd_pool)^2.

        Prevents heteroscedastic bias (where one class having larger std always wins)
        and automatically focuses on features that genuinely separate Bread from Finger/Desk.
        """
        num_b = 0.0
        num_nb = 0.0
        w_sum = 0.0
        top_feats: List[Tuple[float, str]] = []

        for k in GATE_FEATURE_KEYS:
            if k not in bread_stats or k not in nb_stats:
                continue
            v = obs.get(k, float("nan"))
            if not math.isfinite(v):
                continue
            mu_b, sd_b = bread_stats[k]
            mu_nb, sd_nb = nb_stats[k]
            floor = GATE_MIN_STD.get(k, 1e-3)
            # Cap outlier stds using floor + robust pooled scale
            sd_pool = max(floor, math.sqrt(0.5 * (sd_b * sd_b + sd_nb * sd_nb)))
            fisher = ((mu_b - mu_nb) / sd_pool) ** 2
            # Give discriminating features high weight, ignore pure-noise features
            w = 0.15 + min(fisher, 6.0)
            zb = min(abs(v - mu_b) / sd_pool, 5.0)
            znb = min(abs(v - mu_nb) / sd_pool, 5.0)
            num_b += w * (zb * zb)
            num_nb += w * (znb * znb)
            w_sum += w
            top_feats.append((fisher, f"{k}={v:.2g}"))

        if w_sum <= 0:
            return float("nan"), float("nan"), []
        top_feats.sort(reverse=True)
        return math.sqrt(num_b / w_sum), math.sqrt(num_nb / w_sum), [s for _, s in top_feats[:3]]

    @staticmethod
    def _aggregate_grasp(feats: Sequence[FingerTouchFeatures]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        keys = (
            "peak_fz_n",
            "peak_kpa",
            "contact_area_mm2",
            "compliance_mm2_per_n",
            "crackle_drops",
            "shear_ratio_mu",
            "relax_pct",
            "taxel_cv",
            "hysteresis_pct",
            "contact_duration_s",
            "rise_time_s",
            "spatial_roughness",
        )
        for k in keys:
            vals = [getattr(f, k) for f in feats if math.isfinite(getattr(f, k))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
        cr = [f.crackle_drops for f in feats if math.isfinite(f.crackle_drops)]
        if cr:
            out["crackle_drops"] = float(max(cr))
        return out

    def evaluate(self, feats: Sequence[FingerTouchFeatures]) -> BreadGateResult:
        if not feats:
            return BreadGateResult(False, 0.0, "No Contact", "No fingertip force above threshold", calibrated=self.is_calibrated)

        if not self.enabled:
            return BreadGateResult(True, 1.0, "Bread", "Stage-1 Bread Gate bypassed (--no-gate)", calibrated=self.is_calibrated)

        agg = self._aggregate_grasp(feats)
        dur = agg["contact_duration_s"]
        rise = agg["rise_time_s"]
        comp = agg["compliance_mm2_per_n"]
        crackle = agg["crackle_drops"]
        hyst = agg["hysteresis_pct"]
        relax = agg["relax_pct"]

        # --- Stage 1A: Physical sanity gates ---
        if math.isfinite(dur) and dur < 0.20:
            return BreadGateResult(
                False, 0.05, "Tap / Accidental Touch",
                f"Contact too brief ({dur * 1000:.0f} ms < 200 ms) — squeeze & hold >= 0.4 s",
                calibrated=self.is_calibrated,
            )

        if (
            math.isfinite(rise) and rise < 0.06
            and math.isfinite(comp) and comp < 12.0
            and (not math.isfinite(crackle) or crackle < 1.0)
            and (not math.isfinite(hyst) or hyst < 12.0)
        ):
            return BreadGateResult(
                False, 0.04, "Rigid Surface (Desk / Phone / Metal)",
                f"Instant rigid impact (rise={rise * 1000:.0f} ms, compliance={comp:.0f} mm²/N)",
                calibrated=self.is_calibrated,
            )

        # --- Stage 1B: Calibrated pooled-variance Fisher BreadGate ---
        if self.is_calibrated:
            if self.nonbread_stats:
                best_nb_name = "Non-Bread"
                best_pair: Optional[Tuple[float, float, List[str]]] = None
                for nb_label, nb_stats in self.nonbread_stats.items():
                    db, dnb, cues = self._pooled_fisher_distances(agg, self.bread_stats, nb_stats)
                    if math.isfinite(dnb) and (best_pair is None or dnb < best_pair[1]):
                        best_nb_name = nb_label
                        best_pair = (db, dnb, cues)

                if best_pair is not None:
                    d_b, d_nb, cues = best_pair
                    # Logistic probability from squared Fisher-pooled distance margin
                    margin = 1.25 * (d_nb * d_nb - d_b * d_b)
                    margin = max(-15.0, min(15.0, margin))
                    p_bread = 1.0 / (1.0 + math.exp(-margin))
                    cue_txt = ", ".join(cues)

                    if d_b > self.max_bread_z:
                        return BreadGateResult(
                            False, min(p_bread, 0.25), f"Not Bread (Out-of-Distribution)",
                            f"Far from calibrated bread ({d_b:.2f}σ > {self.max_bread_z:.1f}σ; {cue_txt})",
                            d_bread=d_b, d_nonbread=d_nb, calibrated=True,
                        )
                    if p_bread < self.min_bread_prob:
                        return BreadGateResult(
                            False, p_bread, f"Not Bread ({best_nb_name})",
                            f"Matches '{best_nb_name}' ({d_nb:.2f}σ vs bread {d_b:.2f}σ; {cue_txt})",
                            d_bread=d_b, d_nonbread=d_nb, calibrated=True,
                        )
                    return BreadGateResult(
                        True, p_bread, "Bread",
                        f"Matches calibrated bread ({d_b:.2f}σ vs '{best_nb_name}' {d_nb:.2f}σ; {cue_txt})",
                        d_bread=d_b, d_nonbread=d_nb, calibrated=True,
                    )

            d_b = self._rms_z_distance(agg, self.bread_stats)
            p_bread = float(math.exp(-0.35 * d_b * d_b)) if math.isfinite(d_b) else 0.5
            is_b = math.isfinite(d_b) and d_b <= self.max_bread_z
            return BreadGateResult(
                is_b, p_bread, "Bread" if is_b else "Not Bread (Out-of-Distribution)",
                f"Distance to calibrated bread = {d_b:.2f}σ (limit {self.max_bread_z:.1f}σ)",
                d_bread=d_b, calibrated=True,
            )

        # --- Uncalibrated physics fallback (before `paxini-grip calibrate-gate`) ---
        has_crackle = math.isfinite(crackle) and crackle >= 1.0
        low_hyst = math.isfinite(hyst) and hyst < 10.0
        low_comp = math.isfinite(comp) and comp < 36.0
        if (not has_crackle) and low_hyst and low_comp:
            return BreadGateResult(
                False, 0.14, "Elastic / Finger Touch",
                f"Low hysteresis ({hyst:.0f}%) & low compliance ({comp:.0f} mm²/N) — looks like finger/rubber",
                calibrated=False,
            )

        score = 0.60
        if has_crackle:
            score += 0.18
        if math.isfinite(hyst) and hyst >= 14.0:
            score += 0.14
        if math.isfinite(comp) and comp >= 30.0:
            score += 0.10
        if math.isfinite(relax) and relax >= 10.0:
            score += 0.06
        return BreadGateResult(
            True, min(0.95, score), "Bread",
            "Passed Stage-1 physics gate (run `paxini-grip calibrate-gate` to lock to your sensors)",
            calibrated=False,
        )


def _fit_feature_stats(observations: Sequence[FingerTouchFeatures]) -> Dict[str, Tuple[float, float]]:
    """Robust center + scale (median + 1.4826*MAD) so one noisy squeeze never blows up std."""
    stats: Dict[str, Tuple[float, float]] = {}
    for k in GATE_FEATURE_KEYS:
        vals = np.array([getattr(o, k) for o in observations if math.isfinite(getattr(o, k))], dtype=float)
        if len(vals):
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            sd = max(mad if mad > 0 else float(np.std(vals)), GATE_MIN_STD[k])
            stats[k] = (round(med, 4), round(sd, 4))
    return stats


def save_bread_gate(
    path: Path,
    bread_obs: Sequence[FingerTouchFeatures],
    nonbread_by_label: Dict[str, Sequence[FingerTouchFeatures]],
) -> BreadGate:
    """Persist robust real-hardware Bread vs. Non-Bread gate statistics to JSON."""
    bread_stats = _fit_feature_stats(bread_obs)
    nb_stats = {
        label: _fit_feature_stats(obs)
        for label, obs in nonbread_by_label.items()
        if obs
    }
    payload = {
        "bread": {k: [v[0], v[1]] for k, v in bread_stats.items()},
        "non_bread": {
            lbl: {k: [v[0], v[1]] for k, v in st.items()}
            for lbl, st in nb_stats.items()
        },
        "n_bread": len(bread_obs),
        "n_non_bread": {lbl: len(obs) for lbl, obs in nonbread_by_label.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return BreadGate(bread_stats=bread_stats, nonbread_stats=nb_stats)


def load_bread_gate(path: Optional[Path], *, enabled: bool = True) -> BreadGate:
    if not enabled:
        return BreadGate(enabled=False)
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        b_raw = raw.get("bread", {})
        nb_raw = raw.get("non_bread", {})
        b_stats = {
            k: (float(v[0]), max(float(v[1]), GATE_MIN_STD.get(k, 1e-3)))
            for k, v in b_raw.items()
            if k in GATE_FEATURE_KEYS
        }
        nb_stats = {
            lbl: {
                k: (float(v[0]), max(float(v[1]), GATE_MIN_STD.get(k, 1e-3)))
                for k, v in st.items()
                if k in GATE_FEATURE_KEYS
            }
            for lbl, st in nb_raw.items()
            if isinstance(st, dict) and st
        }
        return BreadGate(enabled=True, bread_stats=b_stats, nonbread_stats=nb_stats)
    return BreadGate(enabled=True)


@dataclass
class VoxelColumn:
    """One vertical column in the 3D column-carving bread voxel grid."""

    ix: int
    iy: int
    x_mm: float
    y_mm: float
    nominal_height_mm: float
    carved_height_mm: float
    state: str = "unexplored"
    updates: int = 0
    confidence: float = 0.0                # 0.0 (unexplored) .. 1.0 (directly probed) — GPIS/RBF field
    inferred_state: str = "unexplored"     # RBF-interpolated state for smooth visual feathering
    inferred_weight: float = 0.0           # Accumulated Gaussian kernel weight for smooth interpolation
    inferred_compliance: float = float("nan")
    peak_fz_n: float = float("nan")
    peak_kpa: float = float("nan")
    compliance_mm2_per_n: float = float("nan")
    crackle_drops: float = float("nan")
    shear_ratio_mu: float = float("nan")
    taxel_cv: float = float("nan")
    last_finger: str = ""
    tex_rgb: Optional[Tuple[int, int, int]] = None


def evaluate_force_guard(fz_n: float, compliance_mm2_per_n: Optional[float] = None) -> Dict[str, object]:
    """Non-destructive bread inspection force guard (FruitTouch, IEEE RA-L 2026).

    Keeps human or robotic probing inside ``0.6–2.8 N`` so inspected bread stays 100% sellable,
    warns above ``3.5 N`` crush risk on soft bread, and explicitly distinguishes rock-hard stale
    crust refusing to yield (``> 3.5 N`` with ``compliance < 12 mm²/N``).
    """
    fz = float(fz_n) if math.isfinite(fz_n) else 0.0
    comp = float(compliance_mm2_per_n) if (compliance_mm2_per_n is not None and math.isfinite(compliance_mm2_per_n)) else float("nan")
    if fz < 0.60:
        return {
            "status": "LIGHT",
            "safe": True,
            "crush_risk": False,
            "color_rgb": (148, 163, 184),
            "label": f"⚪ LIGHT TOUCH ({fz:.2f} N — press to 0.6–2.8 N)",
        }
    if fz <= 2.80:
        return {
            "status": "SAFE",
            "safe": True,
            "crush_risk": False,
            "color_rgb": (46, 204, 113),
            "label": f"🟢 SAFE NON-DESTRUCTIVE ({fz:.2f} N · Bread 100% Sellable)",
        }
    if fz <= 3.50:
        return {
            "status": "FIRM",
            "safe": True,
            "crush_risk": False,
            "color_rgb": (245, 158, 11),
            "label": f"🟡 FIRM PRESS ({fz:.2f} N — ease up slightly)",
        }
    if math.isfinite(comp) and comp < 12.0:
        return {
            "status": "ROCK_HARD",
            "safe": False,
            "crush_risk": False,
            "color_rgb": (239, 68, 68),
            "label": f"🔴 ROCK-HARD CRUST ({fz:.1f} N · {comp:.1f} mm²/N — refusing to yield!)",
        }
    return {
        "status": "CRUSH_RISK",
        "safe": False,
        "crush_risk": True,
        "color_rgb": (239, 68, 68),
        "label": f"🔴 CRUSH RISK ({fz:.2f} N > 3.5 N — too hard for sellable bread!)",
    }


def classify_crust_shear(shear_ratio_mu: float) -> Dict[str, object]:
    """Classify crust surface dryness/stickiness from Paxini 3-axis tangential shear ratio ``Fxy/Fz``.

    Thresholds calibrated to curved Paxini GEN4 dome (normal angled dry presses read μ ≈ 0.4–1.3).
    """
    if not math.isfinite(shear_ratio_mu):
        return {"code": "UNKNOWN", "label": "—", "tacky": False}
    mu = float(shear_ratio_mu)
    if mu >= 1.35:
        return {"code": "TACKY_SOGGY", "label": f"Tacky / High-Drag (μ={mu:.2f})", "tacky": True}
    if mu >= 0.45:
        return {"code": "NORMAL_CRUST", "label": f"Normal Crust (μ={mu:.2f})", "tacky": False}
    return {"code": "DRY_CRISP", "label": f"Dry / Crisp (μ={mu:.2f})", "tacky": False}


class AutoTareTracker:
    """Rolling idle-baseline drift guard for wearable tactile gloves (ReSkin, arXiv:2111.00071).

    Neutralizes slow thermal and Velcro-strap offset drift (0.1–0.5 N over long booth sessions)
    whenever a fingertip rests quietly below ``idle_band_n`` for at least ``settle_s`` seconds,
    without ever taring away real bread presses.
    """

    def __init__(
        self,
        finger_names: Sequence[str],
        *,
        enabled: bool = True,
        idle_band_n: float = 0.35,
        max_offset_n: float = 2.0,
        settle_s: float = 2.0,
        ema_alpha: float = 0.06,
        tare_during_contact: bool = True,
    ):
        self.enabled = enabled
        self.idle_band_n = float(idle_band_n)
        self.max_offset_n = float(max_offset_n)
        self.settle_s = float(settle_s)
        self.ema_alpha = float(ema_alpha)
        self.tare_during_contact = tare_during_contact
        self.offsets: Dict[str, Tuple[float, float, float]] = {n: (0.0, 0.0, 0.0) for n in finger_names}
        self._quiet_since: Dict[str, Optional[float]] = {n: None for n in finger_names}
        self._prev_raw_fz: Dict[str, float] = {n: 0.0 for n in finger_names}

    def force_tare(self, finger_name: str, fx: float, fy: float, fz: float) -> None:
        """Immediately latch a stuck Velcro-strap pre-load offset for ``finger_name``."""
        if not self.enabled:
            return
        self.offsets[finger_name] = (
            float(np.clip(fx, -self.max_offset_n, self.max_offset_n)),
            float(np.clip(fy, -self.max_offset_n, self.max_offset_n)),
            float(np.clip(fz, -self.max_offset_n, self.max_offset_n)),
        )
        self._quiet_since[finger_name] = None

    def apply(
        self,
        finger_name: str,
        fx: float,
        fy: float,
        fz: float,
        t_s: float,
        *,
        in_contact: bool = False,
    ) -> Tuple[float, float, float]:
        """Return drift-corrected ``(fx, fy, fz)`` and neutralize idle or steady strap pre-load."""
        if not self.enabled:
            return (fx, fy, fz)
        ox, oy, oz = self.offsets.get(finger_name, (0.0, 0.0, 0.0))
        cfx, cfy, cfz = fx - ox, fy - oy, max(0.0, fz - oz)

        prev_fz = self._prev_raw_fz.get(finger_name, fz)
        self._prev_raw_fz[finger_name] = fz
        steady = abs(fz - prev_fz) <= 0.06
        # Allow normal idle drift tracking OR steady stuck-strap recovery (up to max_offset_n)
        # so a single tight Velcro strap holding 0.4-1.8 N flat never deadlocks the whole glove.
        near_idle = (not in_contact) and (abs(fz - oz) <= self.idle_band_n) and (abs(fz) <= self.max_offset_n)
        stuck_strap = self.tare_during_contact and in_contact and steady and (abs(fz) <= self.max_offset_n)

        if (near_idle and steady) or stuck_strap:
            q_start = self._quiet_since.get(finger_name)
            if q_start is None:
                self._quiet_since[finger_name] = t_s
            else:
                req_s = self.settle_s if near_idle else max(self.settle_s + 0.8, 2.8)
                if (t_s - q_start) >= req_s:
                    a = self.ema_alpha if near_idle else 0.25
                    nx = float(np.clip((1.0 - a) * ox + a * fx, -self.max_offset_n, self.max_offset_n))
                    ny = float(np.clip((1.0 - a) * oy + a * fy, -self.max_offset_n, self.max_offset_n))
                    nz = float(np.clip((1.0 - a) * oz + a * fz, -self.max_offset_n, self.max_offset_n))
                    self.offsets[finger_name] = (nx, ny, nz)
                    cfx, cfy, cfz = fx - nx, fy - ny, max(0.0, fz - nz)
        else:
            self._quiet_since[finger_name] = None

        return (cfx, cfy, cfz)


def extract_finger_touch_features(
    finger_name: str,
    samples: Sequence[Tuple[float, ...]],
    *,
    crackle_thr_n: Optional[float] = None,
) -> Optional[FingerTouchFeatures]:
    """Extract scale-invariant touch features from a sequence of frames for one fingertip.

    Accepted tuple layouts:
      - 6-tuple: ``(fx_n, fy_n, fz_n, area_mm2, peak_kpa, taxel_cv)``
      - 8-tuple: ``(fx_n, fy_n, fz_n, area_mm2, peak_kpa, taxel_cv, t_s, spatial_roughness)``
    """
    if not samples:
        return None
    arr = np.asarray(samples, dtype=float)
    fx, fy, fz = arr[:, 0], arr[:, 1], arr[:, 2]
    area = arr[:, 3]
    kpa = arr[:, 4]
    tcv = arr[:, 5]
    ts = arr[:, 6] if arr.shape[1] >= 7 else None
    rough = arr[:, 7] if arr.shape[1] >= 8 else None

    peak_idx = int(np.nanargmax(fz))
    peak_fz = float(fz[peak_idx])
    if peak_fz < 0.08:
        return None

    # Use values near the peak window for stable compliance & shear (avoids noisy tail frames)
    hi_mask = fz >= 0.70 * peak_fz
    peak_area = float(np.nanmedian(area[hi_mask])) if np.any(hi_mask) else float(np.nanmax(area))
    peak_kpa = float(np.nanmax(kpa))
    peak_shear = float(np.nanmax(np.hypot(fx[hi_mask], fy[hi_mask]))) if np.any(hi_mask) else float(np.nanmax(np.hypot(fx, fy)))
    compliance = peak_area / max(peak_fz, 0.15)
    shear_mu = peak_shear / max(peak_fz, 0.15)

    # Force-invariant AACC standardized-load softness (0.6-2.5 N loading window) + Yuan Stage-1
    # initial loading compliance: eliminates peak-force dome saturation when pressing soft dough/bread
    # firmly (e.g. 4-4.5 N bottoming out onto the table) while preserving rock-hard stale rejection.
    fz_l = fz[: peak_idx + 1]
    area_l = area[: peak_idx + 1]
    kpa_l = kpa[: peak_idx + 1]
    std_win = (fz_l >= 0.60) & (fz_l <= 2.50) & (area_l > 0.0)
    if np.any(std_win):
        std_compliance = float(np.nanmedian(area_l[std_win] / np.maximum(fz_l[std_win], 0.15)))
        std_kpa = float(np.nanmedian(kpa_l[std_win]))
    else:
        std_compliance = compliance
        std_kpa = peak_kpa

    # Cap early loading window at 1.25 N (matching Yuan Stage-1 initial contact) so a firm 5-6 N
    # squeeze into soft dough doesn't dilute initial yield with high-force table-bottoming frames.
    early_thr_lo = min(0.45, max(0.15, 0.08 * peak_fz))
    early_thr_hi = min(1.25, max(0.35, 0.25 * peak_fz))
    early_win = (fz_l >= early_thr_lo) & (fz_l <= early_thr_hi) & (area_l > 0.0)
    if np.any(early_win):
        early_compliance = float(np.nanmedian(area_l[early_win] / np.maximum(fz_l[early_win], 0.15)))
    else:
        n_early = max(1, min(len(fz_l), int(math.ceil(0.20 * len(fz_l)))))
        valid_e = area_l[:n_early] > 0.0
        if np.any(valid_e):
            early_compliance = float(np.nanmedian(area_l[:n_early][valid_e] / np.maximum(fz_l[:n_early][valid_e], 0.15)))
        else:
            early_compliance = float("nan")

    # Strictly loading-phase (0..peak_idx) crust micro-fracture drop count with relative threshold
    # so 0.2 N hand tremor on a 10 N finger squeeze doesn't count as 15 crust fractures!
    thr = crackle_thr_n if crackle_thr_n is not None else max(0.30, 0.06 * peak_fz)
    loading = fz[: peak_idx + 1]
    if len(loading) >= 5:
        pad = np.pad(loading, 2, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
        crackle = float(len(count_drops(med, thr=thr)))
    else:
        crackle = 0.0

    # Steady-hold viscoelastic relaxation ONLY on the top plateau (>= 75% of peak, excluding unloading ramp!)
    relax_pct = float("nan")
    post = fz[peak_idx:]
    plateau_end = int(np.argmax(post < 0.72 * peak_fz)) if np.any(post < 0.72 * peak_fz) else len(post)
    plateau = post[:plateau_end]
    if len(plateau) >= 15 and peak_fz > 0.2:
        f_start = float(np.nanmean(plateau[:3]))
        f_end = float(np.nanmean(plateau[-3:]))
        if f_start > 0.1:
            relax_pct = float(np.clip(100.0 * (f_start - f_end) / f_start, 0.0, 100.0))

    # Normalized loading vs. unloading hysteresis & elastic bounce-back (springiness %)
    hysteresis_pct = float("nan")
    springback_pct = float("nan")
    load_active = loading[loading >= 0.15 * peak_fz]
    unload_active = post[post >= 0.15 * peak_fz]
    if len(load_active) >= 3 and len(unload_active) >= 3:
        q = np.linspace(0.0, 1.0, 20)
        f_load_q = np.interp(q, np.linspace(0.0, 1.0, len(load_active)), load_active)
        f_unload_q = np.interp(q, np.linspace(0.0, 1.0, len(unload_active)), unload_active[::-1])
        a_load = float(np.mean(f_load_q))
        a_unload = float(np.mean(f_unload_q))
        if a_load > 0.05:
            hysteresis_pct = float(np.clip(100.0 * (a_load - a_unload) / a_load, 0.0, 100.0))
            springback_pct = float(np.clip(100.0 * (a_unload / a_load), 0.0, 100.0))

    # Timing features (duration & 10%->90% rise time)
    contact_duration_s = float("nan")
    rise_time_s = float("nan")
    if ts is not None and len(ts) >= 2 and np.isfinite(ts).all():
        contact_duration_s = float(max(0.0, ts[-1] - ts[0]))
        above_10 = np.flatnonzero(loading >= 0.10 * peak_fz)
        above_90 = np.flatnonzero(loading >= 0.90 * peak_fz)
        if len(above_10) and len(above_90):
            rise_time_s = float(max(0.0, ts[above_90[0]] - ts[above_10[0]]))

    finite_tcv = tcv[hi_mask & np.isfinite(tcv)] if np.any(hi_mask) else tcv[np.isfinite(tcv)]
    mean_tcv = float(np.median(finite_tcv)) if len(finite_tcv) else float("nan")

    mean_rough = float("nan")
    if rough is not None:
        fr = rough[hi_mask & np.isfinite(rough)] if np.any(hi_mask) else rough[np.isfinite(rough)]
        if len(fr):
            mean_rough = float(np.median(fr))

    return FingerTouchFeatures(
        finger_name=finger_name,
        peak_fz_n=peak_fz,
        peak_kpa=peak_kpa,
        contact_area_mm2=peak_area,
        compliance_mm2_per_n=compliance,
        crackle_drops=crackle,
        shear_ratio_mu=shear_mu,
        relax_pct=relax_pct,
        taxel_cv=mean_tcv,
        hysteresis_pct=hysteresis_pct,
        contact_duration_s=contact_duration_s,
        rise_time_s=rise_time_s,
        spatial_roughness=mean_rough,
        mean_fx_n=float(np.nanmean(fx)),
        mean_fy_n=float(np.nanmean(fy)),
        springback_pct=springback_pct,
        std_compliance_mm2_per_n=std_compliance,
        std_kpa=std_kpa,
        early_compliance_mm2_per_n=early_compliance,
    )


def classify_column_state(feat: FingerTouchFeatures, *, is_dough: bool = False) -> str:
    """Force-invariant Bakery & Dough Functional Test (Press/Pinch & Bounce-Back) classification.

    Uses AACC standardized-load compliance (``0.6–2.5 N`` loading window) + Yuan Stage-1 initial
    loading yield + viscoelastic bounce-back so pressing soft fresh dough firmly (4–4.5 N) never
    aliases as stale/hard while 2-day-old rock-hard stale bread still rejects 100%.
    """
    sb = feat.springback_pct
    if math.isnan(sb) and not math.isnan(feat.hysteresis_pct):
        sb = float(np.clip(100.0 - feat.hysteresis_pct, 0.0, 100.0))

    eff_comp = (
        feat.std_compliance_mm2_per_n
        if math.isfinite(feat.std_compliance_mm2_per_n)
        else feat.compliance_mm2_per_n
    )
    eff_kpa = feat.std_kpa if math.isfinite(feat.std_kpa) else feat.peak_kpa
    early_comp = feat.early_compliance_mm2_per_n

    if not math.isnan(feat.taxel_cv) and feat.taxel_cv >= 1.15:
        return "hollow_void"
    if eff_comp >= 145.0 and feat.peak_fz_n < 1.1:
        return "hollow_void"
    if (
        (not math.isnan(feat.relax_pct) and feat.relax_pct >= (32.0 if is_dough else 28.0))
        or (not math.isnan(sb) and sb < 48.0 and feat.crackle_drops < 1.0 and feat.peak_kpa < 1200.0)
    ):
        return "underbaked_gummy"

    if is_dough:
        # Baker's Poke Proofing Test for raw/rested dough (no baked crust):
        # Soft conforming dough across all 4 fingertips (including Thumb-Tip low-pressure dome pads)
        # stays below 1,600 kPa; only genuinely brick-hard/unhydrated dense dough trips stiffness.
        if feat.peak_kpa >= 1600.0 or (math.isfinite(eff_kpa) and eff_kpa >= 750.0 and eff_comp < 12.0):
            return "stale_hard"
        return "fresh_soft"

    # Baked bread rules: extreme point-contact pressure (2-day-old rock-hard bread reads 1,680–6,820 kPa)
    if feat.peak_kpa >= 1200.0:
        return "stale_hard"
    # Low-pressure softness invariant: genuinely soft wide-pad presses (e.g. Thumb-Tip <= 450 kPa)
    soft_pressure = (feat.peak_kpa <= 450.0 and math.isfinite(eff_kpa) and eff_kpa <= 350.0 and eff_comp >= 12.0)
    if not soft_pressure:
        if math.isfinite(early_comp) and early_comp < 26.0:
            return "stale_hard"
        if eff_comp < 15.0 or (math.isfinite(eff_kpa) and eff_kpa >= 550.0 and eff_comp < 20.0):
            return "stale_hard"
        if feat.crackle_drops < 1.0 and eff_comp < 18.0 and feat.peak_fz_n >= 2.2:
            return "stale_hard"
    if feat.crackle_drops >= 1.0:
        return "fresh_crispy"
    return "fresh_soft"


def load_profiles(path: Optional[Path]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    profiles = {k: dict(v) for k, v in DEFAULT_BREAD_PROFILES.items()}
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for label, feats in raw.items():
            if isinstance(feats, dict) and feats:
                profiles[label] = {fk: (float(val[0]), max(float(val[1]), 1e-3)) for fk, val in feats.items()}
    return profiles


def save_calibrated_profile(
    path: Path,
    label: str,
    observations: Sequence[FingerTouchFeatures],
) -> Dict[str, Tuple[float, float]]:
    existing: Dict[str, Dict[str, List[float]]] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    keys = ("compliance_mm2_per_n", "crackle_drops", "shear_ratio_mu", "hysteresis_pct")
    proto: Dict[str, List[float]] = {}
    for k in keys:
        vals = np.array([getattr(o, k) for o in observations if math.isfinite(getattr(o, k))], dtype=float)
        if len(vals):
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            sd = max(mad if mad > 0 else float(np.std(vals)), GATE_MIN_STD[k])
            proto[k] = [round(med, 4), round(sd, 4)]
    existing[label] = proto
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return {k: (v[0], v[1]) for k, v in proto.items()}


def finger_anatomical_offsets(n_fingers: int, pinch: bool = False) -> List[Tuple[float, float]]:
    if n_fingers == 1:
        return [(0.0, 0.0)]
    if n_fingers == 2:
        return [(0.0, -16.0), (0.0, 14.0)] if pinch else [(-13.0, 0.0), (13.0, 0.0)]
    if n_fingers == 3:
        return [(-22.0, 4.0), (0.0, 6.0), (22.0, 4.0)]
    base = [
        (0.0, -18.0),    # Thumb (opposing side/wall)
        (-22.0, 12.0),   # Index
        (0.0, 14.0),     # Middle
        (22.0, 12.0),    # Ring
    ]
    while len(base) < n_fingers:
        base.append((22.0 + 18.0 * (len(base) - 3), 10.0))
    return base[:n_fingers]


@dataclass
class ColumnCarvingBreadMap:
    """2-Stage 3D Column-Carving Bread Voxel Map (Stage-1 BreadGate + Stage-2 Voxel QA)."""

    length_mm: float = 180.0
    width_mm: float = 65.0
    height_mm: float = 42.0
    voxel_mm: float = 5.0
    footprint_radius_mm: float = 11.0
    profiles: Dict[str, Dict[str, Tuple[float, float]]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_BREAD_PROFILES.items()}
    )
    bread_gate: BreadGate = field(default_factory=BreadGate)

    columns: List[VoxelColumn] = field(init=False)
    grasp_count: int = field(default=0, init=False)
    rejected_touches: int = field(default=0, init=False)
    cursor_x_mm: float = field(default=30.0, init=False)
    touch_history: List[FingerTouchFeatures] = field(default_factory=list, init=False)
    last_gate: Optional[BreadGateResult] = field(default=None, init=False)
    shape_kind: str = field(default="elongated", init=False)
    shape_from_vision: bool = field(default=False, init=False)
    product_label: str = field(default="", init=False)
    unexplored_rgb: Tuple[int, int, int] = field(default=(82, 74, 66), init=False)
    tpa_springiness_pct: float = field(default=float("nan"), init=False)
    _last_bite: Optional[Tuple[float, float, float, float, float]] = field(default=None, init=False)
    _log_posteriors: Dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.columns = []
        nx = max(1, int(round(self.length_mm / self.voxel_mm)))
        ny = max(1, int(round(self.width_mm / self.voxel_mm)))
        half_l = self.length_mm / 2.0
        half_w = self.width_mm / 2.0
        for ix in range(nx):
            x = (ix + 0.5) * self.voxel_mm
            u = (x - half_l) / max(half_l, 1e-6)
            for iy in range(ny):
                y = (iy + 0.5) * self.voxel_mm - half_w
                v = y / max(half_w, 1e-6)
                r2 = (abs(u) ** 2.6) + (v ** 2)
                if r2 > 1.02:
                    continue
                arch = max(0.30, math.sqrt(max(0.0, 1.0 - 0.85 * min(1.0, r2))))
                nom_h = self.height_mm * arch
                self.columns.append(
                    VoxelColumn(
                        ix=ix,
                        iy=iy,
                        x_mm=x,
                        y_mm=y,
                        nominal_height_mm=nom_h,
                        carved_height_mm=nom_h,
                    )
                )
        self.grasp_count = 0
        self.rejected_touches = 0
        self.cursor_x_mm = self.length_mm * 0.25
        self.touch_history = []
        self.last_gate = None
        self.shape_kind = "elongated"
        self.shape_from_vision = False
        self.unexplored_rgb = STATE_COLORS["unexplored"]
        self.tpa_springiness_pct = float("nan")
        self._last_bite = None
        self._log_posteriors = {name: 0.0 for name in self.profiles}

    def set_shape_from_vision(
        self,
        silhouette_mask: np.ndarray,
        *,
        length_mm: float,
        width_mm: float,
        height_mm: float,
        shape_kind: str = "elongated",
        crust_rgb: Optional[Tuple[int, int, int]] = None,
        texture_rgb: Optional[np.ndarray] = None,
    ) -> int:
        """Rebuild the 3D column grid to match the real bread's silhouette, size, and crust tone.

        Preserves existing carved tactile states if the user already started mapping; otherwise
        sculpts a fresh high-resolution 3D bread mesh matching the exact camera contour.
        """
        l_mm = float(np.clip(length_mm, 35.0, 320.0))
        w_mm = float(np.clip(width_mm, 25.0, 220.0))
        h_mm = float(np.clip(height_mm, 12.0, 110.0))

        # Adaptive voxel pitch keeps ~28 columns along the longest axis for crisp detail at ANY bread size
        vox = float(np.clip(max(l_mm, w_mm) / 28.0, 2.2, 6.5))
        nx = max(8, int(round(l_mm / vox)))
        ny = max(6, int(round(w_mm / vox)))

        # Downsample binary silhouette mask to (ny, nx)
        mask_bin = (np.asarray(silhouette_mask) > 0).astype(np.uint8)
        try:
            import cv2

            grid_mask = cv2.resize(mask_bin * 255, (nx, ny), interpolation=cv2.INTER_AREA) > 96
            # Distance from real bread contour edge -> realistic 3D dome/slice elevation!
            dt = cv2.distanceTransform(grid_mask.astype(np.uint8), cv2.DIST_L2, 3)
            dt_max = float(dt.max())
            dist_norm = (dt / dt_max) if dt_max > 1e-6 else np.ones((ny, nx), dtype=float)
        except ImportError:
            # Pure-NumPy fallback resize + radial distance
            ys = np.linspace(0, mask_bin.shape[0] - 1, ny).astype(int)
            xs = np.linspace(0, mask_bin.shape[1] - 1, nx).astype(int)
            grid_mask = mask_bin[np.ix_(ys, xs)] > 0
            yy, xx = np.mgrid[0:ny, 0:nx]
            yn = (yy + 0.5) / ny * 2.0 - 1.0
            xn = (xx + 0.5) / nx * 2.0 - 1.0
            dist_norm = np.clip(1.0 - np.hypot(xn, yn), 0.0, 1.0)

        # Ensure we never create an empty grid
        if int(np.count_nonzero(grid_mask)) < max(8, int(0.10 * nx * ny)):
            yy, xx = np.mgrid[0:ny, 0:nx]
            yn = (yy + 0.5) / ny * 2.0 - 1.0
            xn = (xx + 0.5) / nx * 2.0 - 1.0
            grid_mask = (xn * xn + yn * yn) <= 0.92
            dist_norm = np.clip(1.0 - np.hypot(xn, yn), 0.0, 1.0)

        self.length_mm = l_mm
        self.width_mm = w_mm
        self.height_mm = h_mm
        self.voxel_mm = vox
        self.footprint_radius_mm = float(np.clip(min(l_mm, w_mm) * 0.23, 6.0, 15.0))
        self.shape_kind = shape_kind
        self.shape_from_vision = True
        if crust_rgb is not None:
            # Tasteful warm crust base tone (slightly muted so bright QA state colors POP)
            r, g, b = crust_rgb
            self.unexplored_rgb = (
                int(np.clip(0.55 * r + 0.45 * 92, 45, 195)),
                int(np.clip(0.55 * g + 0.45 * 74, 38, 168)),
                int(np.clip(0.55 * b + 0.45 * 52, 28, 135)),
            )

        tex_grid: Optional[np.ndarray] = None
        if texture_rgb is not None and texture_rgb.ndim == 3 and texture_rgb.shape[2] == 3:
            try:
                import cv2

                tex_grid = cv2.resize(texture_rgb, (nx, ny), interpolation=cv2.INTER_AREA)
            except ImportError:
                ys = np.linspace(0, texture_rgb.shape[0] - 1, ny).astype(int)
                xs = np.linspace(0, texture_rgb.shape[1] - 1, nx).astype(int)
                tex_grid = texture_rgb[np.ix_(ys, xs)]

        half_w = w_mm / 2.0
        new_cols: List[VoxelColumn] = []
        for ix in range(nx):
            x = (ix + 0.5) * vox
            for iy in range(ny):
                if not grid_mask[iy, ix]:
                    continue
                # Camera top (iy=0) -> +y (back), camera bottom (iy=ny-1) -> -y (front)
                y = half_w - (iy + 0.5) * vox
                d = float(np.clip(dist_norm[iy, ix], 0.0, 1.0))
                if shape_kind == "slice":
                    # Flat-topped sliced bread crumb with slight crust bevel at rim
                    profile = 0.80 + 0.20 * math.sqrt(d)
                elif shape_kind == "rectangular":
                    profile = 0.70 + 0.30 * (d ** 0.35)
                else:
                    # Domed bakery arch (baguette, roll, croissant, boule)
                    profile = 0.36 + 0.64 * (d ** 0.45)
                nom_h = max(6.0, h_mm * profile)
                col_tex = (
                    (int(tex_grid[iy, ix, 0]), int(tex_grid[iy, ix, 1]), int(tex_grid[iy, ix, 2]))
                    if tex_grid is not None
                    else None
                )
                new_cols.append(
                    VoxelColumn(
                        ix=ix,
                        iy=iy,
                        x_mm=x,
                        y_mm=y,
                        nominal_height_mm=nom_h,
                        carved_height_mm=nom_h,
                        tex_rgb=col_tex,
                    )
                )

        self.columns = new_cols
        self.cursor_x_mm = l_mm * 0.5
        return len(self.columns)

    def _carve_patch(self, cx_mm: float, cy_mm: float, feat: FingerTouchFeatures) -> int:
        is_dough = "dough" in self.product_label.lower()
        state = classify_column_state(feat, is_dough=is_dough)
        eff_comp = (
            feat.std_compliance_mm2_per_n
            if math.isfinite(feat.std_compliance_mm2_per_n)
            else feat.compliance_mm2_per_n
        )
        indent_frac = float(np.clip(eff_comp / 180.0, 0.05, 0.58))
        if state == "hollow_void":
            indent_frac = max(indent_frac, 0.52)
        elif state == "stale_hard":
            indent_frac = min(indent_frac, 0.14)

        r2_max = self.footprint_radius_mm ** 2
        # Touch-GS / GPIS Gaussian RBF neighborhood spreads continuous confidence & stiffness smoothly
        sigma = max(self.footprint_radius_mm * 1.45, 20.0)
        r_inf2 = (max(self.footprint_radius_mm * 3.2, 42.0)) ** 2
        inv_2sig2 = 0.5 / (sigma * sigma)
        carved = 0
        for col in self.columns:
            dx = col.x_mm - cx_mm
            dy = col.y_mm - cy_mm
            d2 = dx * dx + dy * dy
            if d2 <= r2_max:
                falloff = math.cos(0.5 * math.pi * math.sqrt(d2) / self.footprint_radius_mm)
                col.carved_height_mm = max(6.0, col.nominal_height_mm * (1.0 - indent_frac * (0.45 + 0.55 * falloff)))
                col.state = state
                col.updates += 1
                col.confidence = 1.0
                col.inferred_state = state
                col.inferred_weight += 1.0
                col.inferred_compliance = eff_comp
                col.peak_fz_n = feat.peak_fz_n
                col.peak_kpa = feat.peak_kpa
                col.compliance_mm2_per_n = eff_comp
                col.crackle_drops = feat.crackle_drops
                col.shear_ratio_mu = feat.shear_ratio_mu
                col.taxel_cv = feat.taxel_cv
                col.last_finger = feat.finger_name
                carved += 1
            elif d2 <= r_inf2:
                w = math.exp(-d2 * inv_2sig2)
                if w >= 0.08:
                    col.confidence = max(col.confidence, min(0.92, w))
                    if col.updates == 0:
                        if col.inferred_weight <= 1e-6 or not math.isfinite(col.inferred_compliance):
                            col.inferred_compliance = eff_comp
                            col.inferred_state = state
                        else:
                            tot_w = col.inferred_weight + w
                            col.inferred_compliance = (
                                col.inferred_compliance * col.inferred_weight + eff_comp * w
                            ) / tot_w
                            if w >= col.inferred_weight * 0.55:
                                col.inferred_state = state
                        col.inferred_weight += w
        return carved

    def _update_bayesian_posteriors(self, feat: FingerTouchFeatures) -> None:
        obs = feat.to_dict()
        for bread_name, proto in self.profiles.items():
            ll = 0.0
            for k, (mu, sd) in proto.items():
                val = obs.get(k, float("nan"))
                if not math.isfinite(val):
                    continue
                z = (val - mu) / max(sd, 1e-3)
                ll += -0.5 * min(z * z, 9.0) - math.log(max(sd, 1e-3))
            self._log_posteriors[bread_name] = self._log_posteriors.get(bread_name, 0.0) + ll * 0.65

    def record_grasp(
        self,
        finger_features: Sequence[FingerTouchFeatures],
        *,
        all_finger_names: Sequence[str],
        pinch: bool = False,
        advance_step_mm: Optional[float] = None,
        override_xy_mm: Optional[Tuple[float, float]] = None,
        finger_xy_mm: Optional[Dict[str, Tuple[float, float]]] = None,
        vision_confirmed_bread: bool = False,
    ) -> Dict[str, object]:
        if not finger_features:
            return self.summary()

        gate_res = self.bread_gate.evaluate(finger_features)
        # When Gemini Vision + ROI/ArUco contact confirmed a real touch ON the bread, accept any
        # firm press/pinch (>= 100 ms @ >= 0.45 N, OR crisp firm press >= 75 ms @ >= 1.20 N)
        # so real bread QA grades accurately while still rejecting tiny micro-glitches.
        if vision_confirmed_bread and not gate_res.is_bread:
            max_dur = max(
                (f.contact_duration_s for f in finger_features if math.isfinite(f.contact_duration_s)),
                default=0.3,
            )
            max_fz = max((f.peak_fz_n for f in finger_features), default=0.0)
            if (max_dur >= 0.10 and max_fz >= 0.45) or (max_dur >= 0.075 and max_fz >= 1.20):
                gate_res = BreadGateResult(
                    True, max(0.88, gate_res.bread_prob), "Bread (Vision + Paxini)",
                    f"Vision confirmed bread + Paxini measured press ({max_fz:.2f} N, {max_dur * 1000:.0f} ms)",
                    d_bread=gate_res.d_bread, d_nonbread=gate_res.d_nonbread, calibrated=gate_res.calibrated,
                )
            else:
                gate_res = BreadGateResult(
                    False, 0.10, "Light Brush / Glitch — Press Firmly",
                    f"Too light/brief ({max_fz:.2f} N, {max_dur * 1000:.0f} ms) — press & release bread firmly",
                    d_bread=gate_res.d_bread, d_nonbread=gate_res.d_nonbread, calibrated=gate_res.calibrated,
                )

        self.last_gate = gate_res
        if not gate_res.is_bread:
            self.rejected_touches += 1
            out = self.summary()
            out["last_carved_cols"] = 0
            return out

        offsets = finger_anatomical_offsets(len(all_finger_names), pinch=pinch)
        # Scale finger spread down gracefully on small slices/rolls so contacts land inside the silhouette
        spread_scale = float(np.clip(min(self.length_mm, self.width_mm) / 65.0, 0.35, 1.0)) if (override_xy_mm is not None or finger_xy_mm) else 1.0
        offset_map = {n: (dx * spread_scale, dy * spread_scale) for n, (dx, dy) in zip(all_finger_names, offsets)}

        if override_xy_mm is not None:
            x_center = float(np.clip(override_xy_mm[0], 4.0, self.length_mm - 4.0))
            y_shift = float(np.clip(override_xy_mm[1], -self.width_mm * 0.46, self.width_mm * 0.46))
            self.cursor_x_mm = x_center
        elif finger_xy_mm:
            xs = [float(np.clip(p[0], 4.0, self.length_mm - 4.0)) for p in finger_xy_mm.values()]
            ys = [float(np.clip(p[1], -self.width_mm * 0.46, self.width_mm * 0.46)) for p in finger_xy_mm.values()]
            x_center = float(np.mean(xs))
            y_shift = float(np.mean(ys))
            self.cursor_x_mm = x_center
        else:
            x_center = self.cursor_x_mm
            y_shift = 0.0

        carved_cols = 0
        # Only carve with fingers that actually carried load (>= 35% of primary finger Fz),
        # so a lightly grazing secondary fingertip never corrupts the QA state!
        max_fz = max((f.peak_fz_n for f in finger_features), default=0.0)
        load_feats = [f for f in finger_features if f.peak_fz_n >= max(0.20, 0.35 * max_fz)] or list(finger_features)
        for feat in load_feats:
            if finger_xy_mm and feat.finger_name in finger_xy_mm:
                fx_mm, fy_mm = finger_xy_mm[feat.finger_name]
                px = float(np.clip(fx_mm, 4.0, self.length_mm - 4.0))
                py = float(np.clip(fy_mm, -self.width_mm * 0.46, self.width_mm * 0.46))
            else:
                dx, dy = offset_map.get(feat.finger_name, (0.0, 0.0))
                px, py = x_center + dx, y_shift + dy
            carved_cols += self._carve_patch(px, py, feat)
            self.touch_history.append(feat)
            self._update_bayesian_posteriors(feat)

        # True Industrial Double-Bite TPA Springiness: if two presses hit the same zone within 8 s,
        # measure how strongly Bite #2 recovers compared to Bite #1!
        import time as _t

        now_t = _t.monotonic()
        primary = max(load_feats, key=lambda x: x.peak_fz_n)
        if self._last_bite is not None:
            lx, ly, lt, l_fz, l_area = self._last_bite
            if (now_t - lt) <= 8.0 and math.hypot(x_center - lx, y_shift - ly) <= max(28.0, self.footprint_radius_mm * 2.2):
                area_rec = min(1.15, primary.contact_area_mm2 / max(l_area, 10.0))
                fz_rec = min(1.15, primary.peak_fz_n / max(l_fz, 0.25))
                sb2 = primary.springback_pct if math.isfinite(primary.springback_pct) else 85.0
                self.tpa_springiness_pct = float(np.clip(100.0 * (0.45 * min(1.0, area_rec) + 0.25 * min(1.0, fz_rec) + 0.30 * (sb2 / 100.0)), 15.0, 100.0))
        self._last_bite = (x_center, y_shift, now_t, primary.peak_fz_n, primary.contact_area_mm2)

        self.grasp_count += 1

        if override_xy_mm is None and not finger_xy_mm:
            step = advance_step_mm if advance_step_mm is not None else (54.0 if len(all_finger_names) >= 3 else 46.0)
            next_x = self.cursor_x_mm + step
            if next_x > self.length_mm - 22.0:
                next_x = 30.0
            self.cursor_x_mm = next_x

        out = self.summary()
        out["last_grasp_x_mm"] = x_center
        out["last_carved_cols"] = carved_cols
        return out

    def glide_step(
        self,
        finger_features: Sequence[FingerTouchFeatures],
        *,
        all_finger_names: Sequence[str],
        dt_s: float,
        pinch: bool = False,
        nominal_speed_mm_s: float = 32.0,
    ) -> Dict[str, object]:
        if not finger_features:
            return self.summary()

        mean_fx = float(np.mean([f.mean_fx_n for f in finger_features]))
        direction = -1.0 if mean_fx > 0.25 else 1.0
        self.cursor_x_mm = float(np.clip(self.cursor_x_mm + direction * nominal_speed_mm_s * dt_s, 18.0, self.length_mm - 18.0))

        offsets = finger_anatomical_offsets(len(all_finger_names), pinch=pinch)
        offset_map = dict(zip(all_finger_names, offsets))
        for feat in finger_features:
            dx, dy = offset_map.get(feat.finger_name, (0.0, 0.0))
            self._carve_patch(self.cursor_x_mm + dx, dy, feat)
            self.touch_history.append(feat)
            self._update_bayesian_posteriors(feat)

        return self.summary()

    def bread_type_probabilities(self) -> Dict[str, float]:
        names = list(self.profiles.keys())
        if not self.touch_history:
            return {n: 1.0 / len(names) for n in names}
        logs = np.array([self._log_posteriors.get(n, 0.0) for n in names], dtype=float)
        logs -= logs.max()
        exps = np.exp(logs)
        probs = exps / max(float(exps.sum()), 1e-12)
        return {n: float(p) for n, p in zip(names, probs)}

    def summary(self) -> Dict[str, object]:
        total = len(self.columns)
        explored = [c for c in self.columns if c.updates > 0]
        coverage_pct = 100.0 * len(explored) / max(1, total)

        probs = self.bread_type_probabilities()
        top_bread, top_prob = max(probs.items(), key=lambda kv: kv[1])

        gate = self.last_gate
        gate_is_bread = gate.is_bread if gate is not None else None
        gate_prob_pct = (gate.bread_prob * 100.0) if gate is not None else 0.0
        gate_category = gate.category if gate is not None else "Waiting"
        gate_reason = gate.reason if gate is not None else "Touch bread (hold >= 0.4 s) for Stage-1 verification"

        if not explored:
            if gate is not None and not gate.is_bread:
                qa_code = "NOT_BREAD"
                qa_label = f"NOT BREAD — {gate.category}"
                qa_action = "Ignored (map untouched) — touch real bread to start QA"
            else:
                qa_code = "WAIT"
                qa_label = "READY — Waiting for confirmed bread touch"
                qa_action = "Squeeze & hold real bread (>= 0.4 s) to pass Stage-1 Bread Gate"
            return {
                "coverage_pct": 0.0,
                "mean_confidence_pct": 0.0,
                "loaf_certified": False,
                "explored_cols": 0,
                "total_cols": total,
                "grasp_count": self.grasp_count,
                "rejected_touches": self.rejected_touches,
                "cursor_x_mm": self.cursor_x_mm,
                "gate_is_bread": gate_is_bread,
                "gate_prob_pct": gate_prob_pct,
                "gate_category": gate_category,
                "gate_reason": gate_reason,
                "gate_calibrated": self.bread_gate.is_calibrated,
                "bread_type": "Not Bread / Unconfirmed",
                "bread_confidence_pct": 0.0,
                "bread_probs": probs,
                "qa_code": qa_code,
                "qa_label": qa_label,
                "qa_action": qa_action,
                "defect_zone": "None",
                "spatial_cv": float("nan"),
                "mean_crackle": float("nan"),
                "mean_compliance": float("nan"),
                "mean_springback_pct": float("nan"),
                "mean_shear_mu": float("nan"),
                "crust_surface": "—",
                "tpa_springiness_pct": float("nan"),
                "freshness_score": float("nan"),
                "est_bake_age": "Waiting for first press",
            }

        counts: Dict[str, int] = {}
        for c in explored:
            counts[c.state] = counts.get(c.state, 0) + 1
        n_exp = len(explored)

        mean_confidence_pct = float(100.0 * np.mean([c.confidence for c in self.columns])) if total > 0 else 0.0
        loaf_certified = bool(
            (mean_confidence_pct >= 72.0)
            or (self.grasp_count >= 3 and mean_confidence_pct >= 50.0)
        )

        comps = np.array([c.compliance_mm2_per_n for c in explored], dtype=float)
        spatial_cv = float(np.nanstd(comps) / np.nanmean(comps)) if np.nanmean(comps) > 1.0 else float("nan")
        mean_crackle = float(np.nanmean([c.crackle_drops for c in explored]))
        mean_comp = float(np.nanmean(comps))
        shears = [f.shear_ratio_mu for f in self.touch_history if math.isfinite(f.shear_ratio_mu)]
        mean_shear_mu = float(np.mean(shears)) if shears else float("nan")
        crust_surface = str(classify_crust_shear(mean_shear_mu)["label"])

        def _zone_text(state_name: str) -> str:
            xs = [c.x_mm for c in explored if c.state == state_name]
            if not xs:
                return "None"
            xm = float(np.mean(xs))
            zone = "Left End" if xm < self.length_mm / 3 else ("Center" if xm < 2 * self.length_mm / 3 else "Right End")
            return f"{zone} (x ≈ {xm:.0f} mm)"

        void_frac = counts.get("hollow_void", 0) / n_exp
        gummy_frac = counts.get("underbaked_gummy", 0) / n_exp
        stale_frac = counts.get("stale_hard", 0) / n_exp
        is_dough = "dough" in self.product_label.lower()

        if void_frac >= 0.22:
            qa_code = "WARN"
            defect_zone = _zone_text("hollow_void")
            if is_dough:
                qa_label = "WARN — Uneven Proofing / Gas Pocket"
                qa_action = f"Inconsistent dough density at {defect_zone} — check mixing / folding"
            else:
                qa_label = "WARN — Internal Hollow / Uneven Crumb"
                qa_action = f"Check proofer/mixer — localized softness/void at {defect_zone}"
        elif stale_frac >= 0.25:
            qa_code = "REJECT"
            defect_zone = _zone_text("stale_hard")
            if is_dough:
                qa_label = "REJECT — Dense / Under-Proofed Dough"
                qa_action = f"Dough too tight/stiff at {defect_zone} — extend bulk rest or check hydration"
            else:
                qa_label = "REJECT — Stale / Hard Crust"
                qa_action = f"Refused to compress — shelf-life risk at {defect_zone}"
        elif gummy_frac >= 0.30:
            qa_code = "ALERT"
            defect_zone = _zone_text("underbaked_gummy")
            if is_dough:
                qa_label = "ALERT — Over-Proofed / Weak Gluten"
                qa_action = f"Poke stayed indented (low bounce-back) at {defect_zone} — bake immediately"
            else:
                qa_label = "ALERT — Poor Bounce-Back / Gummy Crumb"
                qa_action = f"Crumb stayed squished — check bake time at {defect_zone}"
        elif not math.isnan(spatial_cv) and spatial_cv >= 0.58 and self.grasp_count >= 3:
            qa_code = "WARN"
            defect_zone = "Across loaf (high spatial variance)"
            if is_dough:
                qa_label = "WARN — Uneven Proofing / Gas Pocket"
                qa_action = f"Check mixing / fermentation — uneven dough softness ({defect_zone})"
            else:
                qa_label = "WARN — Internal Hollow / Uneven Crumb"
                qa_action = f"Check proofer/mixer — localized softness/void at {defect_zone}"
        else:
            qa_code = "PASS"
            defect_zone = "None"
            if is_dough:
                qa_label = "PASS — Optimal Proofed Dough (Elastic Spring-Back)"
                qa_action = "Optimal gluten elasticity & bounce-back — ready to shape / bake"
            else:
                qa_label = "PASS — Fresh Press & Bounce-Back"
                qa_action = "Release batch — uniform elastic spring-back verified"

        sbs = [
            (f.springback_pct if math.isfinite(f.springback_pct) else (100.0 - f.hysteresis_pct))
            for f in self.touch_history
            if math.isfinite(f.springback_pct) or math.isfinite(f.hysteresis_pct)
        ]
        mean_springback = float(np.mean(sbs)) if sbs else float("nan")

        # Industrial Freshness Score (0..100) fusing AACC 74-09 Firmness/Yield, TPA Bounce-Back,
        # Crumb Homogeneity, and Crust Fracturability
        sb_score = float(np.clip(mean_springback, 0.0, 100.0)) if math.isfinite(mean_springback) else 75.0
        if 18.0 <= mean_comp <= 120.0:
            yield_score = 100.0
        elif mean_comp < 18.0:
            yield_score = float(np.clip(100.0 * (mean_comp / 18.0), 10.0, 100.0))
        else:
            yield_score = float(np.clip(100.0 - (mean_comp - 120.0) * 0.7, 30.0, 100.0))
        tcvs = [f.taxel_cv for f in self.touch_history if math.isfinite(f.taxel_cv)]
        mean_tcv = float(np.mean(tcvs)) if tcvs else 0.25
        unif_score = float(np.clip(100.0 * (1.0 - max(0.0, mean_tcv - 0.15) / 1.15), 20.0, 100.0))
        crisp_bonus = 100.0 if (mean_crackle >= 0.5 or sb_score >= 78.0) else 70.0
        freshness_score = float(
            np.clip(0.45 * sb_score + 0.30 * yield_score + 0.15 * unif_score + 0.10 * crisp_bonus, 5.0, 100.0)
        )
        if qa_code == "REJECT":
            freshness_score = min(freshness_score, 42.0)
        elif qa_code == "ALERT":
            freshness_score = min(freshness_score, 54.0)
        elif qa_code == "WARN":
            freshness_score = min(freshness_score, 68.0)

        if is_dough:
            if freshness_score >= 80.0:
                est_bake_age = "Active Proofing · Optimal Gluten Bounce (Ready to Bake)"
            elif freshness_score >= 62.0:
                est_bake_age = "Developing Dough · Continue Bulk Rest"
            elif qa_code == "ALERT":
                est_bake_age = "Over-Proofed · Weak Gluten Recovery"
            else:
                est_bake_age = "Under-Proofed / Tight Dough (Check Hydration)"
        elif freshness_score >= 82.0:
            est_bake_age = "~1–6 h (Fresh Baked · Peak Shelf-Life)"
        elif freshness_score >= 66.0:
            est_bake_age = "~8–18 h (Day-Fresh · Retail Ready)"
        elif freshness_score >= 46.0:
            est_bake_age = "~24–36 h (Aging · Check Batch)"
        else:
            est_bake_age = "> 48 h / Bake Defect (Hold Lot)"

        return {
            "coverage_pct": coverage_pct,
            "mean_confidence_pct": mean_confidence_pct,
            "loaf_certified": loaf_certified,
            "explored_cols": n_exp,
            "total_cols": total,
            "grasp_count": self.grasp_count,
            "rejected_touches": self.rejected_touches,
            "cursor_x_mm": self.cursor_x_mm,
            "gate_is_bread": gate_is_bread,
            "gate_prob_pct": gate_prob_pct,
            "gate_category": gate_category,
            "gate_reason": gate_reason,
            "gate_calibrated": self.bread_gate.is_calibrated,
            "bread_type": top_bread,
            "bread_confidence_pct": top_prob * 100.0,
            "bread_probs": probs,
            "qa_code": qa_code,
            "qa_label": qa_label,
            "qa_action": qa_action,
            "defect_zone": defect_zone,
            "spatial_cv": spatial_cv,
            "mean_crackle": mean_crackle,
            "mean_compliance": mean_comp,
            "mean_springback_pct": mean_springback,
            "mean_shear_mu": mean_shear_mu,
            "crust_surface": crust_surface,
            "tpa_springiness_pct": self.tpa_springiness_pct,
            "freshness_score": freshness_score,
            "est_bake_age": est_bake_age,
        }

    def next_uncertain_target_uv(self) -> Optional[Tuple[str, float, float, float]]:
        """Return the highest-uncertainty interior bread spot ``(zone_name, u, v, uncertainty_pct)``.

        Inspired by Touch-GS (arXiv:2403.09875): guides the operator directly to the least-known
        crumb region farthest from prior touches so an entire loaf certifies in 3 touches (~4 s).
        """
        if not self.columns:
            return None
        mean_conf = float(np.mean([c.confidence for c in self.columns]))
        if mean_conf >= 0.72 or (self.grasp_count >= 3 and mean_conf >= 0.50):
            return None

        probed_xy = [(c.x_mm, c.y_mm) for c in self.columns if c.updates > 0]
        diag = max(math.hypot(self.length_mm, self.width_mm), 1.0)

        best_col: Optional[VoxelColumn] = None
        best_score = -1.0
        half_w = max(self.width_mm * 0.5, 1.0)
        for c in self.columns:
            u = float(c.x_mm / max(self.length_mm, 1.0))
            v = float(0.5 - c.y_mm / max(self.width_mm, 1.0))
            # Prefer interior loaf body away from extreme edges
            edge_dist = min(u, 1.0 - u, v, 1.0 - v)
            interior_bonus = 0.28 if edge_dist >= 0.18 else (0.10 * edge_dist / 0.18)
            crest_bonus = 0.08 * (1.0 - min(1.0, abs(c.y_mm) / half_w))
            # Max-min spatial exploration bonus: jump farthest from existing touches!
            if probed_xy:
                min_d = min(math.hypot(c.x_mm - px, c.y_mm - py) for px, py in probed_xy)
                far_bonus = 0.35 * min(1.0, min_d / (0.65 * diag))
            else:
                # Before first touch, guide to bread center
                far_bonus = 0.20 * (1.0 - abs(u - 0.5))
            score = (1.0 - c.confidence) + interior_bonus + crest_bonus + far_bonus
            if score > best_score:
                best_score = score
                best_col = c

        if best_col is None:
            return None
        u_c = float(np.clip(best_col.x_mm / max(self.length_mm, 1.0), 0.14, 0.86))
        v_c = float(np.clip(0.5 - best_col.y_mm / max(self.width_mm, 1.0), 0.18, 0.82))
        zone = "LEFT" if u_c < 0.36 else ("RIGHT" if u_c > 0.64 else "CENTER")
        uncert_pct = float(np.clip((1.0 - best_col.confidence) * 100.0, 0.0, 100.0))
        return (zone, u_c, v_c, uncert_pct)

    def next_target_zones_uv(self) -> List[Tuple[str, float, float, bool]]:
        """Return 3 loaf inspection zones (`LEFT`, `CENTER`, `RIGHT`) in normalized bread-box (u, v) coords."""
        zones: List[Tuple[str, float, float, bool]] = []
        thirds = (("LEFT", 0.0, self.length_mm / 3.0), ("CENTER", self.length_mm / 3.0, 2.0 * self.length_mm / 3.0), ("RIGHT", 2.0 * self.length_mm / 3.0, self.length_mm + 1.0))
        for name, x_lo, x_hi in thirds:
            z_cols = [c for c in self.columns if x_lo <= c.x_mm < x_hi]
            if not z_cols:
                continue
            u_c = float(np.clip(np.mean([c.x_mm for c in z_cols]) / max(self.length_mm, 1.0), 0.14, 0.86))
            v_c = float(np.clip(0.5 - np.mean([c.y_mm for c in z_cols]) / max(self.width_mm, 1.0), 0.18, 0.82))
            explored = any(c.updates > 0 for c in z_cols)
            zones.append((name, u_c, v_c, explored))
        return zones

    def to_deformable_mesh(
        self,
        *,
        live_contact: Optional[Tuple[float, float, float]] = None,
        live_contacts: Optional[Sequence[Tuple[float, float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a solid, smooth, webcam-textured 3D Bread Digital Twin mesh for `rr.Mesh3D`.

        Args:
            live_contact: Optional single ``(cx_mm, cy_mm, live_fz_n)`` during active squeezing.
            live_contacts: Optional sequence of ``(cx_mm, cy_mm, live_fz_n)`` for simultaneous
                multi-finger (ArUco-tracked) live 91 Hz elastic indentation!

        Returns:
            ``(vertices (V, 3), triangles (T, 3), vertex_colors (V, 3) uint8)``
        """
        if not self.columns:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint32),
                np.zeros((0, 3), dtype=np.uint8),
            )

        contacts: List[Tuple[float, float, float]] = []
        if live_contacts:
            contacts.extend(c for c in live_contacts if c[2] > 0.05)
        elif live_contact is not None and live_contact[2] > 0.05:
            contacts.append(live_contact)

        n = len(self.columns)
        idx_map: Dict[Tuple[int, int], int] = {}
        # Vertices 0..n-1 are the sculpted top surface; n..2n-1 are the matching base rim (z=0)
        verts = np.empty((2 * n, 3), dtype=np.float32)
        cols_rgb = np.empty((2 * n, 3), dtype=np.uint8)

        base_r, base_g, base_b = self.unexplored_rgb
        h_ref = max(1.0, self.height_mm)
        rad = max(self.footprint_radius_mm * 1.45, 10.0)
        inv_2sig2 = 0.5 / ((rad * 0.55) ** 2)

        for i, c in enumerate(self.columns):
            idx_map[(c.ix, c.iy)] = i
            h = float(c.carved_height_mm)
            heat = 0.0

            # Real-time 91 Hz elastic indentation under 1 or more active fingertips!
            if contacts:
                squish_tot = 0.0
                for lx, ly, lfz in contacts:
                    d2 = (c.x_mm - lx) ** 2 + (c.y_mm - ly) ** 2
                    if d2 <= (rad * 2.2) ** 2:
                        g = math.exp(-d2 * inv_2sig2)
                        squish_tot += min(0.42, 0.14 * lfz) * g
                        heat = max(heat, float(np.clip(g * min(1.0, lfz / 1.8), 0.0, 1.0)))
                if squish_tot > 0.0:
                    h = max(4.0, h * (1.0 - min(0.50, squish_tot)))

            verts[i] = (c.x_mm, c.y_mm, h)
            verts[n + i] = (c.x_mm, c.y_mm, 0.0)

            # Base color: real webcam bread pixel RGB if available, else shaded crust tone
            if c.tex_rgb is not None:
                tr, tg, tb = c.tex_rgb
                shade = 0.85 + 0.15 * min(1.0, h / h_ref)
                r, g_c, b = tr * shade, tg * shade, tb * shade
            else:
                shade = 0.78 + 0.22 * min(1.0, h / h_ref)
                r, g_c, b = base_r * shade, base_g * shade, base_b * shade

            # Blend tactile QA heatmap smoothly via GPIS confidence over real bread texture!
            if c.state != "unexplored":
                qr, qg, qb = STATE_COLORS.get(c.state, STATE_COLORS["unexplored"])
                r = 0.38 * r + 0.62 * qr
                g_c = 0.38 * g_c + 0.62 * qg
                b = 0.38 * b + 0.62 * qb
            elif c.inferred_state != "unexplored" and c.confidence >= 0.14:
                qr, qg, qb = STATE_COLORS.get(c.inferred_state, STATE_COLORS["unexplored"])
                alpha = float(np.clip(0.50 * c.confidence, 0.0, 0.50))
                r = (1.0 - alpha) * r + alpha * qr
                g_c = (1.0 - alpha) * g_c + alpha * qg
                b = (1.0 - alpha) * b + alpha * qb

            # Glowing thermal contact wave while actively pressing!
            if heat > 0.04:
                r = (1.0 - heat) * r + heat * 255.0
                g_c = (1.0 - heat) * g_c + heat * (190.0 - 110.0 * heat)
                b = (1.0 - heat) * b + heat * 35.0

            cols_rgb[i] = (int(np.clip(r, 0, 255)), int(np.clip(g_c, 0, 255)), int(np.clip(b, 0, 255)))
            # Slightly toasted darker underside skirt
            cols_rgb[n + i] = (
                int(np.clip(r * 0.62, 20, 255)),
                int(np.clip(g_c * 0.58, 18, 255)),
                int(np.clip(b * 0.52, 14, 255)),
            )

        tris: List[Tuple[int, int, int]] = []
        # 1. Smooth top bread surface triangles
        for (ix, iy), i00 in idx_map.items():
            i10 = idx_map.get((ix + 1, iy))
            i01 = idx_map.get((ix, iy + 1))
            i11 = idx_map.get((ix + 1, iy + 1))
            if i10 is not None and i01 is not None and i11 is not None:
                tris.append((i00, i10, i11))
                tris.append((i00, i11, i01))
            elif i10 is not None and i01 is not None:
                tris.append((i00, i10, i01))
            elif i10 is not None and i11 is not None:
                tris.append((i00, i10, i11))
            elif i01 is not None and i11 is not None:
                tris.append((i00, i11, i01))

        # 2. Solid outer crust wall skirt down to z = 0 along boundary edges
        for (ix, iy), i0 in idx_map.items():
            for dx, dy in ((1, 0), (0, 1)):
                j0 = idx_map.get((ix + dx, iy + dy))
                if j0 is None:
                    continue
                # Check if edge (i0, j0) sits on the outer silhouette boundary
                if dx == 1:
                    side_a = (ix, iy - 1) in idx_map and (ix + 1, iy - 1) in idx_map
                    side_b = (ix, iy + 1) in idx_map and (ix + 1, iy + 1) in idx_map
                else:
                    side_a = (ix - 1, iy) in idx_map and (ix - 1, iy + 1) in idx_map
                    side_b = (ix + 1, iy) in idx_map and (ix + 1, iy + 1) in idx_map
                if not (side_a and side_b):
                    tris.append((i0, j0, n + j0))
                    tris.append((i0, n + j0, n + i0))

        tri_arr = np.asarray(tris, dtype=np.uint32) if tris else np.zeros((0, 3), dtype=np.uint32)
        return verts, tri_arr, cols_rgb

    def to_voxel_boxes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.columns)
        centers = np.empty((n, 3), dtype=float)
        half_sizes = np.empty((n, 3), dtype=float)
        colors = np.empty((n, 3), dtype=np.uint8)
        half_xy = self.voxel_mm * 0.46
        base_r, base_g, base_b = self.unexplored_rgb
        h_ref = max(1.0, self.height_mm)
        for i, c in enumerate(self.columns):
            h = c.carved_height_mm
            centers[i] = (c.x_mm, c.y_mm, h * 0.5)
            half_sizes[i] = (half_xy, half_xy, h * 0.5)
            if c.state == "unexplored":
                # Subtle elevation shading highlights the sculpted 3D crust curvature
                shade = 0.78 + 0.22 * min(1.0, h / h_ref)
                colors[i] = (
                    int(min(255, base_r * shade)),
                    int(min(255, base_g * shade)),
                    int(min(255, base_b * shade)),
                )
            else:
                colors[i] = STATE_COLORS.get(c.state, STATE_COLORS["unexplored"])
        return centers, half_sizes, colors


def baker_root_cause_diagnosis(
    summary: Dict[str, object],
    *,
    visual_ok: Optional[bool] = None,
    browning_index: float = float("nan"),
) -> str:
    """Actionable industrial bakery root-cause diagnosis fusing Vision + Paxini TPA metrics."""
    qa = str(summary.get("qa_code", "WAIT"))
    sb = float(summary.get("mean_springback_pct", float("nan")))
    comp = float(summary.get("mean_compliance", float("nan")))
    crk = float(summary.get("mean_crackle", float("nan")))
    zone = str(summary.get("defect_zone", "None"))
    bi_s = f" (BI={browning_index:.0f})" if math.isfinite(browning_index) else ""

    if qa in ("WAIT", "NOT_BREAD"):
        return "Place bread inside the camera view and press/pinch firmly on the cyan target zones."
    if qa == "REJECT":
        if visual_ok:
            return (
                f"CAMERA BLIND — Crust looks visually fresh{bi_s}, but Paxini measured hard low-yield shell "
                f"({comp:.0f} mm²/N, crackle={crk:.0f}) at {zone}. Likely starch retrogradation / moisture loss — "
                "inspect cooling tunnel RH & packaging seal."
            )
        return (
            f"Hardened stale crust ({comp:.0f} mm²/N) at {zone} — hold lot and verify oven steam / shelf-life timer."
        )
    if qa == "ALERT":
        if visual_ok:
            return (
                f"CAMERA BLIND — Golden exterior{bi_s} masks gummy underbaked crumb "
                f"(Bounce-Back {sb:.0f}% < 48%) at {zone}. Lower oven top heat 10°C and extend dwell 3–4 min."
            )
        return f"Plastic collapse / poor spring-back ({sb:.0f}%) at {zone} — extend bake time or check dough hydration."
    if qa == "WARN":
        return (
            f"Internal void / uneven crumb density detected at {zone} — check dough degassing rollers, "
            "moulder tension, and proofer steam uniformity."
        )
    sb_txt = f"{sb:.0f}%" if math.isfinite(sb) else "high"
    crk_txt = f" + {crk:.1f} crisp crust micro-fractures" if math.isfinite(crk) and crk >= 0.5 else ""
    return (
        f"Optimal gluten spring-back ({sb_txt} bounce-back{crk_txt}) — non-destructive press & bounce-back check passed; "
        "batch cleared for packaging."
    )
