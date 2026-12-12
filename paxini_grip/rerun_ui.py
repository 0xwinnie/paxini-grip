"""100% Rerun industrial Bread QA viewer for Paxini GEN4/GEN3 tactile fingertips.

Usage:
    paxini-grip viewer --calibrate                     # auto-detect port & zero baseline
    paxini-grip viewer --port /dev/cu.usbmodem...      # explicit serial port

Industrial 3-column Rerun Blueprint:
    Left   (24%): Live S1 vs S2 Contact & Texture Table (Resultant N, Peak kPa,
                  Contact Area mm², CoP x/y, Shear N, L/R Delta)
                  + Factory Batch QA Verdict, Actionable Root Cause & Batch Yield Log
    Center (52%): Dual 3D Curved Tactile Fingertip Domes (S1 | S2) with 3D force
                  arrows & teal -> amber -> red pressure colormap
    Right  (24%): Live S1 vs S2 Overlaid Traces:
                  1) Normal Force Fz (N)   — firmness + 91 Hz crust crackle drops
                  2) Shear Force Fxy (N)   — 3-axis crust friction / stickiness
                  3) Contact Area (mm²)    — soft airy wrap vs hard stale crust

Active-only capture (default): pressing one finger updates only that finger's 3D
dome and signals while the untouched finger stays idle/stale. When a press ends,
the stroke is auto-scored into the Factory Batch QA Verdict & Batch Yield Log.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import FINGERTIP_AREA_M2, FORCE_LSB_N
from .features import count_drops, factory_qa_verdict
from .sensor import detect_paxini_port


def _import_rerun():
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError:
        sys.exit(
            "rerun-sdk is not installed. Install it with:\n"
            "    pip install rerun-sdk"
        )
    return rr, rrb


def resolve_surface_coords(
    n_points: int, sensor_part_override: Optional[str] = None
) -> Tuple[np.ndarray, str]:
    """Load 3D curved fingertip dome coordinates as an (N, 3) float array in mm."""
    try:
        from paxini_sdk import sensor_registry

        if sensor_part_override:
            v = sensor_registry.find_by_part_code(sensor_part_override)
            if v is None:
                raise LookupError(
                    f"Unknown sensor part code: {sensor_part_override!r}. "
                    f"Available: {[s.vendor_part_code for s in sensor_registry.list_sensors()]}"
                )
            pts = np.asarray(sensor_registry.load_points(v), dtype=float)
            return pts, f"{v.vendor_part_code} ({v.sensor_model})"

        v = sensor_registry.find_by_point_count(n_points)
        if v is not None:
            pts = np.asarray(sensor_registry.load_points(v), dtype=float)
            return pts, f"{v.vendor_part_code} ({v.sensor_model})"

        v = sensor_registry.find_by_part_code("PXSR-STDDP03E")
        if v is not None:
            pts = np.asarray(sensor_registry.load_points(v), dtype=float)
            return pts, f"{v.vendor_part_code} (3D dome, {n_points} active pts)"
    except ImportError:
        pass

    from .taxels import _taxel_xyz

    pts = _taxel_xyz(4 if n_points == 85 else 3)
    return np.asarray(pts, dtype=float), f"Approx {len(pts)}-pt layout"


def compute_dome_normals(coords: np.ndarray) -> np.ndarray:
    """Unit outward normals from the fingertip dome centroid so 3D force arrows fan radially."""
    center = coords.mean(axis=0)
    # Shift centroid slightly behind the pad face so vectors point outward
    center = np.array([center[0], center[1], coords[:, 2].min() - 4.0])
    vecs = coords - center
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.where(norms > 1e-6, vecs / np.maximum(norms, 1e-6), np.array([0.0, 0.0, 1.0]))


_CAPSULE_CACHE: Optional[Tuple[np.ndarray, np.ndarray]] = None
_CAPSULE_RBF_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def build_paxini_capsule_field(
    rx: float = 8.0,
    rz: float = 6.5,
    body_h: float = 19.0,
    cap_h: float = 8.0,
    n_body_rings: int = 18,
    n_cap_rings: int = 10,
    n_theta: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate the iconic Paxini DP-S2716 (27 x 16 x 13 mm) upright 3D fingertip capsule field.

    Returns ``(positions (M, 3) in mm, unit_outward_normals (M, 3))`` in Y-up, +Z-front coordinates:
      - Hemispherical/ellipsoidal fingertip crown on top (y = +5.5 .. +13.5 mm)
      - Neat horizontal cylindrical rings along the finger pad (y = -13.5 .. +5.5 mm)
    """
    global _CAPSULE_CACHE
    if _CAPSULE_CACHE is not None and rx == 8.0 and rz == 6.5 and body_h == 19.0 and cap_h == 8.0:
        return _CAPSULE_CACHE

    pts: List[Tuple[float, float, float]] = []
    nrms: List[Tuple[float, float, float]] = []

    y_bot = -(body_h + cap_h) * 0.5            # -13.5 mm
    y_eq = y_bot + body_h                      # +5.5 mm

    # 1. Cylindrical body: neat horizontal rings around full 360 deg
    ys = np.linspace(y_bot, y_eq, n_body_rings)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    for y in ys:
        for th in thetas:
            ct, st = math.cos(th), math.sin(th)
            x, z = rx * ct, rz * st
            nx, nz = ct / rx, st / rz
            inv = 1.0 / max(math.hypot(nx, nz), 1e-9)
            pts.append((x, float(y), z))
            nrms.append((nx * inv, 0.0, nz * inv))

    # 2. Rounded fingertip crown dome (ellipsoid rings tapering smoothly to apex)
    phis = np.linspace(0.10 * (math.pi * 0.5), 0.92 * (math.pi * 0.5), n_cap_rings)
    for phi in phis:
        cp, sp = math.cos(phi), math.sin(phi)
        y = y_eq + cap_h * sp
        k = max(6, int(round(n_theta * cp)))
        for th in np.linspace(0.0, 2.0 * math.pi, k, endpoint=False):
            ct, st = math.cos(th), math.sin(th)
            x, z = rx * cp * ct, rz * cp * st
            nx = (cp * ct) / rx
            ny = sp / cap_h
            nz = (cp * st) / rz
            inv = 1.0 / max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-9)
            pts.append((x, y, z))
            nrms.append((nx * inv, ny * inv, nz * inv))

    # Apex micro-dot
    pts.append((0.0, y_eq + cap_h, 0.0))
    nrms.append((0.0, 1.0, 0.0))

    pos_arr = np.asarray(pts, dtype=np.float32)
    nrm_arr = np.asarray(nrms, dtype=np.float32)
    if rx == 8.0 and rz == 6.5 and body_h == 19.0 and cap_h == 8.0:
        _CAPSULE_CACHE = (pos_arr, nrm_arr)
    return pos_arr, nrm_arr


def _capsule_rbf_weights(hw_coords: np.ndarray, sigma_mm: float = 2.7) -> np.ndarray:
    """Precompute fast (M_capsule, N_hw) Gaussian RBF matrix mapping real 85-pt taxels onto the DP-S2716 pad."""
    n_hw = len(hw_coords)
    cache_key = (n_hw, round(float(hw_coords[:, 0].sum() + hw_coords[:, 1].sum()), 3))
    cached = _CAPSULE_RBF_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cap_pos, _ = build_paxini_capsule_field()
    # Map real hardware pad coordinates cleanly onto the upright front contact pad (x in [-6.8, 6.8], y in [-10.5, 10.5])
    xs = hw_coords[:, 0].astype(float)
    ys = hw_coords[:, 1].astype(float)
    x_span = max(float(xs.max() - xs.min()), 1e-3)
    y_span = max(float(ys.max() - ys.min()), 1e-3)
    xn = ((xs - xs.mean()) / (0.5 * x_span)) * 6.8
    yn = ((ys - ys.mean()) / (0.5 * y_span)) * 10.2
    # Project onto front curved face of the 27x16x13 mm capsule
    zn = 6.5 * np.sqrt(np.clip(1.0 - (xn / 8.0) ** 2, 0.05, 1.0))
    hw_mapped = np.column_stack([xn, yn, zn]).astype(np.float32)

    # Pairwise squared distances (M_capsule, N_hw)
    diff = cap_pos[:, None, :] - hw_mapped[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    W = np.exp(-d2 / (2.0 * sigma_mm * sigma_mm))
    # Confine active tactile field to front & side wrap (back wall stays clean dark teal)
    back_mask = cap_pos[:, 2] < -1.5
    W[back_mask, :] = 0.0
    # Normalize rows using max-preserving soft normalization so peaks stay faithful to hardware LSBs
    row_sum = W.sum(axis=1, keepdims=True)
    W = np.where(row_sum > 1e-5, W / np.maximum(row_sum, 1.0), 0.0).astype(np.float32)
    _CAPSULE_RBF_CACHE[cache_key] = W
    return W


def pressure_colors(
    fz_lsb: np.ndarray,
    fz_full: float = 25.0,
    z_coords: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Official Paxini 4-stop ramp: Mint-Teal (0) -> Gold (80 kPa) -> Tangerine (160) -> Coral-Red (250)."""
    n = len(fz_lsb)
    colors = np.empty((n, 3), dtype=np.uint8)
    idle = fz_lsb <= 0.35
    if z_coords is not None and len(z_coords) == n:
        # Volumetric depth shading: bright mint-teal on front pad, subtle deep teal on back wrap
        front_idle = idle & (z_coords >= 0.0)
        back_idle = idle & (z_coords < 0.0)
        colors[front_idle] = (54, 198, 178)
        colors[back_idle] = (24, 76, 76)
    else:
        colors[idle] = (54, 198, 178)

    active = ~idle
    if np.any(active):
        t = np.clip(fz_lsb[active].astype(float) / max(1.0, fz_full), 0.0, 1.0)
        # 4-stop gradient: 0.00 teal (56,214,194) -> 0.42 gold (242,192,86) -> 0.76 orange (244,132,66) -> 1.00 coral (236,78,74)
        r = np.interp(t, [0.0, 0.42, 0.76, 1.0], [56.0, 242.0, 244.0, 236.0])
        g = np.interp(t, [0.0, 0.42, 0.76, 1.0], [214.0, 192.0, 132.0, 78.0])
        b = np.interp(t, [0.0, 0.42, 0.76, 1.0], [194.0, 86.0, 66.0, 74.0])
        colors[active] = np.column_stack([r, g, b]).round().astype(np.uint8)
    return colors


def compute_contact_metrics(
    coords: np.ndarray,
    fx_n: float,
    fy_n: float,
    fz_n: float,
    pts_xyz_lsb: Sequence[Tuple[int, int, int]],
    n_total_taxels: int,
) -> Dict[str, float]:
    """Compute industrial contact metrics (Resultant N, Peak kPa, Area mm², CoP x/y, Shear N)."""
    n = min(len(pts_xyz_lsb), len(coords))
    area_per_taxel_mm2 = (FINGERTIP_AREA_M2 * 1e6) / max(1, n_total_taxels)
    area_per_taxel_m2 = FINGERTIP_AREA_M2 / max(1, n_total_taxels)

    if n <= 0:
        return {
            "resultant_n": float(math.hypot(fx_n, fy_n, fz_n)),
            "fz_n": float(fz_n),
            "shear_n": float(math.hypot(fx_n, fy_n)),
            "peak_kpa": 0.0,
            "area_mm2": 0.0,
            "cop_x": 0.0,
            "cop_y": 0.0,
            "mx_nmm": 0.0,
            "my_nmm": 0.0,
            "mz_nmm": 0.0,
            "active_taxels": 0.0,
        }

    arr = np.asarray(pts_xyz_lsb[:n], dtype=float)
    fz_tax_n = np.clip(arr[:, 2], 0.0, None) * FORCE_LSB_N
    fx_tax_n = arr[:, 0] * FORCE_LSB_N
    fy_tax_n = arr[:, 1] * FORCE_LSB_N
    active_mask = fz_tax_n > 0.0
    n_active = int(active_mask.sum())
    area_mm2 = n_active * area_per_taxel_mm2
    peak_kpa = float((fz_tax_n.max() / area_per_taxel_m2) / 1000.0) if n_active else 0.0

    tot = float(fz_tax_n.sum())
    if tot > 1e-6:
        w = fz_tax_n / tot
        cop = (coords[:n, :2] * w[:, None]).sum(axis=0)
        cop_x, cop_y = float(cop[0]), float(cop[1])
    else:
        cop_x, cop_y = 0.0, 0.0

    # 3-axis tactile moments Mx, My, Mz (N*mm) via r x F about pad center
    r_rel = coords[:n] - coords[:n].mean(axis=0)
    f_vec = np.column_stack([fx_tax_n, fy_tax_n, fz_tax_n])
    moments = np.cross(r_rel, f_vec).sum(axis=0)

    return {
        "resultant_n": float(math.hypot(fx_n, fy_n, fz_n)),
        "fz_n": float(fz_n),
        "shear_n": float(math.hypot(fx_n, fy_n)),
        "peak_kpa": peak_kpa,
        "area_mm2": area_mm2,
        "cop_x": cop_x,
        "cop_y": cop_y,
        "mx_nmm": float(moments[0]),
        "my_nmm": float(moments[1]),
        "mz_nmm": float(moments[2]),
        "active_taxels": float(n_active),
    }


def build_blueprint(finger_specs: List[Tuple[str, str]]):
    """3-column industrial QA layout: Contact+Verdict | Dual 3D Domes | Overlaid Fz/Fxy/Area."""
    _, rrb = _import_rerun()

    left_col = rrb.Vertical(
        rrb.TextDocumentView(origin="qa/contact", name="Contact & Texture Metrics"),
        rrb.TextDocumentView(origin="qa/verdict", name="Factory Batch QA Verdict"),
        row_shares=[0.40, 0.60],
    )

    center_domes = rrb.Horizontal(
        *[
            rrb.Spatial3DView(
                origin=f"sensor/{slug}/surface",
                name=f"S{idx + 1} | PORT {idx + 1} · {name}",
                background=(11, 12, 16),
                line_grid=rrb.LineGrid3D(visible=False),
            )
            for idx, (name, slug) in enumerate(finger_specs)
        ]
    )

    right_col = rrb.Vertical(
        rrb.TimeSeriesView(origin="signals/fz", name="Fz · Normal Force (N)"),
        rrb.TimeSeriesView(origin="signals/shear", name="Fxy · Crust Shear (N)"),
        rrb.TimeSeriesView(origin="signals/area", name="Contact Area (mm²)"),
        row_shares=[0.36, 0.32, 0.32],
    )

    return rrb.Blueprint(
        rrb.Horizontal(left_col, center_domes, right_col, column_shares=[0.26, 0.48, 0.26]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


def format_contact_markdown(
    finger_specs: List[Tuple[str, str]],
    metrics_by_name: Dict[str, Dict[str, float]],
    active_names: List[str],
    header_info: str = "",
) -> str:
    """Compact S1 vs S2 industrial contact & texture table (Resultant, Peak kPa, Area, CoP, Shear)."""
    cols = [f"S{i + 1} ({name.split('-')[0]})" for i, (name, _) in enumerate(finger_specs)]
    header = "| Metric | " + " | ".join(cols) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(cols)) + " |"

    def row(label: str, fn) -> str:
        vals = [fn(metrics_by_name[name]) for name, _ in finger_specs]
        return f"| **{label}** | " + " | ".join(vals) + " |"

    fzs = [metrics_by_name[n]["fz_n"] for n, _ in finger_specs]
    imbalance = "—"
    if len(fzs) >= 2 and max(fzs) >= 0.1:
        imbalance = f"{100.0 * abs(fzs[0] - fzs[1]) / max(fzs):.0f}%"

    state_str = (
        f"🟢 **ACTIVE:** `{'`, `'.join(active_names)}`"
        if active_names
        else "⚪ **IDLE** *(untouched tips held stale)*"
    )
    lines = [
        f"*{header_info}*" if header_info else "",
        state_str,
        "",
        header,
        sep,
        row("Resultant (N)", lambda m: f"`{m['resultant_n']:.2f}`"),
        row("Normal Fz (N)", lambda m: f"`{m['fz_n']:.2f}`"),
        row("Peak Pressure (kPa)", lambda m: f"`{m['peak_kpa']:.0f}`"),
        row("Contact Area (mm²)", lambda m: f"`{m['area_mm2']:.0f}`"),
        row("Shear Fxy (N)", lambda m: f"`{m['shear_n']:.2f}`"),
        row("CoP x, y (mm)", lambda m: f"`{m['cop_x']:+.1f}, {m['cop_y']:+.1f}`"),
        row("Mx / My (N·mm)", lambda m: f"`{m.get('mx_nmm', 0.0):+.1f} / {m.get('my_nmm', 0.0):+.1f}`"),
        f"\n**L/R Force Imbalance:** `{imbalance}`",
    ]
    return "\n".join(line for line in lines if line is not None)


def format_qa_markdown(
    batch_log: List[Dict[str, object]],
    latest_verdict: Optional[Dict[str, object]] = None,
) -> str:
    """Factory Batch QA verdict, actionable bakery root cause, batch yield %, and log table."""
    lines = []
    if latest_verdict:
        icon = {"PASS": "🟢", "WARN": "🟡", "ALERT": "🟠", "REJECT": "🔴"}.get(latest_verdict["code"], "⚪")
        kpis = latest_verdict["kpis"]
        f_str = "—" if math.isnan(kpis["firmness_n"]) else f"{kpis['firmness_n']:.2f} N"
        c_str = "—" if math.isnan(kpis["crackle_drops"]) else f"{kpis['crackle_drops']:.0f}"
        cv_str = "—" if math.isnan(kpis["uniformity_cv"]) else f"{kpis['uniformity_cv']:.2f}"
        sh_str = "—" if math.isnan(kpis["shear_n"]) else f"{kpis['shear_n']:.2f} N"
        lines.extend([
            f"### {icon} {latest_verdict['label']}",
            f"**Factory Action:** {latest_verdict['action']}  ",
            f"**Evidence:** {latest_verdict['reason']}",
            "",
            "| Firmness | Crackle | L/R CV | Shear |",
            "| :---: | :---: | :---: | :---: |",
            f"| `{f_str}` | `{c_str}` | `{cv_str}` | `{sh_str}` |",
        ])
    else:
        lines.extend([
            "### Ready for Bread Inspection",
            "Press a crusty roll or crumb slice onto the fingertips.",
            "Release to auto-score **Firmness · Crackle · Area · Cavity CV**.",
        ])

    if batch_log:
        n_total = len(batch_log)
        n_pass = sum(1 for r in batch_log if r["code"] == "PASS")
        yield_pct = 100.0 * n_pass / n_total
        lines.extend([
            f"\n### Batch Log — Yield: **{yield_pct:.0f}%** (`{n_pass}/{n_total}` PASS)",
            "| # | Verdict | Peak N | Area mm² | Crackle | L/R CV |",
            "| :---: | :--- | :---: | :---: | :---: | :---: |",
        ])
        for r in reversed(batch_log[-8:]):
            lines.append(
                f"| {r['id']} | **{r['code']}** | {r['peak_fz']:.2f} | {r['peak_area']:.0f} | {r['crackle']:.0f} | {r['cv']} |"
            )
    return "\n".join(lines)


def score_press_episode(
    episode: Dict[str, List[Tuple[float, float, float, float]]],
    *,
    recovery_override: Optional[float] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Score one completed bread press episode.

    Each sample tuple is ``(fx_n, fy_n, fz_n, area_mm2)`` (3-tuples without area are also accepted).
    Crust crackle drops are counted strictly on the **loading** ramp (0..peak) so unloading never
    creates false fracture counts.
    """
    peaks: List[float] = []
    areas: List[float] = []
    drops_list: List[float] = []
    shears: List[float] = []
    active_names: List[str] = []

    for name, samples in episode.items():
        if not samples:
            continue
        arr = np.asarray(samples, dtype=float)
        fz = arr[:, 2]
        peak_fz = float(np.nanmax(fz))
        if peak_fz < 0.05:
            continue
        active_names.append(name)
        peaks.append(peak_fz)
        areas.append(float(np.nanmax(arr[:, 3])) if arr.shape[1] >= 4 else 0.0)
        shears.append(float(np.nanmax(np.hypot(arr[:, 0], arr[:, 1]))))

        peak_idx = int(np.nanargmax(fz))
        loading = fz[: peak_idx + 1]
        if len(loading) >= 5:
            pad = np.pad(loading, 2, mode="edge")
            med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
            drops = count_drops(med, thr=0.2)
        else:
            drops = np.zeros(0)
        drops_list.append(float(len(drops)))

    all_peaks = [
        float(np.nanmax(np.asarray(v, dtype=float)[:, 2])) if v else 0.0
        for v in episode.values()
    ]
    cv = float("nan")
    if len(all_peaks) >= 2 and sum(1 for p in all_peaks if p >= 0.05) >= 2:
        pa = np.asarray(all_peaks, dtype=float)
        if pa.mean() > 0:
            cv = float(pa.std() / pa.mean())

    feats: Dict[str, float] = {
        "crust_peak_n": float(np.mean(peaks)) if peaks else float("nan"),
        "crust_drops": float(np.mean(drops_list)) if drops_list else float("nan"),
        "crust_shear_peak_n": float(np.mean(shears)) if shears else float("nan"),
        "crust_sensor_cv": cv,
    }
    if recovery_override is not None:
        feats["crust_springback"] = recovery_override

    verdict = factory_qa_verdict(feats)
    summary = {
        "code": verdict["code"],
        "fingers": ", ".join(active_names) or "none",
        "peak_fz": float(np.mean(peaks)) if peaks else 0.0,
        "peak_area": float(np.mean(areas)) if areas else 0.0,
        "crackle": float(np.mean(drops_list)) if drops_list else 0.0,
        "cv": "—" if math.isnan(cv) else f"{cv:.2f}",
    }
    return verdict, summary


def log_finger_frame(
    rr,
    slug: str,
    coords: np.ndarray,
    normals: np.ndarray,
    metrics: Dict[str, float],
    pts_xyz_lsb: Sequence[Tuple[int, int, int]],
    *,
    show_arrows: bool = True,
) -> None:
    """Log one finger's DP-S2716 style dense 3D capsule taxel field, hair-thin force/shear arrows & signals."""
    rr.log(f"signals/fz/{slug}", rr.Scalars(metrics["fz_n"]))
    rr.log(f"signals/shear/{slug}", rr.Scalars(metrics["shear_n"]))
    rr.log(f"signals/area/{slug}", rr.Scalars(metrics["area_mm2"]))

    n = min(len(pts_xyz_lsb), len(coords))
    if n <= 0:
        return

    # Project real 85-pt 3-axis hardware taxels smoothly onto the upright 27x16x13 mm DP-S2716 capsule field
    arr = np.asarray(pts_xyz_lsb[:n], dtype=np.float32)
    arr_pos_z = np.column_stack([arr[:, 0], arr[:, 1], np.clip(arr[:, 2], 0.0, None)])
    cap_pos, cap_nrm = build_paxini_capsule_field()
    W = _capsule_rbf_weights(coords[:n])
    cap_xyz = W @ arr_pos_z  # (M_capsule, 3): interpolated fx, fy, fz across the dense fingertip rings
    cap_fz = np.clip(cap_xyz[:, 2], 0.0, None)

    colors = pressure_colors(cap_fz, fz_full=22.0, z_coords=cap_pos[:, 2])
    # Crisp fine micro-dots matching the Paxini DP-S2716 obsidian UI (front slightly brighter/larger than back)
    base_r = np.where(cap_pos[:, 2] >= 0.0, 0.13, 0.09)
    radii = base_r + np.clip(cap_fz * 0.0045, 0.0, 0.10)

    rr.log(
        f"sensor/{slug}/surface/taxels",
        rr.Points3D(positions=cap_pos, colors=colors, radii=radii),
    )

    if show_arrows:
        pressed = cap_fz >= 0.45
        if np.any(pressed):
            # Hair-thin radiating 3D outward normal + tangential shear vectors (Paxini DP-S2716 porcupine burst!)
            mag = np.clip(cap_fz[pressed] * 0.22, 0.55, 4.8)[:, None]
            shear_tilt = np.column_stack([
                cap_xyz[pressed, 0] * 0.12,
                cap_xyz[pressed, 1] * 0.12,
                np.zeros(int(pressed.sum()), dtype=np.float32),
            ])
            vecs = cap_nrm[pressed] * mag + shear_tilt
            rr.log(
                f"sensor/{slug}/surface/arrows",
                rr.Arrows3D(
                    origins=cap_pos[pressed],
                    vectors=vecs,
                    colors=colors[pressed],
                    radii=0.052,
                ),
            )
        else:
            rr.log(
                f"sensor/{slug}/surface/arrows",
                rr.Arrows3D(origins=np.zeros((0, 3)), vectors=np.zeros((0, 3))),
            )


def _connect_or_spawn_rerun(rr, app_id: str, *, spawn: bool, no_viewer: bool) -> None:
    """Attach to an already-running Rerun viewer on 127.0.0.1:9876, else spawn one."""
    import socket

    if no_viewer:
        rr.init(app_id, spawn=False)
        return

    viewer_listening = False
    if not spawn:
        try:
            with socket.create_connection(("127.0.0.1", 9876), timeout=0.15):
                viewer_listening = True
        except OSError:
            viewer_listening = False

    if viewer_listening:
        rr.init(app_id, spawn=False)
        rr.connect_grpc()
    else:
        rr.init(app_id, spawn=True)


def _init_rerun_session(
    rr,
    finger_specs: List[Tuple[str, str]],
    coords_by_name: Dict[str, np.ndarray],
    normals_by_name: Dict[str, np.ndarray],
    n_pts_by_name: Dict[str, int],
    *,
    spawn: bool,
    no_viewer: bool,
    show_arrows: bool,
    header_info: str,
) -> Dict[str, Dict[str, float]]:
    _connect_or_spawn_rerun(rr, "paxini_bread_qa", spawn=spawn, no_viewer=no_viewer)

    rr.send_blueprint(build_blueprint(finger_specs), make_active=True, make_default=True)
    rr.set_time("session_s", duration=0.0)

    palette = [(68, 206, 188), (245, 180, 72), (120, 175, 255), (242, 102, 102)]
    metrics_by_name: Dict[str, Dict[str, float]] = {}

    for idx, (name, slug) in enumerate(finger_specs):
        col = palette[idx % len(palette)]
        label = f"S{idx + 1} · {name}"
        rr.log(f"signals/fz/{slug}", rr.SeriesLines(colors=col, names=label, widths=2.0), static=True)
        rr.log(f"signals/shear/{slug}", rr.SeriesLines(colors=col, names=label, widths=1.8), static=True)
        rr.log(f"signals/area/{slug}", rr.SeriesLines(colors=col, names=label, widths=1.8), static=True)

        coords = coords_by_name[name]
        # Stand fingertip capsule upright (+Y up, +Z front facing viewer) like Paxini DP-S2716 UI
        rr.log(f"sensor/{slug}/surface", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
        zero_pts = [(0, 0, 0)] * n_pts_by_name[name]
        m = compute_contact_metrics(coords, 0.0, 0.0, 0.0, zero_pts, n_pts_by_name[name])
        metrics_by_name[name] = m
        log_finger_frame(rr, slug, coords, normals_by_name[name], m, zero_pts, show_arrows=show_arrows)

    rr.log(
        "qa/contact",
        rr.TextDocument(
            format_contact_markdown(finger_specs, metrics_by_name, [], header_info=header_info),
            media_type="text/markdown",
        ),
    )
    rr.log(
        "qa/verdict",
        rr.TextDocument(format_qa_markdown([], None), media_type="text/markdown"),
    )
    return metrics_by_name


def run_live(
    *,
    port: Optional[str],
    baud: int,
    calibrate: bool,
    duration: Optional[float],
    sensor_part: Optional[str],
    threshold_n: float,
    threshold_lsb: int,
    stream_all: bool,
    spawn: bool,
    show_arrows: bool = True,
    no_viewer: bool = False,
) -> int:
    from paxini_sdk import HighSpeedHandBoard, registers

    rr, _ = _import_rerun()
    resolved_port = port or detect_paxini_port("")
    if not resolved_port:
        sys.exit(
            "No Paxini USB serial port found (/dev/cu.usbmodem*, /dev/cu.usbserial*).\n"
            "Plug the board in or pass --port explicitly."
        )
    active_only = not stream_all

    with HighSpeedHandBoard(resolved_port, baudrate=baud) as hand:
        try:
            firmware = hand.read_version()
        except Exception:
            try:
                hand.disable_auto_push()
            except Exception:
                pass
            firmware = hand.read_version()

        active_ids = hand.read_active_modules()
        if not active_ids:
            sys.exit("No active modules found on board.")

        finger_specs: List[Tuple[str, str]] = []
        coords_by_name: Dict[str, np.ndarray] = {}
        normals_by_name: Dict[str, np.ndarray] = {}
        n_pts_by_name: Dict[str, int] = {}

        print(f"Port: {resolved_port} | Firmware: {firmware!r}")
        for m_id in active_ids:
            name = registers.MODULE_NAMES[m_id]
            slug = name.lower().replace("-", "_")
            n_pts = hand.read_distribution_point_count(m_id)
            coords, label = resolve_surface_coords(n_pts, sensor_part)
            finger_specs.append((name, slug))
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            n_pts_by_name[name] = n_pts
            print(f"  - {name}: {n_pts} pts -> {label}")

        if calibrate:
            print("Calibrating (don't touch sensors) ...")
            hand.calibrate()
            print("Calibration successful.")

        header = f"FW {firmware} · {len(finger_specs)}×{next(iter(n_pts_by_name.values()))} taxels"
        metrics_by_name = _init_rerun_session(
            rr,
            finger_specs,
            coords_by_name,
            normals_by_name,
            n_pts_by_name,
            spawn=spawn,
            no_viewer=no_viewer,
            show_arrows=show_arrows,
            header_info=header,
        )

        mode = "active-only (untouched finger stays stale)" if active_only else "stream-all"
        print(f"Streaming 100% Rerun Industrial QA -> [{mode}]. Press Ctrl+C to stop.")

        was_active: Dict[str, bool] = {name: False for name, _ in finger_specs}
        captured: Dict[str, int] = {name: 0 for name, _ in finger_specs}
        episode: Dict[str, List[Tuple[float, float, float, float]]] = {name: [] for name, _ in finger_specs}
        in_press = False
        batch_log: List[Dict[str, object]] = []
        latest_verdict: Optional[Dict[str, object]] = None
        last_ui_t = 0.0

        t0 = time.monotonic()
        total_frames = 0
        try:
            for frame in hand.stream_auto_push(duration=duration):
                t_now = time.monotonic() - t0
                rr.set_time("session_s", duration=t_now)

                forces_n = frame.resultant_forces_newtons
                distributed = frame.distributed_forces
                currently_active: List[str] = []

                for name, slug in finger_specs:
                    fx, fy, fz = forces_n.get(name, (0.0, 0.0, 0.0))
                    pts = distributed.get(name, [])
                    max_lsb = max((p[2] for p in pts), default=0)

                    is_active = (fz >= threshold_n) or (max_lsb >= threshold_lsb)
                    if is_active:
                        currently_active.append(name)

                    if (not active_only) or is_active or was_active[name]:
                        if is_active or not active_only:
                            captured[name] += 1
                        m = compute_contact_metrics(
                            coords_by_name[name], fx, fy, fz, pts, n_pts_by_name[name]
                        )
                        metrics_by_name[name] = m
                        log_finger_frame(
                            rr,
                            slug,
                            coords_by_name[name],
                            normals_by_name[name],
                            m,
                            pts,
                            show_arrows=show_arrows,
                        )

                    was_active[name] = is_active

                if currently_active:
                    if not in_press:
                        episode = {n: [] for n, _ in finger_specs}
                        in_press = True
                    for name, _ in finger_specs:
                        fx, fy, fz = forces_n.get(name, (0.0, 0.0, 0.0))
                        episode[name].append((fx, fy, fz, metrics_by_name[name]["area_mm2"]))
                    if t_now - last_ui_t >= 0.12:
                        rr.log(
                            "qa/contact",
                            rr.TextDocument(
                                format_contact_markdown(
                                    finger_specs, metrics_by_name, currently_active, header_info=header
                                ),
                                media_type="text/markdown",
                            ),
                        )
                        last_ui_t = t_now
                elif in_press:
                    max_ep_fz = max(
                        (max((s[2] for s in v), default=0.0) for v in episode.values()),
                        default=0.0,
                    )
                    if any(len(v) >= 5 for v in episode.values()) and max_ep_fz >= threshold_n:
                        latest_verdict, summary = score_press_episode(episode)
                        summary["id"] = f"#{len(batch_log) + 1}"
                        batch_log.append(summary)
                        print(
                            f"  [Batch {summary['id']}] {latest_verdict['label']} "
                            f"(peak={summary['peak_fz']:.2f} N, area={summary['peak_area']:.0f} mm², "
                            f"crackle={summary['crackle']:.0f}, CV={summary['cv']})"
                        )
                    in_press = False
                    rr.log(
                        "qa/contact",
                        rr.TextDocument(
                            format_contact_markdown(finger_specs, metrics_by_name, [], header_info=header),
                            media_type="text/markdown",
                        ),
                    )
                    rr.log(
                        "qa/verdict",
                        rr.TextDocument(format_qa_markdown(batch_log, latest_verdict), media_type="text/markdown"),
                    )
                    last_ui_t = t_now

                total_frames += 1
        except KeyboardInterrupt:
            pass

        elapsed = time.monotonic() - t0
        rate = total_frames / elapsed if elapsed > 0 else 0.0
        counts = ", ".join(f"{n}={captured[n]}" for n, _ in finger_specs)
        print(
            f"Done: {total_frames} frames in {elapsed:.1f} s (~{rate:.0f} Hz) "
            f"| captured: {counts} | scored presses: {len(batch_log)}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=None, help="Serial port (auto-detected if omitted).")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="Zero baseline before streaming.")
    p.add_argument("--duration", type=float, default=None, help="Stop after N seconds (default: Ctrl+C).")
    p.add_argument("--sensor-part", default=None, help="Override 3D dome layout (default: PXSR-STDDP03E for 85-pt).")
    p.add_argument("--threshold-n", type=float, default=0.2, help="Normal force Fz threshold (N) to mark a finger active.")
    p.add_argument("--threshold-lsb", type=int, default=3, help="Per-taxel Fz LSB threshold to mark a finger active.")
    p.add_argument("--stream-all", action="store_true", help="Log all fingers continuously instead of freezing idle ones.")
    p.add_argument("--no-arrows", action="store_true", help="Hide 3D per-taxel force arrows.")
    p.add_argument("--spawn", action="store_true", help="Spawn a fresh Rerun window instead of connecting to an open one.")
    p.add_argument("--no-viewer", action="store_true", help="Log in-memory without spawning/connecting a viewer.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return run_live(
        port=args.port,
        baud=args.baud,
        calibrate=args.calibrate,
        duration=args.duration,
        sensor_part=args.sensor_part,
        threshold_n=args.threshold_n,
        threshold_lsb=args.threshold_lsb,
        stream_all=args.stream_all,
        spawn=args.spawn,
        show_arrows=not args.no_arrows,
        no_viewer=args.no_viewer,
    )


if __name__ == "__main__":
    sys.exit(main())
