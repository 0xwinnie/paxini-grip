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
import os
from pathlib import Path
import sys
from functools import lru_cache
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import FINGERTIP_AREA_M2, FORCE_LSB_N
from .features import count_drops, factory_qa_verdict
from .sensor import detect_paxini_port
from .voxel_map import is_fingertip_contact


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


def pressure_colors(fz_lsb: np.ndarray, fz_full: float = 25.0) -> np.ndarray:
    """Teal (idle) -> bright cyan -> yellow/amber -> coral-red industrial pressure ramp."""
    n = len(fz_lsb)
    colors = np.empty((n, 3), dtype=np.uint8)
    idle = fz_lsb <= 0
    colors[idle] = (46, 128, 132)  # cool industrial teal when resting

    active = ~idle
    if np.any(active):
        t = np.clip(fz_lsb[active].astype(float) / max(1.0, fz_full), 0.0, 1.0)
        # 0.0 -> bright teal (68, 206, 188), 0.5 -> amber (245, 196, 81), 1.0 -> red (242, 78, 72)
        low = t <= 0.5
        s = np.where(low, t * 2.0, (t - 0.5) * 2.0)
        r = np.where(low, 68 + (245 - 68) * s, 245 + (242 - 245) * s)
        g = np.where(low, 206 + (196 - 206) * s, 196 + (78 - 196) * s)
        b = np.where(low, 188 + (81 - 188) * s, 81 + (72 - 81) * s)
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
            "active_taxels": 0.0,
        }

    arr = np.asarray(pts_xyz_lsb[:n], dtype=float)
    fz_tax_n = np.clip(arr[:, 2], 0.0, None) * FORCE_LSB_N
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

    return {
        "resultant_n": float(math.hypot(fx_n, fy_n, fz_n)),
        "fz_n": float(fz_n),
        "shear_n": float(math.hypot(fx_n, fy_n)),
        "peak_kpa": peak_kpa,
        "area_mm2": area_mm2,
        "cop_x": cop_x,
        "cop_y": cop_y,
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
                name=f"S{idx + 1} · {name}",
                background=(18, 20, 24),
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
    """Log one finger's 3D curved dome taxels, 3D force arrows, and overlaid right-column signals."""
    rr.log(f"signals/fz/{slug}", rr.Scalars(metrics["fz_n"]))
    rr.log(f"signals/shear/{slug}", rr.Scalars(metrics["shear_n"]))
    rr.log(f"signals/area/{slug}", rr.Scalars(metrics["area_mm2"]))

    n = min(len(pts_xyz_lsb), len(coords))
    if n <= 0:
        return
    arr = np.asarray(pts_xyz_lsb[:n], dtype=float)
    pos = coords[:n]
    fz_vals = np.clip(arr[:, 2], 0.0, None)
    colors = pressure_colors(fz_vals)
    radii = 0.32 + np.clip(fz_vals * 0.035, 0.0, 0.95)

    rr.log(
        f"sensor/{slug}/surface/taxels",
        rr.Points3D(positions=pos, colors=colors, radii=radii),
    )

    if show_arrows:
        pressed = fz_vals > 0
        if np.any(pressed):
            # Outward radial force arrows tilted by per-taxel tangential shear (Fx, Fy)
            mag = np.clip(fz_vals[pressed] * 0.28, 0.6, 7.0)[:, None]
            shear_tilt = np.column_stack([
                arr[pressed, 0] * 0.14,
                arr[pressed, 1] * 0.14,
                np.zeros(int(pressed.sum())),
            ])
            vecs = normals[:n][pressed] * mag + shear_tilt
            rr.log(
                f"sensor/{slug}/surface/arrows",
                rr.Arrows3D(
                    origins=pos[pressed],
                    vectors=vecs,
                    colors=colors[pressed],
                    radii=0.12,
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
        venv_bin = str(Path(sys.executable).parent)
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if venv_bin not in path_parts:
            os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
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
        # Subtle full fingertip shell geometry (keeps dome silhouette visible even when unloaded)
        rr.log(
            f"sensor/{slug}/surface/shell",
            rr.Points3D(positions=coords, colors=[(34, 72, 78)] * len(coords), radii=0.22),
            static=True,
        )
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

    from .sensor import board_call_with_retry, read_high_speed_board_info

    rr, _ = _import_rerun()
    resolved_port = port or detect_paxini_port("")
    if not resolved_port:
        sys.exit(
            "No Paxini USB serial port found (/dev/cu.usbmodem*, /dev/cu.usbserial*).\n"
            "Plug the board in or pass --port explicitly."
        )
    active_only = not stream_all

    with HighSpeedHandBoard(resolved_port, baudrate=baud) as hand:
        firmware, auto_cfg = read_high_speed_board_info(hand, calibrate=False)
        active_ids = auto_cfg.active_modules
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
            n_pts = int(auto_cfg.point_counts.get(m_id, 0))
            coords, label = resolve_surface_coords(n_pts, sensor_part)
            finger_specs.append((name, slug))
            coords_by_name[name] = coords
            normals_by_name[name] = compute_dome_normals(coords)
            n_pts_by_name[name] = n_pts
            print(f"  - {name}: {n_pts} pts -> {label}")

        if calibrate:
            print("Calibrating (don't touch sensors) ...")
            board_call_with_retry(hand, hand.calibrate)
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

        from .sensor import stream_auto_push_resilient

        t0 = time.monotonic()
        total_frames = 0
        try:
            for frame in stream_auto_push_resilient(hand, config=auto_cfg, duration=duration):
                t_now = time.monotonic() - t0
                rr.set_time("session_s", duration=t_now)

                forces_n = frame.resultant_forces_newtons
                distributed = frame.distributed_forces
                currently_active: List[str] = []

                for name, slug in finger_specs:
                    fx, fy, fz = forces_n.get(name, (0.0, 0.0, 0.0))
                    pts = distributed.get(name, [])

                    is_active = is_fingertip_contact(
                        fz,
                        pts,
                        threshold_n=threshold_n,
                        threshold_lsb=threshold_lsb,
                        holding=was_active[name],
                        relaxed=True,
                    )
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


# Blind Challenge — all visible controls are native Rerun entity selections.
_GAME_INK = "#10262C"
_GAME_MINT = "#70E8BE"
_GAME_PAPER = "#F2F7F4"
_GAME_MUTED = "#A4C2BF"
_GAME_AMBER = "#FFCE7C"


@lru_cache(maxsize=100)
def _game_font(size, bold=False):
    from PIL import ImageFont
    face = "Arial Bold.ttf" if bold else "Arial.ttf"
    for path in ("/System/Library/Fonts/Supplemental/" + face, face,
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _tile(w, h, background):
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (w, h), background)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size, color=_GAME_PAPER, bold=False, width=None, anchor="lm"):
        font = _game_font(size, bold)
        while width and font.getlength(str(text)) > width and size > 12:
            size -= 1
            font = _game_font(size, bold)
        draw.text((x, y), str(text), font=font, fill=color, anchor=anchor)
    return image, draw, label


def _game_button(label, width, color, dark=False):
    image, draw, text = _tile(width, 84, _GAME_INK)
    draw.rounded_rectangle((5, 5, width-6, 78), radius=15, fill=color)
    text(width//2, 41, label, 31, _GAME_INK if dark else "white", True, width-34, "mm")
    return image


def _game_card(game, explorer, pred, names, faults=()):
    image, d, text = _tile(816, 590, _GAME_INK)
    mint, muted, amber = _GAME_MINT, _GAME_MUTED, _GAME_AMBER
    phase = game.phase
    reveal = phase in ("result", "choose", "confirm", "scored")
    text(38, 43, f"ROUND   {max(1, game.round):02d}", 22, mint, True)
    text(775, 43, "FROZEN EVAL    /    CAMERA OFF", 19, muted, True, anchor="rm")
    d.line((38, 78, 777, 78), fill="#355157", width=2)
    if reveal:
        pending = game.pending
        uncertain = pending["is_uncertain"] or pending["is_ood"]
        title = "Unknown material" if pending["is_ood"] else names[pred.predicted_class]
        intro = "LOW CONFIDENCE   /   BEST MATCH" if uncertain else "AI PREDICTION"
        if phase == "choose":
            title, intro = "Select the actual object", "CORRECT THE PREDICTION"
        if phase == "confirm":
            title, intro = names[game.choice], "CONFIRM ACTUAL OBJECT"
        if phase == "scored":
            title = names[game.choice] if game.choice else "Round skipped"
            intro = ("RECORDED   /   CORRECT" if game.records[-1].get("correct")
                     else "RECORDED   /   MISSED") if game.choice else "NOT SCORED"
        text(38, 115, intro, 22, amber if uncertain else mint, True)
        text(38, 176, title, 53, bold=True, width=740)
        for j, (key, p) in enumerate(sorted(pred.probabilities.items(), key=lambda kv: -kv[1])[:3]):
            y = 245 + j*50
            text(38, y, names.get(key, key), 24, width=269)
            d.rounded_rectangle((321, y-7, 670, y+7), 7, fill="#29464A")
            d.rounded_rectangle((321, y-7, 321+max(2, int(349*p)), y+7), 7,
                                fill=mint if j == 0 else "#95B4B8")
            text(777, y, f"{100*p:.1f}%", 24, bold=True, anchor="rm")
        s = pred.summary
        for x, lab, val in [(38, "TOUCHES", str(game.touch_count)),
                            (224, "REBOUND", f"{s.get('springback_pct',0):.0f}%"),
                            (407, "SHEAR RATIO", f"{s.get('shear_ratio_mu',0):.2f}"),
                            (621, "AREA / FORCE", f"{s.get('compliance_mm2_per_n',0):.1f} mm²/N")]:
            text(x, 416, lab, 18, muted, True)
            text(x, 455, val, 27, bold=True)
        hint = {"result": "Is the prediction correct?" if not pending['is_ood'] else "Label this object or skip it.",
                "choose": "Choose a class below. You can review before saving.",
                "confirm": "Submit this label to score the round.",
                "scored": "Saved locally. Model unchanged. Ready for another object."}[phase]
    else:
        index = len(explorer.observations)
        region, action, prompt = explorer.planned_step()
        title = {"zeroing":"Hold still", "ready": "Ready to play?", "arming": "Lift your fingers",
                 "playing": region.replace("_", " ").title(), "paused": "Round paused",
                 "stopped": "Session saved"}[phase]
        intro = {"zeroing":"ZEROING ALL FINGERS", "ready": "PURE TOUCH   /   BLIND CHALLENGE", "arming": "WAITING FOR RELEASE",
                 "paused": "ON HOLD", "playing": f"TOUCH  {index+1:02d}    /    {action.upper()}",
                 "stopped": "FINISHED"}[phase]
        text(38, 132, intro, 22, mint, True)
        text(38, 211, title, 59, bold=True, width=740)
        if phase in ("ready", "stopped"):
            lines = [f"Explore one object in {explorer.min_touches} to {explorer.max_touches} touches.",
                     "Release fully after each touch.", "Check the prediction and score the round."]
            if phase == "stopped":
                lines = ["Session closed.", "Scores saved in data/sessions.", game.path.name]
            for j, line in enumerate(lines):
                y = 302 + 64*j
                d.ellipse((38, y-20, 78, y+20), fill="#264B49")
                text(58, y, j+1, 22, mint, True, anchor="mm")
                text(98, y, line, 27, width=660)
        else:
            for j in range(explorer.max_touches):
                step = 738 / explorer.max_touches
                d.rounded_rectangle((38+j*step, 277, 38+(j+1)*step-6, 291), 5,
                                    fill=mint if j<index else amber if j==index else "#345056")
            text(38, 338, f"{index} accepted    /    {explorer.min_touches} required    /    {explorer.max_touches} max", 23, muted)
            import textwrap
            lines = textwrap.wrap(prompt if phase == "playing" else "Keep all fingers clear until the next cue.", 47)
            for j,line in enumerate(lines):
                text(38, 402+40*j, line, 29, width=732)
        hint = game.message or {"zeroing":"Hold still.", "ready":"Place the object within reach. Click Start round.",
               "arming":"Wait for a steady baseline.", "playing":"Release fully before moving to the next point.",
               "paused":"Resume to continue this round.", "stopped":"You can close the viewer."}[phase]
    if phase == "arming" and game.blocked and game.message in ("", "Zero complete.", "Contact too long. Release fully and retry."):
        hint = game.blocked + " active. If clear, click Zero."
    if phase == "playing" and game.blocked:
        hint = game.blocked + " detected. Release fully."
    if faults:
        hint = "Check sensor: " + ", ".join(faults)
    d.rounded_rectangle((29, 506, 786, 563), 12, fill="#233F43")
    text(50, 535, game.error or hint, 24, amber if faults or game.error or game.message else mint, True, 697)
    return image


class GameViewer:
    """Use a dedicated local Rerun viewer. Never block the sensor loop on a selection RPC."""
    def __init__(self, rr, specs, game, names, dev_blueprint):
        import socket
        import threading
        from queue import SimpleQueue
        self.rr, self.specs, self.game = rr, specs, game
        self.names, self.dev_blueprint = names, dev_blueprint
        self.last_layout = self.last_card = self.last_score = None
        self.events = SimpleQueue()
        self.closing = threading.Event()
        self.visible = ()
        self.last_meter = 0.
        self.last_readings = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.viewer = rr.Viewer.spawn(port=port, memory_limit="700MiB", server_memory_limit="100MiB",
                                      hide_welcome_screen=True, detach_process=False)
        rr.init("PaXini Blind Challenge")
        rr.connect_grpc(self.viewer.url)
        print(f"[GAME] Rerun {self.viewer.url} | Scores: {game.path}", flush=True)
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()

    def _listen(self):
        previous = ""
        misses = 0
        while not self.closing.wait(.08):
            try:
                items = self.viewer.get_selection().items
                misses = 0
            except Exception:
                misses += 1
                if misses >= 4:
                    self.events.put("closed")
                    return
                continue
            path = getattr(items[0], "entity_path", "").strip("/") if len(items)==1 else ""
            if path != previous and path.startswith("controls/"):
                action = path.split("/")[-1]
                if action in self.visible:
                    self.events.put(action)
            previous = path

    def poll(self):
        if not self.events.empty():
            action = self.events.get()
            if action == "closed" or action in self.visible:
                return action
        return None

    def image(self, entity, img, static=False):
        frame = self.rr.Image(np.array(img))
        # Buttons can resize between screens. JPEG streams require fixed dimensions.
        self.rr.log(entity, frame if static else frame.compress(jpeg_quality=93), static=static)

    def _layout(self):
        rr, bp, game = self.rr, self.rr.blueprint, self.game
        def panel(path):
            return bp.Spatial2DView(origin=path, titlebar=False, tooltips=False, rulers=False,
                                    background=(16, 38, 44))
        actions = game.actions()
        labels = {"zero":"Zero  /  fingers clear", "cancel":"Cancel", "dev":"Dev Mode", "game":"Game Mode", "stop":"Stop & Save", "yes":"Correct",
                  "no":"Incorrect", "next":"Next round", "start":"Start round", "skip":"Skip",
                  "back":"Back", "resume":"Resume", "pause":"Pause", "choose":"True class", "submit":"Confirm label"}
        labels.update({"pick_"+str(i):self.names[k] for i,k in enumerate(game.classes)})
        def button(key, width):
            color = {"zero":"#315263","stop":"#873D42","no":"#943E44","back":"#35525D","skip":"#35525D",
                     "dev":"#315263","pause":"#855815"}.get(key,_GAME_MINT)
            self.image("controls/"+key, _game_button(labels[key], width, color, color==_GAME_MINT), True)
            return panel("controls/"+key)
        switch = "game" if game.dev else "dev"
        self.visible = tuple(set(actions + [switch, "stop"]))
        top = bp.Horizontal(panel("play/score"),button(switch,262),button("stop",262),column_shares=[970,262,262])
        if game.dev:
            body = self.dev_blueprint(self.specs).root_container
            rows, shares = [top,body],[.1,.9]
        else:
            domes = [bp.Spatial3DView(origin=f"sensor/{slug}/surface", name=name.replace("-Tip",""),
                      line_grid=bp.LineGrid3D(visible=False), background=(16,38,44)) for name,slug in self.specs]
            mid = (len(domes)+1)//2
            sensors = [bp.Horizontal(*domes[:mid])]
            if domes[mid:]:
                sensors.append(bp.Horizontal(*domes[mid:]))
            left = bp.Vertical(*sensors, panel("play/forces"), row_shares=[1]*len(sensors)+[.42])
            body = bp.Horizontal(left,panel("play/card"),column_shares=[.47,.53])
            rows, shares = [top,body], [1,7]
            if game.phase == "choose":
                cut = (len(actions)+1)//2
                for group in [actions[:cut],actions[cut:]]:
                    rows.append(bp.Horizontal(*[button(k,380) for k in group]))
                    shares.append(1)
            else:
                rows.append(bp.Horizontal(*[button(k,1490//len(actions)) for k in actions]))
                shares.append(1)
        rr.send_blueprint(bp.Blueprint(bp.Vertical(*rows,row_shares=shares),
                          bp.TimePanel(state="collapsed"), bp.BlueprintPanel(state="collapsed"),
                          bp.SelectionPanel(state="collapsed"),auto_layout=False,auto_views=False),
                          make_active=True,make_default=True)

    def render(self, explorer, pred, faults=()):
        g = self.game
        layout = (g.dev,tuple(g.actions()))
        if layout != self.last_layout:
            self._layout()
            self.last_layout = layout
        score = (g.dev,len(g.records),len(g.tracker.records),g.phase)
        if score != self.last_score:
            img, d, txt = _tile(970,84,_GAME_INK)
            txt(23,29,"PaXini    /    "+("DEV MODE" if g.dev else "GAME MODE"),26,_GAME_MINT,True)
            txt(23,61,"Switching modes ends an unfinished round.",20,_GAME_MUTED)
            correct = sum(bool(r['correct']) for r in g.tracker.records)
            total = len(g.tracker.records)
            txt(942,41,f"SCORE    {correct} / {total}      "+(f"{correct/total:.0%}" if total else "—"),30,bold=True,anchor="rm")
            self.image("play/score",img)
            self.last_score=score
        card = (g.phase,g.blocked if g.phase in ("playing","arming") else "",g.round,g.choice,g.error,g.message,len(explorer.observations),faults)
        if not g.dev and card != self.last_card:
            self.image("play/card",_game_card(g,explorer,pred,self.names,faults))
            self.last_card=card

    def meter(self, t, forces, metrics):
        if self.game.dev or t-self.last_meter < .12:
            return
        self.last_meter=t
        readings = tuple((name.split("-")[0],round(forces[name][2],1),round(metrics[name]["area_mm2"])) for name,_ in self.specs)
        if self.last_readings == readings:
            return
        self.last_readings=readings
        img,d,txt=_tile(690,96,_GAME_INK)
        w=690/len(readings)
        for i,(name,fz,area) in enumerate(readings):
            x=w*i+17
            txt(x,24,name+"   "+str(area)+" mm²",17,_GAME_MUTED,width=w-26)
            txt(x,60,f"{fz:.1f} N",29,_GAME_MINT,True)
            d.rectangle((x,84,x+w-30,88),fill="#395458")
            d.rectangle((x,84,x+(w-30)*min(1,max(0,fz)/15),88),fill=_GAME_MINT)
        self.image("play/forces",img)

    def close(self):
        self.closing.set()
        try:
            self.rr.disconnect()
        finally:
            self.viewer.quit(wait=False)



# Guided Gen-4 collection. Zone numbers describe a plan, never measured contacts.
def _zone_centers(vertices, count):
    """Place targets on the actual top mesh, ordered in the camera's orientation."""
    xy = vertices[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(high - low, 1e-6)
    uv = (xy - low) / span
    # Long loaves use end-to-end sections. Round loaves use a clockwise tour.
    if count == 5 and max(span) < 1.75 * min(span):
        goals = [(.27, .73), (.73, .73), (.50, .50), (.73, .27), (.27, .27)]
    else:
        goals = [((i + .5) / count, .5) if span[0] >= span[1]
                 else (.5, 1 - (i + .5) / count) for i in range(count)]
    chosen = []
    for goal in goals:
        distances = ((uv - goal) ** 2).sum(axis=1)
        distances[chosen] = np.inf
        chosen.append(int(distances.argmin()))
    return vertices[chosen]


def _bread_guide_mesh(det, label, count):
    from .voxel_map import ColumnCarvingBreadMap

    if det is None or not det.has_bread or det.silhouette_mask is None or not det.est_size_mm:
        return None
    if np.count_nonzero(det.silhouette_mask) < 64 or det.track_score < .45:
        return None
    loaf = ColumnCarvingBreadMap()
    length, width, height = det.est_size_mm
    mask, texture, shape = det.silhouette_mask, det.texture_rgb, det.shape
    from .vision_vlm import verify_collection_bread
    if verify_collection_bread(det):
        return None
    loaf.set_shape_from_vision(
        mask, length_mm=length, width_mm=width, height_mm=height,
        shape_kind=shape, crust_rgb=det.crust_rgb, texture_rgb=texture,
    )
    vertices, triangles, colors = loaf.to_deformable_mesh()
    if len(loaf.columns) < count or not len(triangles):
        return None
    # Stable framing makes rescans comparable and keeps the camera axes consistent.
    vertices = vertices.copy()
    vertices[:, :2] -= (vertices[:, :2].min(0) + vertices[:, :2].max(0)) / 2
    vertices *= 150 / max(np.ptp(vertices, axis=0))
    centers = _zone_centers(vertices[:len(loaf.columns)], count)
    return vertices, triangles, colors, centers


class CollectionGuide:
    """Rerun controls and a stable camera-derived reference for one physical sample."""
    def __init__(self, rr, specs, label, rounds, steps, camera):
        import threading
        from queue import SimpleQueue

        self.rr, self.label = rr, label
        self.rounds, self.steps = rounds, steps
        self.camera = camera
        self.bread = camera and label not in ("water_bottle", "fake_foam", "human_hand")
        self.mesh = self.last = self.last_zone = None
        self.events = SimpleQueue()
        self.closing = threading.Event()
        self.viewer_closed = threading.Event()
        self.token = 0
        self.phase = "waiting" if self.bread else "active"
        self.detected_name = ""
        self.scan_results = SimpleQueue()
        self.scan_message = "Place bread in view. Scan sends a camera snapshot to Gemini."
        self.buttons = {}
        self.disabled = set()
        bp = rr.blueprint

        def panel(path):
            return bp.Spatial2DView(origin=path, titlebar=False, tooltips=False,
                                    rulers=False, background=(16, 38, 44))

        self.button("zero", "Zero  /  hands off")
        top = bp.Horizontal(panel("guide/status"), panel("guide/zero"), column_shares=[1100, 300])
        left = bp.TextDocumentView(origin="collect/progress", name="Action checklist")
        if camera:
            left = bp.Vertical(bp.Spatial2DView(origin="collect/camera", name="Live camera"),
                               left, row_shares=[.43,.57])
        domes = bp.Horizontal(*[
            bp.Spatial3DView(origin=f"sensor/{slug}/surface", name=name.split("-")[0],
                             line_grid=bp.LineGrid3D(visible=False), background=(16,38,44))
            for name, slug in specs])
        plots = bp.Vertical(bp.TimeSeriesView(origin="signals/fz", name="Normal force · N"),
                            bp.TimeSeriesView(origin="signals/shear", name="Shear · N"))
        middle = domes
        if self.bread:
            self.button("scan", "Scan bread")
            title, draw, text = _tile(590, 84, _GAME_INK)
            text(18, 42, "3D Guide", 36, bold=True)
            for x, color, label in [(205, _GAME_AMBER, "Current"), (375, _GAME_MINT, "Completed")]:
                draw.ellipse((x, 33, x+18, 51), fill=color)
                text(x+29, 42, label, 28)
            rr.log("guide/title", rr.Image(np.array(title)), static=True)
            toolbar = bp.Horizontal(panel("guide/title"), panel("guide/scan"), column_shares=[590, 300])
            surface = bp.Spatial3DView(
                origin="guide/loaf", name="3D Guide", titlebar=False,
                line_grid=bp.LineGrid3D(visible=False), background=(16,38,44),
                eye_controls=bp.EyeControls3D(position=[0,-130,265], look_target=[0,0,20],
                                               eye_up=[0,0,1]))
            middle = bp.Vertical(toolbar, surface, domes, row_shares=[.10, .62, .28])
        body = bp.Horizontal(left, middle, plots, column_shares=[.31,.46,.23])
        self.layout = bp.Blueprint(
            bp.Vertical(top,body,row_shares=[1,8]), bp.TimePanel(state="collapsed"),
            bp.BlueprintPanel(state="collapsed"), bp.SelectionPanel(state="collapsed"),
            auto_layout=False, auto_views=False)

    def listen(self):
        import threading
        self.viewer = self.rr.Viewer.connect("rerun+http://127.0.0.1:9876/proxy")
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        previous = ""
        misses = 0
        while not self.closing.wait(.1):
            try:
                items = self.viewer.get_selection().items
                misses = 0
            except Exception:
                misses += 1
                if misses >= 4:
                    self.viewer_closed.set()
                    return
                if self.closing.wait(1):
                    return
                continue
            path = getattr(items[0], "entity_path", "").strip("/") if len(items) == 1 else ""
            if path != previous and path in self.buttons.values():
                self.events.put(path)
            previous = path

    def button(self, key, label, enabled=True):
        # Swap entity after each click so the same control is selectable again.
        rr = self.rr
        previous = self.buttons.get(key)
        if previous:
            rr.log(previous, rr.Clear.flat(), static=True)
        self.token += 1
        path = f"guide/{key}/{self.token}"
        primary = label == "Next Sample"
        color = _GAME_MINT if primary else ("#315263" if enabled else "#233F43")
        tile = _game_button(label, 300, color, dark=primary)
        rr.log(path, rr.Image(np.array(tile)), static=True)
        self.buttons[key] = path
        if enabled:
            self.disabled.discard(key)
        else:
            self.disabled.add(key)

    def poll(self):
        if not self.events.empty():
            path = self.events.get()
            if path in self.buttons.values() and path.split("/")[1] not in self.disabled:
                key = path.split("/")[1]
                if key == "zero" and self.phase == "complete":
                    return "next"
                return key

    def reset_sample(self):
        """Retire the completed sample's controls and clear its reference geometry."""
        if self.phase != "complete":
            raise RuntimeError("Finish the current sample before switching.")
        self.mesh = self.last = self.last_zone = None
        self.detected_name = ""
        self.phase = "waiting" if self.bread else "release"
        self.button("zero", "Zero  /  hands off")
        if self.bread:
            self.scan_message = "Place the next bread in view and select Scan bread."
            self.button("scan", "Scan bread")
            self.clear_loaf()

    def clear_loaf(self):
        for entity in ("bread", "zones", "numbers"):
            self.rr.log("guide/loaf/" + entity, self.rr.Clear.flat())

    def scan(self, frame):
        import threading
        from .vision_vlm import scan_collection_bread

        if not self.bread or self.phase in ("scanning", "complete"):
            return
        self.mesh = self.last = self.last_zone = None
        self.clear_loaf()
        if frame is None:
            self.phase = "waiting"
            self.scan_message = "Camera not ready. Wait for a live frame and retry."
            self.button("scan", "Scan bread")
            return
        self.phase = "scanning"
        self.button("scan", "Scanning…", False)
        self.scan_message = "Checking the camera snapshot with Gemini. No touches are recorded."

        def check(snapshot):
            self.scan_results.put(scan_collection_bread(snapshot))

        threading.Thread(target=check, args=(frame.copy(),), daemon=True).start()

    def finish_scan(self):
        if self.phase != "scanning" or self.scan_results.empty():
            return
        from .vision_vlm import collection_bread_family

        det, reason = self.scan_results.get()
        if not reason:
            family = collection_bread_family(det.bread_type)
            self.mesh = _bread_guide_mesh(det, family, self.rounds)
        self.button("scan", "Rescan")
        if self.mesh is None:
            self.phase = "waiting"
            self.scan_message = reason or "Unclear outline. Show the whole bread and retry."
        else:
            self.label = family
            self.detected_name = det.bread_type
            self.phase = "release"
            self.rr.log("guide/loaf", self.rr.ViewCoordinates.RIGHT_HAND_Z_UP)
            self.scan_message = f"{det.bread_type} · {det.confidence:.0%}. Ready after release."
        print("[collect]", self.scan_message, flush=True)
        return self.mesh is not None

    def accepts(self, touching):
        # The placement grip must never become the first saved action.
        if self.phase == "release" and not touching:
            self.phase = "active"
        return self.phase == "active"

    def paint(self, saved, instruction, note=""):
        done = saved == self.rounds * self.steps
        zone, step = divmod(saved, self.steps)
        key = saved, note, instruction, self.mesh is not None, self.phase, self.scan_message
        if self.last == key:
            return
        self.last = key
        rr = self.rr
        if self.mesh is not None and self.last_zone != zone:
            vertices, faces, rgb, centers = self.mesh
            self.last_zone = zone
            colors = rgb.copy()
            delta = vertices[:, None, :2] - centers[None, :, :2]
            nearest = np.argmin((delta**2).sum(axis=2), axis=1)
            complete = nearest < zone
            colors[complete] = .58*colors[complete] + .42*np.array([35,195,135])
            active = nearest == zone
            colors[active] = .35*colors[active] + .65*np.array([255,190,40])
            rr.log("guide/loaf/bread", rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces,
                                                vertex_colors=colors))
            points = centers.copy()
            points[:,2] += 10
            rr.log("guide/loaf/zones", rr.Points3D(
                positions=points, radii=[7 if i == zone else 4 for i in range(self.rounds)],
                colors=[(64,225,166) if i < zone else (255,192,48) if i == zone
                        else (169,189,209) for i in range(self.rounds)]))
            rr.log("guide/loaf/numbers", rr.Points3D(
                positions=points, radii=.1, colors=[(8,30,36)],
                labels=[str(i+1) for i in range(self.rounds)], show_labels=True))
        img, draw, text = _tile(1100,100,_GAME_INK)
        text(20,49,f"{saved}/{self.rounds*self.steps}",43,_GAME_MINT,True,width=178)
        if done:
            self.phase = "complete"
            self.button("zero", "Next Sample")
            if self.bread:
                self.button("scan","Done",False)
            headline = f"Collection complete   ·   {self.rounds}/{self.rounds} rounds"
            note = "Saved locally. Choose Next Sample or close the window to finish."
        elif self.phase != "active":
            state = {"waiting":"Waiting for bread", "scanning":"Identifying bread…",
                     "release":"Lift all fingers"}[self.phase]
            headline = state + ("    ·    " + self.detected_name if self.phase == "release" else "")
            if not note.startswith(("Zeroing", "Zero failed")):
                note = "Release fully. Collection starts automatically." if self.phase == "release" else self.scan_message
        else:
            region = f"    ·    Zone {zone+1}" if self.mesh is not None else ""
            title = self.label.replace("_", " ").title()
            headline = f"Collecting    ·    {title}    ·    Round {zone+1}/{self.rounds}    ·    Step {step+1}/{self.steps}{region}"
            note = note or instruction
        text(214,30,headline,32,bold=True,width=858)
        text(214,73,note,24,_GAME_MUTED if done else _GAME_AMBER,width=858)
        rr.log("guide/status",rr.Image(np.array(img)),static=True)

    def close(self):
        self.closing.set()
        recording = self.rr.get_data_recording()
        if recording is not None:
            try:
                recording.flush(timeout_sec=3)
            except RuntimeError as exc:
                print(f"Could not refresh the final viewer frame: {exc}")


if __name__ == "__main__":
    sys.exit(main())
