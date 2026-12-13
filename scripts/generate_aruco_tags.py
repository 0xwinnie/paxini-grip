#!/usr/bin/env python3
"""Generate a printable 1:1 scale (300 DPI) 12 mm ArUco fingertip sticker sheet.

Prints DICT_4X4_50 markers for Paxini GEN4 fingertips (ID 0 = Ring-Tip, ID 1 = Little-Tip,
plus optional ID 2 / ID 3 for 4-finger dual-board setups) with 2 mm white quiet borders,
dashed cut guides, and a 50 mm calibration ruler bar to verify 100% print scale.

Usage:
    .venv/bin/python scripts/generate_aruco_tags.py
    .venv/bin/python scripts/generate_aruco_tags.py --out docs/aruco_fingertip_tags_300dpi.png --tag-mm 12
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np


def generate_aruco_sheet(
    out_path: Path,
    *,
    tag_mm: float = 12.0,
    quiet_mm: float = 2.0,
    dpi: int = 300,
    marker_specs: Sequence[Tuple[int, str]] = (
        (0, "ID 0 · Ring-Tip"),
        (1, "ID 1 · Little-Tip"),
        (2, "ID 2 · B2-Ring"),
        (3, "ID 3 · B2-Little"),
    ),
    copies_per_id: int = 4,
) -> Path:
    """Render a 300-DPI printable PNG sheet of ArUco DICT_4X4_50 fingertip tags."""
    px_per_mm = dpi / 25.4
    tag_px = max(24, int(round(tag_mm * px_per_mm)))
    quiet_px = max(8, int(round(quiet_mm * px_per_mm)))
    cell_px = tag_px + 2 * quiet_px
    gap_px = int(round(6.0 * px_per_mm))
    margin_px = int(round(14.0 * px_per_mm))
    header_px = int(round(22.0 * px_per_mm))
    label_h_px = int(round(6.0 * px_per_mm))
    footer_px = int(round(20.0 * px_per_mm))

    n_rows = len(marker_specs)
    n_cols = max(1, copies_per_id)
    width = 2 * margin_px + n_cols * cell_px + (n_cols - 1) * gap_px
    height = (
        margin_px
        + header_px
        + n_rows * (cell_px + label_h_px + gap_px)
        + footer_px
        + margin_px
    )
    sheet = np.full((height, width, 3), 255, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        sheet,
        f"Paxini-Grip Fingertip ArUco Stickers (DICT_4X4_50 · {tag_mm:.0f}x{tag_mm:.0f} mm @ {dpi} DPI)",
        (margin_px, margin_px + int(7 * px_per_mm)),
        font,
        0.55 * (dpi / 300.0),
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Print at 100% scale (Do NOT 'Fit to Page'). Cut on light gray borders & tape flat on back of sensor.",
        (margin_px, margin_px + int(14 * px_per_mm)),
        font,
        0.42 * (dpi / 300.0),
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    for r_idx, (m_id, label) in enumerate(marker_specs):
        y0 = margin_px + header_px + r_idx * (cell_px + label_h_px + gap_px)
        marker_gray = cv2.aruco.generateImageMarker(dictionary, int(m_id), tag_px)
        marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

        for c_idx in range(n_cols):
            x0 = margin_px + c_idx * (cell_px + gap_px)
            # Light gray cut box around white quiet zone
            cv2.rectangle(sheet, (x0, y0), (x0 + cell_px, y0 + cell_px), (185, 185, 185), 1)
            # Crisp black-and-white ArUco code inside quiet zone
            tx, ty = x0 + quiet_px, y0 + quiet_px
            sheet[ty : ty + tag_px, tx : tx + tag_px] = marker_bgr
            cv2.putText(
                sheet,
                label,
                (x0, y0 + cell_px + int(4.2 * px_per_mm)),
                font,
                0.36 * (dpi / 300.0),
                (55, 55, 55),
                1,
                cv2.LINE_AA,
            )

    # 50 mm calibration ruler bar at the bottom so user can verify 100% print scale
    ruler_mm = 50.0
    ruler_px = int(round(ruler_mm * px_per_mm))
    ry = height - margin_px - int(8 * px_per_mm)
    rx = margin_px
    cv2.line(sheet, (rx, ry), (rx + ruler_px, ry), (20, 20, 20), 2)
    for mm_tick in range(0, 51, 10):
        tx = rx + int(round(mm_tick * px_per_mm))
        tick_h = int(3.5 * px_per_mm) if mm_tick in (0, 50) else int(2.2 * px_per_mm)
        cv2.line(sheet, (tx, ry - tick_h), (tx, ry + tick_h), (20, 20, 20), 2)
    cv2.putText(
        sheet,
        "50 mm Scale Check (verify with ruler after printing)",
        (rx, ry + int(7.5 * px_per_mm)),
        font,
        0.42 * (dpi / 300.0),
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), sheet)
    if not ok:
        raise RuntimeError(f"Failed to write ArUco sheet to {out_path}")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("docs/aruco_fingertip_tags_300dpi.png"),
        help="Output PNG path (default: docs/aruco_fingertip_tags_300dpi.png).",
    )
    p.add_argument("--tag-mm", type=float, default=12.0, help="ArUco marker black-square width in mm (default: 12).")
    p.add_argument("--dpi", type=int, default=300, help="Print resolution DPI (default: 300).")
    p.add_argument("--copies", type=int, default=4, help="Copies per fingertip ID (default: 4).")
    args = p.parse_args(argv)
    saved = generate_aruco_sheet(args.out, tag_mm=args.tag_mm, dpi=args.dpi, copies_per_id=args.copies)
    print(f"Saved 1:1 printable {args.tag_mm:.0f} mm ArUco fingertip sticker sheet -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
