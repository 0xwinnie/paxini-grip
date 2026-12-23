"""Hybrid Vision (Fast Gemini Flash-Lite Anchor + 30 fps Local Tracker) for Rerun Tactile-Vision Bread QA.

Architecture:
  - Fast 30 fps local loop (`FastBreadTracker`): tracks the bread bounding box on EVERY webcam
    frame (< 2 ms/frame via multi-scale normalized cross-correlation + HSV crust-color verification
    + EMA smoothing). Keeps a short ring buffer of frames so when Gemini returns a detection for
    an earlier frame, the tracker immediately propagates the box forward to the live frame with
    ZERO visual lag — even while holding and moving the bread in your hand.
  - Smart Gemini VLM anchor (`gemini-flash-lite-latest` with `thinkingLevel: MINIMAL` and persistent
    HTTP keep-alive session, ~1.0–1.7 s latency): tightly bounds ONLY the bread (excluding hands,
    fingers, clothing, and background), identifies the bread type, and provides a visual crust
    verdict. Re-anchors every ~2.0 s or immediately if tracking loses lock.
  - Zero-crash offline fallback: if `GEMINI_API_KEY` is unset or Wi-Fi drops, falls back to
    OpenCV saturation segmentation + tracking so Rerun never stalls.
"""
from __future__ import annotations

import base64
from collections import deque
import json
import os
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .vision import crust_colour, segment_object

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
_FALLBACK_GEMINI_MODELS = ("gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

_BREAD_PROMPT = (
    "Locate the bread, pastry, or raw/fresh/proofed bread dough piece in this live bakery QA camera frame. "
    "Treat raw unbaked dough balls/loaves as valid bread (`has_bread: true`, `bread_type: \"Fresh Dough\"`). "
    "box_2d MUST tightly enclose the ENTIRE visible bread/dough from edge to edge (do not cut off corners or bottom), "
    "while excluding fingers, hands, cast shadows, clothing, and desk background. "
    "Return ONLY valid JSON with these exact keys:\n"
    "{\n"
    '  "has_bread": true or false,\n'
    '  "bread_type": "short specific name e.g. Fresh Dough, Crusty Baguette, Baguette Slice, Soft Roll, Croissant, Sourdough, or None",\n'
    '  "shape": "elongated" or "round" or "slice" or "crescent" or "rectangular",\n'
    '  "est_size_mm": [length_mm, width_mm, height_mm] estimated real size in mm,\n'
    '  "confidence": 0.0 to 1.0,\n'
    '  "box_2d": [ymin, xmin, ymax, xmax] in 0..1000 integer coordinates (or [0,0,0,0] if no bread),\n'
    '  "visual_quality": "brief 5-10 word visual assessment of crust/dough surface color and shape",\n'
    '  "visual_ok": true or false\n'
    "}"
)

_HTTP_SESSION_LOCK = threading.Lock()
_HTTP_SESSION = None


def _get_http_session():
    """Reuse a persistent requests.Session so TLS handshakes are skipped between Gemini calls."""
    global _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is None:
            import requests

            _HTTP_SESSION = requests.Session()
        return _HTTP_SESSION


@dataclass
class BreadVisionDetection:
    """Latest bread detection + live-tracked bounding box, real silhouette & physical size."""

    has_bread: bool
    bread_type: str
    confidence: float
    bbox_xyxy: Optional[Tuple[int, int, int, int]]  # (x1, y1, x2, y2) pixels
    visual_quality: str
    visual_ok: bool
    browning_index: float = float("nan")
    source: str = "opencv"                          # "gemini", "gemini+track", or "opencv"
    timestamp_s: float = 0.0
    error: str = ""
    track_score: float = 1.0
    shape: str = "elongated"                        # "elongated", "round", "slice", "crescent", "rectangular"
    est_size_mm: Optional[Tuple[float, float, float]] = None  # (length_mm, width_mm, height_mm)
    silhouette_mask: Optional[np.ndarray] = None    # 2D uint8 (H, W) binary mask inside bbox_xyxy
    crust_rgb: Optional[Tuple[int, int, int]] = None
    texture_rgb: Optional[np.ndarray] = None        # 3D uint8 (H, W, 3) RGB texture sampled from real bread
    contour_uv: Optional[List[Tuple[float, float]]] = None  # Normalized closed bread silhouette outline in bbox (u, v)


_PLACEHOLDER_PREFIXES = ("paste_", "your_", "sk-xxx", "replace_")


def _is_valid_key(val: str) -> bool:
    s = val.strip()
    if len(s) < 12:
        return False
    low = s.lower()
    return not any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _read_dotenv(repo_root: Optional[Path] = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    search_roots = [repo_root] if repo_root is not None else [Path.cwd(), Path(__file__).resolve().parents[1]]
    for root in search_roots:
        env_file = root / ".env"
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in out:
                out[k] = v
    return out


def load_gemini_api_key(repo_root: Optional[Path] = None) -> Optional[str]:
    """Read GEMINI_API_KEY (or GOOGLE_API_KEY) from env or `.env`, ignoring placeholders."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if _is_valid_key(val):
            return val

    dotenv = _read_dotenv(repo_root)
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = dotenv.get(env_name, "").strip()
        if _is_valid_key(val):
            return val
    return None


def load_gemini_model(default: str = DEFAULT_GEMINI_MODEL, repo_root: Optional[Path] = None) -> str:
    """Read GEMINI_MODEL from env or `.env`, defaulting to cheap `gemini-flash-lite-latest`."""
    val = os.environ.get("GEMINI_MODEL", "").strip()
    if val:
        return val
    dotenv = _read_dotenv(repo_root)
    return dotenv.get("GEMINI_MODEL", "").strip() or default


def parse_gemini_bread_json(
    text: str,
    img_w: int,
    img_h: int,
    *,
    browning_index: float = float("nan"),
) -> BreadVisionDetection:
    """Parse Gemini's JSON response (handling code fences, 0..1000 or 0..1 boxes) into pixel bbox."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(ln for ln in lines if not ln.strip().startswith("```")).strip()

    data = json.loads(cleaned)
    if isinstance(data, list) and data:
        data = data[0]

    has_bread = bool(data.get("has_bread", False))
    bread_type = str(data.get("bread_type") or ("Bread" if has_bread else "None")).strip()
    conf = float(np.clip(float(data.get("confidence", 0.0)), 0.0, 1.0))
    vis_q = str(data.get("visual_quality") or ("Looks normal" if has_bread else "No bread detected")).strip()
    vis_ok = bool(data.get("visual_ok", has_bread))

    raw_shape = str(data.get("shape") or "").strip().lower()
    if raw_shape not in ("elongated", "round", "slice", "crescent", "rectangular"):
        bt_low = bread_type.lower()
        if "slice" in bt_low:
            raw_shape = "slice"
        elif "croissant" in bt_low:
            raw_shape = "crescent"
        elif any(k in bt_low for k in ("roll", "bun", "boule", "round")):
            raw_shape = "round"
        elif any(k in bt_low for k in ("toast", "sandwich", "loaf", "square")):
            raw_shape = "rectangular"
        else:
            raw_shape = "elongated"

    est_size: Optional[Tuple[float, float, float]] = None
    raw_sz = data.get("est_size_mm")
    if isinstance(raw_sz, (list, tuple)) and len(raw_sz) == 3:
        try:
            l_mm = float(np.clip(float(raw_sz[0]), 35.0, 320.0))
            w_mm = float(np.clip(float(raw_sz[1]), 25.0, 220.0))
            h_mm = float(np.clip(float(raw_sz[2]), 12.0, 110.0))
            est_size = (l_mm, w_mm, h_mm)
        except (TypeError, ValueError):
            est_size = None

    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    raw_box = data.get("box_2d")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 1 and isinstance(raw_box[0], (list, tuple)):
        raw_box = raw_box[0]
    if has_bread and isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        vals = [float(v) for v in raw_box]
        denom = 1.0 if (max(vals) <= 1.05 and max(vals) > 0.0) else 1000.0
        ymin, xmin, ymax, xmax = vals
        x1 = int(np.clip(round(xmin / denom * img_w), 0, max(0, img_w - 1)))
        y1 = int(np.clip(round(ymin / denom * img_h), 0, max(0, img_h - 1)))
        x2 = int(np.clip(round(xmax / denom * img_w), 0, max(0, img_w - 1)))
        y2 = int(np.clip(round(ymax / denom * img_h), 0, max(0, img_h - 1)))
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        if (x2 - x1) >= 12 and (y2 - y1) >= 12:
            bbox_xyxy = (x1, y1, x2, y2)
        else:
            has_bread = False

    # Reconcile est_size_mm width/length aspect ratio with the actual camera bounding box
    if has_bread and bbox_xyxy is not None:
        bw = max(1.0, float(bbox_xyxy[2] - bbox_xyxy[0]))
        bh = max(1.0, float(bbox_xyxy[3] - bbox_xyxy[1]))
        aspect_hw = float(np.clip(bh / bw, 0.28, 2.2))
        if est_size is None:
            base_len = 68.0 if raw_shape == "slice" else (95.0 if raw_shape == "round" else 170.0)
            base_h = 20.0 if raw_shape == "slice" else (48.0 if raw_shape == "round" else 52.0)
            est_size = (base_len, float(np.clip(base_len * aspect_hw, 30.0, 180.0)), base_h)
        else:
            l_mm, _, h_mm = est_size
            w_mm = float(np.clip(l_mm * aspect_hw, 28.0, 200.0))
            if raw_shape == "slice":
                h_mm = min(h_mm, 28.0)
            est_size = (l_mm, w_mm, h_mm)

    return BreadVisionDetection(
        has_bread=has_bread and bbox_xyxy is not None,
        bread_type=bread_type if (has_bread and bbox_xyxy is not None) else "No Bread",
        confidence=conf if (has_bread and bbox_xyxy is not None) else 0.0,
        bbox_xyxy=bbox_xyxy,
        visual_quality=vis_q,
        visual_ok=vis_ok,
        browning_index=browning_index,
        source="gemini",
        timestamp_s=time.monotonic(),
        shape=raw_shape,
        est_size_mm=est_size if (has_bread and bbox_xyxy is not None) else None,
    )


def extract_bread_silhouette(
    img_bgr: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    *,
    shape_hint: str = "elongated",
    max_dim: int = 88,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int]]]:
    """Extract the real 2D silhouette mask & median crust RGB inside `bbox_xyxy` via fast GrabCut.

    Falls back smoothly to a shape-matched elliptical mask if contrast is very low.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
    y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
    bw, bh = max(2, x2 - x1), max(2, y2 - y1)

    fg_box: Optional[np.ndarray] = None
    crust_rgb: Optional[Tuple[int, int, int]] = None

    if cv2 is not None and bw >= 16 and bh >= 16:
        try:
            pad_x = max(6, int(bw * 0.14))
            pad_y = max(6, int(bh * 0.14))
            rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            roi = img_bgr[ry1:ry2, rx1:rx2]
            rh, rw = roi.shape[:2]
            s = min(1.0, float(max_dim) / max(1, rw, rh))
            small = cv2.resize(
                roi,
                (max(12, int(round(rw * s))), max(12, int(round(rh * s)))),
                interpolation=cv2.INTER_AREA,
            )
            sh, sw = small.shape[:2]
            bx1 = max(1, int(round((x1 - rx1) * s)))
            by1 = max(1, int(round((y1 - ry1) * s)))
            bx2 = min(sw - 1, max(bx1 + 4, int(round((x2 - rx1) * s))))
            by2 = min(sh - 1, max(by1 + 4, int(round((y2 - ry1) * s))))
            rect = (bx1, by1, bx2 - bx1, by2 - by1)

            if rect[2] >= 4 and rect[3] >= 4:
                gc_mask = np.zeros((sh, sw), np.uint8)
                bgd = np.zeros((1, 65), np.float64)
                fgd = np.zeros((1, 65), np.float64)
                cv2.grabCut(small, gc_mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
                fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                cand = fg[by1:by2, bx1:bx2]
                # Keep largest connected component to drop stray background blobs
                n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
                if n_lbl > 1:
                    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                    cand = np.where(labels == best, 255, 0).astype(np.uint8)
                cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                fill = float(np.count_nonzero(cand)) / max(1, cand.size)
                if 0.18 <= fill <= 0.96:
                    fg_box = cand
                    crop_small = small[by1:by2, bx1:bx2]
                    px = crop_small[cand > 0]
                    if len(px) >= 10:
                        b_med, g_med, r_med = np.median(px, axis=0)
                        crust_rgb = (int(r_med), int(g_med), int(b_med))
        except Exception:
            fg_box = None

    if fg_box is None:
        # Clean aspect-matched fallback mask
        gh = max(12, min(40, int(round(32 * bh / max(1, bw)))))
        gw = 32
        yy, xx = np.mgrid[0:gh, 0:gw]
        xn = (xx + 0.5) / gw * 2.0 - 1.0
        yn = (yy + 0.5) / gh * 2.0 - 1.0
        if shape_hint == "rectangular":
            inside = (np.abs(xn) ** 4 + np.abs(yn) ** 4) <= 0.92
        else:
            inside = (xn * xn + yn * yn) <= 0.95
        fg_box = np.where(inside, 255, 0).astype(np.uint8)

    if crust_rgb is None:
        sub = img_bgr[y1:y2, x1:x2]
        if sub.size > 0:
            b_med, g_med, r_med = np.median(sub.reshape(-1, 3), axis=0)
            crust_rgb = (int(r_med), int(g_med), int(b_med))

    return fg_box, crust_rgb


def refine_bbox_and_contour(
    img_bgr: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    silhouette_mask: np.ndarray,
) -> Tuple[Tuple[int, int, int, int], np.ndarray, Optional[List[Tuple[float, float]]]]:
    """Tight-snap a loose Gemini bbox onto the segmented GrabCut bread contour & return normalized outline.

    Safely guards against collapsing onto tiny noise specs (requires >=45% width & height retention)
    and returns ``(refined_bbox_xyxy, cropped_silhouette_mask, contour_uv)``.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    mask = (np.asarray(silhouette_mask) > 0).astype(np.uint8) * 255
    mh, mw = mask.shape[:2]

    ys, xs = np.nonzero(mask)
    if len(xs) < 12 or mw < 4 or mh < 4:
        return bbox_xyxy, mask, None

    # Map tight silhouette extents back into full-image pixel coords with 3 px breathing margin
    sx = bw / float(mw)
    sy = bh / float(mh)
    mx1, mx2 = int(xs.min()), int(xs.max())
    my1, my2 = int(ys.min()), int(ys.max())
    nx1 = int(np.clip(round(x1 + mx1 * sx) - 3, 0, w - 2))
    ny1 = int(np.clip(round(y1 + my1 * sy) - 3, 0, h - 2))
    nx2 = int(np.clip(round(x1 + (mx2 + 1) * sx) + 3, nx1 + 2, w - 1))
    ny2 = int(np.clip(round(y1 + (my2 + 1) * sy) + 3, ny1 + 2, h - 1))

    # Only accept tight-snap when it stays well-formed (>=45% of original box span)
    nbw, nbh = nx2 - nx1, ny2 - ny1
    if nbw >= 0.45 * bw and nbh >= 0.45 * bh and nbw >= 20 and nbh >= 20:
        refined_box = (nx1, ny1, nx2, ny2)
        refined_sil = mask[my1 : my2 + 1, mx1 : mx2 + 1].copy()
    else:
        refined_box = bbox_xyxy
        refined_sil = mask

    contour_uv: Optional[List[Tuple[float, float]]] = None
    if cv2 is not None and refined_sil.size > 0:
        cnts, _ = cv2.findContours(refined_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            best = max(cnts, key=cv2.contourArea)
            peri = cv2.arcLength(best, True)
            if peri > 4.0:
                approx = cv2.approxPolyDP(best, 0.012 * peri, True).reshape(-1, 2)
                if len(approx) >= 4:
                    sh, sw = refined_sil.shape[:2]
                    pts = [
                        (float(np.clip(px / max(1.0, sw - 1.0), 0.0, 1.0)), float(np.clip(py / max(1.0, sh - 1.0), 0.0, 1.0)))
                        for px, py in approx
                    ]
                    pts.append(pts[0])  # close polygon cleanly
                    contour_uv = pts

    return refined_box, refined_sil, contour_uv


def detect_bread_gemini(
    img_bgr: np.ndarray,
    api_key: str,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout_s: float = 6.5,
) -> BreadVisionDetection:
    """Call Gemini Flash-Lite (`thinkingLevel=MINIMAL`) on one 480 px JPEG snapshot."""
    if cv2 is None:
        raise ImportError("OpenCV (cv2) is required for vision encoding")

    h, w = img_bgr.shape[:2]
    # 480 px wide JPEG keeps vision accuracy razor-sharp while cutting upload & VLM latency
    scale = min(1.0, 480.0 / max(1, w))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else img_bgr
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode webcam frame")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    base_gen_cfg = {
        "temperature": 0.0,
        "maxOutputTokens": 200,
        "responseMimeType": "application/json",
    }
    payload_fast = {
        "contents": [
            {
                "parts": [
                    {"text": _BREAD_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {**base_gen_cfg, "thinkingConfig": {"thinkingLevel": "MINIMAL"}},
    }
    session = _get_http_session()
    models_to_try = [model] + [m for m in _FALLBACK_GEMINI_MODELS if m != model]
    resp = None
    last_err = ""
    for candidate in models_to_try:
        url = _GEMINI_ENDPOINT.format(model=candidate)
        resp = session.post(url, params={"key": api_key}, json=payload_fast, timeout=timeout_s)
        if resp.status_code == 400:
            # Older model that doesn't accept thinkingLevel — retry once without thinkingConfig
            payload_plain = {**payload_fast, "generationConfig": base_gen_cfg}
            resp = session.post(url, params={"key": api_key}, json=payload_plain, timeout=timeout_s)
        if resp.status_code == 200:
            break
        last_err = f"Gemini API ({candidate}) HTTP {resp.status_code}: {resp.text[:240]}"
        if resp.status_code not in (404, 429, 503):
            raise RuntimeError(last_err)
    if resp is None or resp.status_code != 200:
        raise RuntimeError(last_err or "Gemini API request failed")
    body = resp.json()
    try:
        text = body["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected Gemini response structure: {body}") from e

    det = parse_gemini_bread_json(text, w, h)
    if det.bbox_xyxy is not None:
        sil, crust_rgb = extract_bread_silhouette(img_bgr, det.bbox_xyxy, shape_hint=det.shape)
        ref_box, ref_sil, contour_uv = refine_bbox_and_contour(img_bgr, det.bbox_xyxy, sil)
        det.bbox_xyxy = ref_box
        det.silhouette_mask = ref_sil
        det.crust_rgb = crust_rgb
        det.contour_uv = contour_uv
        x1, y1, x2, y2 = ref_box
        # Keep est_size_mm aspect ratio synced to the tight-snapped box
        if det.est_size_mm is not None:
            l_mm, _, h_mm = det.est_size_mm
            aspect_hw = float(np.clip((y2 - y1) / max(1.0, float(x2 - x1)), 0.28, 2.2))
            det.est_size_mm = (l_mm, float(np.clip(l_mm * aspect_hw, 28.0, 200.0)), h_mm)
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size > 0:
            tex_bgr = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
            det.texture_rgb = tex_bgr[:, :, ::-1].copy()
        # Compute CIE L*a*b* browning index strictly on the segmented bread silhouette
        full_mask = np.zeros((h, w), dtype=np.uint8)
        sil_full = cv2.resize(ref_sil, (max(1, x2 - x1), max(1, y2 - y1)), interpolation=cv2.INTER_NEAREST)
        full_mask[y1:y2, x1:x2] = sil_full
        cc = crust_colour(img_bgr, mask=full_mask)
        det.browning_index = float(cc.get("vis_browning_index", float("nan")))
    return det


def detect_bread_local_cv(img_bgr: np.ndarray) -> BreadVisionDetection:
    """Fast offline OpenCV fallback: segments warm/golden bread blob & computes browning index."""
    if cv2 is None:
        return BreadVisionDetection(False, "No Bread", 0.0, None, "OpenCV unavailable", False, source="opencv")
    h, w = img_bgr.shape[:2]
    mask = segment_object(img_bgr)
    area_frac = float(np.count_nonzero(mask)) / max(1, h * w)
    if area_frac < 0.03 or area_frac > 0.85:
        return BreadVisionDetection(
            False, "No Bread", 0.0, None, "No bread contour in frame", False, source="opencv", timestamp_s=time.monotonic()
        )
    ys, xs = np.nonzero(mask)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    sil = mask[y1 : y2 + 1, x1 : x2 + 1].copy()
    sub = img_bgr[y1 : y2 + 1, x1 : x2 + 1]
    px = sub[sil > 0]
    crust_rgb = (int(np.median(px[:, 2])), int(np.median(px[:, 1])), int(np.median(px[:, 0]))) if len(px) >= 10 else None
    tex_rgb = cv2.resize(sub, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy() if sub.size > 0 else None
    bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    est_len = 140.0
    est_w = float(np.clip(est_len * bh / bw, 35.0, 160.0))
    cc = crust_colour(img_bgr, mask=mask)
    bi = float(cc.get("vis_browning_index", float("nan")))
    vis_ok = bool(np.isfinite(bi) and 30.0 <= bi <= 120.0)
    return BreadVisionDetection(
        has_bread=True,
        bread_type="Bread (Local CV)",
        confidence=0.70,
        bbox_xyxy=(x1, y1, x2, y2),
        visual_quality=f"Browning Index {bi:.0f} ({'golden OK' if vis_ok else 'check color'})" if np.isfinite(bi) else "Segmented loaf",
        visual_ok=vis_ok,
        browning_index=bi,
        source="opencv",
        timestamp_s=time.monotonic(),
        shape="round" if 0.75 <= (bh / bw) <= 1.35 else "elongated",
        est_size_mm=(est_len, est_w, 46.0),
        silhouette_mask=sil,
        crust_rgb=crust_rgb,
        texture_rgb=tex_rgb,
    )


class FastBreadTracker:
    """Real-time (< 2 ms/frame) multi-scale template + HSV bread-color tracker.

    Bridges between Gemini anchor frames at full 30 fps AND catches up through frames
    captured while a Gemini HTTP request was in flight, eliminating bounding-box lag.
    """

    def __init__(self, work_width: int = 320):
        self.work_width = work_width
        self._scale = 1.0
        self._template: Optional[np.ndarray] = None      # BGR inner-crop template (half-res)
        self._hsv_hist: Optional[np.ndarray] = None      # 2D Hue-Sat histogram of bread interior
        self._anchor_size: Optional[Tuple[float, float]] = None  # (bw, bh) at init (prevents scale runaway)
        self._box_f: Optional[np.ndarray] = None         # [cx, cy, bw, bh] in full-res coords
        self._lost_frames = 0
        self.last_score = 0.0

    @property
    def active(self) -> bool:
        return self._template is not None and self._box_f is not None

    def reset(self) -> None:
        self._template = None
        self._hsv_hist = None
        self._box_f = None
        self._lost_frames = 0
        self.last_score = 0.0

    def _downscale(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        s = min(1.0, float(self.work_width) / max(1, w))
        if s < 0.99:
            small = cv2.resize(frame_bgr, (max(16, int(round(w * s))), max(16, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
        return small, s

    def init(self, frame_bgr: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> bool:
        if cv2 is None:
            return False
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
        y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
        bw, bh = x2 - x1, y2 - y1
        if bw < 16 or bh < 16:
            self.reset()
            return False

        small, s = self._downscale(frame_bgr)
        sh, sw = small.shape[:2]
        sx1, sy1 = int(round(x1 * s)), int(round(y1 * s))
        sx2, sy2 = int(round(x2 * s)), int(round(y2 * s))
        sbw, sbh = sx2 - sx1, sy2 - sy1
        if sbw < 10 or sbh < 10:
            self.reset()
            return False

        # Trim 8% margin so the template locks onto bread texture rather than background border
        mx, my = max(1, int(sbw * 0.08)), max(1, int(sbh * 0.08))
        tx1, ty1 = min(sw - 6, sx1 + mx), min(sh - 6, sy1 + my)
        tx2, ty2 = max(tx1 + 6, sx2 - mx), max(ty1 + 6, sy2 - my)
        tpl = small[ty1:ty2, tx1:tx2].copy()
        if tpl.size == 0 or tpl.shape[0] < 6 or tpl.shape[1] < 6:
            self.reset()
            return False

        hsv_roi = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
        # Filter out near-black clothing/shadows from bread histogram
        val_mask = cv2.inRange(hsv_roi, (0, 20, 45), (180, 255, 255))
        if int(np.count_nonzero(val_mask)) < 15:
            val_mask = None
        hist = cv2.calcHist([hsv_roi], [0, 1], val_mask, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1.0, cv2.NORM_MINMAX)

        self._scale = s
        self._template = tpl
        self._hsv_hist = hist
        self._anchor_size = (float(bw), float(bh))
        self._box_f = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5, float(bw), float(bh)], dtype=float)
        self._lost_frames = 0
        self.last_score = 1.0
        return True

    def update(
        self,
        frame_bgr: np.ndarray,
        *,
        allow_adapt: bool = True,
        smooth: bool = True,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        """Track the bread into `frame_bgr`. Returns `(bbox_xyxy or None, confidence)`."""
        if cv2 is None or not self.active or self._template is None or self._box_f is None:
            return None, 0.0

        h, w = frame_bgr.shape[:2]
        small, s = self._downscale(frame_bgr)
        sh, sw = small.shape[:2]

        cx_s = self._box_f[0] * s
        cy_s = self._box_f[1] * s
        bw_s = self._box_f[2] * s
        bh_s = self._box_f[3] * s

        # Search window: generous ±0.75× box size (minimum ±55 px at work_width) to track quick hand motion
        pad_x = max(55.0, bw_s * 0.75)
        pad_y = max(55.0, bh_s * 0.75)
        rx1 = max(0, int(round(cx_s - bw_s * 0.5 - pad_x)))
        ry1 = max(0, int(round(cy_s - bh_s * 0.5 - pad_y)))
        rx2 = min(sw, int(round(cx_s + bw_s * 0.5 + pad_x)))
        ry2 = min(sh, int(round(cy_s + bh_s * 0.5 + pad_y)))
        search = small[ry1:ry2, rx1:rx2]

        th0, tw0 = self._template.shape[:2]
        best_val = -1.0
        best_loc = None
        best_scale = 1.0
        best_tw, best_th = tw0, th0

        # 3-scale template match handles moving bread closer/farther from webcam
        best_rank = -2.0
        for sc in (0.94, 1.0, 1.06):
            tw = max(6, int(round(tw0 * sc)))
            th = max(6, int(round(th0 * sc)))
            if search.shape[0] <= th + 1 or search.shape[1] <= tw + 1:
                continue
            tpl_s = self._template if sc == 1.0 else cv2.resize(self._template, (tw, th), interpolation=cv2.INTER_LINEAR)
            res = cv2.matchTemplate(search, tpl_s, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            # Small preference for 1.0x prevents scale jitter on low-texture surfaces
            rank = float(max_val) + (0.015 if sc == 1.0 else 0.0)
            if rank > best_rank:
                best_rank = rank
                best_val = float(max_val)
                best_loc = max_loc
                best_scale = sc
                best_tw, best_th = tw, th

        if best_loc is None:
            self._lost_frames += 1
            self.last_score = 0.0
            if self._lost_frames >= 12:
                self.reset()
            return self._current_xyxy(w, h), 0.0

        # Verify candidate color consistency against bread HSV histogram (prevents snapping to dark clothing)
        cand_x1 = rx1 + best_loc[0]
        cand_y1 = ry1 + best_loc[1]
        cand_patch = small[cand_y1 : cand_y1 + best_th, cand_x1 : cand_x1 + best_tw]
        color_score = 1.0
        if self._hsv_hist is not None and cand_patch.size > 0:
            hsv_c = cv2.cvtColor(cand_patch, cv2.COLOR_BGR2HSV)
            bp = cv2.calcBackProject([hsv_c], [0, 1], self._hsv_hist, [0, 180, 0, 256], 1.0)
            color_score = float(np.clip(np.mean(bp) * 2.2, 0.0, 1.0))

        fused_score = 0.78 * max(0.0, best_val) + 0.22 * color_score
        self.last_score = fused_score

        # Reject matches that wander onto dark clothing / non-bread background; hold steady during hand occlusion
        if color_score < 0.24 or fused_score < 0.40:
            self._lost_frames += 1
            if self._lost_frames >= 35:
                self.reset()
                return None, fused_score
            return self._current_xyxy(w, h), fused_score

        self._lost_frames = 0
        # Hand-approach guard: when fingers descend over the bread BEFORE force hits threshold,
        # similarity drops into [0.40, 0.56). Hold box rock-steady instead of dragging it with the hand!
        if smooth and fused_score < 0.56:
            return self._current_xyxy(w, h), fused_score

        # Map template center back to full-res coordinates; derive size from anchor (no runaway compounding)
        new_cx = (cand_x1 + best_tw * 0.5) / s
        new_cy = (cand_y1 + best_th * 0.5) / s
        base_bw, base_bh = self._anchor_size if self._anchor_size is not None else (self._box_f[2], self._box_f[3])
        new_bw = float(np.clip(base_bw * best_scale, 28.0, w * 0.92))
        new_bh = float(np.clip(base_bh * best_scale, 28.0, h * 0.92))

        if smooth:
            # Stationary deadband: suppress tiny < 3.5 px pixel jitter so box stays laser-locked on resting bread!
            shift_px = float(np.hypot(new_cx - self._box_f[0], new_cy - self._box_f[1]))
            if shift_px >= 3.5:
                a_pos = 0.55 if fused_score >= 0.65 else 0.30
                self._box_f[0] = (1.0 - a_pos) * self._box_f[0] + a_pos * new_cx
                self._box_f[1] = (1.0 - a_pos) * self._box_f[1] + a_pos * new_cy
            if abs(new_bw - self._box_f[2]) >= 6.0 or abs(new_bh - self._box_f[3]) >= 6.0:
                a_sz = 0.18
                self._box_f[2] = (1.0 - a_sz) * self._box_f[2] + a_sz * new_bw
                self._box_f[3] = (1.0 - a_sz) * self._box_f[3] + a_sz * new_bh
        else:
            self._box_f[:] = (new_cx, new_cy, new_bw, new_bh)

        # Gentle online appearance adaptation ONLY on very high-confidence untouched frames
        if allow_adapt and fused_score >= 0.78 and cand_patch.shape[:2] == self._template.shape[:2]:
            self._template = cv2.addWeighted(self._template, 0.95, cand_patch, 0.05, 0.0)

        return self._current_xyxy(w, h), fused_score

    def _current_xyxy(self, img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
        if self._box_f is None:
            return None
        cx, cy, bw, bh = self._box_f
        x1 = int(np.clip(round(cx - bw * 0.5), 0, img_w - 2))
        y1 = int(np.clip(round(cy - bh * 0.5), 0, img_h - 2))
        x2 = int(np.clip(round(cx + bw * 0.5), x1 + 2, img_w - 1))
        y2 = int(np.clip(round(cy + bh * 0.5), y1 + 2, img_h - 1))
        return (x1, y1, x2, y2)


def crop_bbox_roi(frame_bgr: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """Return a clean copy of the bread ROI inside `bbox_xyxy`."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
    y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return None
    return frame_bgr[y1:y2, x1:x2].copy()


def locate_touch_in_roi(
    live_bgr: np.ndarray,
    live_bbox: Tuple[int, int, int, int],
    ref_roi_bgr: Optional[np.ndarray],
    *,
    diff_thr: int = 16,
) -> Optional[Tuple[float, float, float, float]]:
    """Locate where a fingertip enters/deforms the bread box via aligned-ROI diff.

    Returns ``None`` when no real fingertip/deformation motion occurred inside the bread box
    (used to prevent phantom QA passes when the user did NOT touch the bread!).
    """
    if cv2 is None or ref_roi_bgr is None or ref_roi_bgr.size == 0:
        return None
    x1, y1, x2, y2 = live_bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 16:
        return None
    live_roi = crop_bbox_roi(live_bgr, live_bbox)
    if live_roi is None:
        return None

    rh, rw = ref_roi_bgr.shape[:2]
    if live_roi.shape[:2] != (rh, rw):
        live_roi = cv2.resize(live_roi, (rw, rh), interpolation=cv2.INTER_LINEAR)

    roi_live_b = cv2.GaussianBlur(live_roi, (7, 7), 0)
    roi_ref_b = cv2.GaussianBlur(ref_roi_bgr, (7, 7), 0)
    diff = cv2.absdiff(roi_live_b, roi_ref_b)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, diff_thr, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n_px = int(np.count_nonzero(mask))
    if n_px >= max(16, int(0.0035 * rw * rh)):
        weights = gray.astype(float) * (mask > 0)
        tot = float(weights.sum())
        if tot > 1e-6:
            yy, xx = np.indices(gray.shape, dtype=float)
            cx_n = float(np.clip((xx * weights).sum() / tot / max(1, rw), 0.08, 0.92))
            cy_n = float(np.clip((yy * weights).sum() / tot / max(1, rh), 0.08, 0.92))
            return (x1 + cx_n * bw, y1 + cy_n * bh, cx_n, cy_n)

    # Matte-black wearable glove fallback: if the operator's black glove was already hovering
    # over bright dough/bread when ref_roi updated, frame-diff can be small even while the black
    # glove visibly occludes the bright dough/bread inside the box.
    live_gray = cv2.cvtColor(roi_live_b, cv2.COLOR_BGR2GRAY)
    bright_bg = float(np.percentile(live_gray, 75))
    if bright_bg >= 95.0:
        dark_mask = (live_gray < 52).astype(np.uint8) * 255
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        dark_frac = float(np.count_nonzero(dark_mask)) / max(1.0, float(rw * rh))
        if 0.035 <= dark_frac <= 0.80:
            yy, xx = np.indices(live_gray.shape, dtype=float)
            w_dark = (dark_mask > 0).astype(float)
            tot_d = float(w_dark.sum())
            if tot_d > 0.0:
                cx_n = float(np.clip((xx * w_dark).sum() / tot_d / max(1, rw), 0.08, 0.92))
                cy_n = float(np.clip((yy * w_dark).sum() / tot_d / max(1, rh), 0.08, 0.92))
                return (x1 + cx_n * bw, y1 + cy_n * bh, cx_n, cy_n)
    return None


def locate_touch_in_bbox(
    live_bgr: np.ndarray,
    ref_bgr: Optional[np.ndarray],
    bbox_xyxy: Tuple[int, int, int, int],
    *,
    diff_thr: int = 24,
) -> Optional[Tuple[float, float, float, float]]:
    """Backwards-compatible full-frame diff wrapper (delegates to aligned ROI diff)."""
    if ref_bgr is None:
        return None
    ref_roi = crop_bbox_roi(ref_bgr, bbox_xyxy) if ref_bgr.shape == live_bgr.shape else ref_bgr
    return locate_touch_in_roi(live_bgr, bbox_xyxy, ref_roi, diff_thr=diff_thr)


DEFAULT_ARUCO_FINGER_MAP: Dict[int, str] = {
    0: "Ring-Tip",
    1: "Little-Tip",
    2: "B2-Ring-Tip",
    3: "B2-Little-Tip",
}


def build_aruco_finger_map(finger_names: Optional[List[str]] = None) -> Dict[int, str]:
    """Build an ArUco ID -> active fingertip name map matching the connected 2- or 4-finger glove.

    Always preserves ``0 -> Ring-Tip`` and ``1 -> Little-Tip`` when present, and binds ``2`` and ``3``
    to the remaining connected fingers (e.g., ``Index-Tip`` & ``Thumb-Tip`` on a 4-finger single-board
    glove, or ``B2-Ring-Tip`` & ``B2-Little-Tip`` on a dual-board setup).
    """
    if not finger_names:
        return dict(DEFAULT_ARUCO_FINGER_MAP)
    names = list(finger_names)
    mapping: Dict[int, str] = {}
    used = set()
    # Keep established ID 0 / ID 1 bindings for Ring-Tip & Little-Tip
    for mid, preferred in ((0, "Ring-Tip"), (1, "Little-Tip")):
        if preferred in names:
            mapping[mid] = preferred
            used.add(preferred)
    # Prefer Index-Tip on ID 2 and Thumb-Tip on ID 3 for 4-finger single-board glove
    remaining = [n for n in names if n not in used]
    preferred_extra = ["Index-Tip", "Thumb-Tip", "Middle-Tip", "B2-Ring-Tip", "B2-Little-Tip"]
    ordered_rem = [n for n in preferred_extra if n in remaining] + [n for n in remaining if n not in preferred_extra]
    next_id = 0
    for fn in ordered_rem:
        while next_id in mapping:
            next_id += 1
        mapping[next_id] = fn
        next_id += 1
    return mapping
_ARUCO_DETECTOR_CACHE = None


def _get_aruco_detector():
    """Return a cached OpenCV DICT_4X4_50 detector tuned for 12 mm fingertip stickers."""
    global _ARUCO_DETECTOR_CACHE
    if cv2 is None or not hasattr(cv2, "aruco"):
        return None
    if _ARUCO_DETECTOR_CACHE is None:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "ArucoDetector"):
            params = cv2.aruco.DetectorParameters()
            params.minMarkerPerimeterRate = 0.008
            params.adaptiveThreshWinSizeMin = 3
            params.adaptiveThreshWinSizeMax = 35
            params.adaptiveThreshWinSizeStep = 4
            params.polygonalApproxAccuracyRate = 0.05
            params.minCornerDistanceRate = 0.02
            params.minDistanceToBorder = 1
            params.cornerRefinementMethod = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", 1)
            _ARUCO_DETECTOR_CACHE = ("new", cv2.aruco.ArucoDetector(dictionary, params))
        else:
            params = cv2.aruco.DetectorParameters_create()
            params.minMarkerPerimeterRate = 0.008
            _ARUCO_DETECTOR_CACHE = ("old", dictionary, params)
    return _ARUCO_DETECTOR_CACHE


def detect_aruco_fingertips(
    frame_bgr: np.ndarray,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
    *,
    finger_id_map: Optional[Dict[int, str]] = None,
    box_margin: float = 0.22,
) -> Dict[str, Tuple[float, float, float, float, bool]]:
    """Detect printed 12 mm ArUco fingertip markers (DICT_4X4_50, ID 0/1) in `frame_bgr`.

    Inspired by VTacO / VTacOH (arXiv:2303.14498): tracks each fingertip independently at 30 fps
    from a single overhead webcam without a robot arm or depth camera.

    Returns:
        Dict mapping ``finger_name -> (px, py, u_norm, v_norm, on_bread)`` where ``(px, py)``
        is the marker centroid in image pixels, ``(u_norm, v_norm)`` is its normalized coordinate
        inside ``bbox_xyxy`` (clamped to ``[0.06, 0.94]``), and ``on_bread`` is True when the
        marker sits inside or within ``box_margin`` of the bread bounding box (accounting for the
        back-of-fingertip sticker offset relative to the dome apex).
    """
    det = _get_aruco_detector()
    if det is None or frame_bgr is None or frame_bgr.size == 0:
        return {}

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    if det[0] == "new":
        corners, ids, _ = det[1].detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, det[1], parameters=det[2])

    if ids is None or len(ids) == 0:
        return {}

    id_map = finger_id_map if finger_id_map is not None else DEFAULT_ARUCO_FINGER_MAP
    h, w = gray.shape[:2]
    out: Dict[str, Tuple[float, float, float, float, bool]] = {}

    for corner_arr, raw_id in zip(corners, ids.ravel()):
        mid = int(raw_id)
        f_name = id_map.get(mid)
        if f_name is None:
            continue
        pts = np.asarray(corner_arr, dtype=float).reshape(-1, 2)
        px = float(np.mean(pts[:, 0]))
        py = float(np.mean(pts[:, 1]))

        if bbox_xyxy is not None:
            x1, y1, x2, y2 = bbox_xyxy
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            u_raw = (px - x1) / bw
            v_raw = (py - y1) / bh
            on_bread = (-box_margin <= u_raw <= 1.0 + box_margin) and (-box_margin <= v_raw <= 1.0 + box_margin)
            u_norm = float(np.clip(u_raw, 0.06, 0.94))
            v_norm = float(np.clip(v_raw, 0.06, 0.94))
        else:
            on_bread = False
            u_norm = float(np.clip(px / max(1, w), 0.06, 0.94))
            v_norm = float(np.clip(py / max(1, h), 0.06, 0.94))
        out[f_name] = (px, py, u_norm, v_norm, on_bread)

    return out


class WebcamVisionWorker:
    """Background 30 fps webcam capture + fast Gemini anchor + zero-lag real-time bread tracker."""

    def __init__(
        self,
        camera_index: int = 0,
        *,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        vlm_interval_s: float = 2.0,
        width: int = 1280,
        height: int = 720,
        aruco_hold_s: float = 1.0,
        aruco_finger_map: Optional[Dict[int, str]] = None,
    ):
        self.camera_index = camera_index
        self.api_key = api_key if api_key is not None else load_gemini_api_key()
        self.model = model
        self.vlm_interval_s = vlm_interval_s
        self.width = width
        self.height = height
        self.aruco_hold_s = aruco_hold_s
        self.aruco_finger_map = aruco_finger_map

        self._cap = None
        self._lock = threading.Lock()
        self._tracker = FastBreadTracker(work_width=320)
        self._ring: Deque[Tuple[int, np.ndarray]] = deque(maxlen=75)
        self._latest_bgr: Optional[np.ndarray] = None
        self._ref_roi_bgr: Optional[np.ndarray] = None
        self._anchor_det: Optional[BreadVisionDetection] = None
        self._live_det: Optional[BreadVisionDetection] = None
        self._aruco_tips: Dict[str, Tuple[float, float, float, float, bool]] = {}
        self._aruco_tips_ts: Dict[str, float] = {}
        self._stable_bread_type: Optional[str] = None
        self._pending_bread_type: Optional[str] = None
        self._vlm_backoff_until: float = 0.0
        self._frame_seq = 0
        self._touch_active = False
        self._vlm_busy = False
        self._last_vlm_t = 0.0
        self._need_reanchor = True
        self._no_bread_strikes = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None

    def open(self) -> "WebcamVisionWorker":
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required for webcam mode")
        import sys

        backend = cv2.CAP_AVFOUNDATION if (sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION")) else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened() and sys.platform == "darwin":
            # macOS pops Camera permission asynchronously on first open (status 0) — wait briefly
            print("Waiting up to 8 s for macOS Camera permission (click Allow if prompted) ...")
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                time.sleep(0.5)
                cap.release()
                cap = cv2.VideoCapture(self.camera_index, backend)
                if cap.isOpened():
                    break
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam index {self.camera_index}. "
                "Check macOS System Settings -> Privacy & Security -> Camera for your terminal app."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def set_touch_active(self, active: bool) -> None:
        self._touch_active = active

    def _stabilize_label(self, raw_label: str) -> str:
        """2-frame confirmation filter preventing single-frame Gemini label flicker (e.g. Croissant <-> Soft Roll)."""
        lbl = raw_label.strip() or "Bread"
        if self._stable_bread_type is None:
            self._stable_bread_type = lbl
            self._pending_bread_type = None
            return lbl
        if lbl.lower() == self._stable_bread_type.lower():
            self._pending_bread_type = None
            return self._stable_bread_type
        if self._pending_bread_type is not None and lbl.lower() == self._pending_bread_type.lower():
            self._stable_bread_type = lbl
            self._pending_bread_type = None
            return lbl
        self._pending_bread_type = lbl
        return self._stable_bread_type

    def _run_vlm_async(self, anchor_seq: int, anchor_bgr: np.ndarray) -> None:
        vlm_err: Optional[str] = None
        det: Optional[BreadVisionDetection] = None
        try:
            if self.api_key:
                det = detect_bread_gemini(anchor_bgr, self.api_key, model=self.model)
            else:
                det = detect_bread_local_cv(anchor_bgr)
        except Exception as e:
            vlm_err = str(e)
            if not self.api_key:
                det = detect_bread_local_cv(anchor_bgr)
                det.error = vlm_err

        try:
            # Rate-limit / transient Gemini error guard: NEVER clobber a locked tracker with Local CV
            # hallucinating background walls/faces as "Bread (Local CV)"!
            if det is None:
                with self._lock:
                    backoff = 10.0 if (vlm_err and ("429" in vlm_err or "quota" in vlm_err.lower() or "rate" in vlm_err.lower())) else 4.0
                    self._vlm_backoff_until = time.monotonic() + backoff
                    self._need_reanchor = False
                    if self._live_det is not None:
                        self._live_det = replace(self._live_det, error=f"Gemini busy (retrying in {backoff:.0f}s): {vlm_err}")
                return

            # Propagate the Gemini bbox forward from `anchor_seq` -> latest live frame!
            if det.has_bread and det.bbox_xyxy is not None:
                catchup_tracker = FastBreadTracker(work_width=320)
                ok = catchup_tracker.init(anchor_bgr, det.bbox_xyxy)
                live_box = det.bbox_xyxy
                live_score = 1.0

                with self._lock:
                    missed_frames = [f for s, f in self._ring if s > anchor_seq]

                if ok and missed_frames:
                    # Step through every 2nd buffered frame + always include the final live frame
                    step_frames = missed_frames[::2]
                    if step_frames[-1] is not missed_frames[-1]:
                        step_frames.append(missed_frames[-1])
                    for frm in step_frames:
                        upd_box, upd_score = catchup_tracker.update(frm, allow_adapt=False, smooth=False)
                        if upd_box is not None:
                            live_box = upd_box
                            live_score = upd_score

                with self._lock:
                    stable_lbl = self._stabilize_label(det.bread_type)
                    if stable_lbl != det.bread_type:
                        det = replace(det, bread_type=stable_lbl)
                    self._anchor_det = det
                    if ok and catchup_tracker.active:
                        self._tracker = catchup_tracker
                        self._live_det = replace(
                            det,
                            bbox_xyxy=live_box,
                            source=f"{det.source}+track" if det.source == "gemini" else det.source,
                            track_score=live_score,
                            timestamp_s=time.monotonic(),
                        )
                    else:
                        self._live_det = det
                    if not self._touch_active and self._latest_bgr is not None and live_box is not None:
                        roi = crop_bbox_roi(self._latest_bgr, live_box)
                        if roi is not None:
                            self._ref_roi_bgr = roi
                    self._no_bread_strikes = 0
                    self._need_reanchor = False
            else:
                with self._lock:
                    # Occlusion grace window: if hand is actively squeezing or this is the first
                    # missed check after bread was confirmed, hold the last valid bread box!
                    if self._touch_active:
                        self._need_reanchor = False
                    elif self._live_det is not None and self._live_det.has_bread and self._no_bread_strikes < 1:
                        self._no_bread_strikes += 1
                        self._need_reanchor = True
                    else:
                        self._no_bread_strikes += 1
                        self._anchor_det = det
                        self._live_det = det
                        self._tracker.reset()
                        self._ref_roi_bgr = None
                        self._stable_bread_type = None
                        self._pending_bread_type = None
                        self._need_reanchor = False
        finally:
            self._vlm_busy = False

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.015)
                continue
            now = time.monotonic()

            with self._lock:
                self._latest_bgr = frame
                self._frame_seq += 1
                seq_now = self._frame_seq
                self._ring.append((seq_now, frame))

                # Real-time 30 fps tracker update on every frame — EXCEPT freeze box while fingers
                # are actively pressing & occluding the bread so fingertips never drag the box away!
                if (not self._touch_active) and self._tracker.active and self._anchor_det is not None and self._anchor_det.has_bread:
                    tracked_box, score = self._tracker.update(
                        frame, allow_adapt=True, smooth=True
                    )
                    if tracked_box is not None:
                        src = "gemini+track" if self._anchor_det.source == "gemini" else self._anchor_det.source
                        self._live_det = replace(
                            self._anchor_det,
                            bbox_xyxy=tracked_box,
                            source=src,
                            track_score=score,
                            timestamp_s=now,
                        )
                        if (not self._touch_active) and (seq_now % 8 == 0 or self._ref_roi_bgr is None):
                            roi = crop_bbox_roi(frame, tracked_box)
                            if roi is not None:
                                self._ref_roi_bgr = roi
                        if score < 0.48:
                            self._need_reanchor = True
                    else:
                        # Bread left frame or tracker lost lock — clear ghost box & re-detect now!
                        self._live_det = replace(
                            self._anchor_det,
                            has_bread=False,
                            bread_type="Searching...",
                            bbox_xyxy=None,
                            confidence=0.0,
                            track_score=score,
                            timestamp_s=now,
                        )
                        self._need_reanchor = True

                # Smart rate-limit-proof VLM pacing: once 30 fps tracker has solid lock on a well-formed loaf,
                # refresh Gemini every >=6 s (3x fewer API calls). If the first box looked clipped/skinny,
                # refresh faster (~1.8 s) to lock onto the full loaf!
                box_well_formed = False
                if self._live_det is not None and self._live_det.has_bread and self._live_det.bbox_xyxy is not None:
                    bx1, by1, bx2, by2 = self._live_det.bbox_xyxy
                    fh, fw = frame.shape[:2]
                    bw_c, bh_c = max(1, bx2 - bx1), max(1, by2 - by1)
                    area_frac = (bw_c * bh_c) / max(1.0, float(fw * fh))
                    box_well_formed = (area_frac >= 0.025) and (0.32 <= (bh_c / bw_c) <= 2.4)
                tracker_locked = (
                    self._tracker.active
                    and box_well_formed
                    and self._live_det is not None
                    and self._live_det.has_bread
                    and self._live_det.track_score >= 0.50
                )
                steady_interval = max(self.vlm_interval_s * 3.0, 6.0) if tracker_locked else max(self.vlm_interval_s, 1.8)
                should_trigger = (not self._vlm_busy) and (now >= self._vlm_backoff_until) and (
                    self._live_det is None
                    or (self._need_reanchor and (now - self._last_vlm_t) >= 0.9)
                    or ((not self._touch_active) and (now - self._last_vlm_t) >= steady_interval)
                )
                live_bbox_for_aruco = (
                    self._live_det.bbox_xyxy
                    if (self._live_det is not None and self._live_det.has_bread)
                    else None
                )

            # Fast (<2 ms) 30 fps ArUco fingertip pose detection + 0.45 s sticky hold against press blur
            aruco_now = detect_aruco_fingertips(
                frame, live_bbox_for_aruco, finger_id_map=self.aruco_finger_map
            )
            with self._lock:
                for fn, val in aruco_now.items():
                    self._aruco_tips[fn] = val
                    self._aruco_tips_ts[fn] = now
                stale_keys = [fn for fn, ts in self._aruco_tips_ts.items() if (now - ts) > self.aruco_hold_s]
                for fn in stale_keys:
                    self._aruco_tips.pop(fn, None)
                    self._aruco_tips_ts.pop(fn, None)

            if should_trigger:
                self._vlm_busy = True
                self._last_vlm_t = now
                threading.Thread(
                    target=self._run_vlm_async,
                    args=(seq_now, frame.copy()),
                    daemon=True,
                ).start()
            time.sleep(0.01)

    def snapshot(self) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[BreadVisionDetection]]:
        with self._lock:
            return (
                self._frame_seq,
                None if self._latest_bgr is None else self._latest_bgr.copy(),
                None if self._ref_roi_bgr is None else self._ref_roi_bgr.copy(),
                self._live_det,
            )

    def snapshot_aruco(self) -> Dict[str, Tuple[float, float, float, float, bool]]:
        with self._lock:
            return dict(self._aruco_tips)

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def verify_collection_bread(det):
    """Return a blocking reason unless bread was independently detected."""
    if det is None or det.source != "gemini" or det.error:
        return "Scan unavailable. Check Gemini access and retry."
    if not det.has_bread or not det.bbox_xyxy or det.silhouette_mask is None:
        return "No bread detected. Show the whole bread and scan again."
    if not np.isfinite(det.confidence) or det.confidence < .75:
        return "Low confidence. Move closer and scan again."
    return ""


def collection_bread_family(bread_type: str) -> str:
    """Map a confirmed bread to a collection protocol, without inferring staleness."""
    import re

    family_terms = {
        "pretzel": ("pretzel", "brezel"),
        "flaky_croissant": ("croissant", "pain au chocolat"),
        "baguette": ("baguette", "french stick", "french bread", "banh mi"),
        "raw_dough": ("dough",),
        "toast": ("toast", "slice", "sliced", "sandwich bread"),
        "fresh_soft_bun": ("bun", "buns", "roll", "rolls", "brioche", "milk bread", "soft bread", "bao"),
    }
    name = " " + " ".join(re.findall(r"[a-z]+", bread_type.lower())) + " "
    for family, terms in family_terms.items():
        if any(" " + term + " " in name for term in terms):
            return family
    return "other_bread"


def scan_collection_bread(frame):
    """One operator-initiated camera check. Never substitute foreground segmentation."""
    key = load_gemini_api_key()
    if not key:
        return None, "Gemini key missing. Configure it, then retry."
    try:
        det = detect_bread_gemini(frame, key, model=load_gemini_model())
        return det, verify_collection_bread(det)
    except Exception:
        # Requests exceptions may contain credentials. Keep them out of the UI and logs.
        return None, "Gemini unavailable. Check connection and API access, then retry."
