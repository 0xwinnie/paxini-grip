"""Wearable Visuo-Tactile Dataset Recorder (91 Hz Full-Rate ML Episode Exporter).

Captures synchronized multimodal episodes from the Paxini GEN4 wearable glove + webcam:
  - ``tactile_taxels``   : ``(T, F, N_taxels, 3)`` int16 — full 91 Hz 3-axis distributed taxels
  - ``resultant_wrench`` : ``(T, F, 3)`` float32 — full 91 Hz resultant (Fx, Fy, Fz) in Newtons
  - ``contact_metrics``  : ``(T, F, 3)`` float32 — (area_mm2, peak_kpa, shear_n)
  - ``aruco_uv``         : ``(T, F, 2)`` float32 — synchronized 30 fps ArUco fingertip coords
  - ``timestamps_s``     : ``(T,)`` float64 — episode-relative timestamps
  - Synchronized RGB keyframes (contact start, peak force, release) + rich JSON metadata & manifest

Designed for zero-robot human-speed deformable-object data collection (3D-ViTac / UMI / FruitTouch
paradigm) ready to feed LeRobot, Diffusion Policy, or Tactile VLA training pipelines.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_DATASET_DIR = Path("data/datasets/wearable_qa")


def _safe_float(v: object) -> Optional[float]:
    try:
        f = float(v)  # type: ignore[arg-type]
        return f if math.isfinite(f) else None
    except Exception:
        return None


class VisuoTactileDatasetRecorder:
    """Streams real-hardware press episodes into compressed `.npz` + JSON + RGB keyframe datasets."""

    def __init__(
        self,
        root_dir: Path = DEFAULT_DATASET_DIR,
        *,
        task: str = "wearable_bread_qa",
        finger_names: Sequence[str] = ("Ring-Tip", "Little-Tip"),
        n_taxels: int = 85,
    ):
        self.root_dir = Path(root_dir)
        self.episodes_dir = self.root_dir / "episodes"
        self.manifest_path = self.root_dir / "manifest.json"
        self.task = task
        self.finger_names = list(finger_names)
        self.n_taxels = int(n_taxels)
        self.episode_count = 0
        self.total_frames = 0
        self._episodes_index: List[Dict[str, object]] = []
        self._load_existing_manifest()

    def _load_existing_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            eps = raw.get("episodes", [])
            if isinstance(eps, list):
                self._episodes_index = list(eps)
                self.episode_count = len(self._episodes_index)
                self.total_frames = sum(int(e.get("n_frames", 0)) for e in self._episodes_index)
        except Exception:
            pass

    def save_episode(
        self,
        *,
        timestamps_s: Sequence[float],
        taxels_seq: Sequence[Sequence[Sequence[Tuple[int, int, int]]]],
        wrench_seq: Sequence[Sequence[Tuple[float, float, float]]],
        metrics_seq: Sequence[Sequence[Tuple[float, float, float]]],
        aruco_uv_seq: Optional[Sequence[Sequence[Tuple[float, float]]]] = None,
        keyframes_bgr: Optional[Dict[str, Optional[np.ndarray]]] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Persist one synchronized visuo-tactile contact episode to `.npz` + `_meta.json` + keyframes.

        Args:
            timestamps_s: Length-``T`` timestamps in seconds.
            taxels_seq: Shape ``(T, F, N_taxels, 3)`` nested sequence of raw ``(fx, fy, fz)`` LSBs.
            wrench_seq: Shape ``(T, F, 3)`` resultant ``(Fx, Fy, Fz)`` in Newtons.
            metrics_seq: Shape ``(T, F, 3)`` ``(area_mm2, peak_kpa, shear_n)``.
            aruco_uv_seq: Optional shape ``(T, F, 2)`` ArUco fingertip ``(u_norm, v_norm)`` (NaN if absent).
            keyframes_bgr: Optional dict of ``{"start": bgr, "peak": bgr, "release": bgr}``.
            metadata: Object label, QA verdict, freshness score, Yuan 5-stage profile, etc.
        """
        t_len = len(timestamps_s)
        n_f = len(self.finger_names)
        if t_len == 0 or n_f == 0:
            raise ValueError("Cannot save an empty visuo-tactile episode")

        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        ep_num = self.episode_count + 1
        ep_id = f"ep_{ep_num:04d}"

        ts_arr = np.asarray(timestamps_s, dtype=np.float64)
        ts_rel = ts_arr - ts_arr[0]
        dur_s = float(ts_rel[-1]) if t_len >= 2 else 0.0
        hz = float((t_len - 1) / dur_s) if dur_s > 1e-4 else 0.0

        # Pack fixed-shape (T, F, n_taxels, 3) int16 tensor cleanly even if any sensor frame was padded/empty
        tax_arr = np.zeros((t_len, n_f, self.n_taxels, 3), dtype=np.int16)
        for ti in range(t_len):
            row = taxels_seq[ti]
            for fi in range(min(n_f, len(row))):
                pts = row[fi]
                m = min(self.n_taxels, len(pts))
                if m > 0:
                    tax_arr[ti, fi, :m, :] = np.asarray(pts[:m], dtype=np.int16)

        wrench_arr = np.asarray(wrench_seq, dtype=np.float32)
        metrics_arr = np.asarray(metrics_seq, dtype=np.float32)
        if aruco_uv_seq is not None and len(aruco_uv_seq) == t_len:
            aruco_arr = np.asarray(aruco_uv_seq, dtype=np.float32)
        else:
            aruco_arr = np.full((t_len, n_f, 2), np.nan, dtype=np.float32)

        npz_path = self.episodes_dir / f"{ep_id}.npz"
        np.savez_compressed(
            npz_path,
            timestamps_s=ts_rel,
            tactile_taxels=tax_arr,
            resultant_wrench=wrench_arr,
            contact_metrics=metrics_arr,
            aruco_uv=aruco_arr,
        )

        saved_kf: Dict[str, str] = {}
        if keyframes_bgr:
            try:
                import cv2
            except ImportError:
                cv2 = None  # type: ignore[assignment]
            if cv2 is not None:
                for tag, frame in keyframes_bgr.items():
                    if frame is not None and getattr(frame, "size", 0) > 0:
                        kf_name = f"{ep_id}_{tag}.jpg"
                        kf_path = self.episodes_dir / kf_name
                        cv2.imwrite(str(kf_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                        saved_kf[tag] = f"episodes/{kf_name}"

        meta_in = dict(metadata or {})
        clean_meta = {
            "schema": "paxini_visuo_tactile_v1",
            "episode_id": ep_id,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "task": self.task,
            "finger_names": self.finger_names,
            "n_taxels_per_finger": self.n_taxels,
            "n_frames": t_len,
            "duration_s": round(dur_s, 4),
            "sample_rate_hz": round(hz, 1),
            "npz_file": f"episodes/{ep_id}.npz",
            "keyframes": saved_kf,
            "tensors": {
                "tactile_taxels": list(tax_arr.shape),
                "resultant_wrench": list(wrench_arr.shape),
                "contact_metrics": list(metrics_arr.shape),
                "aruco_uv": list(aruco_arr.shape),
            },
            **{
                k: (_safe_float(v) if isinstance(v, (float, np.floating)) else v)
                for k, v in meta_in.items()
            },
        }

        meta_path = self.episodes_dir / f"{ep_id}_meta.json"
        meta_path.write_text(json.dumps(clean_meta, indent=2, default=str), encoding="utf-8")

        self.episode_count = ep_num
        self.total_frames += t_len
        index_entry: Dict[str, object] = {
            "episode_id": ep_id,
            "object_label": clean_meta.get("object_label", "Bread"),
            "qa_code": clean_meta.get("qa_code", "UNKNOWN"),
            "local_state": clean_meta.get("local_state", "unknown"),
            "n_frames": t_len,
            "duration_s": clean_meta["duration_s"],
            "aruco_tracked": bool(clean_meta.get("aruco_tracked", False)),
            "npz_file": clean_meta["npz_file"],
            "meta_file": f"episodes/{ep_id}_meta.json",
        }
        for opt_key in ("sample_id", "exploration_id", "step_index", "region", "action_type", "operator_id"):
            if opt_key in clean_meta and clean_meta[opt_key] not in (None, ""):
                index_entry[opt_key] = clean_meta[opt_key]
        self._episodes_index.append(index_entry)
        self._write_manifest()
        return clean_meta

    def _write_manifest(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "paxini_visuo_tactile_v1",
            "task": self.task,
            "finger_names": self.finger_names,
            "n_taxels_per_finger": self.n_taxels,
            "episode_count": self.episode_count,
            "total_frames": self.total_frames,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "episodes": self._episodes_index,
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def stats(self) -> Dict[str, object]:
        return {
            "root_dir": str(self.root_dir),
            "task": self.task,
            "episode_count": self.episode_count,
            "total_frames": self.total_frames,
            "n_fingers": len(self.finger_names),
            "n_taxels": self.n_taxels,
        }


def load_dataset_manifest(root_dir: Path) -> Dict[str, object]:
    """Read a recorded wearable visuo-tactile dataset manifest."""
    mpath = Path(root_dir) / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {mpath}")
    return json.loads(mpath.read_text(encoding="utf-8"))


def load_episode_bundle(root_dir: Path, episode_entry: Dict[str, object]) -> Dict[str, object]:
    """Load full-rate 91 Hz `.npz` tensors, metadata JSON, and RGB keyframe paths for one episode."""
    base = Path(root_dir)
    npz_path = base / str(episode_entry["npz_file"])
    meta_path = base / str(episode_entry["meta_file"])
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else dict(episode_entry)
    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k]) for k in data.files}
    kf_paths = {
        tag: (base / str(rel))
        for tag, rel in dict(meta.get("keyframes", {})).items()
        if (base / str(rel)).exists()
    }
    return {"meta": meta, "arrays": arrays, "keyframe_paths": kf_paths}


def summarize_dataset(root_dir: Path) -> Dict[str, object]:
    """Return class balance, frame counts, mean Hz, ArUco coverage, and disk size of a recorded dataset."""
    base = Path(root_dir)
    manifest = load_dataset_manifest(base)
    episodes = list(manifest.get("episodes", []))
    by_qa: Dict[str, int] = {}
    by_state: Dict[str, int] = {}
    by_obj: Dict[str, int] = {}
    rates: List[float] = []
    aruco_eps = 0
    total_bytes = 0
    for f in base.rglob("*"):
        if f.is_file():
            total_bytes += f.stat().st_size

    for ep in episodes:
        qa = str(ep.get("qa_code", "UNKNOWN"))
        st = str(ep.get("local_state", "unknown"))
        obj = str(ep.get("object_label", "Bread"))
        by_qa[qa] = by_qa.get(qa, 0) + 1
        by_state[st] = by_state.get(st, 0) + 1
        by_obj[obj] = by_obj.get(obj, 0) + 1
        if ep.get("aruco_tracked"):
            aruco_eps += 1
        dur = float(ep.get("duration_s", 0.0) or 0.0)
        nf = int(ep.get("n_frames", 0) or 0)
        if dur > 1e-3 and nf >= 2:
            rates.append((nf - 1) / dur)

    n_eps = len(episodes)
    return {
        "root_dir": str(base),
        "task": str(manifest.get("task", "wearable_bread_qa")),
        "finger_names": list(manifest.get("finger_names", [])),
        "n_taxels_per_finger": int(manifest.get("n_taxels_per_finger", 85)),
        "episode_count": n_eps,
        "total_frames": int(manifest.get("total_frames", 0)),
        "mean_sample_rate_hz": round(float(np.mean(rates)), 1) if rates else 0.0,
        "aruco_tracked_pct": round(100.0 * aruco_eps / max(1, n_eps), 1),
        "by_qa": by_qa,
        "by_state": by_state,
        "by_object": by_obj,
        "size_mb": round(total_bytes / (1024.0 * 1024.0), 2),
    }
