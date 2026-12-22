#!/usr/bin/env python3
"""Paxini Gen-4 Validation Matrix — 2-Finger vs 4-Finger & Active Exploration Benchmark.

Runs Experiments A through E on unseen physical specimens (`split == "test"`, verifying
strict `sample_id` disjointness between train and test):

| Experiment | Fingers | Recognition Method      |
| ---------- | ------: | ----------------------- |
| A          |       2 | Single touch — baseline |
| B          |       2 | Multi-touch voting      |
| C          |       2 | Full-object exploration |
| D          |       4 | Single touch            |
| E          |       4 | Full-object exploration |

Metrics reported per experiment:
- Accuracy & Macro-F1
- Mean touches & mean recognition time (seconds)
- Retry rate (% of trials requesting extra exploration / low-confidence retry)
- Cross-operator consistency (accuracy std & min/max spread across `operator_id` / source)

Usage:
    # Auto-uses cached or public Hugging Face bundle + models/paper_bag_tacnet.npz
    .venv/bin/python scripts/eval_gen4_matrix.py

    # Evaluate a newly collected Gen-4 exploration bundle
    .venv/bin/python scripts/eval_gen4_matrix.py \
        --bundle data/exports/paper_bag_gen4.zip \
        --model models/paper_bag_tacnet.npz \
        --json-out data/sessions/gen4_matrix.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

from paxini_grip.blind_classifier import (
    ActiveExplorationSession,
    BlindPrediction,
    EpisodeTensors,
    EvaluationSessionTracker,
    TacNet91Hz,
    extract_episode_tensors,
)
from paxini_grip.challenge_runner import MultiTouchVoter, assess_prediction_confidence

DEFAULT_MODEL_PATH = Path("models/paper_bag_tacnet.npz")
DEFAULT_CACHED_BUNDLE = Path("data/exports/paper_bag_joint_391.zip")
HF_PUBLIC_BUNDLE_URL = (
    "https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz/"
    "resolve/main/paper_bag_joint_391.zip"
)


def _ensure_bundle(bundle: Optional[Path]) -> Path:
    target = bundle if bundle is not None else DEFAULT_CACHED_BUNDLE
    if target.exists():
        return target
    if bundle is not None:
        raise FileNotFoundError(f"Dataset bundle not found: {bundle}")
    import urllib.request

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".zip.part")
    print(f"Downloading public dataset bundle from Hugging Face -> {target} ...")
    urllib.request.urlretrieve(HF_PUBLIC_BUNDLE_URL, tmp_path)
    tmp_path.replace(target)
    return target


def _select_finger_subset(
    taxels: np.ndarray,
    wrench: np.ndarray,
    metrics: np.ndarray,
    *,
    max_fingers: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Slice raw `(T, F, ...)` arrays to at most `max_fingers` most-active fingers.

    Selecting the top-force fingers when downsampling 4F -> 2F ensures a fair paired
    comparison against a 2-finger glove (Index + Middle or Thumb + Index) on the
    exact same physical specimens.
    """
    n_f = int(wrench.shape[1]) if wrench.ndim >= 2 else 1
    if n_f <= max_fingers:
        return taxels, wrench, metrics, n_f

    peak_per_f = np.max(np.clip(wrench[:, :, 2], 0.0, None), axis=0)
    # Prefer the first `max_fingers` active fingers (or highest-force if > max_fingers active)
    top_idx = sorted(int(i) for i in np.argsort(peak_per_f)[::-1][:max_fingers])
    return taxels[:, top_idx, :, :], wrench[:, top_idx, :], metrics[:, top_idx, :], len(top_idx)


def _load_bundle_episodes(
    bundle_zip: Path,
    *,
    split: str = "test",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load raw episode arrays & specimen-split audit metadata from a Colab bundle zip."""
    records: List[Dict[str, Any]] = []
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        manifest = json.loads(zf.read("merged_manifest.json"))
        all_eps = list(manifest.get("episodes", []))

        train_sids = {str(e.get("sample_id", "")) for e in all_eps if e.get("split") != "test" and e.get("sample_id")}
        test_sids = {str(e.get("sample_id", "")) for e in all_eps if e.get("split") == "test" and e.get("sample_id")}
        overlap_sids = sorted(train_sids & test_sids)

        selected = [e for e in all_eps if (split == "all" or e.get("split") == split)]
        n_4f_native = 0
        for rec in selected:
            npz_bytes = zf.read(rec["npz_file"])
            with np.load(io.BytesIO(npz_bytes)) as d:
                ts = np.asarray(d["timestamps_s"], dtype=np.float64)
                tax = np.asarray(d["tactile_taxels"], dtype=np.float32)
                wr = np.asarray(d["resultant_wrench"], dtype=np.float32)
                met = np.asarray(d["contact_metrics"], dtype=np.float32)
            n_fingers_raw = int(wr.shape[1]) if wr.ndim >= 2 else 1
            if n_fingers_raw >= 4:
                n_4f_native += 1

            operator_id = (
                str(rec.get("operator_id") or "").strip()
                or str(rec.get("source_bundle") or "").strip()
                or str(rec.get("source_dir") or "default").strip()
            )
            records.append({
                "episode_id": str(rec.get("episode_id", rec["npz_file"])),
                "object_label": str(rec["object_label"]),
                "sample_id": str(rec.get("sample_id") or rec.get("episode_id", "unknown")),
                "exploration_id": str(rec.get("exploration_id") or "").strip(),
                "step_index": int(rec.get("step_index") or 0),
                "region": str(rec.get("region") or "surface"),
                "action_type": str(rec.get("action_type") or "squeeze"),
                "operator_id": operator_id,
                "n_fingers_raw": n_fingers_raw,
                "ts": ts,
                "tax": tax,
                "wr": wr,
                "met": met,
            })

    audit = {
        "n_episodes": len(records),
        "n_test_specimens": len({r["sample_id"] for r in records}),
        "specimen_leakage_count": len(overlap_sids),
        "specimen_leakage_ids": overlap_sids,
        "n_native_4f_episodes": n_4f_native,
        "n_native_2f_episodes": len(records) - n_4f_native,
        "operators": sorted({r["operator_id"] for r in records}),
    }
    return records, audit


def _group_into_explorations(
    episodes: Sequence[Dict[str, Any]],
    *,
    chunk_size: int = 5,
) -> List[List[Dict[str, Any]]]:
    """Group episodes into object-level exploration sequences.

    Uses explicit `(sample_id, exploration_id)` groups ordered by `step_index` whenever
    Gen-4 exploration metadata is present, and falls back to fixed-size sequential chunks
    within each `(object_label, sample_id)` on Gen-1/2/3 datasets.
    """
    explicit: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    legacy: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for ep in episodes:
        if ep["exploration_id"]:
            explicit[(ep["object_label"], ep["sample_id"], ep["exploration_id"])].append(ep)
        else:
            legacy[(ep["object_label"], ep["sample_id"])].append(ep)

    groups: List[List[Dict[str, Any]]] = []
    for key in sorted(explicit):
        seq = sorted(explicit[key], key=lambda r: (r["step_index"], r["episode_id"]))
        groups.append(seq)

    for key in sorted(legacy):
        seq = sorted(legacy[key], key=lambda r: r["episode_id"])
        for i in range(0, len(seq), max(1, int(chunk_size))):
            chunk = seq[i : i + max(1, int(chunk_size))]
            if chunk:
                groups.append(chunk)

    return groups


def _cross_operator_stats(op_hits: Dict[str, List[int]]) -> Dict[str, Any]:
    if not op_hits:
        return {"n_operators": 0, "per_operator_acc": {}, "std_pp": 0.0, "spread_pp": 0.0}
    per_op = {
        op: round(float(np.mean(vals)), 4)
        for op, vals in sorted(op_hits.items())
        if vals
    }
    accs = list(per_op.values())
    std_pp = round(float(np.std(accs)) * 100.0, 2) if len(accs) >= 2 else 0.0
    spread_pp = round((max(accs) - min(accs)) * 100.0, 2) if len(accs) >= 2 else 0.0
    return {
        "n_operators": len(per_op),
        "per_operator_acc": per_op,
        "std_pp": std_pp,
        "spread_pp": spread_pp,
    }


def _extract_for_finger_cap(
    rec: Dict[str, Any],
    *,
    max_fingers: int,
) -> EpisodeTensors:
    tax, wr, met, _ = _select_finger_subset(rec["tax"], rec["wr"], rec["met"], max_fingers=max_fingers)
    return extract_episode_tensors(rec["ts"], tax, wr, met)


def _eval_single_touch(
    model: TacNet91Hz,
    episodes: Sequence[Dict[str, Any]],
    *,
    max_fingers: int,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
) -> Dict[str, Any]:
    tracker = EvaluationSessionTracker()
    op_hits: Dict[str, List[int]] = defaultdict(list)

    for rec in episodes:
        ep = _extract_for_finger_cap(rec, max_fingers=max_fingers)
        pred = model.predict(ep)
        uncertain, _, _ = assess_prediction_confidence(
            pred, min_confidence=min_confidence, min_margin_pp=min_margin_pp
        )
        ok = (pred.predicted_class == rec["object_label"]) and (not pred.is_ood)
        op_hits[rec["operator_id"]].append(1 if ok else 0)
        tracker.record(
            true_label=rec["object_label"],
            predicted_label=pred.predicted_class,
            confidence=pred.confidence,
            recognition_time_s=float(ep.duration_s),
            n_touches=1,
            used_retry=bool(uncertain or pred.is_ood),
            is_uncertain=bool(uncertain),
            is_ood=bool(pred.is_ood),
            exploration_id=rec["exploration_id"] or rec["episode_id"],
        )

    out = tracker.summary()
    out["cross_operator"] = _cross_operator_stats(op_hits)
    return out


def _eval_multitouch_voting(
    model: TacNet91Hz,
    episodes: Sequence[Dict[str, Any]],
    *,
    max_fingers: int,
    votes: int = 3,
    inter_touch_gap_s: float = 0.45,
    min_confidence: float = 0.50,
    min_margin_pp: float = 10.0,
) -> Dict[str, Any]:
    groups = _group_into_explorations(episodes, chunk_size=votes)
    tracker = EvaluationSessionTracker()
    op_hits: Dict[str, List[int]] = defaultdict(list)

    for grp in groups:
        k = max(1, min(votes, len(grp)))
        voter = MultiTouchVoter(required_votes=k)
        final_pred: Optional[BlindPrediction] = None
        elapsed = 0.0
        for idx, rec in enumerate(grp[:k]):
            ep = _extract_for_finger_cap(rec, max_fingers=max_fingers)
            elapsed += float(ep.duration_s) + (inter_touch_gap_s if idx > 0 else 0.0)
            raw = model.predict(ep)
            fused, _, _ = voter.push(
                raw,
                display_names=model.display_names,
                qa_status_map=model.qa_status_map,
            )
            if fused is not None:
                final_pred = fused
        assert final_pred is not None
        uncertain, _, _ = assess_prediction_confidence(
            final_pred, min_confidence=min_confidence, min_margin_pp=min_margin_pp
        )
        truth = grp[0]["object_label"]
        ok = (final_pred.predicted_class == truth) and (not final_pred.is_ood)
        op_hits[grp[0]["operator_id"]].append(1 if ok else 0)
        tracker.record(
            true_label=truth,
            predicted_label=final_pred.predicted_class,
            confidence=final_pred.confidence,
            recognition_time_s=elapsed,
            n_touches=k,
            used_retry=bool(uncertain or final_pred.is_ood),
            is_uncertain=bool(uncertain),
            is_ood=bool(final_pred.is_ood),
            exploration_id=grp[0]["exploration_id"] or grp[0]["sample_id"],
        )

    out = tracker.summary()
    out["cross_operator"] = _cross_operator_stats(op_hits)
    return out


def _eval_full_exploration(
    model: TacNet91Hz,
    episodes: Sequence[Dict[str, Any]],
    *,
    max_fingers: int,
    min_touches: int = 3,
    max_touches: int = 5,
    inter_touch_gap_s: float = 0.45,
    min_confidence: float = 0.55,
    min_margin_pp: float = 12.0,
) -> Dict[str, Any]:
    groups = _group_into_explorations(episodes, chunk_size=max_touches)
    tracker = EvaluationSessionTracker()
    op_hits: Dict[str, List[int]] = defaultdict(list)

    for grp in groups:
        eff_min = max(1, min(min_touches, len(grp)))
        eff_max = max(eff_min, min(max_touches, len(grp)))
        session = ActiveExplorationSession(
            min_touches=eff_min,
            max_touches=eff_max,
            min_confidence=min_confidence,
            min_margin_pp=min_margin_pp,
        )
        session.start_new(grp[0]["exploration_id"] or None)
        t_sim = 0.0
        final_status = None
        for idx, rec in enumerate(grp[:eff_max]):
            ep = _extract_for_finger_cap(rec, max_fingers=max_fingers)
            t_sim += float(ep.duration_s) + (inter_touch_gap_s if idx > 0 else 0.0)
            raw = model.predict(ep)
            st = session.add_observation(
                ep,
                raw,
                timestamp_s=t_sim,
                region=rec["region"],
                action_type=rec["action_type"],
                display_names=model.display_names,
                qa_status_map=model.qa_status_map,
            )
            final_status = st
            if st.is_complete:
                break

        assert final_status is not None
        pred = final_status.fused_prediction
        uncertain = (not pred.is_ood) and (
            pred.confidence < min_confidence or final_status.gap_pp < min_margin_pp
        )
        truth = grp[0]["object_label"]
        ok = (pred.predicted_class == truth) and (not pred.is_ood)
        op_hits[grp[0]["operator_id"]].append(1 if ok else 0)
        tracker.record(
            true_label=truth,
            predicted_label=pred.predicted_class,
            confidence=pred.confidence,
            recognition_time_s=t_sim,
            n_touches=final_status.n_touches,
            used_retry=bool(final_status.used_retry),
            is_uncertain=bool(uncertain),
            is_ood=bool(pred.is_ood),
            exploration_id=final_status.exploration_id,
        )

    out = tracker.summary()
    out["cross_operator"] = _cross_operator_stats(op_hits)
    return out


def run_gen4_validation_matrix(
    model_path: Path,
    bundle_zip: Path,
    *,
    split: str = "test",
    min_touches: int = 3,
    max_touches: int = 5,
    only_native_4f: bool = False,
) -> Dict[str, Any]:
    """Run Experiments A-E on unseen specimens and return structured results."""
    model = TacNet91Hz.load(model_path)
    episodes, audit = _load_bundle_episodes(bundle_zip, split=split)
    if only_native_4f:
        episodes = [e for e in episodes if e["n_fingers_raw"] >= 4]

    experiments = [
        ("A", 2, "Single touch — baseline", _eval_single_touch(model, episodes, max_fingers=2)),
        (
            "B",
            2,
            "Multi-touch voting (k=3)",
            _eval_multitouch_voting(model, episodes, max_fingers=2, votes=min_touches),
        ),
        (
            "C",
            2,
            "Full-object exploration",
            _eval_full_exploration(
                model, episodes, max_fingers=2, min_touches=min_touches, max_touches=max_touches
            ),
        ),
        ("D", 4, "Single touch", _eval_single_touch(model, episodes, max_fingers=4)),
        (
            "E",
            4,
            "Full-object exploration",
            _eval_full_exploration(
                model, episodes, max_fingers=4, min_touches=min_touches, max_touches=max_touches
            ),
        ),
    ]

    rows = []
    for exp_id, fingers, method, res in experiments:
        rows.append({
            "experiment": exp_id,
            "fingers": fingers,
            "method": method,
            **res,
        })

    return {
        "model": str(model_path),
        "model_generation": int(model.model_generation),
        "bundle": str(bundle_zip),
        "split": split,
        "only_native_4f": bool(only_native_4f),
        "audit": audit,
        "experiments": rows,
    }


def format_matrix_markdown(report: Dict[str, Any]) -> str:
    audit = report["audit"]
    lines = [
        "## Paxini Gen-4 Validation Matrix (A–E)",
        "",
        f"- **Model:** `{report['model']}` (Gen `{report['model_generation']}`)",
        f"- **Bundle:** `{report['bundle']}` (`split={report['split']}`, `{audit['n_episodes']}` episodes across `{audit['n_test_specimens']}` unseen specimens)",
        f"- **Specimen Split Integrity:** `{audit['specimen_leakage_count']}` train/test `sample_id` overlaps",
        f"- **Finger Coverage:** `{audit['n_native_4f_episodes']}` native 4-finger episodes | `{audit['n_native_2f_episodes']}` 2-finger episodes",
        f"- **Operators / Sources:** `{', '.join(audit['operators']) or 'default'}`",
        "",
        "| Exp | Fingers | Recognition Method | Trials | Accuracy | Macro-F1 | Mean Touches | Mean Time | Retry Rate | Cross-Op Spread |",
        "| :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["experiments"]:
        co = r.get("cross_operator", {})
        co_str = (
            f"{co['spread_pp']:.1f} pp ({co['n_operators']} ops)"
            if co.get("n_operators", 0) >= 2
            else "1 op"
        )
        lines.append(
            f"| **{r['experiment']}** | {r['fingers']} | {r['method']} | {r['n_trials']} | "
            f"**{r['accuracy'] * 100:.1f}%** | {r['macro_f1'] * 100:.1f}% | "
            f"{r['mean_touches']:.2f} | {r['mean_recognition_time_s']:.2f} s | "
            f"{r['retry_rate'] * 100:.1f}% | {co_str} |"
        )
    if audit["n_native_4f_episodes"] == 0:
        lines.append("")
        lines.append(
            "> Note: This bundle contains 2-finger recordings only, so D/E match A/C until 4-finger "
            "`collect-explore` episodes are added."
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Paxini Gen-4 2F-vs-4F & Active Exploration Validation Matrix (Experiments A-E)."
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="TacNet91Hz .npz model path.")
    p.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Exported Colab dataset bundle zip (auto-downloads public HF bundle if omitted).",
    )
    p.add_argument("--split", choices=["test", "all"], default="test", help="Dataset split to evaluate.")
    p.add_argument("--min-touches", type=int, default=3, help="Minimum exploration touches for B/C/E.")
    p.add_argument("--max-touches", type=int, default=5, help="Maximum exploration touches for C/E.")
    p.add_argument(
        "--only-native-4f",
        action="store_true",
        help="Restrict evaluation strictly to native 4-finger episodes (paired 4F vs masked 2F).",
    )
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON report.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    bundle = _ensure_bundle(args.bundle)
    report = run_gen4_validation_matrix(
        args.model,
        bundle,
        split=args.split,
        min_touches=args.min_touches,
        max_touches=args.max_touches,
        only_native_4f=args.only_native_4f,
    )
    print(format_matrix_markdown(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
