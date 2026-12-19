#!/usr/bin/env python3
"""Turnkey Gen-3 Data Boost, Dataset Packaging & Holdout Evaluation CLI.

Closes the 3 thin-class specimen gaps from Gen-2 (`stale_baguette`, `water_bottle`,
`pretzel`) and evaluates `models/paper_bag_tacnet.npz` against any exported bundle.

Usage:
    # 1. Inspect specimen coverage gaps in a dataset bundle
    .venv/bin/python scripts/gen3_boost.py plan --bundle data/exports/paper_bag_joint_391.zip

    # 2. Guided 3-item hardware collection on the real PaXini GEN4 glove (~5-10 min)
    .venv/bin/python scripts/gen3_boost.py collect --out data/datasets/paper_bag_gen3 --calibrate --audio

    # 3. Merge new Gen-3 episodes + existing datasets into a Colab-ready zip
    .venv/bin/python scripts/gen3_boost.py package \\
        --base-zip data/exports/paper_bag_joint_391.zip \\
        --extra-datasets data/datasets/paper_bag_gen3 \\
        --out data/exports/paper_bag_gen3.zip

    # 4. Evaluate TacNet-91Hz offline accuracy, latency & confusion matrix on locked holdout
    .venv/bin/python scripts/gen3_boost.py eval \\
        --model models/paper_bag_tacnet.npz \\
        --bundle data/exports/paper_bag_joint_391.zip
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

from paxini_grip.blind_classifier import (
    TacNet91Hz,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)

GEN3_BOOST_TARGETS: Tuple[Tuple[str, str, int, str], ...] = (
    (
        "stale_baguette",
        "stale_baguette_B",
        15,
        "Day-old / hardened baguette or crusty loaf (unseen holdout specimen)",
    ),
    (
        "water_bottle",
        "water_bottle_B",
        15,
        "Different rigid plastic/metal water bottle (unseen non-bread decoy)",
    ),
    (
        "pretzel",
        "pretzel_B",
        15,
        "Second distinct pretzel specimen (balances train vs test specimens)",
    ),
)


def summarize_bundle_coverage(bundle_zip: Path) -> Dict[str, Dict[str, object]]:
    """Return per-class episode & specimen counts split across train/test."""
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        manifest = json.loads(zf.read("merged_manifest.json"))

    stats: Dict[str, Dict[str, object]] = {}
    by_class: Dict[str, List[dict]] = defaultdict(list)
    for ep in manifest.get("episodes", []):
        by_class[str(ep.get("object_label", "unknown"))].append(ep)

    for cls in sorted(by_class):
        eps = by_class[cls]
        train_eps = [e for e in eps if e.get("split") != "test"]
        test_eps = [e for e in eps if e.get("split") == "test"]
        train_specs = sorted({str(e.get("sample_id", "")) for e in train_eps})
        test_specs = sorted({str(e.get("sample_id", "")) for e in test_eps})
        stats[cls] = {
            "total": len(eps),
            "train": len(train_eps),
            "test": len(test_eps),
            "train_specimens": len(train_specs),
            "test_specimens": len(test_specs),
            "needs_boost": len(train_specs) < 2 or len(test_specs) < 1,
        }
    return stats


def evaluate_model_on_bundle(
    model_path: Path,
    bundle_zip: Path,
    *,
    split: str = "test",
) -> Dict[str, object]:
    """Evaluate a pure-NumPy TacNet91Hz checkpoint on a bundle split."""
    model = TacNet91Hz.load(model_path)
    cm: Counter[Tuple[str, str]] = Counter()
    per_class_ok: Counter[str] = Counter()
    per_class_total: Counter[str] = Counter()
    latencies_ms: List[float] = []
    n_total = 0
    n_correct = 0

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        manifest = json.loads(zf.read("merged_manifest.json"))
        episodes = [
            e for e in manifest.get("episodes", [])
            if (split == "all" or e.get("split") == split)
        ]
        for ep in episodes:
            with np.load(io.BytesIO(zf.read(ep["npz_file"]))) as d:
                tensors = extract_episode_tensors(
                    d["timestamps_s"],
                    d["tactile_taxels"],
                    d["resultant_wrench"],
                    d["contact_metrics"],
                )
            t0 = time.perf_counter()
            pred = model.predict(tensors)
            latencies_ms.append((time.perf_counter() - t0) * 1e3)
            truth = str(ep["object_label"])
            n_total += 1
            per_class_total[truth] += 1
            cm[(truth, pred.predicted_class)] += 1
            if pred.predicted_class == truth:
                n_correct += 1
                per_class_ok[truth] += 1

    acc = (n_correct / n_total) if n_total else 0.0
    per_class = {
        cls: {
            "correct": int(per_class_ok[cls]),
            "total": int(per_class_total[cls]),
            "recall": round(per_class_ok[cls] / per_class_total[cls], 4),
        }
        for cls in sorted(per_class_total)
    }
    return {
        "model": str(model_path),
        "bundle": str(bundle_zip),
        "split": split,
        "n_episodes": n_total,
        "correct": n_correct,
        "accuracy": round(acc, 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
        "per_class": per_class,
        "confusion": {f"{yt} -> {yp}": int(cnt) for (yt, yp), cnt in sorted(cm.items())},
    }


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.bundle and args.bundle.exists():
        cov = summarize_bundle_coverage(args.bundle)
        print(f"Specimen Coverage Audit: {args.bundle}")
        print(f"{'Class':18s} {'Total':>5s} {'Train(spec)':>12s} {'Test(spec)':>11s}  Status")
        print("-" * 64)
        for cls, row in cov.items():
            flag = "BOOST NEEDED" if row["needs_boost"] else "OK"
            print(
                f"{cls:18s} {row['total']:5d} "
                f"{row['train']:4d} ({row['train_specimens']:2d})    "
                f"{row['test']:4d} ({row['test_specimens']:2d})    {flag}"
            )
        print()

    print("Recommended Gen-3 Hardware Boost Queue (45 squeezes total, ~5-10 min):")
    for idx, (label, sample_id, target, desc) in enumerate(GEN3_BOOST_TARGETS, start=1):
        print(f"  {idx}. {label:16s} | sample_id={sample_id:18s} | target={target:2d} | {desc}")
    print("\nRun guided collection on the PaXini GEN4 glove:")
    print(
        "  .venv/bin/python scripts/gen3_boost.py collect "
        "--out data/datasets/paper_bag_gen3 --calibrate --audio"
    )
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    from paxini_grip import challenge_runner

    ports = [p.strip() for p in args.ports.split(",") if p.strip()] if args.ports else None
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (label, sample_id, default_target, desc) in enumerate(GEN3_BOOST_TARGETS, start=1):
        target = args.target or default_target
        print(f"\n[{idx}/{len(GEN3_BOOST_TARGETS)}] Next item: {label} ({sample_id}) — {desc}")
        print(f"    Target: {target} deliberate 1.0–1.5 s squeezes (>= 1.0 N)")
        if not args.yes:
            ans = input("    Place item in bag & press Enter to start (or 's' to skip, 'q' to quit): ").strip().lower()
            if ans == "q":
                break
            if ans == "s":
                continue
        rc = challenge_runner.run_collect_bag(
            label=label,
            sample_id=sample_id,
            target=target,
            out_dir=out_dir,
            ports=ports,
            baud=args.baud,
            calibrate=args.calibrate,
            camera_index=args.camera,
            audio=args.audio,
            no_viewer=args.no_viewer,
            spawn=args.spawn,
        )
        if rc != 0:
            return rc

    print(f"\nGen-3 hardware boost saved under {out_dir}. Package for Colab next with:")
    print(
        f"  .venv/bin/python scripts/gen3_boost.py package "
        f"--extra-datasets {out_dir} --out data/exports/paper_bag_gen3.zip"
    )
    return 0


def _cmd_package(args: argparse.Namespace) -> int:
    dataset_dirs: List[Path] = []
    tmpdir: Optional[Path] = None
    try:
        if args.base_zip:
            tmpdir = Path(tempfile.mkdtemp(prefix="paxini_gen3_base_"))
            with zipfile.ZipFile(args.base_zip, "r") as zf:
                zf.extractall(tmpdir)
            merged_manifest = tmpdir / "merged_manifest.json"
            if merged_manifest.exists() and not (tmpdir / "manifest.json").exists():
                shutil.copy2(merged_manifest, tmpdir / "manifest.json")
            dataset_dirs.append(tmpdir)

        for d in args.extra_datasets:
            if d.exists():
                dataset_dirs.append(d)

        if not dataset_dirs:
            raise SystemExit("No existing dataset directories or --base-zip provided.")

        summary = merge_and_export_colab_bundle(
            dataset_dirs=dataset_dirs,
            out_zip=args.out,
            benchmark_split_path=args.benchmark_split,
            test_fraction=args.test_fraction,
            seed=args.seed,
        )
        print(f"Packaged Gen-3 Colab bundle: {args.out}")
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if tmpdir and tmpdir.exists():
            shutil.rmtree(tmpdir, ignore_errors=True)


def _cmd_eval(args: argparse.Namespace) -> int:
    report = evaluate_model_on_bundle(args.model, args.bundle, split=args.split)
    print(
        f"Model: {report['model']}\n"
        f"Bundle: {report['bundle']} (split={report['split']}, n={report['n_episodes']})\n"
        f"Accuracy: {report['correct']}/{report['n_episodes']} = {report['accuracy'] * 100:.2f}% | "
        f"Mean CPU latency: {report['mean_latency_ms']:.3f} ms/episode"
    )
    print("\nPer-class recall:")
    for cls, row in report["per_class"].items():
        print(f"  {cls:18s}: {row['correct']:3d}/{row['total']:3d} ({row['recall'] * 100:5.1f}%)")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Audit class/specimen gaps and print Gen-3 boost queue")
    p_plan.add_argument("--bundle", type=Path, default=None, help="Optional existing Colab bundle .zip to audit")
    p_plan.set_defaults(func=_cmd_plan)

    p_col = sub.add_parser("collect", help="Run guided 3-item Gen-3 hardware boost collection on PaXini GEN4")
    p_col.add_argument("--out", type=Path, default=Path("data/datasets/paper_bag_gen3"))
    p_col.add_argument("--target", type=int, default=None, help="Override squeezes per specimen (default: 15)")
    p_col.add_argument("--ports", default=None, help="Comma-separated Paxini serial ports")
    p_col.add_argument("--baud", type=int, default=921600)
    p_col.add_argument("--calibrate", action="store_true")
    p_col.add_argument("--camera", type=int, nargs="?", const=0, default=None)
    p_col.add_argument("--audio", action="store_true")
    p_col.add_argument("--no-viewer", action="store_true")
    p_col.add_argument("--spawn", action="store_true")
    p_col.add_argument("--yes", action="store_true", help="Skip interactive Enter prompts between items")
    p_col.set_defaults(func=_cmd_collect)

    p_pkg = sub.add_parser("package", help="Merge base bundle + new Gen-3 dataset into a Colab-ready zip")
    p_pkg.add_argument("--base-zip", type=Path, default=None, help="Optional base bundle zip (e.g. paper_bag_joint_391.zip)")
    p_pkg.add_argument("--extra-datasets", type=Path, nargs="+", default=[Path("data/datasets/paper_bag_gen3")])
    p_pkg.add_argument("--out", type=Path, default=Path("data/exports/paper_bag_gen3.zip"))
    p_pkg.add_argument("--benchmark-split", type=Path, default=Path("data/exports/benchmark_split.json"))
    p_pkg.add_argument("--test-fraction", type=float, default=0.2)
    p_pkg.add_argument("--seed", type=int, default=42)
    p_pkg.set_defaults(func=_cmd_package)

    p_eval = sub.add_parser("eval", help="Evaluate TacNet-91Hz accuracy, latency & confusion matrix on a bundle")
    p_eval.add_argument("--model", type=Path, default=Path("models/paper_bag_tacnet.npz"))
    p_eval.add_argument("--bundle", type=Path, required=True, help="Exported Colab bundle .zip")
    p_eval.add_argument("--split", choices=("test", "train", "all"), default="test")
    p_eval.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path")
    p_eval.set_defaults(func=_cmd_eval)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
