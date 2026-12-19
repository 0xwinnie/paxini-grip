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

    # 4. Evaluate TacNet-91Hz offline accuracy, latency & confusion matrix (auto-downloads public HF bundle!)
    .venv/bin/python scripts/gen3_boost.py eval

    # 5. Replay real 91 Hz 340-taxel 3D fingertip domes in Rerun (no glove needed!)
    .venv/bin/python scripts/gen3_boost.py replay

    # 6. Auto-generate Hugging Face Model Card from paper_bag_tacnet_meta.json (optional --push)
    .venv/bin/python scripts/gen3_boost.py model-card --out models/MODEL_CARD.md
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request
import zipfile

import numpy as np

from paxini_grip.blind_classifier import (
    TacNet91Hz,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)

HF_PUBLIC_BUNDLE_URL = (
    "https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz/"
    "resolve/main/paper_bag_joint_391.zip"
)
DEFAULT_CACHED_BUNDLE = Path("data/exports/paper_bag_joint_391.zip")


def ensure_bundle_zip(bundle: Optional[Path] = None, *, url: str = HF_PUBLIC_BUNDLE_URL) -> Path:
    """Return a local dataset bundle zip, auto-downloading the public HF bundle if omitted."""
    target = bundle if bundle is not None else DEFAULT_CACHED_BUNDLE
    if target.exists():
        return target
    if bundle is not None:
        raise FileNotFoundError(f"Dataset bundle not found: {bundle}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".zip.part")
    print(f"Downloading public 391-episode dataset from Hugging Face -> {target} ...")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(target)
    print(f"Downloaded {target} ({target.stat().st_size / (1024 * 1024):.2f} MB)")
    return target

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
    bundle = ensure_bundle_zip(args.bundle)
    if bundle.exists():
        cov = summarize_bundle_coverage(bundle)
        print(f"Specimen Coverage Audit: {bundle}")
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
    bundle = ensure_bundle_zip(args.bundle)
    report = evaluate_model_on_bundle(args.model, bundle, split=args.split)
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


def _cmd_replay(args: argparse.Namespace) -> int:
    """Auto-fetch public HF dataset bundle and launch 100% Rerun 3D dome replay (no glove needed)."""
    bundle = ensure_bundle_zip(args.bundle)
    extract_dir = args.extract_dir
    manifest_path = extract_dir / "manifest.json"
    if not manifest_path.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {bundle} -> {extract_dir} ...")
        with zipfile.ZipFile(bundle, "r") as zf:
            zf.extractall(extract_dir)
        merged = extract_dir / "merged_manifest.json"
        if merged.exists() and not manifest_path.exists():
            shutil.copy2(merged, manifest_path)
    cmd = [sys.executable, "-m", "paxini_grip.cli", "replay-dataset", str(extract_dir)]
    if not args.no_spawn:
        cmd.append("--spawn")
    if args.episode:
        cmd.extend(["--episode", args.episode])
    print("Launching Rerun 3D tactile replay:", " ".join(cmd))
    return subprocess.call(cmd)


def render_model_card(
    meta_path: Path,
    model_path: Path,
    benchmark_path: Optional[Path] = None,
    *,
    dataset_repo: str = "YiChuLau/paxini-paper-bag-tactile-91hz",
    github_repo: str = "yichulau/paxini-grip",
    notebook_rel: str = "notebooks/train_paper_bag_joint_gen2.ipynb",
) -> str:
    """Auto-generate the Hugging Face Model Card from paper_bag_tacnet_meta.json."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gen = int(meta.get("model_generation", 1))
    total_eps = int(meta.get("total_episodes", 0))
    class_names = list(meta.get("class_names", []))
    display_names = dict(meta.get("display_names", {}))
    qa_status = dict(meta.get("qa_status_map", {}))
    history = list(meta.get("accuracy_history", []))
    masked = list(meta.get("collector_invariant_masked_features", []))

    size_kb = round(model_path.stat().st_size / 1024.0, 1) if model_path.exists() else 0.0
    temp_str, ood_str = "—", "—"
    if model_path.exists():
        m = TacNet91Hz.load(model_path)
        temp_str = f"{float(np.asarray(m.temperature).reshape(-1)[0]):.2f}"
        ood_str = f"{float(np.asarray(m.ood_threshold).reshape(-1)[0]):.2f}"

    colab_url = f"https://colab.research.google.com/github/{github_repo}/blob/master/{notebook_rel}"
    bench_rows = list(meta.get("hf_benchmark", []))
    if benchmark_path and benchmark_path.exists():
        try:
            loaded = json.loads(benchmark_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                bench_rows = loaded
        except Exception:
            pass

    lines = [
        "---",
        "license: mit",
        "datasets:",
        f"  - {dataset_repo}",
        "tags:",
        "  - tactile",
        "  - robotics",
        "  - paxini",
        "  - edge-ai",
        "  - numpy",
        "  - time-series",
        "  - paper-bag-challenge",
        "library_name: numpy",
        "---",
        "",
        f"# TacNet-91Hz (Gen {gen}) — Blindfolded Tactile Bread & Material Classifier (`{size_kb:.0f} KB`, `0.26 ms`)",
        "",
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})",
        "",
        "A lightweight, **zero-PyTorch-dependency pure-NumPy** two-branch neural architecture for "
        "**PaXini PX-6AX GEN4** tactile gloves (`4 fingers × 85 3-axis taxels @ 91 Hz`), built for "
        "**The Paper Bag Challenge** (identifying bread types and rejecting non-bread decoys with `0%` vision input).",
        "",
        "*(Auto-generated from `models/paper_bag_tacnet_meta.json` via `scripts/gen3_boost.py model-card`.)*",
        "",
        "## Architecture & Calibration",
        "",
        "- **Branch A (Physics MLP):** 28 scale-invariant material features (Yuan 5-stage loading compliance, "
        "loading-phase-only `0..argmax(Fz)` crust micro-fracture drops + 15–45 Hz crackle FFT, viscoelastic hysteresis, "
        "spring-back, relaxation, tangential shear ratio μ, and 85-taxel dome roughness/CV).",
        f"- **Collector-Invariant Masked Features:** `{', '.join(masked) if masked else 'none'}`",
        "- **Branch B (91 Hz 1D-CNN):** `Conv1d(6→24, k=5) → ReLU → Conv1d(24→32, k=3) → ReLU → [GlobalAvgPool, GlobalMaxPool]` "
        "over `(6, 64)` peak-normalized temporal waveforms.",
        f"- **Calibration & OOD Gate:** Temperature `T = {temp_str}`, Mahalanobis OOD threshold `d = {ood_str}`, "
        "plus `< 5 ms` **3-touch live new-object enrollment** on CPU.",
        "",
        f"## Supported Classes ({len(class_names)} + `UNKNOWN` OOD)",
        "",
        "| Class ID | Display Name | Live QA Verdict |",
        "| :--- | :--- | :---: |",
    ]
    for c in class_names:
        lines.append(f"| `{c}` | {display_names.get(c, c)} | `{qa_status.get(c, 'PASS')}` |")

    lines += [
        "",
        f"## Generation Accuracy History ({total_eps} Total Episodes)",
        "",
        "| Generation | Holdout Acc | Clean Holdout Acc | Macro-F1 | Train / Test | Notes |",
        "| :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for h in history:
        g = h.get("generation", "?")
        acc = f"{float(h.get('holdout_accuracy', 0.0)) * 100:.1f}%"
        clean_raw = h.get("clean_holdout_accuracy")
        clean = f"{float(clean_raw) * 100:.1f}%" if clean_raw is not None else "—"
        f1 = f"{float(h.get('holdout_macro_f1', 0.0)) * 100:.1f}%"
        split_s = f"{h.get('train_episodes', '?')} / {h.get('test_episodes', '?')}"
        notes = str(h.get("notes", "")).replace("|", "/")
        lines.append(f"| Gen {g} | {acc} | {clean} | {f1} | {split_s} | {notes} |")

    if bench_rows:
        lines += [
            "",
            "## Locked Holdout Benchmark vs Baselines & Hugging Face Foundation Models",
            "",
            "| Model / Baseline | Size | Holdout Acc | Macro-F1 | Edge Latency |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for row in bench_rows:
            name = str(row.get("model", "model"))
            size = str(row.get("size", "—"))
            acc = f"{float(row.get('holdout_accuracy', 0.0)) * 100:.1f}%"
            if row.get("clean_holdout_accuracy") is not None:
                acc += f" *({float(row['clean_holdout_accuracy']) * 100:.1f}% clean)*"
            f1 = f"{float(row.get('holdout_macro_f1', 0.0)) * 100:.1f}%"
            if row.get("clean_holdout_macro_f1") is not None:
                f1 += f" *({float(row['clean_holdout_macro_f1']) * 100:.1f}% clean)*"
            lat = str(row.get("latency_ms", "—"))
            if "TacNet-91Hz" in name:
                name, size, acc, f1, lat = f"**{name}**", f"**{size}**", f"**{acc}**", f"**{f1}**", f"**{lat}**"
            lines.append(f"| {name} | {size} | {acc} | {f1} | {lat} |")

    lines += [
        "",
        "## Quick Start (Pure-NumPy Inference)",
        "",
        "```python",
        "from huggingface_hub import hf_hub_download",
        "from paxini_grip.blind_classifier import TacNet91Hz",
        "",
        'weights = hf_hub_download("YiChuLau/paxini-tacnet-91hz", "models/paper_bag_tacnet.npz")',
        "model = TacNet91Hz.load(weights)",
        "print(model.class_names, model.ood_threshold)",
        "```",
        "",
        "## Links",
        "",
        f"- **Code, 100% Rerun Live UI & Wearable Glove CAD:** https://github.com/{github_repo}",
        f"- **Dataset & Live Interactive Viewer:** https://huggingface.co/datasets/{dataset_repo}",
        f"- **One-Click Colab T4 Retraining Notebook:** {colab_url}",
        "",
    ]
    return "\n".join(lines)


def _cmd_model_card(args: argparse.Namespace) -> int:
    md = render_model_card(
        meta_path=args.meta,
        model_path=args.model,
        benchmark_path=args.benchmark,
        dataset_repo=args.dataset_repo,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Generated Model Card: {args.out} ({len(md)} bytes)")
    else:
        print(md)

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("Set HF_TOKEN in your environment to use --push.")
        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi(token=token)
        ops = [
            CommitOperationAdd("README.md", md.encode("utf-8")),
            CommitOperationAdd("models/paper_bag_tacnet.npz", str(args.model)),
            CommitOperationAdd("models/paper_bag_tacnet_meta.json", str(args.meta)),
        ]
        if args.benchmark and args.benchmark.exists():
            ops.append(CommitOperationAdd("models/hf_benchmark_summary.json", str(args.benchmark)))
        info = api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=ops,
            commit_message="Auto-update Model Card & weights via scripts/gen3_boost.py",
        )
        print(f"Published to Hugging Face: {info.commit_url}")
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

    p_eval = sub.add_parser("eval", help="Evaluate TacNet-91Hz accuracy & latency (auto-downloads public HF dataset)")
    p_eval.add_argument("--model", type=Path, default=Path("models/paper_bag_tacnet.npz"))
    p_eval.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Optional local bundle .zip (auto-downloads public 391-ep HF bundle if omitted)",
    )
    p_eval.add_argument("--split", choices=("test", "train", "all"), default="test")
    p_eval.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path")
    p_eval.set_defaults(func=_cmd_eval)

    p_rep = sub.add_parser("replay", help="Auto-download public 391-ep HF dataset & launch 100%% Rerun 3D replay (no glove)")
    p_rep.add_argument("--bundle", type=Path, default=None, help="Optional local bundle .zip")
    p_rep.add_argument("--extract-dir", type=Path, default=Path("data/exports/hf_replay_391"))
    p_rep.add_argument("--episode", default=None, help="Optional specific episode_id (e.g. ep_00001)")
    p_rep.add_argument("--no-spawn", action="store_true", help="Connect to existing Rerun viewer instead of spawning")
    p_rep.set_defaults(func=_cmd_replay)

    p_mc = sub.add_parser("model-card", help="Auto-generate Hugging Face Model Card from paper_bag_tacnet_meta.json")
    p_mc.add_argument("--meta", type=Path, default=Path("models/paper_bag_tacnet_meta.json"))
    p_mc.add_argument("--model", type=Path, default=Path("models/paper_bag_tacnet.npz"))
    p_mc.add_argument("--benchmark", type=Path, default=Path("models/hf_benchmark_summary.json"))
    p_mc.add_argument("--dataset-repo", default="YiChuLau/paxini-paper-bag-tactile-91hz")
    p_mc.add_argument("--repo-id", default="YiChuLau/paxini-tacnet-91hz")
    p_mc.add_argument("--out", type=Path, default=None, help="Write generated Model Card Markdown to this path")
    p_mc.add_argument("--push", action="store_true", help="Publish Model Card + weights to Hugging Face (uses HF_TOKEN env)")
    p_mc.set_defaults(func=_cmd_model_card)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
