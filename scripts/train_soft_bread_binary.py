#!/usr/bin/env python3
"""Train a focused 2-class `fresh_soft_bread` vs `non_bread` TacNet91Hz model & BreadGate.

Merges open-air 2-finger opposing-pinch captures (`soft_bread_qa` + `soft_bread_v1`),
evaluates strict unseen-specimen Leave-One-Specimen-Pair-Out CV (both single-touch and
3-touch exploration consensus), exports a Colab-ready zip, trains a pure-NumPy
`TacNet91Hz` checkpoint (`models/soft_bread_tacnet.npz`) reusing the pretrained 91 Hz
1D-CNN sequence encoder, and calibrates `data/bread_gate.json`.

Usage:
    .venv/bin/python scripts/train_soft_bread_binary.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from paxini_grip.blind_classifier import (
    EMBED_DIM,
    MODEL_SCHEMA,
    PHYS_FEATURE_DIM,
    SEQ_CHANNELS,
    EpisodeTensors,
    TacNet91Hz,
    _conv1d_numpy,
    _softmax,
    extract_episode_tensors,
    merge_and_export_colab_bundle,
)
from paxini_grip.voxel_map import (
    FingerTouchFeatures,
    extract_finger_touch_features,
    save_bread_gate,
)

CLASS_NAMES = ["fresh_soft_bread", "non_bread"]
DISPLAY_NAMES = {
    "fresh_soft_bread": "Fresh Soft Bread",
    "non_bread": "Non-Bread (Reject)",
}
QA_STATUS_MAP = {
    "fresh_soft_bread": "PASS",
    "non_bread": "REJECT",
}
SPOKEN_TEMPLATES = {
    "fresh_soft_bread": (
        "Fresh Soft Bread! {confidence_pct:.0f} percent sure — "
        "{compliance:.0f} compliance and {springback:.0f} percent bounce-back."
    ),
    "non_bread": (
        "Not bread! {confidence_pct:.0f} percent sure — "
        "tactile compliance {compliance:.0f} does not match soft bread."
    ),
}

# Mask timing/finger-count shortcuts so fast taps and slow squeezes generalize cleanly
MASKED_PHYS_INDICES = (21, 22, 23, 24)


def _load_records() -> Tuple[List[Dict[str, object]], Path]:
    """Load `soft_bread_qa` (normalized to fresh_soft_bread) + `soft_bread_v1`."""
    records: List[Dict[str, object]] = []
    sources = [
        (Path("data/datasets/soft_bread_qa"), ("fresh_soft_bread", "soft_bread_A")),
        (Path("data/datasets/soft_bread_v1"), None),
    ]
    for ds_dir, override in sources:
        mp = ds_dir / "manifest.json"
        if not mp.exists():
            raise FileNotFoundError(f"Missing dataset manifest: {mp}")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for ep in manifest.get("episodes", []):
            npz_p = ds_dir / ep["npz_file"]
            with np.load(npz_p) as d:
                ts = np.asarray(d["timestamps_s"], dtype=np.float64)
                tax = np.asarray(d["tactile_taxels"], dtype=np.float32)
                wr = np.asarray(d["resultant_wrench"], dtype=np.float32)
                met = np.asarray(d["contact_metrics"], dtype=np.float32)
            tensors = extract_episode_tensors(ts, tax, wr, met)
            lbl = override[0] if override else str(ep["object_label"])
            sid = override[1] if override else str(ep["sample_id"])
            if lbl not in CLASS_NAMES:
                continue

            # Also extract FingerTouchFeatures for Stage-1 BreadGate calibration
            fi = int(np.argmax(wr[:, :, 2].max(axis=0)))
            samples_ft = []
            for t_i in range(len(ts)):
                tz = tax[t_i, fi, :, 2]
                pos = tz[tz > 0]
                tcv = float(np.std(pos) / np.mean(pos)) if len(pos) >= 2 and np.mean(pos) > 0 else 0.0
                samples_ft.append((
                    float(wr[t_i, fi, 0]),
                    float(wr[t_i, fi, 1]),
                    float(max(0.0, wr[t_i, fi, 2])),
                    float(met[t_i, fi, 0]),
                    float(met[t_i, fi, 1]),
                    tcv,
                    float(ts[t_i]),
                ))
            ft = extract_finger_touch_features("lead", samples_ft)

            records.append({
                "label": lbl,
                "y": CLASS_NAMES.index(lbl),
                "sample_id": sid,
                "episode_id": str(ep["episode_id"]),
                "source_dir": ds_dir,
                "tensors": tensors,
                "ft": ft,
            })

    # Export clean Colab-ready bundle with normalized labels
    bundle_out = Path("data/exports/soft_bread_binary_72.zip")
    tmp = Path(tempfile.mkdtemp(prefix="paxini_sb_norm_"))
    try:
        qa_copy = tmp / "soft_bread_qa_norm"
        shutil.copytree("data/datasets/soft_bread_qa", qa_copy)
        m_qa = json.loads((qa_copy / "manifest.json").read_text(encoding="utf-8"))
        for ep in m_qa.get("episodes", []):
            ep["object_label"] = "fresh_soft_bread"
            ep["sample_id"] = "soft_bread_A"
            ep["trust_tier"] = "GOLD"
            meta_p = qa_copy / ep["meta_file"]
            if meta_p.exists():
                md = json.loads(meta_p.read_text(encoding="utf-8"))
                md["object_label"] = "fresh_soft_bread"
                md["sample_id"] = "soft_bread_A"
                md["trust_tier"] = "GOLD"
                meta_p.write_text(json.dumps(md, indent=2), encoding="utf-8")
        (qa_copy / "manifest.json").write_text(json.dumps(m_qa, indent=2), encoding="utf-8")
        merge_and_export_colab_bundle(
            [qa_copy, Path("data/datasets/soft_bread_v1")],
            bundle_out,
            benchmark_split_path=Path("data/exports/soft_bread_binary_split.json"),
            test_fraction=0.5,
            seed=42,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return records, bundle_out


def _extract_pretrained_seq_features(
    base_model: TacNet91Hz,
    x_seqs: np.ndarray,
) -> np.ndarray:
    """Compute frozen 64-dim 91 Hz 1D-CNN embeddings using pretrained Gen-3 conv weights."""
    feats = []
    for xs_raw in x_seqs:
        xs = base_model.standardize_seq(xs_raw)
        h1 = np.maximum(_conv1d_numpy(xs, base_model.conv1_w, base_model.conv1_b, padding=2), 0.0)
        h2 = np.maximum(_conv1d_numpy(h1, base_model.conv2_w, base_model.conv2_b, padding=1), 0.0)
        feats.append(np.concatenate([h2.mean(axis=1), h2.max(axis=1)], axis=0))
    return np.asarray(feats, dtype=np.float64)


def _fit_tacnet_binary(
    base_model: TacNet91Hz,
    train_recs: Sequence[Dict[str, object]],
    *,
    l2_reg: float = 0.08,
    seq_scale: float = 0.25,
    seed: int = 42,
) -> TacNet91Hz:
    """Fit a regularized pure-NumPy TacNet91Hz model reusing pretrained 91 Hz conv layers.

    Uses a clean two-layer ReLU physics+fusion embedding trained jointly with L-BFGS
    (deterministic, <1s on CPU) + Mahalanobis OOD calibration.
    """
    rng = np.random.default_rng(seed)
    X_phys_raw = np.stack([r["tensors"].x_phys for r in train_recs]).astype(np.float64)
    X_seq_raw = np.stack([r["tensors"].x_seq for r in train_recs]).astype(np.float32)
    y = np.array([int(r["y"]) for r in train_recs], dtype=np.int64)
    n_samples = len(y)

    # Standardize physics features & mask timing shortcuts
    phys_mean = np.mean(X_phys_raw, axis=0)
    phys_std = np.maximum(np.std(X_phys_raw, axis=0), 1e-3)
    for idx in MASKED_PHYS_INDICES:
        phys_mean[idx] = 0.0
        phys_std[idx] = 1e6  # Effectively zeroes out timing/finger-count shortcuts

    Xp = np.clip((X_phys_raw - phys_mean) / phys_std, -8.0, 8.0)
    S_feat = _extract_pretrained_seq_features(base_model, X_seq_raw)  # (N, 64)

    # Balance class weights inversely to class frequency
    counts = np.bincount(y, minlength=2).astype(np.float64)
    cls_w = n_samples / (2.0 * np.maximum(counts, 1.0))
    sw = cls_w[y]

    # Physics branch: map 28 standardized physics features -> 32 ReLU channels via deterministic
    # paired positive/negative identity+PCA basis so zero information is lost on small datasets
    phys_w = np.zeros((32, PHYS_FEATURE_DIM), dtype=np.float64)
    phys_b = np.zeros((32,), dtype=np.float64)
    # Highlight high-signal physical axes in positive & negative rectified pairs
    # (0:early_comp, 1:peak_comp, 10:hyst, 11:springback, 12:relax, 13:shear_mu, 17:tcv, 19:kpa/N, 20:taxel_frac, 27:slope)
    key_feats = [0, 1, 2, 4, 6, 7, 10, 11, 12, 13, 14, 17, 18, 19, 20, 27]
    for out_i, feat_i in enumerate(key_feats):
        phys_w[2 * out_i, feat_i] = 1.0
        phys_b[2 * out_i] = 0.5
        phys_w[2 * out_i + 1, feat_i] = -1.0
        phys_b[2 * out_i + 1] = 0.5

    P_feat = np.maximum(Xp @ phys_w.T + phys_b[None, :], 0.0)  # (N, 32)
    F_all = np.concatenate([S_feat, P_feat], axis=1)  # (N, 96)

    # Compute standardized scale for fusion input to keep sequence & physics balanced
    f_scale = np.ones((96,), dtype=np.float64)
    s_std = np.maximum(np.std(S_feat, axis=0), 1e-2)
    f_scale[:64] = seq_scale / s_std

    # Build 32-dim fusion projection (top physics channels + compressed sequence projection)
    # Train (fuse_w, fuse_b, head_w, head_b) via L-BFGS with smooth Softplus/ReLU surrogate
    # Keep fuse_w well-conditioned: 24 physics-aligned + 8 sequence-aligned hidden units -> 32-dim z
    # Initialize fuse_w from data SVD for rock-solid conditioning
    F_scaled = F_all * f_scale[None, :]
    # 1. Fit L2-regularized logistic head directly on F_scaled (convex global optimum!),
    # then embed into the exact 32-dim ReLU `fuse_w/b -> head_w/b` TacNet91Hz layer!
    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:96]
        b = params[96]
        z_lin = F_scaled @ w + b  # positive => non_bread (class 1)
        # Binary cross-entropy with label smoothing (0.04)
        y_sm = np.where(y == 1, 0.96, 0.04)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z_lin, -30.0, 30.0)))
        eps = 1e-9
        bce = -np.mean(sw * (y_sm * np.log(p1 + eps) + (1.0 - y_sm) * np.log(1.0 - p1 + eps)))
        reg = 0.5 * l2_reg * float(np.sum(w * w))
        diff = sw * (p1 - y_sm) / n_samples
        gw = F_scaled.T @ diff + l2_reg * w
        gb = float(np.sum(diff))
        return float(bce + reg), np.concatenate([gw, [gb]])

    res = minimize(_loss_and_grad, np.zeros((97,), dtype=np.float64), jac=True, method="L-BFGS-B")
    w_opt = res.x[:96] * f_scale  # fold f_scale directly into fuse_w!
    b_opt = float(res.x[96])

    # Pack exact linear decision direction + top-30 PCA manifold directions into 32-dim ReLU `fuse_w`
    # z[0] = ReLU(+w_opt @ F + b_opt), z[1] = ReLU(-w_opt @ F - b_opt) => z[0] - z[1] == w_opt @ F + b_opt EXACTLY!
    # z[2..31] = shifted SVD basis of F_scaled for rich 32-dim Mahalanobis OOD & Tier-1 online adaptation!
    fuse_w = np.zeros((EMBED_DIM, 96), dtype=np.float64)
    fuse_b = np.zeros((EMBED_DIM,), dtype=np.float64)
    fuse_w[0, :] = w_opt
    fuse_b[0] = b_opt
    fuse_w[1, :] = -w_opt
    fuse_b[1] = -b_opt

    F_centered = F_scaled - np.mean(F_scaled, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(F_centered, full_matrices=False)
    n_pca = min(EMBED_DIM - 2, vt.shape[0])
    for k in range(n_pca):
        proj = vt[k] * f_scale
        vals = F_all @ proj
        shift = float(-np.percentile(vals, 5) + 0.5)
        fuse_w[2 + k, :] = proj
        fuse_b[2 + k] = shift

    # Exact 2-class head: logit(fresh_soft_bread) = -0.5*(z[0]-z[1]), logit(non_bread) = +0.5*(z[0]-z[1])
    head_w = np.zeros((2, EMBED_DIM), dtype=np.float64)
    head_b = np.zeros((2,), dtype=np.float64)
    head_w[0, 0] = -0.5
    head_w[0, 1] = 0.5
    head_w[1, 0] = 0.5
    head_w[1, 1] = -0.5

    # Compute 32-dim training embeddings for Mahalanobis OOD calibration
    Z = np.maximum(F_all @ fuse_w.T + fuse_b[None, :], 0.0)
    centroids = np.stack([Z[y == c].mean(axis=0) for c in range(2)], axis=0)
    residuals = Z - centroids[y]
    cov = (residuals.T @ residuals) / max(1, n_samples - 2) + 0.15 * np.eye(EMBED_DIM)
    inv_cov = np.linalg.inv(cov)

    dists = []
    for zi in Z:
        diffs = zi[None, :] - centroids
        d2 = np.sum((diffs @ inv_cov) * diffs, axis=1)
        dists.append(math.sqrt(max(0.0, float(np.min(d2)))))
    ood_thr = float(np.percentile(dists, 98) * 1.45)

    weights = {
        "conv1_w": base_model.conv1_w.astype(np.float32),
        "conv1_b": base_model.conv1_b.astype(np.float32),
        "conv2_w": base_model.conv2_w.astype(np.float32),
        "conv2_b": base_model.conv2_b.astype(np.float32),
        "phys_w": phys_w.astype(np.float32),
        "phys_b": phys_b.astype(np.float32),
        "fuse_w": fuse_w.astype(np.float32),
        "fuse_b": fuse_b.astype(np.float32),
        "head_w": head_w.astype(np.float32),
        "head_b": head_b.astype(np.float32),
        "phys_mean": phys_mean.astype(np.float32),
        "phys_std": phys_std.astype(np.float32),
        "seq_mean": base_model.seq_mean.astype(np.float32),
        "seq_std": base_model.seq_std.astype(np.float32),
        "temperature": np.array([1.0], dtype=np.float32),
        "class_centroids": centroids.astype(np.float32),
        "ood_inv_cov": inv_cov.astype(np.float32),
        "ood_threshold": np.array([ood_thr], dtype=np.float32),
    }
    meta = {
        "schema": MODEL_SCHEMA,
        "model_generation": 1,
        "class_names": list(CLASS_NAMES),
        "display_names": dict(DISPLAY_NAMES),
        "qa_status_map": dict(QA_STATUS_MAP),
        "spoken_templates": dict(SPOKEN_TEMPLATES),
        "total_episodes": int(n_samples),
        "masked_phys_indices": list(MASKED_PHYS_INDICES),
    }
    return TacNet91Hz(weights, meta)


def _eval_fold(model: TacNet91Hz, test_recs: Sequence[Dict[str, object]]) -> Tuple[float, float, float, float]:
    """Return (single_acc, vote3_acc, bread_recall, non_bread_recall)."""
    hits = []
    bread_hits = []
    nb_hits = []
    by_sid: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for r in test_recs:
        pred = model.predict(r["tensors"])
        ok = pred.predicted_class == r["label"]
        hits.append(1 if ok else 0)
        if r["label"] == "fresh_soft_bread":
            bread_hits.append(1 if ok else 0)
        else:
            nb_hits.append(1 if ok else 0)
        probs = np.array([pred.probabilities[c] for c in CLASS_NAMES], dtype=np.float64)
        by_sid.setdefault(str(r["sample_id"]), []).append((str(r["label"]), probs))

    # 3-touch soft-probability consensus within each unseen specimen
    v3_hits = []
    for sid, items in by_sid.items():
        for i in range(0, len(items), 3):
            chunk = items[i : i + 3]
            if not chunk:
                continue
            avg_p = np.mean([p for _, p in chunk], axis=0)
            pred_cls = CLASS_NAMES[int(np.argmax(avg_p))]
            v3_hits.append(1 if pred_cls == chunk[0][0] else 0)

    return (
        float(np.mean(hits)),
        float(np.mean(v3_hits)) if v3_hits else 0.0,
        float(np.mean(bread_hits)) if bread_hits else 0.0,
        float(np.mean(nb_hits)) if nb_hits else 0.0,
    )


def main() -> int:
    records, bundle_out = _load_records()
    base_model = TacNet91Hz.load(Path("models/paper_bag_tacnet.npz"))
    print(f"Loaded {len(records)} real 2-finger opposing-pinch episodes -> bundle: {bundle_out}")

    # 1. Strict Leave-One-Specimen-Pair-Out CV (completely unseen bread AND unseen non-bread!)
    pairs = [
        ("soft_bread_B", "non_bread_soft"),
        ("soft_bread_B", "non_bread_firm"),
        ("soft_bread_A", "non_bread_soft"),
        ("soft_bread_A", "non_bread_firm"),
    ]
    print("\n=== Strict Unseen-Specimen Cross-Validation (TacNet91Hz Binary) ===")
    cv_rows = []
    for b_sid, nb_sid in pairs:
        te = [r for r in records if r["sample_id"] in (b_sid, nb_sid)]
        tr = [r for r in records if r["sample_id"] not in (b_sid, nb_sid)]
        m_cv = _fit_tacnet_binary(base_model, tr)
        s_acc, v3_acc, b_rec, nb_rec = _eval_fold(m_cv, te)
        cv_rows.append((b_sid, nb_sid, s_acc, v3_acc, b_rec, nb_rec))
        print(
            f"  Unseen {b_sid:13s} + {nb_sid:14s} | "
            f"Single={s_acc*100:5.1f}% (bread={b_rec*100:5.1f}%, non_bread={nb_rec*100:5.1f}%) | "
            f"3-Touch={v3_acc*100:5.1f}%"
        )

    mean_single = float(np.mean([r[2] for r in cv_rows]))
    mean_v3 = float(np.mean([r[3] for r in cv_rows]))
    print(f"  --> MEAN UNSEEN-SPECIMEN ACC: Single={mean_single*100:.1f}% | 3-Touch={mean_v3*100:.1f}%")

    # 2. Train final production binary model on all 72 real episodes
    final_model = _fit_tacnet_binary(base_model, records)
    final_model.holdout_accuracy = round(mean_single, 4)
    final_model.accuracy_history = [
        {
            "generation": 1,
            "holdout_accuracy": round(mean_single, 4),
            "vote3_holdout_accuracy": round(mean_v3, 4),
            "total_episodes": len(records),
            "classes": list(CLASS_NAMES),
        }
    ]
    out_model = Path("models/soft_bread_tacnet.npz")
    final_model.save(out_model)
    print(f"\nSaved binary TacNet91Hz model -> {out_model} ({out_model.stat().st_size / 1024:.1f} KB)")

    # Verify reload & latency
    reloaded = TacNet91Hz.load(out_model)
    all_ok = sum(1 for r in records if reloaded.predict(r["tensors"]).predicted_class == r["label"])
    print(f"Reload check: {all_ok}/{len(records)} ({all_ok/len(records)*100:.1f}%) fit across all 72 episodes")

    # 3. Also calibrate Stage-1 BreadGate (`data/bread_gate.json`) for `paxini-grip map --camera 0`
    bread_fts: List[FingerTouchFeatures] = [r["ft"] for r in records if r["label"] == "fresh_soft_bread" and r["ft"] is not None]
    nb_by_lbl: Dict[str, List[FingerTouchFeatures]] = {}
    for r in records:
        if r["label"] == "non_bread" and r["ft"] is not None:
            nb_by_lbl.setdefault(str(r["sample_id"]), []).append(r["ft"])
    gate = save_bread_gate(Path("data/bread_gate.json"), bread_fts, nb_by_lbl)
    # Audit gate accuracy across all 72 touches
    g_b_ok = sum(1 for ft in bread_fts if gate.evaluate([ft]).is_bread)
    g_nb_tot = sum(len(v) for v in nb_by_lbl.values())
    g_nb_ok = sum(1 for v in nb_by_lbl.values() for ft in v if not gate.evaluate([ft]).is_bread)
    print(
        f"Updated Stage-1 BreadGate -> data/bread_gate.json "
        f"(bread pass={g_b_ok}/{len(bread_fts)}, non_bread reject={g_nb_ok}/{g_nb_tot})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
