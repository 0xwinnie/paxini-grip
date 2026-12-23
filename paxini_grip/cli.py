"""Command-line interface for paxini-grip.

Two groups of sub-commands share the `paxini-grip` entry point:

* SDK tools (in-house SDK, GEN3 verified / GEN4 experimental): ``list``, ``sensors``, ``smoke``, ``record``,
  ``sniff`` (raw serial capture + protocol identification for an unknown / GEN4 board)
* Press-rig bread QA: ``run``, ``panel``, ``features``, ``mock-dataset``, ``train``,
  ``predict``, ``viewer`` (Rerun 3D tactile QA), ``rig``, ``demo``. Every hardware command has ``--mock``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import time
import subprocess
import sys
import zlib
import os
from typing import List, Optional, Sequence

from .boards import HandFrame, HighSpeedBoard, MockBreadBoard, SerialBoard
from .recorder import save_hand_frames_csv
from .gen import get_profile, set_generation
from .registry import list_sensors
from .transport import list_ports

# press-rig QA layer
from . import features as feat
from . import ml
from .bread_model import SampleSpec
from .logging_io import SampleMeta, append_panel_row, load_recording
from .qa_protocols import PROTOCOLS
from .session import Session, panel_features


def _cmd_list() -> int:
    ports = list_ports()
    if not ports:
        print("No serial ports found.")
        return 0
    for p in ports:
        print(p)
    return 0


def _cmd_sensors(args: Optional[argparse.Namespace] = None) -> int:
    gen = int(getattr(args, "sensor_gen", None) or 3)
    print(f"{'Part Code':16s} {'Model':32s} {'Geometry':18s} {'Pts':>5s}")
    print("-" * 76)
    for s in list_sensors(gen):
        pts = "?" if s.n_points is None else f"{s.n_points}{'' if s.n_points_confirmed else '~'}"
        print(f"{s.vendor_part_code or '(unknown)':16s} {s.sensor_model:32s} {s.geometry:18s} {pts:>5s}")
    if gen == 4:
        print("\n? = taxel count not public (GEN4 manual is login-gated); only DP-S2015-Elite=85 and GR-M2824-Gripper=135 "
              "are confirmed by third parties. See docs/gen4_notes.md.")
    return 0


def _cmd_stream(args: argparse.Namespace, *, record_out: Optional[Path] = None) -> int:
    captured: List[HandFrame] = []
    prof = get_profile(getattr(args, "sensor_gen", None) or 3)
    sensor = args.sensor or (prof.part_code or prof.model)
    baud = args.baud or prof.baud
    if prof.gen == 4 and args.board != "mock":
        print("NOTE: GEN4 over UART is UNVERIFIED (docs/gen4_notes.md). If nothing comes back, run: "
              f"paxini-grip sniff --port {args.port}")
    if args.board == "mock":
        ctx = MockBreadBoard(sensor=sensor, condition=args.condition, realtime=args.realtime)
    elif args.board == "high-speed":
        ctx = HighSpeedBoard(args.port, baud, auto_track_tare=args.auto_tare)
    else:
        ctx = SerialBoard(args.port, sensor=sensor, generation=prof.gen, baudrate=baud,
                          auto_track_tare=args.auto_tare)

    with ctx as board:
        if args.board == "high-speed":
            print("Firmware:", board.read_version())
            layout = board.read_layout()
            print("Active modules:", layout.active_modules, "Point counts:", layout.point_counts)
        if args.calibrate:
            board.calibrate()
            print("Hardware zero-calibration sent.")
        try:
            for frame in board.stream(duration_s=args.duration, max_frames=args.max_frames):
                captured.append(frame)
                if frame.seq == 1 or frame.seq % args.print_every == 0:
                    parts = [
                        f"{name}=(Fx:{m.fx:+.2f}, Fy:{m.fy:+.2f}, Fz:{m.fz:.2f}N, {m.n_points}pts)"
                        for name, m in frame.modules.items()
                    ]
                    print(f"[{frame.timestamp_s:6.2f}s #{frame.seq:04d}] " + " | ".join(parts))
        except KeyboardInterrupt:
            print("\nStopped by user.")

    if record_out is not None and captured:
        save_hand_frames_csv(captured, record_out, module_name=args.module)
        print(f"Saved {len(captured)} frames to {record_out}")
    return 0



# ---- Press-rig bread QA commands -------------------------------------------

DEFAULT_MODEL = "models/baseline.joblib"


def _add_sample_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("sample metadata")
    g.add_argument("--sample-id", default="S0001")
    g.add_argument("--bread-type", default="white_sandwich")
    g.add_argument("--age-h", type=float, default=None, help="hours since baking (also drives the mock sample)")
    g.add_argument("--rating", type=int, default=None, help="baker firmness rating 1 (very soft) .. 5 (very firm)")
    g.add_argument("--notes", default="")
    g.add_argument("--product", choices=["bread", "dough"], default="bread")
    g.add_argument("--side", choices=["crumb", "crust"], default="crumb")
    g.add_argument("--thickness", type=float, default=25.0, help="sample thickness, mm")
    g.add_argument("--location", default="")
    g.add_argument("--operator", default="")
    h = p.add_argument_group("hardware")
    h.add_argument("--mock", action="store_true", help="simulated rig + sensors")
    h.add_argument("--rig-port", help="press-rig serial port (ESP32/Uno)")
    h.add_argument("--sensor-port", help="Paxini High-Speed Communication Board port")
    h.add_argument("--modules", help="comma list of board module names, e.g. Thumb-Tip,Index-Tip,Middle-Tip")
    h.add_argument("--no-calibrate", action="store_true", help="skip sensor zeroing at start")
    h.add_argument("--sensor-board", choices=["high-speed", "serial"], default=None,
                   help="in-house backend only: High-Speed board (GEN3 default) or one serial board per fingertip "
                        "(GEN4 default; --sensor-port may be a comma list of ports)")
    h.add_argument("--sensor-baud", type=int, default=None, help="override the sensor baud rate (default 921600)")
    h.add_argument("--sensor-backend", choices=["auto", "paxini-sdk", "inhouse"], default="auto",
                   help="hardware reader: community paxini-sdk or this repo's in-house SDK (auto = paxini-sdk if installed)")
    h.add_argument("--surface-hint", type=float, default=None, help="approx. surface position (mm) to speed up approach")
    m = p.add_argument_group("mock sample (only with --mock)")
    m.add_argument("--mock-uniformity", type=float, default=0.8)
    m.add_argument("--mock-proof", choices=["under", "proper", "over"], default="proper")
    m.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="data/sessions", help="output folder for recordings")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--model", default=DEFAULT_MODEL)


def _meta(a) -> SampleMeta:
    return SampleMeta(sample_id=a.sample_id, bread_type=a.bread_type, age_h=a.age_h, baker_rating=a.rating,
                      notes=a.notes, product=a.product, side=a.side, thickness_mm=a.thickness,
                      location=a.location, operator=a.operator, source="mock" if a.mock else "hardware")


def build_session(a) -> Session:
    kw = dict(out_dir=a.out, save=not a.no_save, surface_hint_mm=a.surface_hint)
    if a.mock:
        spec = SampleSpec(sample_id=a.sample_id, product=a.product, bread_type=a.bread_type,
                          age_h=a.age_h if a.age_h is not None else 4.0, thickness_mm=a.thickness,
                          uniformity=a.mock_uniformity, crust=a.side == "crust", proof=a.mock_proof, seed=a.seed)
        return Session.mock(spec, **kw)
    if not (a.rig_port and a.sensor_port):
        sys.exit("hardware mode needs --rig-port and --sensor-port (or use --mock)")
    from .rig import SerialRig
    from .sensor import open_sensor_reader

    modules = a.modules.split(",") if a.modules else None
    sensor = open_sensor_reader(a.sensor_port, backend=a.sensor_backend, modules=modules,
                                calibrate=not a.no_calibrate, board=a.sensor_board, baud=a.sensor_baud)
    print(f"Paxini board {sensor.version} via {type(sensor).__name__}; modules {sensor.modules}")
    rig = SerialRig(a.rig_port)
    print("Homing rig ...")
    rig.home()
    return Session(rig, sensor, **kw)


def _try_predict(model_path: str, feats: dict) -> Optional[dict]:
    if not Path(model_path).exists():
        return None
    return ml.predict(ml.load(model_path), feats)


def _print(obj):
    print(json.dumps(obj, indent=2, default=lambda x: str(x)))


def cmd_run(a):
    sess = build_session(a)
    try:
        res = sess.run_test(a.test, _meta(a))
    finally:
        sess.close()
    print(f"{PROTOCOLS[a.test].title}: rig command `{res.command}`, {len(res.df)} frames")
    _print({k: round(v, 4) if isinstance(v, float) else v for k, v in res.features.items()})
    if a.test == "poke":
        print("proof call:", feat.proof_call(res.features["poke_springback"]))
    for k, p in res.paths.items():
        print(f"saved {k}: {p}")


def cmd_panel(a):
    sess = build_session(a)
    meta = _meta(a)
    between = None if a.mock else (lambda t: input(f"Move the sample to a fresh spot for '{t}' and press Enter "))
    try:
        results = sess.run_panel(meta, between=between)
    finally:
        sess.close()
    feats = panel_features(results)
    pred = _try_predict(a.model, feats)
    _print({k: round(feats[k], 4) for k in ml.FEATURES if k in feats})
    if pred:
        print("prediction:")
        _print(pred)
    else:
        print(f"(no model at {a.model}; run `paxini-grip train` to get predictions)")
    if not a.no_save:
        print("panel row ->", append_panel_row(a.out, meta, feats, pred))


def cmd_features(a):
    for p in a.paths:
        df, meta, test = load_recording(p)
        print(f"{p} [{test}] sample={meta.sample_id}")
        _print(feat.extract(test, df, meta.thickness_mm))


def cmd_mock_dataset(a):
    df = ml.generate_mock_dataset(a.n, seed=a.seed, progress=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} rows -> {a.out}")
    print(df.groupby("freshness")[["tpa_f25", "tpa_springiness", "tpa_cohesiveness", "relax_pct"]].mean().round(3))


def cmd_train(a):
    import pandas as pd

    df = pd.read_csv(a.data)
    bundle = ml.train(df, seed=a.seed)
    ml.save(bundle, a.out)
    for name, m in bundle["metrics"].items():
        extra = f", within±1 {m['within_one']:.3f}" if m.get("within_one") is not None else ""
        if "cv_accuracy" in m:
            print(f"{name}: {m['n']} samples, CV accuracy {m['cv_accuracy']:.3f}{extra}")
            print(f"  labels {m['labels']}  confusion {m['confusion']}")
        top = list(m["importances"].items())[:4]
        print("  top features:", ", ".join(f"{k} {v:.2f}" for k, v in top))
    print(f"model -> {a.out}")


def cmd_predict(a):
    bundle = ml.load(a.model)
    if a.features_json:
        feats = json.loads(Path(a.features_json).read_text())
    else:
        feats = {}
        for p in a.recordings:
            df, meta, test = load_recording(p)
            feats.update(feat.extract(test, df, meta.thickness_mm))
    missing = [f for f in bundle["features"] if f not in feats]
    if missing:
        print(f"warning: missing features {missing} (imputed). Pass both TPA and relaxation recordings.", file=sys.stderr)
    _print(ml.predict(bundle, feats))


def cmd_viewer(a):
    from . import rerun_ui

    rc = rerun_ui.run_live(
        port=a.port,
        baud=a.baud,
        calibrate=a.calibrate,
        duration=a.duration,
        sensor_part=a.sensor_part,
        threshold_n=a.threshold_n,
        threshold_lsb=a.threshold_lsb,
        stream_all=a.stream_all,
        spawn=a.spawn,
        show_arrows=not a.no_arrows,
        no_viewer=a.no_viewer,
    )
    if rc:
        sys.exit(rc)


def cmd_map(a):
    from . import tactile_mapper

    ports = [s.strip() for s in a.ports.split(",") if s.strip()] if a.ports else None
    rc = tactile_mapper.run_mapper(
        ports=ports,
        baud=a.baud,
        calibrate=a.calibrate,
        duration=a.duration,
        mode=a.mode,
        pinch=a.pinch,
        loaf_length_mm=a.loaf_length,
        threshold_n=a.threshold_n,
        threshold_lsb=a.threshold_lsb,
        sensor_part=a.sensor_part,
        profiles_path=a.profiles,
        save_profile_label=a.save_profile,
        golden_path=a.golden,
        save_golden_label=a.save_golden,
        gate_path=a.gate,
        no_gate=a.no_gate,
        camera_index=a.camera,
        vlm_model=a.vlm_model,
        vlm_interval_s=a.vlm_interval,
        dataset_dir=(None if a.no_record_dataset else a.record_dataset),
        dataset_task=a.dataset_task,
        auto_tare=not a.no_auto_tare,
        audio=a.audio,
        show_arrows=not a.no_arrows,
        spawn=a.spawn,
    )
    if rc:
        sys.exit(rc)


def cmd_replay(a):
    from . import tactile_mapper

    rc = tactile_mapper.run_replay(
        a.jsonl,
        speed=a.speed,
        golden_path=a.golden,
        save_golden_label=a.save_golden,
        spawn=a.spawn,
        no_viewer=a.no_viewer,
    )
    if rc:
        sys.exit(rc)


def cmd_replay_dataset(a):
    from . import tactile_mapper

    rc = tactile_mapper.run_replay_dataset(
        a.dataset_dir,
        episode_id=a.episode,
        summary_only=a.summary_only,
        speed=a.speed,
        spawn=a.spawn,
        no_viewer=a.no_viewer,
    )
    if rc:
        sys.exit(rc)


def cmd_calibrate_gate(a):
    from . import tactile_mapper

    ports = [s.strip() for s in a.ports.split(",") if s.strip()] if a.ports else None
    rc = tactile_mapper.run_calibrate_gate(
        ports=ports,
        baud=a.baud,
        calibrate=a.calibrate,
        n_samples=a.samples,
        out_path=a.out,
        threshold_n=a.threshold_n,
        threshold_lsb=a.threshold_lsb,
        sensor_part=a.sensor_part,
    )
    if rc:
        sys.exit(rc)


def cmd_collect_bag(a):
    from . import challenge_runner

    ports = [s.strip() for s in a.ports.split(",") if s.strip()] if a.ports else None
    rc = challenge_runner.run_collect_bag(
        label=a.label,
        sample_id=a.sample_id,
        target=a.target,
        out_dir=a.out,
        ports=ports,
        baud=a.baud,
        calibrate=a.calibrate,
        camera_index=a.camera,
        vlm_model=a.vlm_model,
        vlm_interval=a.vlm_interval,
        threshold_n=a.threshold_n,
        threshold_lsb=a.threshold_lsb,
        sensor_part=a.sensor_part,
        audio=a.audio,
        no_viewer=a.no_viewer,
        spawn=a.spawn,
        auto_tare=not a.no_auto_tare,
        allow_bag_wall=a.allow_bag_wall,
        require_both_fingers=a.pinch,
    )
    if rc:
        sys.exit(rc)


def cmd_collect_explore(a):
    from . import challenge_runner

    ports = [s.strip() for s in a.ports.split(",") if s.strip()] if a.ports else None
    rc = challenge_runner.run_collect_explore(
        label=a.label,
        sample_id=a.sample_id,
        explorations=a.explorations,
        out_dir=a.out,
        operator_id=a.operator,
        ports=ports,
        baud=a.baud,
        calibrate=a.calibrate,
        camera_index=a.camera,
        threshold_n=a.threshold_n,
        threshold_lsb=a.threshold_lsb,
        sensor_part=a.sensor_part,
        audio=a.audio,
        no_viewer=a.no_viewer,
        spawn=a.spawn,
        auto_tare=not a.no_auto_tare,
    )
    if rc:
        sys.exit(rc)


def cmd_export_colab(a):
    from .blind_classifier import merge_and_export_colab_bundle

    summary = merge_and_export_colab_bundle(
        dataset_dirs=a.datasets,
        out_zip=a.out,
        benchmark_split_path=a.benchmark_split,
        test_fraction=a.test_fraction,
        seed=a.seed,
    )
    print(f"Exported Colab bundle -> {summary['out_zip']}")
    if summary.get("benchmark_split_path"):
        print(f"Locked benchmark split -> {summary['benchmark_split_path']}")
    print(
        f"Episodes: {summary['total_episodes']} total "
        f"(train={summary['train_episodes']}, test={summary['test_episodes']}) | "
        f"skipped: unverified={summary['skipped_unverified']}, duplicates={summary['skipped_duplicates']}"
    )
    tiers = summary.get("trust_tier_counts") or {}
    print(
        f"Trust tiers: GOLD={tiers.get('GOLD', 0)}, SILVER={tiers.get('SILVER', 0)} | "
        f"corrections (2x weight)={summary.get('correction_count', 0)}"
    )
    print("Class balance:")
    for cls_name, cnt in dict(summary.get("class_counts") or {}).items():
        print(f"  - {cls_name:24s}: {cnt}")


def cmd_challenge(a):
    from . import challenge_runner

    ports = [s.strip() for s in a.ports.split(",") if s.strip()] if a.ports else None
    rc = challenge_runner.run_paper_bag_challenge(
        model_path=a.model,
        online_state_path=a.online_state,
        live_dataset_dir=a.live_dataset,
        reset_online=a.reset_online,
        ports=ports,
        baud=a.baud,
        calibrate=a.calibrate,
        camera_index=a.camera,
        blind=a.blind,
        audio=a.audio,
        threshold_n=a.threshold_n,
        threshold_lsb=a.threshold_lsb,
        sensor_part=a.sensor_part,
        auto_tare=not a.no_auto_tare,
        show_arrows=not a.no_arrows,
        spawn=a.spawn,
        no_viewer=a.no_viewer,
        votes=a.votes,
        min_confidence=a.min_confidence,
        min_margin_pp=a.min_margin,
        telemetry_log_path=a.telemetry_log,
        mode=a.mode,
        explore=a.explore,
        game_mode=a.game,
        min_touches=a.min_touches,
        max_touches=a.max_touches,
        require_both_fingers=a.pinch,
        fuse_vlm=not a.no_fuse_vlm,
    )
    if rc:
        sys.exit(rc)


def cmd_sniff(a):
    from . import sniff as sn

    if a.analyze:
        data = Path(a.analyze).read_bytes()
        an = sn.analyze(data)
        print(json.dumps(an, indent=2))
        return
    if a.fake:
        from .mock_gen4 import FakeGen4Serial, Gen4FakeDevice

        dev = Gen4FakeDevice()
        dev.set_load(2.5, 0.3, -0.1)
        opener = lambda port, baud: FakeGen4Serial(dev, baud, ok_baud=a.fake_baud, garbage_when_wrong=True)  # noqa: E731
        port = a.port or "fake"
    else:
        if not a.port:
            sys.exit("sniff needs --port (see `paxini-grip list`) or --fake")
        opener, port = sn._open_pyserial, a.port
    out = Path(a.out) / time.strftime("sniff_%Y%m%d_%H%M%S")
    ids = [int(x, 0) for x in a.device_ids.split(",")]
    summary = sn.sniff(port, sn.parse_bauds(a.baud), listen_s=a.listen, probe=not a.no_probe,
                       device_ids=ids, out_dir=out, opener=opener)
    print(sn.format_report(summary))
    print(f"\nraw logs + summary.json in {out}")


def cmd_rig(a):
    from .rig import FakeFirmwareSerial, SerialRig

    rig = SerialRig(ser=FakeFirmwareSerial()) if a.fake else SerialRig(a.port)
    lines = a.commands or iter(lambda: input("rig> "), "quit")
    for line in lines:
        if not line.strip():
            continue
        verb = line.split()[0].upper()
        if verb in ("HOME", "MOVE", "PRESS", "TPA", "POKE", "STICK", "AACC"):
            s = rig.execute(line, timeout=180)
            print(f"{len(s)} samples; end pos {s[-1].pos_mm:.3f} mm" if s else "done")
        else:
            print(rig.command(line))
    rig.close()


def cmd_squeeze(a):
    """Board 2: squeeze between the gripper jaws (mock or hardware)."""
    sess = build_session(a)
    if not a.mock:
        from .gripper import SerialGripper
        from .layout import open_role_reader
        sess.gripper = SerialGripper(sess.rig, open_role_reader("grip", backend=a.sensor_backend,
                                                                  calibrate=not a.no_calibrate))
    try:
        res = sess.run_squeeze(_meta(a), force_limit_n=a.force_limit)
    finally:
        sess.close()
    _print({k: round(v, 4) for k, v in res.features.items()})
    print("pass/fail:", feat.pass_fail("squeeze", res.features)["status"])


def cmd_handheld(a):
    """Board 3: record presses from the handheld baker probe (field data collection)."""
    from .handheld import mock_hand_press, probe_features, record_live, save_handheld
    from .layout import open_role_reader
    meta = SampleMeta(sample_id=a.sample_id, bread_type=a.bread_type, age_h=a.age_h, baker_rating=a.rating,
                      notes=a.notes, product=a.product, location=a.site, operator=a.baker,
                      source="mock" if a.mock else "handheld")
    reader = None if a.mock else open_role_reader("probe", backend=a.sensor_backend)
    try:
        for k in range(a.presses):
            if a.mock:
                df = mock_hand_press(SampleSpec(sample_id=a.sample_id, bread_type=a.bread_type,
                                                age_h=a.age_h or 4.0, seed=(a.seed or 0) + k), a.duration)
            else:
                input(f"press {k + 1}/{a.presses}: press Enter, then press the probe into the bread ")
                df = record_live(reader, a.duration)
            f = probe_features(df)
            paths = save_handheld(df, meta, f, a.out, site=a.site, baker=a.baker)
            print(f"press {k + 1}: peak {f['probe_peak_n']:.2f} N, tilt {f['probe_tilt']:.2f} -> {paths['csv']}")
    finally:
        if reader:
            reader.close()


def _glove_report(b, cfg, xy, label: str):
    """Analyse one recorded squeeze, print what happened, return its features."""
    from .glove import analyze_squeeze, quality_flags
    f = analyze_squeeze(b.t, b.fz, b.taxels_fz, xy, cfg)
    flags = quality_flags(f, cfg)
    if f["glove_t_rise_s"] == f["glove_t_rise_s"]:
        print(f"  {label}: {f['glove_t_rise_s']:.1f} s to {cfg.target_n:g} N, overshoot {f['glove_overshoot']:.2f}x, "
              f"force after {cfg.hold_s:g} s hold {f['glove_relax_ratio']:.2f} of peak, "
              f"patch {f['glove_patch_n']:.0f} taxels / {f['glove_patch_spread_mm']:.1f} mm spread")
    for r in flags:
        print(f"    redo: {r}")
    return f, flags


def cmd_glove(a):
    """Board 2 on the glove: beep at the target force, hold, release -> features -> live verdict."""
    from .glove import (GloveClassifier, GloveConfig, MockHand, average_features, capture_squeeze, glove_verdict,
                        mock_glove_dataset, mock_squeeze)
    from .layout import open_role_reader
    from .taxels import taxel_xy

    cfg = GloveConfig(target_n=a.target, hold_s=a.hold)
    xy = taxel_xy()
    clf = GloveClassifier.load(a.model) if a.model else None
    if clf is None and a.train_mock:
        print("training a mock-only classifier (replace with baker data: docs/glove_design.md) ...")
        df = mock_glove_dataset(a.train_mock, seed=0, cfg=cfg, squeezes=3)
        clf = GloveClassifier().fit(df, df["label"])
        if a.save_model:
            clf.save(a.save_model)
    reader = None if a.mock else open_role_reader(a.role, backend=a.sensor_backend)
    good = []
    try:
        k = 0
        while len(good) < a.squeezes and k < a.squeezes + a.max_retries:
            if a.mock:
                spec = SampleSpec(sample_id=a.sample_id, age_h=a.age_h if a.age_h is not None else 4.0,
                                  seed=(a.seed or 0) + k)
                hand = MockHand(speed_mm_s=a.speed, hold_s=cfg.hold_s)
                b = mock_squeeze(spec, hand, cfg)
                print(f"squeeze {k + 1}: BEEP at {cfg.target_n:g} N, hold {cfg.hold_s:g} s, release")
            else:
                input(f"squeeze {k + 1}: press Enter, then pinch the slice slowly until you hear the beep ")

                def on_event(name, t):
                    if name == "beep":
                        print(f"\a  BEEP: hold for {cfg.hold_s:g} s", flush=True)
                    elif name == "release":
                        print("\a  release", flush=True)
                b = capture_squeeze(reader, cfg, on_event=on_event)
            f, flags = _glove_report(b, cfg, xy, f"squeeze {k + 1}")
            if not flags:
                good.append(f)
            k += 1
    finally:
        if reader:
            reader.close()
    if not good:
        print("no usable squeeze")
        return
    feats = average_features(good)
    v = glove_verdict(feats, clf, cfg)
    print(f"verdict ({len(good)} usable squeezes): {v['status'].upper()}  " + "; ".join(v["reasons"]))
    if v["proba"]:
        print("   " + ", ".join(f"{c} {p:.0%}" for c, p in v["proba"].items()))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"glove_{a.sample_id}.json"
        path.write_text(json.dumps({"sample_id": a.sample_id, "age_h": a.age_h, "features": feats, "verdict": v,
                                    "squeezes": good}, indent=2, default=float))
        print("saved", path)


def cmd_vision(a):
    """Camera: crust colour, crumb cells and size/shape (mock = synthetic images)."""
    from .vision import MockCamera, UsbCamera, analyse, vision_pass_fail
    import cv2
    if a.image or a.slice:
        top = cv2.imread(a.image) if a.image else None
        sl = cv2.imread(a.slice) if a.slice else None
        feats = analyse(top, sl, a.mm_per_px)
    else:
        cam = MockCamera(SampleSpec(seed=a.seed, uniformity=a.mock_uniformity)) if a.mock else UsbCamera(a.camera)
        fr = cam.grab() if a.mock else cam.grab(lambda: input("Put the cut slice under the camera, Enter "))
        feats = analyse(fr.top, fr.slice, cam.mm_per_px)
        if a.save_frames:
            Path(a.save_frames).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(a.save_frames) / "top.png"), fr.top)
            if fr.slice is not None:
                cv2.imwrite(str(Path(a.save_frames) / "slice.png"), fr.slice)
    _print({k: round(v, 3) for k, v in feats.items()})
    _print({k: v["status"] for k, v in vision_pass_fail(feats).items()})


def cmd_calibrate_platform(a):
    """No-switch workflow: touch the empty platform once; thickness = platform - surface afterwards."""
    sess = build_session(a)
    try:
        if not a.mock:
            input("Remove any sample from the platform and press Enter ")
        p = sess.calibrate_platform()
    finally:
        sess.close()
    print(f"platform at {p:.3f} mm (saved to {sess.PLATFORM_FILE})")


def cmd_demo(a):
    """Everything, mock, in one go: dataset -> model -> 3 samples -> predictions."""
    out = Path(a.out)
    print("1/3 simulating mock dataset ...")
    df = ml.generate_mock_dataset(a.n, seed=0)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "mock_features.csv", index=False)
    print("2/3 training baseline ...")
    bundle = ml.train(df)
    ml.save(bundle, out / "baseline.joblib")
    print(f"   freshness CV acc {bundle['metrics']['freshness']['cv_accuracy']:.2f}, "
          f"grade CV acc {bundle['metrics']['grade']['cv_accuracy']:.2f}")
    print("3/3 testing three unseen loaves ...")
    for sid, age in (("demo-fresh", 3), ("demo-dayold", 32), ("demo-stale", 80)):
        spec = SampleSpec(sample_id=sid, age_h=age, seed=zlib.crc32(sid.encode()) % 1000)
        sess = Session.mock(spec, out_dir=out / "sessions")
        meta = SampleMeta(sample_id=sid, age_h=age, source="mock")
        feats = panel_features(sess.run_panel(meta))
        p = ml.predict(bundle, feats)
        print(f"   {sid:12s} age {age:3d} h  F25 {feats['tpa_f25']:.2f} N  -> {p['freshness']:8s} "
              f"(p={p['freshness_proba'][p['freshness']]:.2f}), grade {p.get('grade')}")


def _add_sdk_commands(sub) -> None:

    sub.add_parser("list", help="Discover attached USB-serial ports")
    sub.add_parser("sensors", help="Print all 12 supported PaXini PX-6AX GEN3 sensor SKUs")

    for name, help_text in [("smoke", "Stream live tactile readings"), ("record", "Record tactile stream to CSV")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--board", choices=["high-speed", "serial", "mock"], default="high-speed")
        p.add_argument("--port", default="/dev/ttyUSB0", help="Serial port (COM7, /dev/ttyUSB0, /dev/cu.usbserial-*)")
        p.add_argument("--sensor", default=None,
                       help="Vendor part code or model (default PXSR-STDDP03G on GEN3, PX6AX-GEN4-DP-S2015-Elite on GEN4)")
        p.add_argument("--baud", type=int, default=None, help="Baud rate (default 921600)")
        p.add_argument("--condition", default="fresh_optimal", help="Bread condition when --board mock")
        p.add_argument("--calibrate", action="store_true", help="Send hardware zero-calibration before streaming")
        p.add_argument("--auto-tare", action="store_true", help="Enable rolling thermal-drift software auto-tare")
        p.add_argument("--duration", type=float, default=5.0, help="Capture duration in seconds")
        p.add_argument("--max-frames", type=int, default=None, help="Optional maximum frame count")
        p.add_argument("--print-every", type=int, default=10, help="Print status every N frames")
        p.add_argument("--realtime", action="store_true", help="Pace mock stream in real time")
        p.add_argument("--module", default=None, help="Module name to export when recording multi-finger CSV")
        if name == "record":
            p.add_argument("--out", type=Path, required=True, help="Output CSV file path")



_GEN_COMMANDS = ("sensors", "smoke", "record", "run", "panel", "mock-dataset", "viewer", "demo", "features")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paxini-grip", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_sdk_commands(sub)

    p = sub.add_parser("run", help="run one test on one sample")
    p.add_argument("test", choices=list(PROTOCOLS))
    _add_sample_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("panel", help="standard panel (TPA + relaxation) + prediction")
    _add_sample_args(p)
    p.set_defaults(func=cmd_panel)

    p = sub.add_parser("features", help="re-extract features from saved recordings")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("mock-dataset", help="simulate a labelled training set")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/mock/mock_features.csv")
    p.set_defaults(func=cmd_mock_dataset)

    p = sub.add_parser("train", help="train freshness + grade models")
    p.add_argument("--data", default="data/mock/mock_features.csv")
    p.add_argument("--out", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="predict from recordings or a features JSON")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--recordings", nargs="*", default=[])
    p.add_argument("--features-json")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("sniff", help="capture raw serial bytes and identify the protocol (day-one GEN4 tool)")
    p.add_argument("--port", help="serial port, e.g. /dev/ttyUSB0 or COM7")
    p.add_argument("--baud", default="all",
                   help="comma list of baud rates to try, or 'all' (default: 921600,115200,460800,1000000,... )")
    p.add_argument("--listen", type=float, default=1.0, help="passive listen time per baud, s (default 1)")
    p.add_argument("--no-probe", action="store_true", help="listen only; never transmit")
    p.add_argument("--device-ids", default="1", help="fin_master device ids to probe, comma list (default 1)")
    p.add_argument("--out", default="data/sniff", help="folder for raw logs (a timestamped subfolder is created)")
    p.add_argument("--analyze", help="analyse a saved raw capture file offline instead of opening a port")
    p.add_argument("--fake", action="store_true", help="dry run against the built-in fake GEN4 device")
    p.add_argument("--fake-baud", type=int, default=921600, help="baud at which the fake device answers")
    p.set_defaults(func=cmd_sniff)

    p = sub.add_parser("viewer", help="launch the Rerun 2-finger 3D tactile & Factory QA viewer")
    p.add_argument("--port", default=None, help="Paxini serial port (auto-detected if omitted)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="zero baseline before streaming")
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds (default: Ctrl+C)")
    p.add_argument("--sensor-part", default=None, help="override 3D fingertip layout (default: PXSR-STDDP03E for 85-pt)")
    p.add_argument("--threshold-n", type=float, default=0.35)
    p.add_argument("--threshold-lsb", type=int, default=3)
    p.add_argument("--stream-all", action="store_true", help="log all fingers continuously instead of freezing idle ones")
    p.add_argument("--no-arrows", action="store_true", help="hide 3D per-taxel force arrows")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window instead of connecting to an open one")
    p.add_argument("--no-viewer", action="store_true", help="log in-memory without spawning/connecting a viewer")
    p.set_defaults(func=cmd_viewer)

    p = sub.add_parser("map", help="vision-free 3D column-carving bread voxel mapper in Rerun (2 or 4 fingertips)")
    p.add_argument("--ports", default=None, help="comma-separated Paxini ports (auto-detects all boards if omitted)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="zero all connected boards before mapping")
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds (default: Ctrl+C)")
    p.add_argument("--mode", choices=["walk", "glide"], default="walk", help="multi-grasp walk or continuous tactile glide")
    p.add_argument("--pinch", action="store_true", help="for 2 fingertips: opposing pinch geometry")
    p.add_argument("--loaf-length", type=float, default=180.0, help="nominal loaf length in mm (default: 180)")
    p.add_argument("--threshold-n", type=float, default=0.35)
    p.add_argument("--threshold-lsb", type=int, default=3)
    p.add_argument("--sensor-part", default=None, help="override 3D dome layout (default: PXSR-STDDP03E for 85-pt)")
    p.add_argument("--profiles", type=Path, default=Path("data/bread_profiles.json"))
    p.add_argument("--save-profile", default=None, help="save captured real bread touches under this label")
    p.add_argument("--golden", type=Path, default=Path("data/golden_reference.json"), help="Golden Fresh Reference JSON path")
    p.add_argument("--save-golden", default=None, help="save captured real fresh loaf as the Golden Reference envelope")
    p.add_argument("--gate", type=Path, default=Path("data/bread_gate.json"), help="Stage-1 Bread Gate JSON path")
    p.add_argument("--no-gate", action="store_true", help="bypass Stage-1 Bread vs. Not-Bread gate")
    p.add_argument("--camera", type=int, nargs="?", const=0, default=None, help="enable live webcam + Gemini VLM bread detection (default camera 0)")
    p.add_argument("--vlm-model", default=None, help="Gemini model name (default: gemini-flash-lite-latest)")
    p.add_argument("--vlm-interval", type=float, default=2.0, help="seconds between Gemini anchor refreshes (30fps tracker runs continuously)")
    p.add_argument("--record-dataset", type=Path, default=Path("data/datasets/wearable_qa"), help="directory to save full-rate 91 Hz ML episodes (.npz + JSON + RGB keyframes)")
    p.add_argument("--no-record-dataset", action="store_true", help="disable automatic full-rate ML episode recording")
    p.add_argument("--dataset-task", default="wearable_bread_qa", help="task label saved into ML dataset manifest")
    p.add_argument("--no-auto-tare", action="store_true", help="disable rolling glove thermal/strap drift auto-tare")
    p.add_argument("--audio", action="store_true", help="play eyes-free macOS chimes on press / PASS / REJECT / crush risk")
    p.add_argument("--no-arrows", action="store_true", help="hide 3D per-taxel force arrows")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window")
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("replay", help="replay a REAL recorded GEN4 JSONL session in Rerun (Golden Envelope + 72h Forecast)")
    p.add_argument("jsonl", type=Path, nargs="?", default=Path("data/sessions/live_map.jsonl"), help="path to recorded live_map.jsonl")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (e.g. 0.25 for slow-mo crust crackle)")
    p.add_argument("--golden", type=Path, default=Path("data/golden_reference.json"), help="Golden Fresh Reference JSON path")
    p.add_argument("--save-golden", default=None, help="save this recorded fresh loaf as the Golden Reference envelope")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window")
    p.add_argument("--no-viewer", action="store_true", help="log in-memory without spawning/connecting a viewer")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("replay-dataset", help="inspect & replay TRUE 91 Hz recorded .npz ML episodes + RGB keyframes in Rerun")
    p.add_argument("dataset_dir", type=Path, nargs="?", default=Path("data/datasets/wearable_qa"), help="path to recorded wearable ML dataset folder")
    p.add_argument("--episode", default=None, help="replay a single episode ID (e.g. ep_0007)")
    p.add_argument("--summary-only", action="store_true", help="print dataset stats & class balance without launching Rerun")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window")
    p.add_argument("--no-viewer", action="store_true", help="log in-memory without spawning/connecting a viewer")
    p.set_defaults(func=cmd_replay_dataset)

    p = sub.add_parser("calibrate-gate", help="30-sec real-hardware Stage-1 Bread vs. Not-Bread calibration")
    p.add_argument("--ports", default=None, help="comma-separated Paxini ports (auto-detects all boards if omitted)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", default=True, help="zero sensors before capture (default: True)")
    p.add_argument("--samples", type=int, default=5, help="number of touches per class (default: 5)")
    p.add_argument("--out", type=Path, default=Path("data/bread_gate.json"), help="output Bread Gate JSON path")
    p.add_argument("--threshold-n", type=float, default=0.35)
    p.add_argument("--threshold-lsb", type=int, default=3)
    p.add_argument("--sensor-part", default=None)
    p.set_defaults(func=cmd_calibrate_gate)

    p = sub.add_parser(
        "collect",
        aliases=["collect-bag"],
        help="collect 91 Hz GOLD labeled tactile + webcam episodes on real GEN4 hardware",
    )
    p.add_argument("--label", required=True, help="target object class label (e.g. pretzel, fake_foam, or 'auto' with --camera)")
    p.add_argument("--sample-id", default=None, help="physical specimen ID for honest train/test grouping (auto if omitted)")
    p.add_argument("--target", type=int, default=25, help="number of valid episodes to collect (default: 25)")
    p.add_argument("--out", type=Path, default=Path("data/datasets/paper_bag_v1"), help="output dataset directory")
    p.add_argument("--ports", default=None, help="comma-separated Paxini ports (auto-detects all boards if omitted)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="zero all connected boards before capture")
    p.add_argument("--camera", type=int, nargs="?", const=0, default=None, help="capture live webcam RGB keyframes + VLM metadata during training collection (default camera 0)")
    p.add_argument("--vlm-model", default=None, help="Gemini VLM model name when --camera is enabled")
    p.add_argument("--vlm-interval", type=float, default=2.0, help="seconds between Gemini VLM refreshes when --camera is enabled")
    p.add_argument("--threshold-n", type=float, default=0.35, help="normal force Fz activation threshold in Newtons")
    p.add_argument("--threshold-lsb", type=int, default=3, help="per-taxel Fz LSB activation threshold")
    p.add_argument("--sensor-part", default=None, help="override 3D dome layout (default: PXSR-STDDP03E for 85-pt)")
    p.add_argument("--audio", action="store_true", help="play non-blocking macOS chimes & completion speech")
    p.add_argument("--no-viewer", action="store_true", help="skip launching/connecting Rerun viewer")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window")
    p.add_argument("--no-auto-tare", action="store_true", help="disable rolling glove drift auto-tare")
    p.add_argument("--allow-bag-wall", action="store_true", help="relax Bag-Entry Guard to capture negative bag-wall brushes")
    p.add_argument("--pinch", action="store_true", help="require at least 2 opposing fingertips in contact (rejects 1-finger idle taps)")
    p.set_defaults(func=cmd_collect_bag)

    p = sub.add_parser(
        "collect-explore",
        help="guided Gen-4 object-level active exploration collector (multi-region squeezes + surface slides, 2F or 4F)",
    )
    p.add_argument("--label", required=True, help="target object label (e.g. baguette, toast, croissant, pretzel, fake_foam, human_hand)")
    p.add_argument("--sample-id", default=None, help="physical specimen ID for honest train/test grouping (auto if omitted)")
    p.add_argument("--explorations", type=int, default=5, help="number of complete multi-region explorations to collect (default: 5)")
    p.add_argument("--out", type=Path, default=Path("data/datasets/paper_bag_gen4"), help="output dataset directory")
    p.add_argument("--operator", "--operator-id", dest="operator", default="", help="operator name for cross-operator validation tracking")
    p.add_argument("--ports", default=None, help="comma-separated Paxini ports (auto-detects all boards if omitted)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="zero all connected boards before capture")
    p.add_argument("--camera", type=int, nargs="?", const=0, default=None, help="optional webcam index for RGB keyframes")
    p.add_argument("--threshold-n", type=float, default=0.35, help="normal force Fz activation threshold in Newtons")
    p.add_argument("--threshold-lsb", type=int, default=3, help="per-taxel Fz LSB activation threshold")
    p.add_argument("--sensor-part", default=None, help="override 3D dome layout (default: PXSR-STDDP03E for 85-pt)")
    p.add_argument("--audio", action="store_true", help="play non-blocking macOS chimes & voice prompts")
    p.add_argument("--no-viewer", action="store_true", help="skip launching/connecting Rerun viewer")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window")
    p.add_argument("--no-auto-tare", action="store_true", help="disable rolling glove drift auto-tare")
    p.set_defaults(func=cmd_collect_explore)

    p = sub.add_parser(
        "export-colab",
        help="merge, deduplicate, weight, and zip tactile datasets + locked benchmark split for Colab TacNet91Hz training",
    )
    p.add_argument(
        "--datasets",
        type=Path,
        nargs="+",
        default=[Path("data/datasets/paper_bag_v1")],
        help="one or more recorded dataset directories to merge",
    )
    p.add_argument("--out", type=Path, default=Path("data/exports/paper_bag_v1.zip"), help="output Colab .zip path")
    p.add_argument(
        "--benchmark-split",
        type=Path,
        default=Path("data/exports/benchmark_split.json"),
        help="locked sample_id train/test split JSON preserved across model generations",
    )
    p.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="holdout fraction of specimen sample_ids per class (default: 0.2 = 20%%)",
    )
    p.add_argument("--seed", type=int, default=42, help="deterministic split RNG seed (default: 42)")
    p.set_defaults(func=cmd_export_colab)

    p = sub.add_parser(
        "challenge",
        help="launch the 100%% Rerun Paper-Bag Blindfolded Tactile Challenge with live Tier-1 recursive learning",
    )
    p.add_argument("--model", type=Path, default=Path("models/paper_bag_tacnet.npz"), help="TacNet91Hz .npz weights path")
    p.add_argument(
        "--online-state",
        type=Path,
        default=Path("models/paper_bag_online_state.npz"),
        help="Tier-1 online memory & enrolled classes .npz path",
    )
    p.add_argument(
        "--live-dataset",
        type=Path,
        default=Path("data/datasets/paper_bag_live"),
        help="directory where confirmed/corrected/enrolled live 91 Hz episodes are recorded",
    )
    p.add_argument("--reset-online", action="store_true", help="clear prior Tier-1 online updates before starting")
    p.add_argument("--ports", default=None, help="comma-separated Paxini ports (auto-detects all boards if omitted)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--calibrate", action="store_true", help="zero all connected boards before streaming")
    p.add_argument("--camera", type=int, nargs="?", const=0, default=None, help="optional webcam index (auto-detects tape/blindfold)")
    p.add_argument("--blind", action="store_true", help="force red CAMERA BLIND (0%% vision) banner & disable vision teacher")
    p.add_argument("--audio", action="store_true", help="enable non-blocking macOS chimes & Samantha TTS spoken reveals")
    p.add_argument("--threshold-n", type=float, default=0.35, help="normal force Fz activation threshold in Newtons")
    p.add_argument("--threshold-lsb", type=int, default=3, help="per-taxel Fz LSB activation threshold")
    p.add_argument("--sensor-part", default=None, help="override 3D dome layout (default: PXSR-STDDP03E for 85-pt)")
    p.add_argument("--no-auto-tare", action="store_true", help="disable rolling glove drift auto-tare")
    p.add_argument("--no-arrows", action="store_true", help="hide 3D per-taxel force & shear arrows")
    p.add_argument("--spawn", action="store_true", help="spawn a fresh Rerun window")
    p.add_argument("--no-viewer", action="store_true", help="skip launching/connecting Rerun viewer")
    p.add_argument("--votes", type=int, default=1, help="number of squeezes to average before final reveal (e.g. 3 for 3-touch voting)")
    p.add_argument("--min-confidence", type=float, default=0.50, help="minimum top-1 probability (0..1) before flagging UNCERTAIN (default: 0.50)")
    p.add_argument("--min-margin", type=float, default=10.0, help="minimum top-1 vs top-2 margin in percentage points before flagging UNCERTAIN (default: 10.0)")
    p.add_argument("--telemetry-log", type=Path, default=None, help="optional JSONL path for automatic per-squeeze telemetry logging")
    p.add_argument("--mode", choices=["learn", "eval"], default="learn", help="learn (live Tier-1 adaptation) or eval (strictly frozen model scoreboard)")
    p.add_argument("--game", action="store_true", help="open interactive Game / Dev views in a dedicated Rerun window (frozen, blind exploration)")
    p.add_argument("--explore", action="store_true", help="enable Gen-4 Active Tactile Exploration mode (multi-point + adaptive surface slide)")
    p.add_argument("--min-touches", type=int, default=3, help="minimum touches per exploration in --explore mode (default: 3)")
    p.add_argument("--max-touches", type=int, default=5, help="maximum touches per exploration when confidence is low (default: 5)")
    p.add_argument("--pinch", action="store_true", help="require at least 2 opposing fingertips in contact (ignores 1-finger idle taps)")
    p.add_argument("--no-fuse-vlm", action="store_true", help="disable open-air Gemini VLM + tactile fusion when --camera is active")
    p.set_defaults(func=cmd_challenge)

    p = sub.add_parser("rig", help="send raw commands to the press rig")
    p.add_argument("--port")
    p.add_argument("--fake", action="store_true", help="talk to the built-in fake firmware")
    p.add_argument("commands", nargs="*")
    p.set_defaults(func=cmd_rig)

    p = sub.add_parser("calibrate-platform", help="touch the empty platform once (thickness reference)")
    _add_sample_args(p)
    p.set_defaults(func=cmd_calibrate_platform)

    p = sub.add_parser("squeeze", help="board 2: squeeze test on the servo pinch gripper")
    _add_sample_args(p)
    p.add_argument("--force-limit", type=float, default=3.0, help="mean jaw Fz (N) at which to hold")
    p.set_defaults(func=cmd_squeeze)

    p = sub.add_parser("handheld", help="board 3: record presses from the handheld baker probe")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--sample-id", default="H0001")
    p.add_argument("--bread-type", default="white_sandwich")
    p.add_argument("--product", default="bread")
    p.add_argument("--age-h", type=float, default=None)
    p.add_argument("--rating", type=int, default=None)
    p.add_argument("--notes", default="")
    p.add_argument("--site", default="", help="bakery / city, e.g. 'HCMC-1'")
    p.add_argument("--baker", default="")
    p.add_argument("--presses", type=int, default=3)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sensor-backend", default="auto")
    p.add_argument("--out", default="data/sessions")
    p.set_defaults(func=cmd_handheld)

    p = sub.add_parser("glove", help="board 2 on the wearable glove: squeeze to the beep, hold, release, verdict")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--sample-id", default="G0001")
    p.add_argument("--age-h", type=float, default=None, help="mock only: bread age")
    p.add_argument("--speed", type=float, default=2.2, help="mock only: wearer's closing speed, mm/s")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--squeezes", type=int, default=3, help="usable squeezes to average per sample")
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--target", type=float, default=1.0, help="beep at this mean tip force (N)")
    p.add_argument("--hold", type=float, default=2.0, help="seconds to hold after the beep")
    p.add_argument("--role", default="grip", help="board role in the layout (board 2 is 'grip' by default)")
    p.add_argument("--model", default=None, help="GloveClassifier .joblib")
    p.add_argument("--train-mock", type=int, default=0, metavar="N", help="train a mock classifier on N squeezes per class")
    p.add_argument("--save-model", default=None)
    p.add_argument("--sensor-backend", default="auto")
    p.add_argument("--sensor-gen", type=int, choices=[3, 4], default=4, help="the glove uses GEN4 tips (default 4)")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_glove)

    p = sub.add_parser("vision", help="camera: crust colour, crumb cells, size/shape")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", help="analyse a saved top-down photo instead")
    p.add_argument("--slice", help="analyse a saved cut-slice photo")
    p.add_argument("--mm-per-px", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mock-uniformity", type=float, default=0.8)
    p.add_argument("--save-frames")
    p.set_defaults(func=cmd_vision)

    p = sub.add_parser("demo", help="mock end-to-end: dataset, train, predict 3 loaves")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--out", default="data/demo")
    p.set_defaults(func=cmd_demo)


    for name in _GEN_COMMANDS:
        sub.choices[name].add_argument(
            "--sensor-gen", type=int, choices=[3, 4], default=None,
            help="sensor generation: 3 (default, verified) or 4 (EXPERIMENTAL, see docs/gen4_notes.md); "
                 "env PAXINI_SENSOR_GEN also works")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    gen = getattr(args, "sensor_gen", None) or int(os.environ.get("PAXINI_SENSOR_GEN", "0") or 0) or None
    if gen:
        args.sensor_gen = gen
        set_generation(gen)
    if args.cmd == "list":
        return _cmd_list()
    if args.cmd == "sensors":
        return _cmd_sensors(args)
    if args.cmd == "smoke":
        return _cmd_stream(args)
    if args.cmd == "record":
        return _cmd_stream(args, record_out=args.out)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
