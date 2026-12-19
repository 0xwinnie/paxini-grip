#!/usr/bin/env python3
"""Repository linter & verification checker for paxini-grip.

Enforces ironclad project rules:
  1. Rerun-ONLY visualization (zero Streamlit, Gradio, Dash, Plotly, WebGL/Three.js,
     FastAPI/Flask UI, Tkinter/Qt, or Matplotlib inside paxini_grip/).
  2. Zero *dashboard*.py files in paxini_grip/ or tests/.
  3. Zero mock mode (--mock / run_mock) in paxini_grip/rerun_ui.py or `viewer` CLI.
  4. pyproject.toml declares rerun-sdk and zero banned UI frameworks.
  5. Every Python file compiles cleanly (AST + py_compile).
  6. CLI help strings parse cleanly (catches Python 3.14 argparse `%` bugs).
  7. Optional full pytest run (omit with --skip-pytest for fast pre-commit checks).

Usage:
    .venv/bin/python scripts/verify_repo.py                # full lint + pytest
    .venv/bin/python scripts/verify_repo.py --skip-pytest  # fast lint & policy only
"""
from __future__ import annotations

import argparse
import ast
import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# Strictly banned visualization / web-UI / GUI frameworks across the entire codebase
BANNED_IMPORTS_ALL = {
    "streamlit",
    "gradio",
    "dash",
    "bokeh",
    "panel",
    "plotly",
    "altair",
    "flask",
    "fastapi",
    "uvicorn",
    "starlette",
    "tornado",
    "aiohttp",
    "nicegui",
    "reflex",
    "tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "pyvista",
    "open3d",
    "vispy",
    "matplotlib_inline",
}

# Additionally banned inside paxini_grip/ and tests/ (all runtime viz must use Rerun)
BANNED_IMPORTS_PACKAGE = BANNED_IMPORTS_ALL | {"matplotlib", "seaborn", "pylab"}

# Banned WebGL / JS live viewer references in runtime Python / JS / HTML under paxini_grip/ and scripts/
BANNED_WEBGL_PATTERNS = [
    re.compile(r"\bthree(?:\.min)?\.js\b", re.IGNORECASE),
    re.compile(r"\bbabylon(?:\.min)?\.js\b", re.IGNORECASE),
    re.compile(r"\bwebgl2?\b", re.IGNORECASE),
    re.compile(r"\bplotly(?:\.min)?\.js\b", re.IGNORECASE),
    re.compile(r"\bchart(?:\.min)?\.js\b", re.IGNORECASE),
]

# Legacy offline static-figure scripts predating the Rerun-only policy
LEGACY_STATIC_FIGURE_SCRIPTS = {
    "scripts/make_design_figures.py",
    "scripts/glove_demo.py",
    "scripts/plot_mock_examples.py",
}


def _iter_py_files(root: Path, dirs: tuple[str, ...]) -> List[Path]:
    out: List[Path] = []
    for d in dirs:
        base = root / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            out.append(p)
    return out


def _imported_roots(tree: ast.AST) -> List[tuple[int, str]]:
    found: List[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def check_rerun_only_policy(root: Path = REPO_ROOT) -> List[str]:
    """Return a list of policy violation messages (empty list == PASS)."""
    errors: List[str] = []

    # 1. No *dashboard*.py files in paxini_grip/ or tests/
    for d in ("paxini_grip", "tests"):
        for p in sorted((root / d).rglob("*dashboard*.py")):
            if "__pycache__" not in p.parts:
                errors.append(f"Forbidden dashboard file: {p.relative_to(root)} (use paxini_grip/rerun_ui.py)")

    # 2. AST import scan across paxini_grip/, scripts/, tests/
    for p in _iter_py_files(root, ("paxini_grip", "scripts", "tests")):
        rel = p.relative_to(root).as_posix()
        src = p.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as e:
            errors.append(f"Syntax error in {rel}:{e.lineno}: {e.msg}")
            continue

        # Exclude this linter itself from string/import self-matches (it only imports stdlib)
        banned = BANNED_IMPORTS_PACKAGE if rel.startswith(("paxini_grip/", "tests/")) else BANNED_IMPORTS_ALL
        if rel.startswith("scripts/") and rel not in LEGACY_STATIC_FIGURE_SCRIPTS:
            banned = BANNED_IMPORTS_PACKAGE

        for lineno, mod in _imported_roots(tree):
            if mod in banned:
                errors.append(f"{rel}:{lineno}: banned non-Rerun visualization/UI import '{mod}'")

        # No WebGL / JS viewer references in paxini_grip/ or runtime scripts/
        if rel.startswith(("paxini_grip/", "scripts/")) and rel != "scripts/verify_repo.py":
            for pat in BANNED_WEBGL_PATTERNS:
                m = pat.search(src)
                if m:
                    errors.append(f"{rel}: banned WebGL/JS visualization reference {m.group(0)!r}")

    # 3. No stray HTML/JS viewers inside paxini_grip/ or scripts/
    for d in ("paxini_grip", "scripts"):
        for ext in ("*.html", "*.js", "*.jsx", "*.ts", "*.tsx"):
            for p in sorted((root / d).rglob(ext)):
                errors.append(f"Forbidden web UI asset inside {d}/: {p.relative_to(root)} (Rerun-only policy)")

    # 4. No mock mode in live hardware Rerun runners
    hardware_only_runners = (
        "paxini_grip/rerun_ui.py",
        "paxini_grip/tactile_mapper.py",
        "paxini_grip/challenge_runner.py",
    )
    rerun_ui_path = root / "paxini_grip" / "rerun_ui.py"
    if not rerun_ui_path.exists():
        errors.append("Missing required Rerun viewer module: paxini_grip/rerun_ui.py")
    for rel_runner in hardware_only_runners:
        runner_path = root / rel_runner
        if not runner_path.exists():
            continue
        runner_src = runner_path.read_text(encoding="utf-8")
        if re.search(r"\bdef\s+run_mock\b", runner_src) or re.search(r'["\']--mock["\']', runner_src):
            errors.append(
                f"{rel_runner} must not define run_mock or --mock (real hardware-only Rerun runner)"
            )

    # 5. pyproject.toml dependency check
    pyproj = root / "pyproject.toml"
    if pyproj.exists():
        txt = pyproj.read_text(encoding="utf-8")
        for pkg in ("streamlit", "gradio", "dash", "bokeh", "plotly", "fastapi", "flask", "uvicorn", "nicegui", "matplotlib"):
            if re.search(rf'["\']{re.escape(pkg)}\b', txt, re.IGNORECASE):
                errors.append(f"pyproject.toml contains banned visualization/UI dependency '{pkg}' (Rerun-only)")
        if "rerun-sdk" not in txt:
            errors.append("pyproject.toml must declare 'rerun-sdk' for visualization")

    return errors


def check_stream_gateway_invariant(root: Path = REPO_ROOT) -> List[str]:
    """Enforce single resilient GEN4 auto-push gateway (prevents 0x17 & handshake crashes).

    Direct ``.stream_auto_push(...)`` calls are only allowed inside
    ``stream_auto_push_resilient`` in ``paxini_grip/sensor.py``.
    """
    errors: List[str] = []
    for p in _iter_py_files(root, ("paxini_grip",)):
        rel = p.relative_to(root).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError:
            continue
        allowed_lines: set[int] = set()
        if rel == "paxini_grip/sensor.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "stream_auto_push_resilient":
                    for sub in ast.walk(node):
                        if hasattr(sub, "lineno"):
                            allowed_lines.add(int(sub.lineno))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "stream_auto_push"
                and int(node.lineno) not in allowed_lines
            ):
                errors.append(
                    f"{rel}:{node.lineno}: direct `.stream_auto_push(...)` call is forbidden — "
                    "use `paxini_grip.sensor.stream_auto_push_resilient(board, config=...)` instead "
                    "(recovers from GEN4 0x17 warnings & saturated fingertips)"
                )
    return errors


def check_single_contact_detector_invariant(root: Path = REPO_ROOT) -> List[str]:
    """Prevent duplicated/drifting fingertip contact-onset formulas across live runners.

    All live fingertip contact detection must call
    ``paxini_grip.voxel_map.is_fingertip_contact(...)`` instead of inline ``is_active = (fz >= ...)``.
    """
    errors: List[str] = []
    pat = re.compile(r"(\bis_active\s*=|\bif)\s*\(\s*fz\s*>=")
    for p in _iter_py_files(root, ("paxini_grip",)):
        rel = p.relative_to(root).as_posix()
        if rel == "paxini_grip/voxel_map.py":
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if pat.search(line):
                errors.append(
                    f"{rel}:{lineno}: inline fingertip contact formula `{line.strip()}` is forbidden — "
                    "call `paxini_grip.voxel_map.is_fingertip_contact(fz, pts, threshold_n=..., "
                    "threshold_lsb=..., holding=...)` instead"
                )
    return errors


SECRET_PATTERNS = (
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b")),
    ("API secret key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
)


def check_notebooks_and_secrets_invariant(root: Path = REPO_ROOT) -> List[str]:
    """Validate Colab notebook AST/weight-key parity and block hardcoded secrets."""
    errors: List[str] = []

    required_keys: Tuple[str, ...] = ()
    try:
        from paxini_grip.blind_classifier import REQUIRED_WEIGHT_KEYS

        required_keys = tuple(REQUIRED_WEIGHT_KEYS)
    except Exception:
        required_keys = ()

    nb_dir = root / "notebooks"
    if nb_dir.exists():
        for nb_path in sorted(nb_dir.glob("*.ipynb")):
            rel = nb_path.relative_to(root).as_posix()
            raw = nb_path.read_text(encoding="utf-8")
            for label, pat in SECRET_PATTERNS:
                if pat.search(raw):
                    errors.append(
                        f"{rel}: hardcoded {label} detected — load secrets via environment variables or Colab userdata"
                    )
            try:
                nb = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}: invalid notebook JSON ({exc})")
                continue

            code_chunks: List[str] = []
            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                src = "".join(cell.get("source", []))
                code_chunks.append(src)
                cleaned = "\n".join(
                    line if not line.lstrip().startswith(("!", "%")) else "pass"
                    for line in src.splitlines()
                )
                try:
                    ast.parse(cleaned, filename=f"{rel}:cell[{idx}]")
                except SyntaxError as exc:
                    errors.append(
                        f"{rel}:cell[{idx}]: Python syntax/indentation error ({exc.msg} at line {exc.lineno})"
                    )

            if nb_path.name.startswith("train_paper_bag") and required_keys:
                full_code = "\n".join(code_chunks)
                missing = [k for k in required_keys if k not in full_code]
                if missing:
                    errors.append(
                        f"{rel}: missing TacNet91Hz REQUIRED_WEIGHT_KEYS {missing} "
                        "(must match paxini_grip/blind_classifier.py)"
                    )

    for p in _iter_py_files(root, ("paxini_grip", "scripts", "tests")):
        rel = p.relative_to(root).as_posix()
        if rel in ("scripts/verify_repo.py", "tests/test_repo_policy.py"):
            continue
        src = p.read_text(encoding="utf-8")
        for label, pat in SECRET_PATTERNS:
            if pat.search(src):
                errors.append(
                    f"{rel}: hardcoded {label} detected — use environment variables instead of committing credentials"
                )
    return errors


def check_syntax_and_cli(root: Path = REPO_ROOT) -> List[str]:
    """Compile all Python files and dynamically verify --help on EVERY CLI subcommand."""
    errors: List[str] = []
    for p in _iter_py_files(root, ("paxini_grip", "scripts", "tests")):
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as e:
            errors.append(f"py_compile failed for {p.relative_to(root)}: {e}")

    probe = (
        "import argparse; from paxini_grip.cli import build_parser; "
        "p = build_parser(); p.format_help(); "
        "subs = [a for a in p._actions if isinstance(a, argparse._SubParsersAction)]; "
        "assert subs, 'no subparsers registered'; "
        "checked = []; "
        "[ (sub.format_help(), checked.append(name)) for sp in subs for name, sub in sp.choices.items() ]; "
        "print(len(checked))"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        errors.append(f"Dynamic CLI --help check failed:\n{res.stderr.strip()}")
    return errors


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-pytest", action="store_true", help="Run policy, syntax, and CLI checks only (fast).")
    args = ap.parse_args(argv)

    print("[1/3] Checking Rerun-only visualization & hardware-viewer policies ...")
    policy_errors = (
        check_rerun_only_policy(REPO_ROOT)
        + check_stream_gateway_invariant(REPO_ROOT)
        + check_single_contact_detector_invariant(REPO_ROOT)
        + check_notebooks_and_secrets_invariant(REPO_ROOT)
    )
    if policy_errors:
        for e in policy_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: 100% Rerun-only visualization policy passed.")

    print("[2/3] Checking Python syntax & CLI argument parsing ...")
    syntax_errors = check_syntax_and_cli(REPO_ROOT)
    if syntax_errors:
        for e in syntax_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: All .py files compile & CLI --help checks passed.")

    all_errors = policy_errors + syntax_errors
    if all_errors:
        print(f"\nVerification FAILED ({len(all_errors)} issue(s)).")
        return 1

    if args.skip_pytest:
        print("[3/3] Skipping pytest (--skip-pytest).")
        print("\nVerification PASSED.")
        return 0

    print("[3/3] Running pytest suite ...")
    res = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(REPO_ROOT))
    if res.returncode != 0:
        print("\nVerification FAILED (pytest errors).")
        return res.returncode

    print("\nVerification PASSED (policy + syntax + CLI + pytest).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
