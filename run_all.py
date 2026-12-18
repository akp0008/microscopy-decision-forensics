#!/usr/bin/env python3
"""One-command end-to-end reproducible pipeline for Challenge 1.3: Decision-Making Forensics.

Author: Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India.

Usage:
    .venv/bin/python run_all.py                 # Full reproducible run (data check -> figures & docs)
    .venv/bin/python run_all.py --figures-only  # Regenerate figures & submission docs from cached results
    .venv/bin/python run_all.py --run-tests     # Also run pytest verification suite at the end
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def _run_step(title: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n{'=' * 78}\n[PIPELINE] {title}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {title}")
    print(f"[PIPELINE] Completed '{title}' in {dt:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Challenge 1.3 Decision-Making Forensics pipeline.")
    parser.add_argument("--download", action="store_true", help="Attempt dataset download if missing.")
    parser.add_argument("--figures-only", action="store_true", help="Skip modeling; rebuild tables, figures & docs.")
    parser.add_argument("--skip-discovery", action="store_true", help="Skip src/discovery/run_discovery.py.")
    parser.add_argument("--run-tests", action="store_true", help="Run pytest verification suite at the end.")
    args = parser.parse_args()

    py = sys.executable
    env = os.environ.copy()
    env["PATH"] = str(Path(py).parent) + ":" + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_forensics")

    t_start = time.perf_counter()

    # Step 0: Verify dataset presence (optionally download)
    dl_cmd = [py, "scripts/download_data.py"] + ([] if args.download else ["--check-only"])
    _run_step("0. Verify Official Dataset Integrity", dl_cmd, env)

    if not args.figures_only:
        _run_step("1. Phase 1 DGP & Exact 0.00-px Spatial Registration Audit", [py, "src/forensics/dgp_audit.py"], env)
        _run_step("2. Phase 2 Physics-Informed AFM Feature Extraction & VIF Audit", [py, "src/forensics/features.py"], env)
        _run_step("3. Phase 2 Canonical Splits (LOGO, Blocked-5F, Chrono, Luce-IIA Spatial)", [py, "src/forensics/evaluation.py"], env)
        _run_step("4. Phase 2 Models, Ablations, Nonlinear Benchmarks, Permutations & Transfer", [py, "src/forensics/run_experiments.py"], env)

    _run_step("5. Export Summary CSVs & Explicit Closed-Form Reward Equations", [py, "src/forensics/export_tables.py"], env)

    discovery_runner = ROOT / "src" / "discovery" / "run_discovery.py"
    if not args.skip_discovery and not args.figures_only and discovery_runner.exists():
        _run_step("6. Scientific Discovery Suite (Identifiability, Consistency, PFM Physics, Active Query)", [py, str(discovery_runner)], env)

    _run_step("7. Generate Publication-Grade Nature/APS Figures (PDF & 300-DPI PNG)", [py, "src/forensics/visualization.py"], env)

    nb_builder = ROOT / "scripts" / "build_notebook.py"
    if nb_builder.exists():
        _run_step("8. Build & Execute Showcase Jupyter Notebook", [py, str(nb_builder)], env)

    doc_builder = ROOT / "scripts" / "build_submission_docs.py"
    if doc_builder.exists():
        _run_step("9. Build Submission PDF Summary, 4 Slides & Methodology PDF", [py, str(doc_builder)], env)

    if args.run_tests:
        _run_step("10. Execute Verification & Anti-Leakage Test Suite (pytest)", [py, "-m", "pytest", "tests/", "-v"], env)

    print(f"\n[PIPELINE] ALL STEPS SUCCEEDED in {time.perf_counter() - t_start:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
