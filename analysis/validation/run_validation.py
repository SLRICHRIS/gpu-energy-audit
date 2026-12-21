"""Reproduce the matched controls, duration regressions and grouped tuning.

Run from a terminal with python validation/run_validation.py after the main
results are available. The full reproduce.py command also runs these checks.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
KIT = ROOT.parent


def main():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"

    stages = [
        ("baselines/phase_controls.py", KIT),
        ("wu/duration.py", "--kit", KIT),
        ("tune/validation.py", KIT, "100"),
        ("tune/trees.py", KIT),
        ("summary.py", KIT),
    ]
    for path, *args in stages:
        print(f"Running validation/{path}", flush=True)
        subprocess.run([sys.executable, ROOT / path, *args], cwd=KIT, check=True, env=env)
    print("See validation/matched_random.csv and validation/tuning_summary.csv.")


if __name__ == "__main__":
    main()
