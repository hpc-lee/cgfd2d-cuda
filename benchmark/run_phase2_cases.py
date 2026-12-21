#!/usr/bin/env python3
"""Run all phase-2 media benchmark cases serially with cgfd2d-cuda."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(REPO, "benchmark", "cases")
OUT = os.path.join(REPO, "benchmark", "output")
LOGS = os.path.join(REPO, "benchmark", "logs")


def main():
    os.makedirs(LOGS, exist_ok=True)
    cases = sorted(
        d for d in os.listdir(CASES)
        if d.startswith("p2_") and os.path.isdir(os.path.join(CASES, d))
    )
    failed = []
    for case in cases:
        out_dir = os.path.join(OUT, case)
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        cfg = os.path.join("benchmark", "cases", case, "config.json")
        log = os.path.join(LOGS, case + ".log")
        print(f"=== {case}", flush=True)
        with open(log, "w") as f:
            proc = subprocess.run(
                [sys.executable, "-m", "cgfd2d", cfg, "--quiet"],
                cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            print(f"FAILED {case}, exit={proc.returncode}; see {log}")
            failed.append(case)
    if failed:
        print(f"{len(failed)} failed: {failed}")
        return 1
    print(f"all {len(cases)} phase2 cases completed serially")
    return 0


if __name__ == "__main__":
    sys.exit(main())
