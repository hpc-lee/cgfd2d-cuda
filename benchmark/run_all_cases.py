#!/usr/bin/env python3
"""Run all benchmark cases serially with cgfd2d."""
from __future__ import annotations

import json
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
        if os.path.isdir(os.path.join(CASES, d))
    )
    failed = []
    skipped = []
    completed = 0
    for case in cases:
        cfg = os.path.join("benchmark", "cases", case, "config.json")
        raw = json.load(open(os.path.join(REPO, cfg), "r",
                             encoding="utf-8"))
        if raw.get("medium", {}).get("equivalent_method") == "tti":
            print(f"=== {case}: SKIP (tti equivalent method)")
            skipped.append(case)
            continue
        out_dir = os.path.join(OUT, case)
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        log = os.path.join(LOGS, case + ".log")
        print(f"=== {case}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.run(
                [sys.executable, "-m", "cgfd2d", cfg],
                cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            print(f"FAILED {case}, exit={proc.returncode}; see {log}")
            failed.append(case)
        else:
            completed += 1
    if failed:
        print(f"{len(failed)} failed: {failed}")
        return 1
    print(
        f"{completed} benchmark cases completed serially"
        + (f"; skipped {len(skipped)}: {skipped}" if skipped else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
