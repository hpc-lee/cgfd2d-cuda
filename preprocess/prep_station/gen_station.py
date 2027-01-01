"""Generate the 2D station JSON input file.

Station positions are set inside this script.  It writes a JSON file matching
the schema read by ``cgfd2d.io.station`` (default:
``preprocess/station.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

# Editable station parameters (physical coordinates).
# 17 surface stations at z = 0 and 7 vertical stations below the source.
SURFACE_Z = 0.0
SURFACE_X_START = 5000.0
SURFACE_X_STEP = 2500.0
N_SURFACE_STATIONS = 17
SURFACE_PREFIX = "h"
VERTICAL_X = 25000.0
VERTICAL_Z_START = -2000.0
VERTICAL_Z_STEP = -2000.0
N_VERTICAL_STATIONS = 7
VERTICAL_PREFIX = "v"


def build_stations() -> dict:
    """Build the station dictionary in the cgfd2d JSON input schema."""
    stations = []
    for idx in range(N_SURFACE_STATIONS):
        stations.append({
            "name": f"{SURFACE_PREFIX}{idx:02d}",
            "x": SURFACE_X_START + idx * SURFACE_X_STEP,
            "z": SURFACE_Z,
        })
    for idx in range(N_VERTICAL_STATIONS):
        stations.append({
            "name": f"{VERTICAL_PREFIX}{idx:02d}",
            "x": VERTICAL_X,
            "z": VERTICAL_Z_START + idx * VERTICAL_Z_STEP,
        })
    return {"coordinate_type": "physical", "stations": stations}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the station JSON input file"
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "station.json"),
        help="output station JSON path (default: preprocess/station.json)",
    )
    args = parser.parse_args(argv)
    data = build_stations()
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
