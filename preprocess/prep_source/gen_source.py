"""Generate the 2D source JSON input file.

Source positions, mechanism, source-time function, and moment/force weights
are set inside this script.  It writes a JSON file matching the schema read
by ``cgfd2d.io.source`` (default: ``preprocess/source.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

# Editable source parameters (physical coordinates, SI units).
EVENT = "event_example"
SOURCE_X = 25000.0
SOURCE_Z = -15000.0
TSTART = 0.0

# Analytic source-time function: Ricker wavelet (frequency, time shift).
STF_TYPE = "analytic"
STF_LENGTH = 1.2
WAVELET_TYPE = "ricker"
WAVELET_COEFFICIENTS = [5.0, 0.2]

# Mechanism: "moment", "force", or "both".
MECHANISM = "moment"
MOMENT_XX = 1.0e10
MOMENT_ZZ = 1.0e10
MOMENT_XZ = 0.0
FORCE_X = 0.0
FORCE_Z = 0.0


def build_source() -> dict:
    """Build the source dictionary in the cgfd2d JSON input schema."""
    source = {
        "x": SOURCE_X,
        "z": SOURCE_Z,
        "tstart": TSTART,
        "wavelet": {
            "type": WAVELET_TYPE,
            "coefficients": list(WAVELET_COEFFICIENTS),
        },
    }
    if MECHANISM in ("moment", "both"):
        source["moment"] = {
            "xx": MOMENT_XX,
            "zz": MOMENT_ZZ,
            "xz": MOMENT_XZ,
        }
    if MECHANISM in ("force", "both"):
        source["force"] = {"x": FORCE_X, "z": FORCE_Z}
    return {
        "event": EVENT,
        "coordinate_type": "physical",
        "mechanism": MECHANISM,
        "stf": {"type": STF_TYPE, "length": STF_LENGTH},
        "sources": [source],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the source JSON input file"
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "source.json"),
        help="output source JSON path (default: preprocess/source.json)",
    )
    args = parser.parse_args(argv)
    data = build_source()
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
