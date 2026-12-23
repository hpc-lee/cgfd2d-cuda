"""Generate an elastic TTI (Bond rotation) layered medium (``.md2lay``)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import write_layer_file
from preprocess.prep_medium.model_common import (
    basin_elevations, make_interface, x_grid)


def build_interfaces() -> list[dict]:
    x = x_grid()
    elevs = basin_elevations(x)
    params = [
        {"rho": (1500.0, 0.0, 1.0), "c11": (25.2e9, 0.0, 1.0),
         "c33": (18.0e9, 0.0, 1.0), "c55": (5.12e9, 0.0, 1.0),
         "c13": (10.9620e9, 0.0, 1.0), "dip": (20.0, 0.0, 1.0)},
        {"rho": (1900.0, 0.0, 1.0), "c11": (31.0e9, 0.0, 1.0),
         "c33": (24.0e9, 0.0, 1.0), "c55": (7.2e9, 0.0, 1.0),
         "c13": (13.5e9, 0.0, 1.0), "dip": (30.0, 0.0, 1.0)},
        {"rho": (2200.0, 0.0, 1.0), "c11": (40.0e9, 0.0, 1.0),
         "c33": (32.0e9, 0.0, 1.0), "c55": (10.0e9, 0.0, 1.0),
         "c13": (17.0e9, 0.0, 1.0), "dip": (0.0, 0.0, 1.0)},
        {"rho": (2500.0, 0.0, 1.0), "c11": (25.2e9, 0.0, 1.0),
         "c33": (18.0e9, 0.0, 1.0), "c55": (5.12e9, 0.0, 1.0),
         "c13": (10.9620e9, 0.0, 1.0), "dip": (0.0, 0.0, 1.0)},
    ]
    return [make_interface(x, dels, deltas)
            for dels, deltas in zip(elevs, params)]


def main() -> None:
    out = Path(__file__).resolve().parent / "basin_el_tti_bond.md2lay"
    write_layer_file(str(out), "elastic_tti_bond", build_interfaces())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
