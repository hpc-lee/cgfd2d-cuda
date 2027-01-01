"""Generate an elastic TTI (Thomsen) layered medium file (``.md2lay``)."""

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
        {"rho": (1500.0, 0.0, 1.0), "vp0": (1800.0, 0.2, 1.0),
         "vs0": (900.0, 0.1, 1.0), "epsilon": (0.20, 0.0, 1.0),
         "delta": (0.10, 0.0, 1.0), "dip": (20.0, 0.0, 1.0)},
        {"rho": (1900.0, 0.0, 1.0), "vp0": (2400.0, 0.0, 1.0),
         "vs0": (1300.0, 0.0, 1.0), "epsilon": (0.10, 0.0, 1.0),
         "delta": (0.05, 0.0, 1.0), "dip": (30.0, 0.0, 1.0)},
        {"rho": (2200.0, 0.0, 1.0), "vp0": (2800.0, 0.0, 1.0),
         "vs0": (1600.0, 0.0, 1.0), "epsilon": (0.05, 0.0, 1.0),
         "delta": (0.02, 0.0, 1.0), "dip": (0.0, 0.0, 1.0)},
        {"rho": (2500.0, 0.0, 1.0), "vp0": (3000.0, 0.0, 1.0),
         "vs0": (1800.0, 0.0, 1.0), "epsilon": (0.0, 0.0, 1.0),
         "delta": (0.0, 0.0, 1.0), "dip": (0.0, 0.0, 1.0)},
    ]
    return [make_interface(x, dels, deltas)
            for dels, deltas in zip(elevs, params)]


def main() -> None:
    out = Path(__file__).resolve().parent / "basin_el_tti.md2lay"
    write_layer_file(str(out), "elastic_tti_thomsen", build_interfaces())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
