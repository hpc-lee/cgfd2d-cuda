"""Generate an elastic VTI (PREM parametrization) layered medium (``.md2lay``)."""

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
        {"rho": (1500.0, 0.0, 1.0), "vph": (1900.0, 0.2, 1.0),
         "vpv": (1800.0, 0.2, 1.0), "vsv": (900.0, 0.1, 1.0),
         "eta": (0.12, 0.0, 1.0)},
        {"rho": (1900.0, 0.0, 1.0), "vph": (2500.0, 0.0, 1.0),
         "vpv": (2400.0, 0.0, 1.0), "vsv": (1300.0, 0.0, 1.0),
         "eta": (0.08, 0.0, 1.0)},
        {"rho": (2200.0, 0.0, 1.0), "vph": (2900.0, 0.0, 1.0),
         "vpv": (2800.0, 0.0, 1.0), "vsv": (1600.0, 0.0, 1.0),
         "eta": (0.04, 0.0, 1.0)},
        {"rho": (2500.0, 0.0, 1.0), "vph": (3000.0, 0.0, 1.0),
         "vpv": (3000.0, 0.0, 1.0), "vsv": (1800.0, 0.0, 1.0),
         "eta": (0.0, 0.0, 1.0)},
    ]
    return [make_interface(x, dels, deltas)
            for dels, deltas in zip(elevs, params)]


def main() -> None:
    out = Path(__file__).resolve().parent / "basin_el_vti_prem.md2lay"
    write_layer_file(str(out), "elastic_vti_prem", build_interfaces())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
