"""Generate an elastic-isotropic layered medium file (``.md2lay``).

The model follows the layered basinal structure of the 3-D MATLAB example
(``gen_eliso_lay.m``) reduced to a 2-D x-z section.  Running this script
writes ``basin_el_iso.md2lay`` next to it.
"""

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
        {"rho": (1500.0, 0.0, 1.0), "vp": (1800.0, 0.2, 1.0),
         "vs": (900.0, 0.1, 1.0)},
        {"rho": (1900.0, 0.0, 1.0), "vp": (2400.0, 0.0, 1.0),
         "vs": (1300.0, 0.0, 1.0)},
        {"rho": (2200.0, 0.0, 1.0), "vp": (2800.0, 0.0, 1.0),
         "vs": (1600.0, 0.0, 1.0)},
        {"rho": (2500.0, 0.0, 1.0), "vp": (3000.0, 0.0, 1.0),
         "vs": (1800.0, 0.0, 1.0)},
    ]
    return [make_interface(x, dels, deltas)
            for dels, deltas in zip(elevs, params)]


def main() -> None:
    out = Path(__file__).resolve().parent / "basin_el_iso.md2lay"
    write_layer_file(str(out), "elastic_isotropic", build_interfaces())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
