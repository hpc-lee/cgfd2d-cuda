"""Generate an elastic anisotropic (2-D CIJ) layered medium (``.md2lay``)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import write_layer_file
from preprocess.prep_medium.model_common import (
    basin_elevations, make_interface, x_grid)


def _cij(scale: float, c15_scale: float) -> dict:
    # 2-D anisotropic stiffness components (Pa): rho, c11, c13, c15, c33,
    # c35, c55.  Nonzero c15/c35 exercise the general anisotropic format.
    return {
        "rho": (1500.0 * scale, 0.0, 1.0),
        "c11": (25.2e9 * scale, 0.0, 1.0),
        "c13": (10.9620e9 * scale, 0.0, 1.0),
        "c15": (1.0e9 * c15_scale, 0.0, 1.0),
        "c33": (18.0e9 * scale, 0.0, 1.0),
        "c35": (0.5e9 * c15_scale, 0.0, 1.0),
        "c55": (5.12e9 * scale, 0.0, 1.0),
    }


def build_interfaces() -> list[dict]:
    x = x_grid()
    elevs = basin_elevations(x)
    params = [
        _cij(1.0, 1.0),
        _cij(1.5, 0.5),
        _cij(2.0, 0.0),
        _cij(2.5, 0.0),
    ]
    return [make_interface(x, dels, deltas)
            for dels, deltas in zip(elevs, params)]


def main() -> None:
    out = Path(__file__).resolve().parent / "basin_el_aniso.md2lay"
    write_layer_file(str(out), "elastic_aniso_cij", build_interfaces())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
