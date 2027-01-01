"""Generate an elastic anisotropic (2-D CIJ) layered grid medium (``.md2grd``)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import write_grid_file
from preprocess.prep_medium.model_common import build_grid_rows


def build_grid_model():
    """Return (ngz, nx, minx, dx, elevation, props)."""
    layer_props = [
        {
            "rho": 1500.0,
            "c11": 25200000000.0,
            "c13": 10962000000.0,
            "c15": 1000000000.0,
            "c33": 18000000000.0,
            "c35": 500000000.0,
            "c55": 5120000000.0,
        },
        {
            "rho": 1900.0,
            "c11": 37800000000.0,
            "c13": 16443000000.0,
            "c15": 500000000.0,
            "c33": 27000000000.0,
            "c35": 250000000.0,
            "c55": 7680000000.0,
        },
        {
            "rho": 2200.0,
            "c11": 50400000000.0,
            "c13": 21924000000.0,
            "c15": 0.0,
            "c33": 36000000000.0,
            "c35": 0.0,
            "c55": 10240000000.0,
        },
    ]
    return build_grid_rows(layer_props)


def main() -> None:
    out = Path(__file__).resolve().parent / "topolay_el_aniso.md2grd"
    ngz, nx, x0, dx, elevation, props = build_grid_model()
    write_grid_file(str(out), "elastic_aniso_cij", ngz, nx, x0, dx,
                    elevation, props)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
