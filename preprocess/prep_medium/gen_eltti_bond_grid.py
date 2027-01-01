"""Generate an elastic TTI (Bond) layered grid medium (``.md2grd``)."""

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
            "c33": 18000000000.0,
            "c55": 5120000000.0,
            "c13": 10962000000.0,
            "dip": 20.0,
        },
        {
            "rho": 1900.0,
            "c11": 31000000000.0,
            "c33": 24000000000.0,
            "c55": 7200000000.0,
            "c13": 13500000000.0,
            "dip": 30.0,
        },
        {
            "rho": 2200.0,
            "c11": 40000000000.0,
            "c33": 32000000000.0,
            "c55": 10000000000.0,
            "c13": 17000000000.0,
            "dip": 0.0,
        },
    ]
    return build_grid_rows(layer_props)


def main() -> None:
    out = Path(__file__).resolve().parent / "topolay_el_tti_bond.md2grd"
    ngz, nx, x0, dx, elevation, props = build_grid_model()
    write_grid_file(str(out), "elastic_tti_bond", ngz, nx, x0, dx,
                    elevation, props)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
