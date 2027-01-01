"""Generate an elastic TTI (Thomsen) layered grid medium (``.md2grd``)."""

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
            "vp0": 1800.0,
            "vs0": 900.0,
            "epsilon": 0.2,
            "delta": 0.1,
            "dip": 20.0,
        },
        {
            "rho": 1900.0,
            "vp0": 2400.0,
            "vs0": 1300.0,
            "epsilon": 0.1,
            "delta": 0.05,
            "dip": 30.0,
        },
        {
            "rho": 2200.0,
            "vp0": 2800.0,
            "vs0": 1600.0,
            "epsilon": 0.05,
            "delta": 0.02,
            "dip": 0.0,
        },
    ]
    return build_grid_rows(layer_props)


def main() -> None:
    out = Path(__file__).resolve().parent / "topolay_el_tti.md2grd"
    ngz, nx, x0, dx, elevation, props = build_grid_model()
    write_grid_file(str(out), "elastic_tti_thomsen", ngz, nx, x0, dx,
                    elevation, props)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
