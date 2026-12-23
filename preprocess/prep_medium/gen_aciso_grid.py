"""Generate an acoustic-isotropic layered grid medium (``.md2grd``)."""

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
            "vp": 1800.0,
        },
        {
            "rho": 1900.0,
            "vp": 2400.0,
        },
        {
            "rho": 2200.0,
            "vp": 2800.0,
        },
    ]
    return build_grid_rows(layer_props)


def main() -> None:
    out = Path(__file__).resolve().parent / "topolay_ac_iso.md2grd"
    ngz, nx, x0, dx, elevation, props = build_grid_model()
    write_grid_file(str(out), "acoustic_isotropic", ngz, nx, x0, dx,
                    elevation, props)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
