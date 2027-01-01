"""Generate an elastic VTI layered grid medium file (``.md2grd``)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import write_grid_file
from preprocess.prep_medium.model_common import basin_elevations, x_grid

F32 = torch.float32


def build_grid_model():
    """Return (ngz, nx, minx, dx, elevation, props) for a VTI grid model."""
    x = x_grid()
    nx = x.numel()
    x0 = float(x[0])
    dx = float(x[1] - x[0])
    elevs = basin_elevations(x)[:3]
    ngz = [5, 7, 11]
    base = [
        {"rho": 1500.0, "vp0": 1800.0, "vs0": 900.0,
         "epsilon": 0.20, "delta": 0.10},
        {"rho": 1900.0, "vp0": 2400.0, "vs0": 1300.0,
         "epsilon": 0.10, "delta": 0.05},
        {"rho": 2200.0, "vp0": 2800.0, "vs0": 1600.0,
         "epsilon": 0.05, "delta": 0.02},
    ]
    names = ["rho", "vp0", "vs0", "epsilon", "delta"]
    total = sum(ngz)
    elevation = torch.zeros((total, nx), dtype=F32)
    props = {name: torch.zeros((total, nx), dtype=F32) for name in names}
    k0 = 0
    for ilay in range(3):
        npts = ngz[ilay]
        top = elevs[ilay]
        bot = elevs[ilay + 1] if ilay < 2 else top - float(npts - 1) * 100.0
        for ipt in range(npts):
            j = k0 + ipt
            if ipt == 0:
                elevation[j] = top
            elif ipt == npts - 1:
                elevation[j] = bot
            else:
                frac = float(ipt) / float(npts - 1)
                elevation[j] = top + (bot - top) * frac
            for name in names:
                props[name][j] = base[ilay][name]
        k0 += npts
    return ngz, nx, x0, dx, elevation, props


def main() -> None:
    out = Path(__file__).resolve().parent / "topolay_el_vti.md2grd"
    ngz, nx, x0, dx, elevation, props = build_grid_model()
    write_grid_file(str(out), "elastic_vti_thomsen", ngz, nx, x0, dx,
                    elevation, props)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
