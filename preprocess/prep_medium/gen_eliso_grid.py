"""Generate an elastic-isotropic layered grid medium file (``.md2grd``).

Analogous to the 3-D MATLAB ``gen_eliso_grid.m``, the script defines layer
interfaces and writes vertical samples within every layer in the C-compatible
layered grid table format.  Running it writes ``topolay_el_iso.md2grd`` next
to this script.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import write_grid_file

F32 = torch.float32


def build_grid_model():
    """Return (ngz, nx, minx, dx, elevation, props) for the grid model."""
    x0, dx, nx = -100.0, 10.0, 81
    x = x0 + torch.arange(nx, dtype=F32) * dx
    length = float(nx - 1) * dx
    center = 0.5 * (float(x[0]) + float(x[-1]))

    # Three layers, with the first and last row of adjacent layers sharing
    # the interface elevation (the C grid-table convention).
    ngz = [5, 7, 11]
    vp = [1800.0, 2400.0, 2800.0]
    vs = [900.0, 1300.0, 1600.0]
    rho = [1500.0, 1900.0, 2200.0]
    dz_bottom = 100.0

    elevs = [
        torch.zeros(nx, dtype=F32),
        -80.0 - 100.0 * torch.exp(-((x - center) / 120.0) ** 2),
        -350.0 + 15.0 * torch.cos(2.0 * torch.pi * (x - x0) / length),
    ]
    total = sum(ngz)
    elevation = torch.zeros((total, nx), dtype=F32)
    vp_arr = torch.zeros((total, nx), dtype=F32)
    vs_arr = torch.zeros((total, nx), dtype=F32)
    rho_arr = torch.zeros((total, nx), dtype=F32)

    k0 = 0
    for ilay in range(3):
        npts = ngz[ilay]
        top = elevs[ilay]
        if ilay < 2:
            bot = elevs[ilay + 1]
        else:
            bot = top - float(npts - 1) * dz_bottom
        for ipt in range(npts):
            j = k0 + ipt
            if ipt == 0:
                elevation[j] = top
            elif ipt == npts - 1:
                elevation[j] = bot
            else:
                frac = float(ipt) / float(npts - 1)
                elevation[j] = top + (bot - top) * frac
            # Include a mild vertical variation inside each layer.
            if ilay == 0:
                vp_arr[j] = vp[ilay] + ipt * 10.0
                vs_arr[j] = vs[ilay] + ipt * 20.0
            elif ilay == 1:
                vp_arr[j] = vp[ilay] - ipt * 10.0
                vs_arr[j] = vs[ilay] - ipt * 10.0
            else:
                vp_arr[j] = vp[ilay]
                vs_arr[j] = vs[ilay]
            rho_arr[j] = rho[ilay]
        k0 += npts
    props = {"rho": rho_arr, "vp": vp_arr, "vs": vs_arr}
    return ngz, nx, x0, dx, elevation, props


def main() -> None:
    out = Path(__file__).resolve().parent / "topolay_el_iso.md2grd"
    ngz, nx, x0, dx, elevation, props = build_grid_model()
    write_grid_file(str(out), "elastic_isotropic", ngz, nx, x0, dx,
                    elevation, props)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
