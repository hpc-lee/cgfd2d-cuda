"""Plot grid metric fields exported by cgfd2d."""

from __future__ import annotations

import matplotlib.pyplot as plt

from ._shared import colormap as _colormap
from ._shared import to_plot_array
from .netcdf_io import gather_coord, gather_metric


def draw_metric(output_dir: str, subs=(1, 1), subc=(-1, -1), subt=(1, 1),
                varnm: str = "jac", flag_km: int = 1, flag_print: int = 0,
                flag_clb: int = 1, flag_title: int = 1,
                scl_daspect=(1, 1, 1), clrmp: str = "parula",
                scl_caxis=None, output_path: str | None = None,
                show: bool = False):
    x, z = gather_coord(output_dir, subs, subc, subt)
    v = gather_metric(output_dir, varnm, subs, subc, subt)

    if flag_km:
        x = x / 1e3
        z = z / 1e3
        str_unit = "km"
    else:
        str_unit = "m"

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")

    xp = to_plot_array(x)
    zp = to_plot_array(z)
    vp = to_plot_array(v)
    if scl_caxis is not None:
        mesh = ax.pcolormesh(
            xp, zp, vp, shading="auto", cmap=_colormap(clrmp),
            vmin=scl_caxis[0], vmax=scl_caxis[1],
        )
    else:
        mesh = ax.pcolormesh(
            xp, zp, vp, shading="auto", cmap=_colormap(clrmp)
        )

    ax.set_xlabel(f"X axis ({str_unit})")
    ax.set_ylabel(f"Z axis ({str_unit})")
    if scl_daspect is not None and scl_daspect[0] == scl_daspect[1]:
        ax.set_aspect("equal", adjustable="box")
    ax.autoscale(enable=True, tight=True)
    if flag_title:
        ax.set_title(varnm)
    if flag_clb:
        fig.colorbar(mesh, ax=ax)

    if flag_print:
        fig.set_size_inches(500 / 72, 500 / 72)
        fig.savefig(output_path or f"{varnm}.png", dpi=100)
    if show:
        plt.show()
    return fig, ax
