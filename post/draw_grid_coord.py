"""Plot the curvilinear grid coordinates exported by cgfd2d."""

from __future__ import annotations

import matplotlib.pyplot as plt

from ._shared import to_plot_array
from .netcdf_io import gather_coord


def draw_grid_coord(output_dir: str, subs=(1, 1), subc=(-1, -1),
                    subt=(8, 8), flag_km: int = 0, flag_print: int = 0,
                    flag_title: int = 0, output_path: str | None = None,
                    show: bool = False):
    x, z = gather_coord(output_dir, subs, subc, subt)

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
    ax.plot(xp, zp, "r-")
    ax.plot(xp.T, zp.T, "r-")

    ax.set_xlabel(f"X axis ({str_unit})", fontsize=10)
    ax.set_ylabel(f"Z axis ({str_unit})", fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.autoscale(enable=True, tight=True)

    if flag_title:
        ax.set_title("XOZ-Grid")

    if flag_print:
        fig.savefig(
            output_path or "grid_model4.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    if show:
        plt.show()
    return fig, ax
