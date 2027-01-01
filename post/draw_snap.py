"""Plot snapshot frames and optionally save an animated GIF."""

from __future__ import annotations

import io
import math
import os

import matplotlib.pyplot as plt
from PIL import Image

from cgfd2d.config import load_config
from ._shared import to_plot_array
from .netcdf_io import gather_coord, gather_snap


def draw_snap(parfnm: str, output_dir: str, id: int = 1, varnm: str = "Vz",
              ns: int = 1, ne: int = 1, nt: int = 1,
              subs=(1, 1), subc=(-1, -1), subt=(3, 3),
              scl_caxis=None, flag_km: int = 1, flag_print: int = 0,
              savegif: int = 1, scl_daspect=(1, 1, 1), clrmp: str = "jet",
              taut: float = 0.5, save_dir: str = ".", show: bool = False):
    cfg = load_config(parfnm)
    if nt <= 0:
        raise ValueError(f"nt must be > 0, got {nt}")
    if ns < 0 or ne < ns:
        raise ValueError(f"invalid frame range ns={ns}, ne={ne}")
    if id < 1 or id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[id - 1]
    snap_subs = [snap.start[0], snap.start[1]]
    snap_subc = [snap.count[0], snap.count[1]]
    snap_subt = [snap.increment[0], snap.increment[1]]

    subs1 = [snap_subs[d] + (subs[d] - 1) * snap_subt[d] + 1
             for d in range(2)]
    subt1 = [snap_subt[d] * subt[d] for d in range(2)]
    subc1 = [0, 0]
    for d in range(2):
        if subc[d] == -1:
            subc1[d] = int(math.ceil((snap_subc[d] - subs[d] + 1) / subt[d]))
        else:
            subc1[d] = int(subc[d])

    x, z = gather_coord(output_dir, subs1, subc1, subt1)
    if flag_km:
        x = x / 1e3
        z = z / 1e3
        str_unit = "km"
    else:
        str_unit = "m"

    if savegif or flag_print:
        os.makedirs(save_dir, exist_ok=True)
    filename1 = os.path.join(save_dir, f"{varnm}.gif")
    frames = []
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    cbar = None

    # Frame 0 is zeros at t0; frames 1..N are saved frames from the NetCDF file.
    for nlayer in range(ns, ne + 1, nt):
        v, t = gather_snap(
            parfnm, output_dir, nlayer, varnm, subs, subc, subt, snap_id=id
        )
        ax.clear()
        if scl_caxis is not None:
            mesh = ax.pcolormesh(
                to_plot_array(x), to_plot_array(z), to_plot_array(v),
                shading="gouraud", cmap=clrmp,
                vmin=scl_caxis[0], vmax=scl_caxis[1],
            )
        else:
            mesh = ax.pcolormesh(
                to_plot_array(x), to_plot_array(z), to_plot_array(v),
                shading="gouraud", cmap=clrmp,
            )
        ax.set_xlabel(f"X axis ({str_unit})")
        ax.set_ylabel(f"Z axis ({str_unit})")
        if scl_daspect is not None and scl_daspect[0] == scl_daspect[1]:
            ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Snapshot of {varnm} at {t:7.3f}s")

        if cbar is None:
            cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        else:
            cbar.update_normal(mesh)

        fig.canvas.draw()
        if savegif:
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            buf.seek(0)
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

        if flag_print == 1:
            fnm_out = os.path.join(save_dir, f"{varnm}_ndim_{nlayer:05d}.png")
            fig.savefig(fnm_out, dpi=100)

    if savegif and frames:
        frames[0].save(
            filename1, save_all=True, append_images=frames[1:],
            duration=int(taut * 1000), loop=0,
        )
    if show:
        plt.show()
    return fig, ax, frames
