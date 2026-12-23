#!/usr/bin/env python3
"""Plot the final Vx snapshot of the preprocess example."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from cgfd2d.config import load_config
from post import gather_coord, gather_snap


def main() -> None:
    cfg_path = REPO_ROOT / "preprocess" / "config.json"
    cfg = load_config(str(cfg_path))
    out_dir = REPO_ROOT / cfg.output.directory
    snap_name = cfg.snapshots[0].name
    with Dataset(out_dir / f"{snap_name}.nc", "r") as ds:
        nframes = len(ds.dimensions["time"])
    x, z = gather_coord(str(out_dir), subs=(1, 1), subc=(-1, -1), subt=(1, 1))
    v, t = gather_snap(str(cfg_path), str(out_dir), nframes, "Vx",
                       subs=(1, 1), subc=(-1, -1), subt=(1, 1), snap_id=1)
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    mesh = ax.pcolormesh(x, z, v, shading="auto", cmap="seismic")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(f"elastic_iso_cfspml_code_analytic: Vx at t = {t:.3f} s")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(mesh, ax=ax, label="Vx")
    out_path = HERE / "example_figure.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
