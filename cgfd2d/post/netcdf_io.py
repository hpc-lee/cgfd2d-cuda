"""NetCDF readers used by the post-processing/plotting helpers."""

from __future__ import annotations

import json
import os

import numpy as np
from netCDF4 import Dataset

from ..config import remove_comment_keys


def _load_raw_config(fname: str) -> dict:
    with open(fname, "r", encoding="utf-8") as f:
        return remove_comment_keys(json.load(f))


def _counts_1based(nx: int, nz: int, subs, subc, subt):
    """Compute sample counts with MATLAB-style 1-based start/count/stride."""
    if subc[0] == -1:
        xc = int(np.ceil((nx - subs[0] + 1) / subt[0]))
    else:
        xc = int(subc[0])
    if subc[1] == -1:
        zc = int(np.ceil((nz - subs[1] + 1) / subt[1]))
    else:
        zc = int(subc[1])
    return xc, zc


def _read_2d_var(ds, varnm, subs, subc, subt):
    """Read a (k, i) NetCDF variable with 1-based [x, z] sub-sampling."""
    xzc = ds.getncattr("count_of_physical_points")
    nx, nz = int(xzc[0]), int(xzc[1])
    xc, zc = _counts_1based(nx, nz, subs, subc, subt)

    x0 = int(subs[0]) - 1
    z0 = int(subs[1]) - 1
    x1 = x0 + (xc - 1) * int(subt[0]) + 1
    z1 = z0 + (zc - 1) * int(subt[1]) + 1

    v = ds[varnm][z0:z1:int(subt[1]), x0:x1:int(subt[0])]
    return np.asarray(v)


def _open_check(fname: str, func_name: str) -> Dataset:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{func_name}: file {fname} does not exist")
    return Dataset(fname, "r")


def gather_coord(output_dir: str, subs, subc, subt):
    """Read x, z coordinates, returning arrays of shape (zc, xc)."""
    fname = os.path.join(output_dir, "coord_px0_pz0.nc")
    with _open_check(fname, "gather_coord") as ds:
        x = _read_2d_var(ds, "x", subs, subc, subt)
        z = _read_2d_var(ds, "z", subs, subc, subt)
    return x, z


def gather_media(output_dir: str, varnm: str, subs, subc, subt):
    """Read a medium variable from media_px0_pz0.nc."""
    fname = os.path.join(output_dir, "media_px0_pz0.nc")
    with _open_check(fname, "gather_media") as ds:
        v = _read_2d_var(ds, varnm, subs, subc, subt)
    return v


def gather_metric(output_dir: str, varnm: str, subs, subc, subt):
    """Read a metric variable from metric_px0_pz0.nc."""
    fname = os.path.join(output_dir, "metric_px0_pz0.nc")
    with _open_check(fname, "gather_metric") as ds:
        v = _read_2d_var(ds, varnm, subs, subc, subt)
    return v


def gather_snap(parfnm: str, output_dir: str, nlayer: int, varnm: str,
                subs, subc, subt, snap_id: int = 1):
    """Read one snapshot layer (nlayer is 1-based), returning (v, t)."""
    par = _load_raw_config(parfnm)
    snap = par["snapshot"][snap_id - 1]
    snap_name = snap.get("name", "volume_vel")
    snap_subc = snap["grid_index_count"]

    fname = os.path.join(output_dir, f"{snap_name}.nc")
    if not os.path.exists(fname):
        raise FileNotFoundError(f"gather_snap: file {fname} does not exist")

    with Dataset(fname, "r") as ds:
        tdim = ds.dimensions["time"]
        ntime = len(tdim)
        if ntime == 0 or (nlayer - 1) >= ntime or nlayer < 1:
            raise ValueError(
                f"{nlayer}th layer is beyond current time dim ({ntime}) in "
                f"{fname}"
            )

        xc, zc = _counts_1based(
            int(snap_subc[0]), int(snap_subc[1]), subs, subc, subt
        )
        x0 = int(subs[0]) - 1
        z0 = int(subs[1]) - 1
        x1 = x0 + (xc - 1) * int(subt[0]) + 1
        z1 = z0 + (zc - 1) * int(subt[1]) + 1

        v = ds[varnm][nlayer - 1, z0:z1:int(subt[1]), x0:x1:int(subt[0])]
        v = np.asarray(v)
        t = float(ds["time"][nlayer - 1])
    return v, t
