"""NetCDF readers used by the post-processing/plotting helpers."""

from __future__ import annotations

import os

import torch
from netCDF4 import Dataset

from cgfd2d.io.netcdf import read_2d_var, subsample_bounds
from cgfd2d.config import load_config


def _open_check(fname: str, func_name: str) -> Dataset:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{func_name}: file {fname} does not exist")
    ds = Dataset(fname, "r")
    ds.set_auto_mask(False)
    return ds


def open_netcdf(fname: str, func_name: str) -> Dataset:
    """Open an existing NetCDF file with a consistent missing-file error."""
    return _open_check(fname, func_name)


def gather_coord(output_dir: str, subs, subc, subt):
    """Read x, z coordinates, returning arrays of shape (zc, xc)."""
    fname = os.path.join(output_dir, "coord_px0_pz0.nc")
    with _open_check(fname, "gather_coord") as ds:
        x = read_2d_var(ds, "x", subs, subc, subt)
        z = read_2d_var(ds, "z", subs, subc, subt)
    return x, z


def gather_media(output_dir: str, varnm: str, subs, subc, subt):
    """Read a medium variable from media_px0_pz0.nc."""
    fname = os.path.join(output_dir, "media_px0_pz0.nc")
    with _open_check(fname, "gather_media") as ds:
        v = read_2d_var(ds, varnm, subs, subc, subt)
    return v


def gather_metric(output_dir: str, varnm: str, subs, subc, subt):
    """Read a metric variable from metric_px0_pz0.nc."""
    fname = os.path.join(output_dir, "metric_px0_pz0.nc")
    with _open_check(fname, "gather_metric") as ds:
        v = read_2d_var(ds, varnm, subs, subc, subt)
    return v


def gather_snap(parfnm: str, output_dir: str, nlayer: int, varnm: str,
                subs, subc, subt, snap_id: int = 1):
    """Read one snapshot layer, returning (v, t).

    Stored layers 1..N are post-step frames starting at t0 + dt (no t=0),
    with times from the NetCDF ``time`` variable; layer 0 returns zeros at t0.
    """
    cfg = load_config(parfnm)
    snap = cfg.snapshots[snap_id - 1]
    snap_name = snap.name or "volume_vel"
    snap_subc = [snap.count[0], snap.count[1]]

    fname = os.path.join(output_dir, f"{snap_name}.nc")
    if not os.path.exists(fname):
        raise FileNotFoundError(f"gather_snap: file {fname} does not exist")

    x0, z0, x1, z1 = subsample_bounds(
        int(snap_subc[0]), int(snap_subc[1]), subs, subc, subt
    )
    slice_x = slice(x0, x1, int(subt[0]))
    slice_z = slice(z0, z1, int(subt[1]))

    with Dataset(fname, "r") as ds:
        if nlayer < 0:
            raise ValueError(f"snapshot layer must be >= 0, got {nlayer}")
        if nlayer == 0:
            zlen = len(range(z0, z1, int(subt[1])))
            xlen = len(range(x0, x1, int(subt[0])))
            return (
                torch.zeros((zlen, xlen), dtype=torch.float32),
                float(cfg.time.start),
            )

        tdim = ds.dimensions["time"]
        ntime = len(tdim)
        if ntime == 0 or (nlayer - 1) >= ntime:
            raise ValueError(
                f"{nlayer}th layer is beyond current time dim ({ntime}) in "
                f"{fname}"
            )
        v = torch.as_tensor(
            ds[varnm][nlayer - 1, slice_z, slice_x], dtype=torch.float32
        )
        t = float(ds["time"][nlayer - 1])
    return v, t
