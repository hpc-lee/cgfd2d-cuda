"""NetCDF input/output for cgfd2d grid, metric, media, and snapshots."""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
from netCDF4 import Dataset


def _ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def read_coord_file(directory: str):
    path = os.path.join(directory, "coord_px0_pz0.nc")
    with Dataset(path, "r") as ds:
        x = np.array(ds.variables["x"][:], dtype=np.float32)
        z = np.array(ds.variables["z"][:], dtype=np.float32)
    return x, z


def read_metric_file(directory: str):
    path = os.path.join(directory, "metric_px0_pz0.nc")
    names = ["jac", "xi_x", "xi_z", "zeta_x", "zeta_z"]
    out = {}
    with Dataset(path, "r") as ds:
        for name in names:
            out[name] = np.array(ds.variables[name][:], dtype=np.float32)
    return out


def read_media_components(directory: str, names):
    path = os.path.join(directory, "media_px0_pz0.nc")
    out = {}
    with Dataset(path, "r") as ds:
        for name in names:
            out[name] = np.array(ds.variables[name][:], dtype=np.float32)
    return out


def read_media_file(directory: str):
    path = os.path.join(directory, "media_px0_pz0.nc")
    with Dataset(path, "r") as ds:
        rho = np.array(ds.variables["rho"][:], dtype=np.float32)
        lam = np.array(ds.variables["lambda"][:], dtype=np.float32)
        mu = np.array(ds.variables["mu"][:], dtype=np.float32)
    return rho, lam, mu


def _create_2d_variable(ds: Dataset, name: str):
    v = ds.createVariable(name, "f4", ("k", "i"))
    return v


def write_coord_file(directory: str, x: np.ndarray, z: np.ndarray, ni: int,
                     nk: int) -> None:
    _ensure_dir(directory)
    path = os.path.join(directory, "coord_px0_pz0.nc")
    with Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("i", ni)
        ds.createDimension("k", nk)
        vx = _create_2d_variable(ds, "x")
        vz = _create_2d_variable(ds, "z")
        ds.setncattr(
            "count_of_physical_points", np.array([ni, nk], dtype=np.int32)
        )
        vx[:] = np.asarray(x, dtype=np.float32).reshape(nk, ni)
        vz[:] = np.asarray(z, dtype=np.float32).reshape(nk, ni)


def write_metric_file(directory: str, metric: Dict[str, np.ndarray], ni: int,
                      nk: int) -> None:
    _ensure_dir(directory)
    path = os.path.join(directory, "metric_px0_pz0.nc")
    with Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("i", ni)
        ds.createDimension("k", nk)
        var_names = ["jac", "xi_x", "xi_z", "zeta_x", "zeta_z"]
        variables = {
            name: _create_2d_variable(ds, name) for name in var_names
        }
        ds.setncattr(
            "count_of_physical_points", np.array([ni, nk], dtype=np.int32)
        )
        for name in var_names:
            variables[name][:] = np.asarray(
                metric[name], dtype=np.float32
            ).reshape(nk, ni)


def write_media_file(directory: str, components: Dict[str, np.ndarray],
                     ni: int, nk: int) -> None:
    _ensure_dir(directory)
    path = os.path.join(directory, "media_px0_pz0.nc")
    with Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("i", ni)
        ds.createDimension("k", nk)
        variables = {
            name: _create_2d_variable(ds, name) for name in components
        }
        ds.setncattr(
            "count_of_physical_points", np.array([ni, nk], dtype=np.int32)
        )
        for name, data in components.items():
            variables[name][:] = np.asarray(
                data, dtype=np.float32
            ).reshape(nk, ni)


def write_snapshot_file(directory: str, snap: Dict[str, Any]) -> str:
    _ensure_dir(directory)
    path = os.path.join(directory, f"{snap['name']}.nc")
    nk = int(snap["nk"])
    ni = int(snap["ni"])
    nframes = int(len(snap["times"]))
    with Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", None)
        ds.createDimension("k", nk)
        ds.createDimension("i", ni)
        vtime = ds.createVariable("time", "f4", ("time",))
        variables = {}
        is_acoustic = int(snap.get("is_acoustic", 0)) == 1
        if int(snap["out_vel"]) == 1:
            variables["Vx"] = ds.createVariable("Vx", "f4",
                                                ("time", "k", "i"))
            variables["Vz"] = ds.createVariable("Vz", "f4",
                                                ("time", "k", "i"))
        if int(snap["out_stress"]) == 1:
            if is_acoustic:
                variables["Tii"] = ds.createVariable("Tii", "f4",
                                                     ("time", "k", "i"))
            else:
                variables["Txx"] = ds.createVariable("Txx", "f4",
                                                     ("time", "k", "i"))
                variables["Tzz"] = ds.createVariable("Tzz", "f4",
                                                     ("time", "k", "i"))
                variables["Txz"] = ds.createVariable("Txz", "f4",
                                                     ("time", "k", "i"))
        if int(snap["out_strain"]) == 1:
            if is_acoustic:
                # Acoustic snapshots create Eii but do not populate it.
                ds.createVariable("Eii", "f4", ("time", "k", "i"))
            else:
                variables["Exx"] = ds.createVariable("Exx", "f4",
                                                     ("time", "k", "i"))
                variables["Ezz"] = ds.createVariable("Ezz", "f4",
                                                     ("time", "k", "i"))
                variables["Exz"] = ds.createVariable("Exz", "f4",
                                                     ("time", "k", "i"))
        ds.setncattr(
            "first_index_to_snapshot_output",
            np.array(
                [int(snap["i1_to_glob"]), int(snap["k1_to_glob"])],
                dtype=np.int32,
            ),
        )
        ds.setncattr(
            "first_index_in_this_thread_with_ghosts",
            np.array([int(snap["i1"]), int(snap["k1"])], dtype=np.int32),
        )
        ds.setncattr(
            "index_stride_in_this_thread",
            np.array([int(snap["di"]), int(snap["dk"])], dtype=np.int32),
        )
        times = np.asarray(snap["times"], dtype=np.float32)
        vtime[:] = times
        for name, var in variables.items():
            data = np.asarray(snap[name], dtype=np.float32)
            var[:] = data.reshape(nframes, nk, ni)
    return path
