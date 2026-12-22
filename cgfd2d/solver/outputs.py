"""Streaming NetCDF writers for snapshots, stations, and receiver lines."""

from __future__ import annotations

import os
from typing import Any, Dict

import torch
from netCDF4 import Dataset

from ..config.models import SimulationConfig, SourceConfig
from .strain import compute_strain_traces

def estimate_snapshot_bytes(cfg: SimulationConfig, steps: int) -> int:
    """Estimate total snapshot output size in bytes."""
    is_acoustic = cfg.medium.kind == 1
    total = 0
    for snap in cfg.snapshots:
        if steps <= snap.time_start:
            frames = 0
        else:
            frames = (steps - 1 - snap.time_start) // snap.time_increment + 1
        npoints = max(0, snap.count[0]) * max(0, snap.count[1])
        ncomp = 0
        if snap.save_velocity:
            ncomp += 2
        if snap.save_stress:
            ncomp += 1 if is_acoustic else 3
        if snap.save_strain and cfg.medium.kind in (2, 5):
            ncomp += 3
        total += frames * npoints * ncomp * 4
    return total


def _create_f4_variable(ds: Dataset, name: str, dims):
    return ds.createVariable(name, "f4", dims)


def _to_netcdf_array(value):
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.detach().cpu().contiguous().__array__()


class _SnapshotWriter:
    def __init__(self, directory: str, meta: Dict[str, Any]):
        self.meta = meta
        self.nk = int(meta["nk"])
        self.ni = int(meta["ni"])
        path = os.path.join(directory, f"{meta['name']}.nc")
        self.ds = Dataset(path, "w", format="NETCDF3_CLASSIC")
        self.ds.createDimension("time", None)
        self.ds.createDimension("k", self.nk)
        self.ds.createDimension("i", self.ni)
        self.time = _create_f4_variable(self.ds, "time", ("time",))
        self.variables = {}
        is_acoustic = int(meta["is_acoustic"]) == 1
        dims = ("time", "k", "i")
        if int(meta["out_vel"]) == 1:
            self.variables["Vx"] = _create_f4_variable(self.ds, "Vx", dims)
            self.variables["Vz"] = _create_f4_variable(self.ds, "Vz", dims)
        if int(meta["out_stress"]) == 1:
            if is_acoustic:
                self.variables["Tii"] = _create_f4_variable(
                    self.ds, "Tii", dims
                )
            else:
                for name in ("Txx", "Tzz", "Txz"):
                    self.variables[name] = _create_f4_variable(
                        self.ds, name, dims
                    )
        if int(meta["out_strain"]) == 1:
            if is_acoustic:
                self.ds.createVariable("Eii", "f4", dims)
            else:
                for name in ("Exx", "Ezz", "Exz"):
                    self.variables[name] = _create_f4_variable(
                        self.ds, name, dims
                    )
        self.ds.setncattr(
            "first_index_to_snapshot_output",
            torch.tensor([int(meta["i1_to_glob"]), int(meta["k1_to_glob"])],
                         dtype=torch.int32).__array__(),
        )
        self.ds.setncattr(
            "first_index_in_this_thread_with_ghosts",
            torch.tensor([int(meta["i1"]), int(meta["k1"])],
                         dtype=torch.int32).__array__(),
        )
        self.ds.setncattr(
            "index_stride_in_this_thread",
            torch.tensor([int(meta["di"]), int(meta["dk"])],
                         dtype=torch.int32).__array__(),
        )
        self.offset = 0

    def append(self, snap_chunk: Dict[str, Any]) -> None:
        nframes = len(snap_chunk["times"])
        if nframes == 0:
            return
        sl = slice(self.offset, self.offset + nframes)
        self.time[sl] = _to_netcdf_array(snap_chunk["times"])
        for name, var in self.variables.items():
            data = torch.as_tensor(snap_chunk[name], dtype=torch.float32)
            var[sl, :, :] = _to_netcdf_array(
                data.reshape(nframes, self.nk, self.ni)
            )
        self.offset += nframes

    def close(self) -> None:
        self.ds.close()


class _StationWriter:
    def __init__(self, directory: str, event: str,
                 stations: list, cmp_names: list, include_strain: bool):
        self.stations = stations
        self.cmp_names = list(cmp_names)
        self.include_strain = include_strain
        nsta = len(stations)
        self.nsta = nsta
        max_len = max([len(st["name"]) for st in stations] + [1])
        path = os.path.join(directory, f"{event}.stations.nc")
        self.ds = Dataset(path, "w", format="NETCDF3_CLASSIC")
        self.ds.createDimension("time", None)
        self.ds.createDimension("station", nsta)
        self.ds.createDimension("name_len", max_len)
        self.time = _create_f4_variable(self.ds, "time", ("time",))
        names_var = self.ds.createVariable(
            "station_name", "S1", ("station", "name_len")
        )
        buf = b"".join(
            st["name"].encode("utf-8")[:max_len].ljust(max_len, b" ")
            for st in stations
        )
        names_var[:] = [
            [bytes([c]) for c in buf[i * max_len:(i + 1) * max_len]]
            for i in range(nsta)
        ]
        x_var = _create_f4_variable(self.ds, "x", ("station",))
        z_var = _create_f4_variable(self.ds, "z", ("station",))
        x_var[:] = _to_netcdf_array(
            torch.tensor([st["x"] for st in stations], dtype=torch.float32)
        )
        z_var[:] = _to_netcdf_array(
            torch.tensor([st["z"] for st in stations], dtype=torch.float32)
        )
        self.variables = {
            name: _create_f4_variable(self.ds, name, ("time", "station"))
            for name in self.cmp_names
        }
        if include_strain:
            for name in ("Exx", "Ezz", "Exz"):
                self.variables[name] = _create_f4_variable(
                    self.ds, name, ("time", "station")
                )
        self.offset = 0

    def append(self, chunk: Dict[str, Any]) -> None:
        n = int(chunk["nsteps"])
        if n == 0:
            return
        sl = slice(self.offset, self.offset + n)
        self.time[sl] = _to_netcdf_array(chunk["times"])
        data = torch.as_tensor(chunk["receivers"], dtype=torch.float32)
        for icmp, name in enumerate(self.cmp_names):
            self.variables[name][sl, :] = _to_netcdf_array(
                data[:, icmp, :].T
            )
        if self.include_strain:
            exx = torch.empty((n, self.nsta), dtype=torch.float32)
            ezz = torch.empty((n, self.nsta), dtype=torch.float32)
            exz = torch.empty((n, self.nsta), dtype=torch.float32)
            for i, st in enumerate(self.stations):
                exx[:, i], ezz[:, i], exz[:, i] = compute_strain_traces(
                    data[i], float(st["lam0"]), float(st["mu0"])
                )
            self.variables["Exx"][sl, :] = _to_netcdf_array(exx)
            self.variables["Ezz"][sl, :] = _to_netcdf_array(ezz)
            self.variables["Exz"][sl, :] = _to_netcdf_array(exz)
        self.offset += n

    def close(self) -> None:
        self.ds.close()


class _LineWriter:
    def __init__(self, directory: str, event: str, line: Dict[str, Any],
                 cmp_names: list):
        self.cmp_names = list(cmp_names)
        self.line = line
        nr = int(line["nr"])
        self.nr = nr
        path = os.path.join(directory, f"{event}.{line['name']}.nc")
        self.ds = Dataset(path, "w", format="NETCDF3_CLASSIC")
        self.ds.createDimension("time", None)
        self.ds.createDimension("record", nr)
        self.time = _create_f4_variable(self.ds, "time", ("time",))
        seq_var = self.ds.createVariable("seq", "i4", ("record",))
        seq_var[:] = torch.tensor(
            line["recv_seq"], dtype=torch.int32
        ).__array__()
        x_var = _create_f4_variable(self.ds, "x", ("record",))
        z_var = _create_f4_variable(self.ds, "z", ("record",))
        x_var[:] = _to_netcdf_array(
            torch.tensor(line["recv_x"], dtype=torch.float32)
        )
        z_var[:] = _to_netcdf_array(
            torch.tensor(line["recv_z"], dtype=torch.float32)
        )
        self.variables = {
            name: _create_f4_variable(self.ds, name, ("time", "record"))
            for name in self.cmp_names
        }
        self.offset = 0

    def append(self, chunk: Dict[str, Any], data: torch.Tensor) -> None:
        n = int(chunk["nsteps"])
        if n == 0:
            return
        sl = slice(self.offset, self.offset + n)
        self.time[sl] = _to_netcdf_array(chunk["times"])
        arr = torch.as_tensor(data, dtype=torch.float32)
        for icmp, name in enumerate(self.cmp_names):
            self.variables[name][sl, :] = _to_netcdf_array(
                arr[:, icmp, :].T
            )
        self.offset += n

    def close(self) -> None:
        self.ds.close()


class OutputWriters:
    """Create all output files before the run and append each chunk."""

    def __init__(self, cfg: SimulationConfig, meta: Dict[str, Any],
                 src_cfg: SourceConfig):
        out_dir = cfg.output.directory
        os.makedirs(out_dir, exist_ok=True)
        self.snapshots = [
            _SnapshotWriter(out_dir, snap) for snap in meta["snapshots"]
        ]
        stations = meta["receivers"]
        self.stations = None
        if stations:
            self.stations = _StationWriter(
                out_dir, src_cfg.evtnm, stations, meta["cmp_names"],
                int(meta["medium_type"]) == 2,
            )
        self.lines = [
            _LineWriter(out_dir, src_cfg.evtnm, line, meta["cmp_names"])
            for line in meta["lines"]
        ]

    def write(self, chunk: Dict[str, Any]) -> None:
        for snap_chunk in chunk["snapshots"]:
            self.snapshots[int(snap_chunk["index"])].append(snap_chunk)
        if self.stations is not None:
            self.stations.append(chunk)
        for idx, line_data in enumerate(chunk["lines"]):
            self.lines[idx].append(chunk, line_data)

    def close(self) -> None:
        writers = [*self.snapshots, self.stations, *self.lines]
        for writer in writers:
            if writer is not None:
                writer.close()
