"""Python-side MPI communication for halo exchange and output gathering.

C++ owns the wavefield and provides pack/unpack kernels for the halo slabs.
All MPI traffic uses mpi4py with communicators created in ``parallel.py``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from .contract import SNAPSHOT_META_FIELD_KEYS, snapshot_fields, validate_halo_plan


class HaloExchange:
    """Nonblocking x-then-z halo exchange around a C++ Simulation."""

    _TAG_X_LEFT_RECV = 101
    _TAG_X_RIGHT_RECV = 102
    _TAG_X_LEFT_SEND = 102
    _TAG_X_RIGHT_SEND = 101
    _TAG_Z_LOW_RECV = 104
    _TAG_Z_HIGH_RECV = 103
    _TAG_Z_LOW_SEND = 103
    _TAG_Z_HIGH_SEND = 104

    def __init__(self, sim, parallel):
        self.sim = sim
        self.active = False
        self.comm = None
        self._mpi = None
        self._float = None
        self._x_reqs = []
        self._z_reqs = []
        if parallel is None or parallel.size <= 1:
            return
        plan = sim.halo_plan()
        validate_halo_plan(plan)
        if not bool(plan["active"]):
            return
        from mpi4py import MPI

        self._mpi = MPI
        self._float = MPI.FLOAT
        self.comm = parallel.comm
        self.neighbors = tuple(int(v) for v in plan["neighbors"])
        self.xcount = int(plan["xcount"])
        self.zcount = int(plan["zcount"])
        self.send_bufs = [
            torch.empty(self.xcount, dtype=torch.float32),
            torch.empty(self.xcount, dtype=torch.float32),
            torch.empty(self.zcount, dtype=torch.float32),
            torch.empty(self.zcount, dtype=torch.float32),
        ]
        self.recv_bufs = [
            torch.empty(self.xcount, dtype=torch.float32),
            torch.empty(self.xcount, dtype=torch.float32),
            torch.empty(self.zcount, dtype=torch.float32),
            torch.empty(self.zcount, dtype=torch.float32),
        ]
        self.active = True

    def _irecv(self, buf: torch.Tensor, source: int, tag: int):
        return self.comm.Irecv(
            [buf, self._float], source=source, tag=tag
        )

    def _isend(self, buf: torch.Tensor, dest: int, tag: int):
        return self.comm.Isend(
            [buf, self._float], dest=dest, tag=tag
        )

    def begin(self) -> None:
        if not self.active:
            return
        gx_low, gx_high, _, _ = self.neighbors
        self._x_reqs = []
        if gx_low >= 0:
            self._x_reqs.append(self._irecv(
                self.recv_bufs[0], gx_low, self._TAG_X_LEFT_RECV
            ))
        if gx_high >= 0:
            self._x_reqs.append(self._irecv(
                self.recv_bufs[1], gx_high, self._TAG_X_RIGHT_RECV
            ))

    def send(self, stage_kind: int) -> None:
        if not self.active:
            return
        self.sim.halo_pack_x(stage_kind, self.send_bufs[0], self.send_bufs[1])
        gx_low, gx_high, _, _ = self.neighbors
        if gx_low >= 0:
            self._x_reqs.append(self._isend(
                self.send_bufs[0], gx_low, self._TAG_X_LEFT_SEND
            ))
        if gx_high >= 0:
            self._x_reqs.append(self._isend(
                self.send_bufs[1], gx_high, self._TAG_X_RIGHT_SEND
            ))

    def finish(self, stage_kind: int) -> None:
        if not self.active:
            return
        if self._x_reqs:
            self._mpi.Request.Waitall(self._x_reqs)
            self._x_reqs = []
        self.sim.halo_unpack_x(stage_kind, self.recv_bufs[0], self.recv_bufs[1])

        _, _, gz_low, gz_high = self.neighbors
        self._z_reqs = []
        if gz_low >= 0:
            self._z_reqs.append(self._irecv(
                self.recv_bufs[2], gz_low, self._TAG_Z_LOW_RECV
            ))
        if gz_high >= 0:
            self._z_reqs.append(self._irecv(
                self.recv_bufs[3], gz_high, self._TAG_Z_HIGH_RECV
            ))
        self.sim.halo_pack_z(stage_kind, self.send_bufs[2], self.send_bufs[3])
        if gz_low >= 0:
            self._z_reqs.append(self._isend(
                self.send_bufs[2], gz_low, self._TAG_Z_LOW_SEND
            ))
        if gz_high >= 0:
            self._z_reqs.append(self._isend(
                self.send_bufs[3], gz_high, self._TAG_Z_HIGH_SEND
            ))
        if self._z_reqs:
            self._mpi.Request.Waitall(self._z_reqs)
            self._z_reqs = []
        self.sim.halo_unpack_z(stage_kind, self.recv_bufs[2], self.recv_bufs[3])


def complete_parallel_metadata(meta: Dict[str, Any], parallel) -> Dict[str, Any]:
    """Combine rank-local receiver stiffness and line coordinates on all ranks."""
    if parallel is None or parallel.size <= 1:
        return meta
    receivers = meta.get("receivers", [])
    local_recv = [
        (idx, float(rec["lam0"]), float(rec["mu0"]))
        for idx, rec in enumerate(receivers)
        if rec.get("owned")
    ]
    for part in parallel.allgather(local_recv):
        for idx, lam0, mu0 in part:
            receivers[idx]["lam0"] = lam0
            receivers[idx]["mu0"] = mu0

    lines = meta.get("lines", [])
    local_lines = []
    for l_idx, line in enumerate(lines):
        recv_x = line["recv_x"]
        recv_z = line["recv_z"]
        for slot in line.get("local_slots", []):
            slot = int(slot)
            local_lines.append(
                (l_idx, slot, float(recv_x[slot]), float(recv_z[slot]))
            )
    for part in parallel.allgather(local_lines):
        for l_idx, slot, x, z in part:
            lines[l_idx]["recv_x"][slot] = x
            lines[l_idx]["recv_z"][slot] = z
    return meta


def _snapshot_fields(info: Dict[str, Any]) -> List[str]:
    return list(snapshot_fields(info))


def gather_chunk_outputs(local_chunk: Dict[str, Any], parallel,
                         meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Gather local output chunks to rank 0 and assemble serial-layout chunks.

    Small metadata/station/line records travel in a pickled header; snapshot
    fields are exchanged with buffer-based ``Gatherv`` so large grids do not
    pay Python pickling overhead for full 2D/3D arrays.
    """
    if parallel is None or parallel.size <= 1:
        return local_chunk
    from mpi4py import MPI

    comm = parallel.comm
    is_root = parallel.rank == 0
    header = dict(local_chunk)
    header["snapshots"] = [
        {key: snap[key] for key in SNAPSHOT_META_FIELD_KEYS if key in snap}
        for snap in local_chunk.get("snapshots", [])
    ]
    headers = comm.gather(header, root=0)

    local_snaps = {
        int(snap["index"]): snap
        for snap in local_chunk.get("snapshots", [])
    }
    snap_info_list = meta.get("snapshots", [])
    arrays_by_sn: List[Dict[str, torch.Tensor]] = [{} for _ in snap_info_list]
    for sn_idx, info in enumerate(snap_info_list):
        local_snap = local_snaps.get(sn_idx)
        nframes = (
            int(local_snap["times"].numel())
            if local_snap is not None else 0
        )
        global_nk = int(info["nk"])
        global_ni = int(info["ni"])
        fields = _snapshot_fields(info)
        if nframes == 0:
            if is_root:
                for field in fields:
                    arrays_by_sn[sn_idx][field] = torch.zeros(
                        (0, global_nk, global_ni), dtype=torch.float32
                    )
            continue
        for field in fields:
            send_flat = local_snap[field].reshape(-1)
            if is_root:
                counts = []
                displs = []
                cursor = 0
                for rank_header in headers:
                    h_snap = next(
                        (s for s in rank_header["snapshots"]
                         if int(s["index"]) == sn_idx),
                        None,
                    )
                    count = 0
                    if h_snap is not None and bool(h_snap.get("local_active", 0)):
                        lni = int(h_snap.get("local_ni", 0))
                        lnk = int(h_snap.get("local_nk", 0))
                        if lni > 0 and lnk > 0:
                            count = nframes * lnk * lni
                    counts.append(count)
                    displs.append(cursor)
                    cursor += count
                recv_flat = torch.empty(cursor, dtype=torch.float32)
                comm.Gatherv(
                    [send_flat, MPI.FLOAT],
                    [recv_flat, counts, displs, MPI.FLOAT],
                    root=0,
                )
                arr = torch.zeros(
                    (nframes, global_nk, global_ni), dtype=torch.float32
                )
                for rank_header, count, disp in zip(headers, counts, displs):
                    if count == 0:
                        continue
                    h_snap = next(
                        (s for s in rank_header["snapshots"]
                         if int(s["index"]) == sn_idx)
                    )
                    lni = int(h_snap["local_ni"])
                    lnk = int(h_snap["local_nk"])
                    i0 = int(h_snap["local_i0"])
                    k0 = int(h_snap["local_k0"])
                    segment = recv_flat[disp:disp + count].reshape(
                        nframes, lnk, lni
                    )
                    arr[:, k0:k0 + lnk, i0:i0 + lni] = segment
                arrays_by_sn[sn_idx][field] = arr
            else:
                comm.Gatherv([send_flat, MPI.FLOAT], None, root=0)

    if not is_root:
        return None
    root = headers[0]
    out: Dict[str, Any] = {
        "start_step": root["start_step"],
        "nsteps": root["nsteps"],
        "times": root["times"],
    }

    nsteps = int(root["nsteps"])
    ncmp = int(meta["ncmp"])
    nsta = len(meta.get("receivers", []))
    receivers = torch.zeros((nsta, ncmp, nsteps), dtype=torch.float32)
    for part in headers:
        slots = part.get("receiver_slots", [])
        if slots:
            idx = torch.tensor(slots, dtype=torch.long)
            receivers[idx] = part["receivers"]
    out["receivers"] = receivers

    lines_out = []
    for l_idx, info in enumerate(meta.get("lines", [])):
        nr = int(info["nr"])
        arr = torch.zeros((nr, ncmp, nsteps), dtype=torch.float32)
        for part in headers:
            line_slots = part.get("line_slots", [])
            if l_idx < len(line_slots) and line_slots[l_idx]:
                slots = line_slots[l_idx]
                idx = torch.tensor(slots, dtype=torch.long)
                arr[idx] = part["lines"][l_idx]
        lines_out.append(arr)
    out["lines"] = lines_out

    snapshots_out = []
    for sn_idx, info in enumerate(snap_info_list):
        root_snap = next(
            (s for s in root["snapshots"] if int(s["index"]) == sn_idx),
            None,
        )
        times = (
            root_snap["times"] if root_snap is not None
            else torch.zeros(0, dtype=torch.float32)
        )
        snap_out: Dict[str, Any] = {
            "index": sn_idx,
            "name": info["name"],
            "times": times,
        }
        snap_out.update(arrays_by_sn[sn_idx])
        snapshots_out.append(snap_out)
    out["snapshots"] = snapshots_out
    return out
