"""Domain decomposition and MPI process-grid helpers for 2D runs.

Each point has a computation weight of 2 inside PML layers and 1 elsewhere.
The total weight ``W = N + L0 + L1`` is divided among the processes in the
direction, with possible remainder assigned to lower-numbered processes, and
contiguous point ranges are accumulated from left to right by weight.  Each
process owns a contiguous block in x and z; solver arrays add ``nghosts`` (3)
layers on every side.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


NGHOSTS = 3


@dataclass(frozen=True)
class AxisPartition:
    total: int
    pml_low: int
    pml_high: int
    nprocs: int
    nghosts: int
    starts: Tuple[int, ...]
    sizes: Tuple[int, ...]

    def local(self, coord: int) -> Tuple[int, int]:
        """Return ``(global_start, size)`` for process coordinate ``coord``."""
        return self.starts[coord], self.sizes[coord]

    def owner(self, global_index: int) -> int:
        if not (0 <= global_index < self.total):
            raise ValueError(
                f"global index {global_index} outside axis [0,{self.total})"
            )
        for coord, (s, n) in enumerate(zip(self.starts, self.sizes)):
            if s <= global_index < s + n:
                return coord
        raise AssertionError("partition does not cover global index")


def _axis_partition(total: int, pml_low: int, pml_high: int,
                    nprocs: int, nghosts: int = NGHOSTS) -> AxisPartition:
    if total <= 0:
        raise ValueError(f"grid size must be > 0, got {total}")
    if nprocs <= 0:
        raise ValueError(f"process count must be > 0, got {nprocs}")
    if pml_low < 0 or pml_high < 0:
        raise ValueError("PML layer counts must be >= 0")
    if pml_low + pml_high > total:
        raise ValueError(
            f"PML layers ({pml_low},{pml_high}) exceed axis size {total}"
        )
    total_weight = total + pml_low + pml_high
    avg, rem = divmod(total_weight, nprocs)
    min_points = 2 * nghosts
    if avg < min_points:
        raise ValueError(
            f"cannot split axis of {total} points over {nprocs} processes: "
            f"average {avg} < {min_points} (2*nghosts)"
        )
    if avg < pml_low or avg < pml_high:
        raise ValueError(
            f"cannot split axis of {total} points over {nprocs} processes: "
            f"average {avg} < PML layers ({pml_low},{pml_high})"
        )
    starts = []
    sizes = []
    cursor = 0
    cumulative = 0
    target = 0
    for coord in range(nprocs):
        start = cursor
        target += avg + (1 if coord < rem else 0)
        if coord == nprocs - 1:
            cursor = total
            cumulative = total_weight
        else:
            while cursor < total and cumulative < target:
                weight = 2 if (
                    cursor < pml_low or cursor >= total - pml_high
                ) else 1
                cumulative += weight
                cursor += 1
        n = cursor - start
        if n < min_points:
            raise ValueError(
                f"process {coord} on axis of {total} points gets {n} "
                f"points (< {min_points})"
            )
        if coord == 0 and n < pml_low:
            raise ValueError(
                f"process 0 on axis of {total} points gets {n} points "
                f"(< PML layers {pml_low})"
            )
        if coord == nprocs - 1 and n < pml_high:
            raise ValueError(
                f"last process on axis of {total} points gets {n} points "
                f"(< PML layers {pml_high})"
            )
        starts.append(start)
        sizes.append(n)
    if sum(sizes) != total:
        raise AssertionError(
            f"partition sizes [{sizes}] sum to {sum(sizes)}, expected {total}"
        )
    return AxisPartition(
        total=total,
        pml_low=pml_low,
        pml_high=pml_high,
        nprocs=nprocs,
        nghosts=nghosts,
        starts=tuple(starts),
        sizes=tuple(sizes),
    )


@dataclass(frozen=True)
class Partition:
    global_ni: int
    global_nk: int
    npx: int
    npz: int
    x: AxisPartition
    z: AxisPartition

    @property
    def nprocs(self) -> int:
        return self.npx * self.npz

    def rank(self, ix: int, iz: int) -> int:
        # MPI Cartesian (row-major) ordering for dims [npx, npz]: the last
        # dimension varies fastest.
        return ix * self.npz + iz

    def coords(self, rank: int) -> Tuple[int, int]:
        if not 0 <= rank < self.nprocs:
            raise ValueError(f"rank {rank} outside [0,{self.nprocs})")
        return rank // self.npz, rank % self.npz

    def block(self, ix: int, iz: int) -> Tuple[int, int, int, int]:
        xi0, xni = self.x.local(ix)
        zk0, znk = self.z.local(iz)
        return xi0, zk0, xni, znk

    def neighbors(self, ix: int, iz: int) -> Dict[str, Optional[int]]:
        def at(cx: int, cz: int) -> Optional[int]:
            if cx < 0 or cx >= self.npx or cz < 0 or cz >= self.npz:
                return None
            return self.rank(cx, cz)

        return {
            "x_low": at(ix - 1, iz),
            "x_high": at(ix + 1, iz),
            "z_low": at(ix, iz - 1),
            "z_high": at(ix, iz + 1),
        }

    def owner(self, gi: int, gk: int) -> int:
        ix = self.x.owner(gi)
        iz = self.z.owner(gk)
        return self.rank(ix, iz)


def pml_layers_from_boundaries(boundaries) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Extract ``((x_low, x_high), (z_low, z_high))`` CFSPML layer counts."""
    def layers(side) -> int:
        if getattr(side, "type", "none") == "cfspml":
            return int(side.number_of_layers)
        return 0

    return (
        (layers(boundaries.x_left), layers(boundaries.x_right)),
        (layers(boundaries.z_bottom), layers(boundaries.z_top)),
    )


def make_partition(shape: Tuple[int, int], nprocs: int,
                   boundaries=None, process_grid: Optional[Tuple[int, int]] = None,
                   nghosts: int = NGHOSTS) -> Partition:
    """Build a Cartesian x/z decomposition for ``shape=(ni, nk)``."""
    ni, nk = int(shape[0]), int(shape[1])
    if shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"grid shape must be positive, got {shape}")
    if nprocs <= 0:
        raise ValueError(f"process count must be > 0, got {nprocs}")
    if boundaries is None:
        pml_x = (0, 0)
        pml_z = (0, 0)
    else:
        pml_x, pml_z = pml_layers_from_boundaries(boundaries)
    if process_grid is None:
        raise ValueError(
            "process_grid must be configured explicitly via "
            "parallel.process_grid"
        )
    npx, npz = int(process_grid[0]), int(process_grid[1])
    if npx <= 0 or npz <= 0 or npx * npz != nprocs:
        raise ValueError(
            f"process grid {process_grid} must be positive and multiply "
            f"to {nprocs}"
        )
    xpart = _axis_partition(ni, pml_x[0], pml_x[1], npx, nghosts=nghosts)
    zpart = _axis_partition(nk, pml_z[0], pml_z[1], npz, nghosts=nghosts)
    return Partition(
        global_ni=ni,
        global_nk=nk,
        npx=npx,
        npz=npz,
        x=xpart,
        z=zpart,
    )


# Launcher-specific environment markers only; scheduler allocation variables
# such as SLURM_NTASKS do not imply that this process was started by mpirun.
_MPI_ENV_KEYS = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_RANK",
    "MV2_COMM_WORLD_SIZE",
)



_LOCAL_RANK_ENV = (
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "PMI_LOCAL_RANK",
    "SLURM_LOCALID",
)


def local_rank_from_env():
    for name in _LOCAL_RANK_ENV:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            continue
        try:
            value = int(raw.strip())
        except ValueError:
            continue
        if value >= 0:
            return value
    return None


def mpi_local_rank(rank=None) -> int:
    """Return zero-based rank within the current node (or local-rank index)."""
    value = local_rank_from_env()
    if value is not None:
        return value
    my_rank = 0 if rank is None else int(rank)
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        if int(comm.Get_size()) <= 1:
            return my_rank
        host = MPI.Get_processor_name()
        names = comm.allgather(host)
        return sum(1 for i in range(my_rank) if names[i] == host)
    except Exception:
        return my_rank


def mpi_launched() -> bool:
    """Return True only when the process was started by an MPI launcher."""
    return any(key in os.environ for key in _MPI_ENV_KEYS)


class ParallelContext:
    """Runtime MPI context (Cartesian communicator plus local domain)."""

    def __init__(self, comm, partition: Partition, rank: int, size: int,
                 ix: int, iz: int, block, physical, neighbors):
        self.comm = comm
        self.partition = partition
        self.rank = int(rank)
        self.size = int(size)
        self.ix = int(ix)
        self.iz = int(iz)
        self.block = tuple(int(v) for v in block)
        self.physical = tuple(bool(v) for v in physical)
        self.neighbors = dict(neighbors)

    @property
    def gi0(self) -> int:
        return self.block[0]

    @property
    def gk0(self) -> int:
        return self.block[1]

    @property
    def ni(self) -> int:
        return self.block[2]

    @property
    def nk(self) -> int:
        return self.block[3]

    @classmethod
    def create(cls, cfg) -> Optional["ParallelContext"]:
        if not mpi_launched():
            return None
        from mpi4py import MPI

        world = MPI.COMM_WORLD
        size = world.Get_size()
        if cfg.parallel is None:
            raise ValueError(
                "parallel.process_grid must be set in configuration when "
                "running under MPI"
            )
        process_grid = cfg.parallel.process_grid
        if process_grid[0] * process_grid[1] != size:
            raise ValueError(
                f"parallel.process_grid {list(process_grid)} product "
                f"{process_grid[0] * process_grid[1]} does not match "
                f"MPI process count {size}"
            )
        partition = make_partition(
            cfg.grid.shape, size, cfg.boundaries,
            process_grid=process_grid,
        )
        cart = world.Create_cart(
            [partition.npx, partition.npz],
            periods=[False, False],
            reorder=False,
        )
        rank = cart.Get_rank()
        ix, iz = cart.Get_coords(rank)
        if partition.rank(ix, iz) != rank:
            raise RuntimeError("MPI Cartesian rank ordering mismatch")
        block = partition.block(ix, iz)
        physical = (
            ix == 0,
            ix == partition.npx - 1,
            iz == 0,
            iz == partition.npz - 1,
        )
        neighbors = partition.neighbors(ix, iz)
        return cls(cart, partition, rank, size, ix, iz, block, physical,
                   neighbors)

    def attach_grid(self, gd) -> None:
        gd.mpi_launched = True
        gd.mpi_rank = self.rank
        gd.mpi_size = self.size
        gd.npx = self.partition.npx
        gd.npz = self.partition.npz
        gd.neigh_x_low = (-1 if self.neighbors["x_low"] is None
                          else int(self.neighbors["x_low"]))
        gd.neigh_x_high = (-1 if self.neighbors["x_high"] is None
                           else int(self.neighbors["x_high"]))
        gd.neigh_z_low = (-1 if self.neighbors["z_low"] is None
                          else int(self.neighbors["z_low"]))
        gd.neigh_z_high = (-1 if self.neighbors["z_high"] is None
                           else int(self.neighbors["z_high"]))
        gd.x_part_starts = list(self.partition.x.starts)
        gd.x_part_sizes = list(self.partition.x.sizes)
        gd.z_part_starts = list(self.partition.z.starts)
        gd.z_part_sizes = list(self.partition.z.sizes)

    def allreduce_min(self, value: float) -> float:
        from mpi4py import MPI

        return float(self.comm.allreduce(float(value), op=MPI.MIN))

    def allreduce_max(self, value: float) -> float:
        from mpi4py import MPI

        return float(self.comm.allreduce(float(value), op=MPI.MAX))

    def gather_to_root(self, obj: Any) -> Optional[Any]:
        return self.comm.gather(obj, root=0)

    def allgather(self, obj: Any):
        return self.comm.allgather(obj)


def local_boundary_dict(boundary_cfg, physical) -> Dict[str, Dict[str, Any]]:
    """Return boundary settings active on this process.

    Sides that are process-grid splits (not global physical boundaries) are
    disabled on this rank; physical outer sides keep their configured BC.
    """
    full = boundary_cfg.to_dict()
    names = ("x_left", "x_right", "z_bottom", "z_top")
    disabled = {
        "pml": 0, "ablexp": 0, "free_surf": 0, "num_layers": 0,
        "alpha_max": 0.0, "beta_max": 0.0, "ref_vel": 0.0,
    }
    out = {}
    for idx, name in enumerate(names):
        out[name] = dict(full[name]) if physical[idx] else dict(disabled)
    return out
