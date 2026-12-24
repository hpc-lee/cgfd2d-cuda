"""Prepared solver inputs passed from Python to C++ in one structure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SolverInputs:
    # Grid layout and full-grid tensors (including ghost cells).
    ni: int
    nk: int
    nx: int
    nz: int
    ni1: int
    ni2: int
    nk1: int
    nk2: int
    fdx_nghosts: int
    fdz_nghosts: int
    xmin: float
    xmax: float
    zmin: float
    zmax: float
    x: torch.Tensor
    z: torch.Tensor
    jac: torch.Tensor
    xi_x: torch.Tensor
    xi_z: torch.Tensor
    zeta_x: torch.Tensor
    zeta_z: torch.Tensor
    metric_cart: int = 0
    metric_cart_x_xi: Any = None
    metric_cart_x_zt: Any = None
    metric_cart_z_xi: Any = None
    metric_cart_z_zt: Any = None
    fd: Any = None
    source: Any = None
    global_ni: int = 0
    global_nk: int = 0
    gi0: int = 0
    gk0: int = 0
    physical_left: bool = True
    physical_right: bool = True
    physical_bottom: bool = True
    physical_top: bool = True
    mpi_rank: int = 0
    mpi_size: int = 1
    mpi_launched: bool = False
    npx: int = 1
    npz: int = 1
    neigh_x_low: int = -1
    neigh_x_high: int = -1
    neigh_z_low: int = -1
    neigh_z_high: int = -1
    global_xmin: float = 0.0
    global_xmax: float = 0.0
    global_zmin: float = 0.0
    global_zmax: float = 0.0

    @classmethod
    def from_grid_and_fd(cls, grid, fd_tables) -> "SolverInputs":
        physical = getattr(grid, "physical", (True, True, True, True))
        return cls(
            ni=grid.ni,
            nk=grid.nk,
            nx=grid.nx,
            nz=grid.nz,
            ni1=grid.ni1,
            ni2=grid.ni2,
            nk1=grid.nk1,
            nk2=grid.nk2,
            fdx_nghosts=grid.fdx_nghosts,
            fdz_nghosts=grid.fdz_nghosts,
            xmin=float(grid.xmin),
            xmax=float(grid.xmax),
            zmin=float(grid.zmin),
            zmax=float(grid.zmax),
            x=grid.x,
            z=grid.z,
            jac=grid.jac,
            xi_x=grid.xi_x,
            xi_z=grid.xi_z,
            zeta_x=grid.zeta_x,
            zeta_z=grid.zeta_z,
            metric_cart=int(getattr(grid, "metric_cart", 0)),
            metric_cart_x_xi=getattr(grid, "metric_cart_x_xi", None),
            metric_cart_x_zt=getattr(grid, "metric_cart_x_zt", None),
            metric_cart_z_xi=getattr(grid, "metric_cart_z_xi", None),
            metric_cart_z_zt=getattr(grid, "metric_cart_z_zt", None),
            fd=fd_tables,
            global_ni=int(getattr(grid, "global_ni", grid.ni)),
            global_nk=int(getattr(grid, "global_nk", grid.nk)),
            gi0=int(getattr(grid, "gi0", 0)),
            gk0=int(getattr(grid, "gk0", 0)),
            physical_left=bool(physical[0]),
            physical_right=bool(physical[1]),
            physical_bottom=bool(physical[2]),
            physical_top=bool(physical[3]),
            mpi_rank=int(getattr(grid, "mpi_rank", 0)),
            mpi_size=int(getattr(grid, "mpi_size", 1)),
            mpi_launched=bool(getattr(grid, "mpi_launched", False)),
            npx=int(getattr(grid, "npx", 1)),
            npz=int(getattr(grid, "npz", 1)),
            neigh_x_low=int(getattr(grid, "neigh_x_low", -1)),
            neigh_x_high=int(getattr(grid, "neigh_x_high", -1)),
            neigh_z_low=int(getattr(grid, "neigh_z_low", -1)),
            neigh_z_high=int(getattr(grid, "neigh_z_high", -1)),
            global_xmin=float(getattr(grid, "global_xmin", grid.xmin)),
            global_xmax=float(getattr(grid, "global_xmax", grid.xmax)),
            global_zmin=float(getattr(grid, "global_zmin", grid.zmin)),
            global_zmax=float(getattr(grid, "global_zmax", grid.zmax)),
        )
