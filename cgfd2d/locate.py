"""Coordinate localization, depth conversion, and station resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import torch

if TYPE_CHECKING:
    from .grid import Grid


def _f32_t(value) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32)


def _is_inner(grid: Grid, i: int, k: int) -> bool:
    return grid.ni1 <= i <= grid.ni2 and grid.nk1 <= k <= grid.nk2


def _is_point_in_quad(px: torch.Tensor, py: torch.Tensor,
                      vertx: torch.Tensor, verty: torch.Tensor) -> bool:
    vx = torch.stack((vertx[0], vertx[1], vertx[3], vertx[2]))
    vy = torch.stack((verty[0], verty[1], verty[3], verty[2]))
    sum1 = _f32_t(0.0)
    sum2 = _f32_t(0.0)
    for i in range(4):
        j = 0 if i == 3 else i + 1
        ex = vx[j] - vx[i]
        ey = vy[j] - vy[i]
        pxv = px - vx[i]
        pyv = py - vy[i]
        cross = ex * pyv - ey * pxv
        sum1 = sum1 + cross
        sum2 = (
            sum2.to(torch.float64) + torch.abs(cross.to(torch.float64))
        ).to(torch.float32)
    if float(torch.abs(sum1.to(torch.float64))) - float(
        sum2.to(torch.float64)
    ) > 1e-6:
        return False
    return True


def _coord2index_sample(sx: torch.Tensor, sz: torch.Tensor,
                        points_x: torch.Tensor,
                        points_z: torch.Tensor) -> Tuple[float, float]:
    n1 = torch.arange(101, dtype=torch.float32)
    n3 = torch.arange(101, dtype=torch.float32)
    denom = _f32_t(100.0)
    lx1 = n1 / denom
    lx0 = _f32_t(1.0) - lx1
    lz1 = n3 / denom
    lz0 = _f32_t(1.0) - lz1
    # C++ loops kk (n3) then ii (n1), accumulating p0..p3.
    x_pt = (lx0[None, :] * lz0[:, None]) * points_x[0]
    x_pt = x_pt + (lx1[None, :] * lz0[:, None]) * points_x[1]
    x_pt = x_pt + (lx0[None, :] * lz1[:, None]) * points_x[2]
    x_pt = x_pt + (lx1[None, :] * lz1[:, None]) * points_x[3]
    z_pt = (lx0[None, :] * lz0[:, None]) * points_z[0]
    z_pt = z_pt + (lx1[None, :] * lz0[:, None]) * points_z[1]
    z_pt = z_pt + (lx0[None, :] * lz1[:, None]) * points_z[2]
    z_pt = z_pt + (lx1[None, :] * lz1[:, None]) * points_z[3]
    dx = sx - x_pt
    dz = sz - z_pt
    dist = torch.sqrt(dx * dx + dz * dz)
    flat = int(torch.argmin(dist))
    min_k = flat // 101
    min_i = flat % 101
    # Return fractional offsets relative to the cell lower-left corner; the
    # caller combines them with its small corner offset.  Do not add the
    # absolute grid index and subtract it later: float32 rounding at large
    # indices makes the weight depend on the process block origin.
    frac_i = _f32_t(min_i) / denom
    frac_k = _f32_t(min_k) / denom
    return float(frac_i), float(frac_k)


def depth_to_axis_values(xs: torch.Tensor, zs: torch.Tensor,
                         xmin: float, xmax: float, sx: float,
                         sz: float) -> float:
    """Existing depth-to-absolute-z algorithm on one surface coordinate row."""
    sx_t = _f32_t(sx)
    sz_t = _f32_t(sz)
    if float(sx_t) < xmin or float(sx_t) > xmax:
        return float(sz_t)
    x0 = xs[:-1]
    x1 = xs[1:]
    mask = (sx_t >= x0) & (sx_t < x1)
    idxs = torch.nonzero(mask, as_tuple=False).flatten()
    if idxs.numel() > 0:
        idx = int(idxs[-1])
        xa = xs[idx]
        xb = xs[idx + 1]
        za = zs[idx]
        zb = zs[idx + 1]
    else:
        xa = xb = _f32_t(0.0)
        za = zb = _f32_t(0.0)
    ztopo = ((sx_t - xb) / (xa - xb)) * za + (
        (sx_t - xa) / (xb - xa)
    ) * zb
    return float(ztopo - sz_t)


def coord_to_local_index(
    grid: Grid, sx: float, sz: float, local_claim: bool = False
) -> Tuple[int, int, int, float, float]:
    """Locate a physical point relative to the nearest grid node.

    Returns ``(inside, min_i, min_k, di, dk)`` where ``min_i/min_k`` are
    local-array indices of the nearest node and ``di/dk`` are the fractional
    offsets to the containing-cell parametric coordinate.  In serial/full
    grids the nearest node must be in the interior.  With ``local_claim=True``
    on an MPI block the nearest node may lie in a ghost layer so points in a
    cell crossing a process seam are still found; ownership is decided after
    shifting negative offsets to the containing cell's lower-left node in
    :func:`resolve_stations`.
    """
    sx_t = _f32_t(sx)
    sz_t = _f32_t(sz)
    if (float(sx_t) < grid.xmin or float(sx_t) > grid.xmax or
            float(sz_t) < grid.zmin or float(sz_t) > grid.zmax):
        return 0, -1000, -1000, 0.0, 0.0
    dx = grid.x - sx_t
    dz = grid.z - sz_t
    dist2 = dx * dx + dz * dz
    flat = int(torch.argmin(dist2))
    min_i = flat % grid.nx
    min_k = flat // grid.nx
    full_grid = (
        int(getattr(grid, "gi0", 0)) == 0 and
        int(getattr(grid, "gk0", 0)) == 0 and
        grid.ni == grid.global_ni and grid.nk == grid.global_nk
    )
    if (not local_claim or full_grid) and not _is_inner(
        grid, min_i, min_k
    ):
        return 0, -1000, -1000, 0.0, 0.0
    if local_claim and not (0 <= min_i < grid.nx and 0 <= min_k < grid.nz):
        return 0, -1000, -1000, 0.0, 0.0
    gi0 = int(getattr(grid, "gi0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    for kk in range(2):
        for ii in range(2):
            cur_i = min_i - 1 + ii
            cur_k = min_k - 1 + kk
            if local_claim and (
                cur_i < 0 or cur_i + 1 >= grid.nx or
                cur_k < 0 or cur_k + 1 >= grid.nz
            ):
                continue
            pxs = []
            pzs = []
            for n3 in range(2):
                for n1 in range(2):
                    gi = cur_i + n1
                    gk = cur_k + n3
                    pxs.append(grid.x[gk, gi])
                    pzs.append(grid.z[gk, gi])
            px = torch.stack(pxs)
            pz = torch.stack(pzs)
            if _is_point_in_quad(sx_t, sz_t, px, pz):
                frac_i, frac_k = _coord2index_sample(
                    sx_t, sz_t, px, pz
                )
                # absolute-index float32 weight rounding, using global
                # array indices so local blocks agree with the full grid
                si_curv = _f32_t(cur_i + gi0) + _f32_t(frac_i)
                sk_curv = _f32_t(cur_k + gk0) + _f32_t(frac_k)
                di = si_curv - _f32_t(min_i + gi0)
                dk = sk_curv - _f32_t(min_k + gk0)
                return 1, min_i, min_k, float(di), float(dk)
    return 1, -1000, -1000, 0.0, 0.0


def resolve_stations(grid: Grid, stations, local_claim: bool = False,
                     global_shape=None) -> Dict[str, object]:
    """Resolve station coordinates to grid nodes and interpolation weights.

    For physical stations on an MPI local block (``local_claim=True``), the
    containing cell is found from the nearest-node offsets returned by
    :func:`coord_to_local_index`; negative fractional offsets are shifted to
    the containing cell's lower-left node, and the station is claimed only if
    that lower-left node lies in the local interior.  Cells crossing process
    seams therefore belong to exactly one block (the one owning the
    lower-left node).  On a full/serial grid the legacy nearest-node-interior
    rule is preserved.  Index-coordinate stations are absolute indices and
    are claimed by the block whose local interior contains the node.
    """
    located = []
    skipped = []
    gi0 = int(getattr(grid, "gi0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    for st in stations:
        rx = _f32_t(st["x"])
        rz = _f32_t(st["z"])
        is_coord = int(st["is_coord"])
        rx_inc = _f32_t(0.0)
        rz_inc = _f32_t(0.0)
        if is_coord == 0:
            rx = rx + _f32_t(grid.fdx_nghosts)
            rz = rz + _f32_t(grid.fdz_nghosts)
            ix = int(float(rx))
            iz = int(float(rz))
            rx_inc = rx - _f32_t(ix)
            rz_inc = rz - _f32_t(iz)
            if local_claim:
                local_ix = ix - gi0
                local_iz = iz - gk0
                if not _is_inner(grid, local_ix, local_iz):
                    skipped.append(st["name"])
                    continue
                rx = grid.x[local_iz, local_ix]
                rz = grid.z[local_iz, local_ix]
                located.append({
                    "name": st["name"],
                    "x": float(rx),
                    "z": float(rz),
                    "di": float(rx_inc),
                    "dk": float(rz_inc),
                    "i": int(ix),
                    "k": int(iz),
                })
                continue
        else:
            # rxi/rzi are exact nearest-node-relative offsets computed from
            # the cell-local fractional sample (no large-index subtraction).
            _, ix, iz, rxi, rzi = coord_to_local_index(
                grid, float(rx), float(rz), local_claim=local_claim
            )
            rx_inc = _f32_t(rxi)
            rz_inc = _f32_t(rzi)
            if float(rx_inc) < 0.0:
                rx_inc = _f32_t(1.0) + rx_inc
                ix -= 1
            if float(rz_inc) < 0.0:
                rz_inc = _f32_t(1.0) + rz_inc
                iz -= 1
        if not _is_inner(grid, ix, iz):
            skipped.append(st["name"])
            continue
        if is_coord == 0:
            rx = grid.x[iz, ix]
            rz = grid.z[iz, ix]
            out_i, out_k = int(ix), int(iz)
        else:
            out_i = int(ix) + (gi0 if local_claim else 0)
            out_k = int(iz) + (gk0 if local_claim else 0)
        located.append({
            "name": st["name"],
            "x": float(rx),
            "z": float(rz),
            "di": float(rx_inc),
            "dk": float(rz_inc),
            "i": out_i,
            "k": out_k,
        })
    return {"stations": located, "skipped": skipped}
