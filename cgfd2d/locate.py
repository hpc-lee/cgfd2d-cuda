"""Coordinate localization, depth conversion, and station resolution."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Tuple

import torch

if TYPE_CHECKING:
    from .grid import Grid


_OUTSIDE_RESULT = (0, -1000, -1000, 0.0, 0.0, -1000, -1000)
_TILE_COUNT = 8


def _f32_t(value) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32)


def _is_inner(grid: Grid, i: int, k: int) -> bool:
    return grid.ni1 <= i <= grid.ni2 and grid.nk1 <= k <= grid.nk2


def _is_point_in_quad(px: torch.Tensor, py: torch.Tensor,
                      vertx: torch.Tensor, verty: torch.Tensor) -> bool:
    """Convex quadrilateral containment test with boundary inclusion.

    The four vertices are ordered counter-clockwise along the cell boundary
    as ``vertx[0], vertx[1], vertx[3], vertx[2]``.  The test works for both
    coordinate orientations (z increasing or decreasing with ``k``) by
    checking every edge against the polygon's signed area orientation.
    """
    vx = [float(vertx[i]) for i in (0, 1, 3, 2)]
    vy = [float(verty[i]) for i in (0, 1, 3, 2)]
    px_f = float(px)
    py_f = float(py)
    area = 0.0
    for i in range(4):
        j = 0 if i == 3 else i + 1
        area += vx[i] * vy[j] - vx[j] * vy[i]
    if abs(area) <= 1.0e-20:
        return False
    orient = 1.0 if area > 0.0 else -1.0
    scale = max(max(vx) - min(vx), max(vy) - min(vy))
    coord_scale = max(
        max(abs(v) for v in vx), max(abs(v) for v in vy),
        abs(px_f), abs(py_f), 1.0,
    )
    # Tolerance in physical distance: half-ulp of float32 coordinates plus
    # a small relative cell-size term so boundary points are accepted.
    tol = (
        4.0 * 1.1920929e-7 * coord_scale
        + 1.0e-9 * max(scale, 1.0)
    )
    for i in range(4):
        j = 0 if i == 3 else i + 1
        ex = vx[j] - vx[i]
        ey = vy[j] - vy[i]
        edge_len = math.hypot(ex, ey)
        if edge_len <= 1.0e-15:
            return False
        cross = ex * (py_f - vy[i]) - ey * (px_f - vx[i])
        if orient * cross < -tol * edge_len:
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
    frac_i = _f32_t(min_i) / denom
    frac_k = _f32_t(min_k) / denom
    return float(frac_i), float(frac_k)


def _cell_corners(grid: Grid, ci: int, ck: int
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the four cell corners in the order used by the sampler."""
    x = grid.x
    z = grid.z
    points_x = torch.stack((
        x[ck, ci], x[ck, ci + 1],
        x[ck + 1, ci], x[ck + 1, ci + 1],
    ))
    points_z = torch.stack((
        z[ck, ci], z[ck, ci + 1],
        z[ck + 1, ci], z[ck + 1, ci + 1],
    ))
    return points_x, points_z


def _cell_global_valid(grid: Grid, ci: int, ck: int) -> bool:
    """True when the local cell is a physical cell of the global grid.

    Local grid/cell indices include the three ghost layers.  Global physical
    cell lower-left indices range from 0 to ``global_n - 2``.
    """
    gi = int(getattr(grid, "gi0", 0)) + ci - int(grid.ni1)
    gk = int(getattr(grid, "gk0", 0)) + ck - int(grid.nk1)
    return (
        0 <= gi <= int(grid.global_ni) - 2
        and 0 <= gk <= int(grid.global_nk) - 2
    )


def _cell_owned_by_rank(grid: Grid, ci: int, ck: int) -> bool:
    """Cell ownership: its lower-left node must belong to this block."""
    return (
        int(grid.ni1) <= ci <= int(grid.ni2)
        and int(grid.nk1) <= ck <= int(grid.nk2)
    )


def _tile_ranges(n_cells: int, start: int) -> Tuple[list, list]:
    if n_cells <= 0:
        return [], []
    avg, rem = divmod(n_cells, _TILE_COUNT)
    starts = []
    ends = []
    cursor = start
    for tile in range(_TILE_COUNT):
        count = avg + (1 if tile < rem else 0)
        starts.append(cursor)
        ends.append(cursor + count - 1)
        cursor += count
    return starts, ends


def _valid_cell_ranges(grid: Grid) -> Tuple[int, int, int, int]:
    """Local lower-left cell indices that are globally valid physical cells."""
    gi0 = int(getattr(grid, "gi0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    ni1 = int(grid.ni1)
    nk1 = int(grid.nk1)
    ci_lo = max(0, ni1 - gi0)
    ci_hi = min(
        int(grid.nx) - 2,
        int(grid.global_ni) - 2 + ni1 - gi0,
    )
    ck_lo = max(0, nk1 - gk0)
    ck_hi = min(
        int(grid.nz) - 2,
        int(grid.global_nk) - 2 + nk1 - gk0,
    )
    return ci_lo, ci_hi, ck_lo, ck_hi


def _ensure_tile_info(grid: Grid) -> Dict[str, object]:
    """Cache 2-D tile bounding boxes and lazy tile cell AABBs."""
    cache = getattr(grid, "_locate_tile_cache", None)
    if cache is not None:
        return cache
    ci_lo, ci_hi, ck_lo, ck_hi = _valid_cell_ranges(grid)
    ci_starts, ci_ends = _tile_ranges(
        ci_hi - ci_lo + 1 if ci_hi >= ci_lo else 0, ci_lo
    )
    ck_starts, ck_ends = _tile_ranges(
        ck_hi - ck_lo + 1 if ck_hi >= ck_lo else 0, ck_lo
    )
    tile_bounds = [[None] * _TILE_COUNT for _ in range(_TILE_COUNT)]
    if ci_hi >= ci_lo and ck_hi >= ck_lo:
        x = grid.x
        z = grid.z
        for kt in range(_TILE_COUNT):
            ck0, ck1 = ck_starts[kt], ck_ends[kt]
            if ck0 > ck1:
                continue
            for it in range(_TILE_COUNT):
                ci0, ci1 = ci_starts[it], ci_ends[it]
                if ci0 > ci1:
                    continue
                xs = x[ck0:ck1 + 2, ci0:ci1 + 2]
                zs = z[ck0:ck1 + 2, ci0:ci1 + 2]
                tile_bounds[kt][it] = (
                    float(xs.min()), float(xs.max()),
                    float(zs.min()), float(zs.max()),
                )
    cache = {
        "empty": ci_hi < ci_lo or ck_hi < ck_lo,
        "ci_starts": ci_starts,
        "ci_ends": ci_ends,
        "ck_starts": ck_starts,
        "ck_ends": ck_ends,
        "tile_bounds": tile_bounds,
        "cell_bounds": {},
    }
    grid._locate_tile_cache = cache
    return cache


def _tile_containing_cell(
    grid: Grid, sx_t: torch.Tensor, sz_t: torch.Tensor,
):
    """Search all local globally valid physical cells with tile AABBs.

    Cells are grouped into 8x8 tiles, filtered by tile and cell AABBs, then
    checked exactly with `_is_point_in_quad`.  The lexicographically largest
    containing cell is returned so on-boundary points keep the same
    canonical ownership.
    """
    cache = _ensure_tile_info(grid)
    if bool(cache["empty"]):
        return None
    ci_starts = cache["ci_starts"]
    ci_ends = cache["ci_ends"]
    ck_starts = cache["ck_starts"]
    ck_ends = cache["ck_ends"]
    tile_bounds = cache["tile_bounds"]
    cell_bounds_cache = cache["cell_bounds"]
    sx_f = float(sx_t)
    sz_f = float(sz_t)
    x = grid.x
    z = grid.z
    best_i = -1000
    best_k = -1000
    best_key = None
    best_px = None
    best_pz = None
    for kt in range(_TILE_COUNT):
        ck0, ck1 = ck_starts[kt], ck_ends[kt]
        if ck0 > ck1:
            continue
        for it in range(_TILE_COUNT):
            ci0, ci1 = ci_starts[it], ci_ends[it]
            if ci0 > ci1:
                continue
            bounds = tile_bounds[kt][it]
            if bounds is None:
                continue
            if (sx_f < bounds[0] or sx_f > bounds[1] or
                    sz_f < bounds[2] or sz_f > bounds[3]):
                continue
            tile_key = (kt, it)
            cell_bounds = cell_bounds_cache.get(tile_key)
            if cell_bounds is None:
                xs = x[ck0:ck1 + 2, ci0:ci1 + 2]
                zs = z[ck0:ck1 + 2, ci0:ci1 + 2]
                xmin = torch.minimum(
                    torch.minimum(xs[:-1, :-1], xs[:-1, 1:]),
                    torch.minimum(xs[1:, :-1], xs[1:, 1:]),
                )
                xmax = torch.maximum(
                    torch.maximum(xs[:-1, :-1], xs[:-1, 1:]),
                    torch.maximum(xs[1:, :-1], xs[1:, 1:]),
                )
                zmin = torch.minimum(
                    torch.minimum(zs[:-1, :-1], zs[:-1, 1:]),
                    torch.minimum(zs[1:, :-1], zs[1:, 1:]),
                )
                zmax = torch.maximum(
                    torch.maximum(zs[:-1, :-1], zs[:-1, 1:]),
                    torch.maximum(zs[1:, :-1], zs[1:, 1:]),
                )
                cell_bounds = (xmin, xmax, zmin, zmax)
                cell_bounds_cache[tile_key] = cell_bounds
            xmin, xmax, zmin, zmax = cell_bounds
            mask = (
                (xmin <= sx_t) & (sx_t <= xmax)
                & (zmin <= sz_t) & (sz_t <= zmax)
            )
            candidates = torch.nonzero(mask, as_tuple=False)
            for cand in candidates:
                ci = ci0 + int(cand[1])
                ck = ck0 + int(cand[0])
                key = (ci, ck)
                if best_key is not None and key <= best_key:
                    continue
                px, pz = _cell_corners(grid, ci, ck)
                if not _is_point_in_quad(sx_t, sz_t, px, pz):
                    continue
                best_key = key
                best_i, best_k = ci, ck
                best_px, best_pz = px, pz
    if best_key is None:
        return None
    return best_i, best_k, best_px, best_pz


def _cell_fraction(node_idx: int, cell_idx: int, offset: float) -> float:
    """Convert a nearest-node offset into a [0, 1] cell fraction."""
    if node_idx == cell_idx:
        return float(_f32_t(offset))
    return float(_f32_t(1.0) + _f32_t(offset))


def _coord_to_local_index(
    grid: Grid, sx: float, sz: float,
    local_claim: bool = False, canonical_cell: bool = False,
) -> Tuple[int, int, int, float, float, int, int]:
    """Locate a physical point in the containing cell of a local grid block.

    Returns ``(inside, node_i, node_k, di, dk, cell_i, cell_k)`` where
    ``node_i/node_k`` are local-array indices of the nearest node,
    ``di/dk`` are offsets in (-0.5, 0.5] relative to that node, and
    ``cell_i/cell_k`` are local-array lower-left indices of the containing
    cell.  Local indices include the three ghost layers.

    The search always scans all local globally valid physical cells using
    2-D tile AABB filtering and exact quadrilateral containment.  With
    ``canonical_cell=True`` the lexicographically largest containing cell is
    selected (so points on cell edges/nodes have one unambiguous cell), and
    the point is returned only by the rank owning that cell's lower-left
    node.
    """
    sx_t = _f32_t(sx)
    sz_t = _f32_t(sz)
    if (float(sx_t) < grid.xmin or float(sx_t) > grid.xmax or
            float(sz_t) < grid.zmin or float(sz_t) > grid.zmax):
        return _OUTSIDE_RESULT
    found = _tile_containing_cell(grid, sx_t, sz_t)
    if found is None:
        return _OUTSIDE_RESULT
    best_i, best_k, best_px, best_pz = found
    if (canonical_cell or local_claim) and not _cell_owned_by_rank(
        grid, best_i, best_k
    ):
        return _OUTSIDE_RESULT

    frac_i, frac_k = _coord2index_sample(
        sx_t, sz_t, best_px, best_pz
    )
    frac_i = float(_f32_t(frac_i))
    frac_k = float(_f32_t(frac_k))
    node_i = best_i
    node_k = best_k
    if frac_i > 0.5:
        node_i += 1
        frac_i = float(_f32_t(frac_i - 1.0))
    if frac_k > 0.5:
        node_k += 1
        frac_k = float(_f32_t(frac_k - 1.0))
    return 1, node_i, node_k, frac_i, frac_k, best_i, best_k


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
    local-array indices of the nearest node and ``di/dk`` are offsets in
    (-0.5, 0.5] relative to that node.  The containing cell is found by
    scanning all local globally valid physical cells with tile AABB
    filtering and exact quadrilateral containment.
    """
    result = _coord_to_local_index(
        grid, sx, sz, local_claim=local_claim, canonical_cell=False
    )
    return result[0], result[1], result[2], result[3], result[4]


def resolve_stations(grid: Grid, stations, local_claim: bool = False,
                     global_shape=None) -> Dict[str, object]:
    """Resolve station coordinates to grid nodes and interpolation weights.

    Physical stations use the same containing-cell search and canonical rank
    ownership as physical sources.  Returned ``i/k`` are the containing
    cell's lower-left global array indices and ``di/dk`` are cell fractions
    in [0, 1].  Index-coordinate stations are absolute global indices and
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
            (
                inside, node_i, node_k, off_i, off_k, cell_i, cell_k,
            ) = _coord_to_local_index(
                grid, float(rx), float(rz),
                local_claim=local_claim, canonical_cell=True,
            )
            if not inside or node_i == -1000:
                skipped.append(st["name"])
                continue
            if not _is_inner(grid, cell_i, cell_k):
                skipped.append(st["name"])
                continue
            rx_inc = _cell_fraction(node_i, cell_i, off_i)
            rz_inc = _cell_fraction(node_k, cell_k, off_k)
            located.append({
                "name": st["name"],
                "x": float(rx),
                "z": float(rz),
                "di": float(rx_inc),
                "dk": float(rz_inc),
                "i": int(cell_i + gi0),
                "k": int(cell_k + gk0),
            })
            continue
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
