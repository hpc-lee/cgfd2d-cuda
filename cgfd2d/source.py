"""Source localization, wavelets, and injection arrays in PyTorch."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch

from .grid import Grid
from .locate import coord_to_local_index
from .numeric import f32, f32_add, f32_div, f32_mul, f32_sub

PI_D = 3.14159265358979323846264338327950288419716939937510


@dataclass
class SourceData:
    total_number: int
    max_nt: int
    max_stage: int
    max_ext: int
    force_actived: int
    moment_actived: int
    it_begin: torch.Tensor
    it_end: torch.Tensor
    ext_num: torch.Tensor
    ext_indx: torch.Tensor
    ext_coef: torch.Tensor
    Fx: torch.Tensor
    Fz: torch.Tensor
    Mxx: torch.Tensor
    Mzz: torch.Tensor
    Mxz: torch.Tensor
    skipped_source_indices: List[int] = field(default_factory=list)
    si: List[int] = field(default_factory=list)
    sk: List[int] = field(default_factory=list)
    sx_inc: List[float] = field(default_factory=list)
    sz_inc: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_number": self.total_number,
            "max_nt": self.max_nt,
            "max_stage": self.max_stage,
            "max_ext": self.max_ext,
            "force_actived": self.force_actived,
            "moment_actived": self.moment_actived,
            "it_begin": self.it_begin,
            "it_end": self.it_end,
            "ext_num": self.ext_num,
            "ext_indx": self.ext_indx,
            "ext_coef": self.ext_coef,
            "Fx": self.Fx,
            "Fz": self.Fz,
            "Mxx": self.Mxx,
            "Mzz": self.Mzz,
            "Mxz": self.Mxz,
        }


def _t32(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(dtype=torch.float32)
    return torch.tensor(x, dtype=torch.float32)


def _ricker(t: float, fc: float, t0: float) -> float:
    t = f32(t)
    fc = f32(fc)
    t0 = f32(t0)
    d = f32_sub(t, t0)
    u = f32(d * 2.0 * PI_D * fc)
    uu = f32_mul(u, u)
    v = (1.0 - uu / 2.0) * math.exp(-uu / 4.0)
    return f32(v)


def _ricker_deriv(t: float, fc: float, t0: float) -> float:
    t = f32(t)
    fc = f32(fc)
    t0 = f32(t0)
    d = f32_sub(t, t0)
    u = f32(d * 2.0 * PI_D * fc)
    v = (
        u * (-3.0 + 0.5 * u * u) * math.exp(-0.25 * u * u) * PI_D
        * fc
    )
    return f32(v)


def _sqrtf(x: float) -> float:
    return float(torch.sqrt(_t32(x)).item())


def _gauss(t: float, a: float, t0: float) -> float:
    t32 = _t32(t)
    t0_32 = _t32(t0)
    a32 = _t32(a)
    d = t32 - t0_32
    num = -(d * d) / (a32 * a32)
    e = torch.exp(num.to(torch.float64))
    denom = _t32(_sqrtf(f32(PI_D))) * a32
    return float((e / denom.to(torch.float64)).to(torch.float32))


def _gauss_deriv(t: float, a: float, t0: float) -> float:
    t32 = _t32(t)
    t0_32 = _t32(t0)
    a32 = _t32(a)
    d = t32 - t0_32
    num = -(d * d) / (a32 * a32)
    e = torch.exp(num.to(torch.float64))
    denom = _t32(_sqrtf(f32(PI_D))) * a32
    der = _t32(-2.0) * d / (a32 * a32)
    v = (e / denom.to(torch.float64)) * der.to(torch.float64)
    return float(v.to(torch.float32))


def cal_wavelet(t: float, name: str, coefs) -> float:
    if name == "ricker":
        return _ricker(t, float(coefs[0]), float(coefs[1]))
    if name == "gaussian":
        return _gauss(t, float(coefs[0]), float(coefs[1]))
    if name == "ricker_deriv":
        return _ricker_deriv(t, float(coefs[0]), float(coefs[1]))
    if name == "gaussian_deriv":
        return _gauss_deriv(t, float(coefs[0]), float(coefs[1]))
    raise RuntimeError(f"wavelet_name={name} not implemented yet")


def lag_interp_piecewise_1d(t_arr, z_arr, order: int, t_start: float,
                            dt: float, ti: float) -> float:
    """Piecewise Lagrange interpolation matching the original formulation."""
    n = len(z_arr)
    t_start = f32(t_start)
    dt = f32(dt)
    ti = f32(ti)
    lower = order // 2 if order % 2 == 0 else int(math.floor(order / 2.0))
    upper = lower if order % 2 == 0 else int(math.floor(order / 2.0)) + 1
    q = f32_div(f32_sub(ti, t_start), dt)
    indx = int(q + 0.5)
    if indx > n - 1:
        indx = n - 1
    lx = [0.0] * (order + 1)
    li = 0.0

    def weight(lx_val, i_idx, j_idx):
        t_i = f32(float(t_arr[i_idx]))
        t_j = f32(float(t_arr[j_idx]))
        return f32_div(f32_mul(lx_val, f32_sub(ti, t_j)),
                       f32_sub(t_i, t_j))

    if indx - lower >= 0 and indx + upper <= n - 1:
        for i in range(indx - lower, indx + upper + 1):
            lx[i - indx + lower] = 1.0
            for j in range(indx - lower, indx + upper + 1):
                if i == j:
                    continue
                lx[i - indx + lower] = weight(
                    lx[i - indx + lower], i, j
                )
        for i in range(indx - lower, indx + upper + 1):
            li = f32_add(li, f32_mul(lx[i - indx + lower],
                                      float(z_arr[i])))
    if indx - lower < 0:
        inc = lower - indx
        hi = indx + upper + inc
        for i in range(0, hi + 1):
            lx[i] = 1.0
            for j in range(0, hi + 1):
                if i == j:
                    continue
                lx[i] = weight(lx[i], i, j)
        for i in range(0, hi + 1):
            li = f32_add(li, f32_mul(lx[i], float(z_arr[i])))
    if indx + upper > n - 1:
        inc = indx + upper - (n - 1)
        lo = indx - lower - inc
        for i in range(lo, n):
            slot = i - indx + lower + inc
            lx[slot] = 1.0
            for j in range(lo, n):
                if i == j:
                    continue
                lx[slot] = weight(lx[slot], i, j)
        for i in range(lo, n):
            slot = i - indx + lower + inc
            li = f32_add(li, f32_mul(lx[slot], float(z_arr[i])))
    return li


def source_time_range(rec, t0: float, dt: float, max_nt: int):
    """Return the local time-step range ``(it_begin, it_end)`` of a source."""
    wavelet_tstart = float(rec["tstart"])
    it_b = int(float(_t32((_t32(wavelet_tstart) - _t32(t0)) / _t32(dt))))
    return it_b, it_b + int(max_nt) - 1


def gather_source_claims(parts, nsrc: int) -> Dict[str, List]:
    """Merge per-block source claims into global localization records."""
    si = [0] * nsrc
    sk = [0] * nsrc
    sx_inc = [0.0] * nsrc
    sz_inc = [0.0] * nsrc
    inside = [0] * nsrc
    for claims in parts:
        for isrc, s_i, s_k, d_i, d_k in claims:
            if inside[isrc] == 1:
                if (si[isrc], sk[isrc], sx_inc[isrc], sz_inc[isrc]) != (
                    s_i, s_k, d_i, d_k
                ):
                    raise RuntimeError(
                        f"source {isrc} claimed by multiple processes with "
                        "inconsistent indices"
                    )
                continue
            si[isrc] = s_i
            sk[isrc] = s_k
            sx_inc[isrc] = d_i
            sz_inc[isrc] = d_k
            inside[isrc] = 1
    return {
        "si": si,
        "sk": sk,
        "sx_inc": sx_inc,
        "sz_inc": sz_inc,
        "inside": inside,
    }


def build_source_data(grid: Grid, src_cfg, t0: float, dt: float,
                      rk_rhs_time: torch.Tensor,
                      npoint_half_ext: int = 3) -> SourceData:
    """Build source injection arrays on a full (serial) grid.

    The full grid is treated as one local block and reuses the shared local
    localization and array builder.
    """
    global_shape = (grid.global_ni, grid.global_nk)
    if int(src_cfg.is_coord) == 0:
        locs = localize_sources_index(src_cfg, global_shape)
    else:
        claims = localize_sources_local(grid, src_cfg)
        locs = gather_source_claims([claims], len(src_cfg.sources))
    return build_local_source_data(
        grid, global_shape, locs, src_cfg, t0, dt, rk_rhs_time,
        npoint_half_ext,
    )


def localize_sources_index(src_cfg, global_shape):
    """Locate absolute-index sources arithmetically (no grid needed)."""
    if int(src_cfg.is_coord) != 0:
        raise ValueError("localize_sources_index requires index sources")
    gn_i, gn_k = int(global_shape[0]), int(global_shape[1])
    ni1 = nk1 = 3
    ni2 = ni1 + gn_i - 1
    nk2 = nk1 + gn_k - 1
    si_all = []
    sk_all = []
    sx_inc_all = []
    sz_inc_all = []
    inside_all = []
    for rec in src_cfg.sources:
        sx = _t32(rec["x"]) + _t32(3)
        sz = _t32(rec["z"]) + _t32(3)
        si = int(float(sx + _t32(0.5)))
        sk = int(float(sz + _t32(0.5)))
        sx_inc = float(sx - _t32(si))
        sz_inc = float(sz - _t32(sk))
        si_all.append(si)
        sk_all.append(sk)
        sx_inc_all.append(sx_inc)
        sz_inc_all.append(sz_inc)
        inside_all.append(
            1 if (ni1 <= si <= ni2 and nk1 <= sk <= nk2) else 0
        )
    return {
        "si": si_all,
        "sk": sk_all,
        "sx_inc": sx_inc_all,
        "sz_inc": sz_inc_all,
        "inside": inside_all,
    }


def localize_sources_local(grid: Grid, src_cfg):
    """Locate physical-coordinate sources on a local block and claim cells.

    Returns a list of tuples ``(source_index, global_si, global_sk, sx_inc,
    sz_inc)`` for sources owned by this block.  On an MPI local block a source
    is claimed by the block owning its containing cell: the cell's lower-left
    local node (chosen from the nearest-node offset sign) must lie in the
    local interior, so seam cells belong to exactly one block.  On a
    full/serial grid the legacy criterion (containing cell exists and nearest
    node lies in the global interior) is preserved.
    """
    if int(src_cfg.is_coord) == 0:
        raise ValueError("localize_sources_local requires physical sources")
    gi0 = int(getattr(grid, "gi0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    full_grid = (
        gi0 == 0 and gk0 == 0 and
        grid.ni == grid.global_ni and grid.nk == grid.global_nk
    )
    claims = []
    for isrc, rec in enumerate(src_cfg.sources):
        sx = _t32(rec["x"])
        sz = _t32(rec["z"])
        # di/dk are exact fractional offsets relative to the nearest node;
        # their sign selects the containing cell's lower-left node, and the
        # values do not depend on the local array index magnitude.
        inside, si_l, sk_l, di, dk = coord_to_local_index(
            grid, float(sx), float(sz), local_claim=not full_grid
        )
        if not inside or si_l == -1000:
            continue
        if full_grid:
            if not (grid.ni1 <= si_l <= grid.ni2 and
                    grid.nk1 <= sk_l <= grid.nk2):
                continue
            cell_i, cell_k = si_l, sk_l
        else:
            cell_i = si_l - 1 if di < 0.0 else si_l
            cell_k = sk_l - 1 if dk < 0.0 else sk_l
            if not (grid.ni1 <= cell_i <= grid.ni2 and
                    grid.nk1 <= cell_k <= grid.nk2):
                continue
        claims.append((isrc, si_l + gi0, sk_l + gk0, float(di), float(dk)))
    return claims


def build_local_source_data(grid, global_shape, locs, src_cfg, t0: float,
                            dt: float, rk_rhs_time: torch.Tensor,
                            npoint_half_ext: int = 3) -> SourceData:
    """Build source injection arrays for one local MPI block.

    Source positions come from a single global localization.  Every 7x7
    footprint point is injected exactly once by the process owning that grid
    point; sources with no footprint point in this block are omitted locally.
    """
    gn_i, gn_k = int(global_shape[0]), int(global_shape[1])
    len_ext = 2 * npoint_half_ext + 1
    max_ext = len_ext * len_ext
    in_num_source = src_cfg.in_num_source
    if in_num_source <= 0:
        raise RuntimeError("ERROR: in_num_source <= 0")
    if not isinstance(locs, dict):
        raise TypeError("localized source positions must be a dict")
    si_all = locs["si"]
    sk_all = locs["sk"]
    sx_inc_all = locs["sx_inc"]
    sz_inc_all = locs["sz_inc"]
    inside_all = locs["inside"]
    if len(si_all) != in_num_source:
        raise RuntimeError("source localization count mismatch")
    global_num_here = sum(1 for v in inside_all if v == 1)
    if global_num_here < 1:
        raise RuntimeError("no source inside calculation area")
    force_actived = int(src_cfg.cmp_type in (1, 3))
    moment_actived = int(src_cfg.cmp_type in (2, 3))
    if src_cfg.stf_given == 0:
        q = _t32(_t32(src_cfg.stf_length) / _t32(dt))
        max_nt = int(float(q.to(torch.float64)) + 0.5)
    else:
        q = _t32(
            (_t32(src_cfg.stf_nt - 1) * _t32(src_cfg.stf_dt)) / _t32(dt)
        )
        max_nt = int(float(q.to(torch.float64)) + 0.5) + 1

    # Local owned range in global-array indices (array index = physical + 3).
    l_i0 = grid.gi0 + grid.ni1
    l_i1 = grid.gi0 + grid.ni2
    l_k0 = grid.gk0 + grid.nk1
    l_k1 = grid.gk0 + grid.nk2
    included = []
    for isrc, rec in enumerate(src_cfg.sources):
        if inside_all[isrc] != 1:
            continue
        si = int(si_all[isrc])
        sk = int(sk_all[isrc])
        if (max(si - npoint_half_ext, l_i0) <=
                min(si + npoint_half_ext, l_i1) and
                max(sk - npoint_half_ext, l_k0) <=
                min(sk + npoint_half_ext, l_k1)):
            included.append(isrc)
    num_here = len(included)
    skipped = [i for i in range(in_num_source) if inside_all[i] != 1]

    it_begin = torch.zeros(num_here, dtype=torch.int32)
    it_end = torch.zeros(num_here, dtype=torch.int32)
    ext_num = torch.zeros(num_here, dtype=torch.int32)
    ext_indx = torch.zeros((num_here, max_ext), dtype=torch.int32)
    ext_coef = torch.zeros((num_here, max_ext), dtype=torch.float32)
    Fx = torch.zeros((num_here, max_nt, 4), dtype=torch.float32)
    Fz = torch.zeros_like(Fx)
    Mxx = torch.zeros_like(Fx)
    Mzz = torch.zeros_like(Fx)
    Mxz = torch.zeros_like(Fx)
    si_list = []
    sk_list = []
    sx_inc_list = []
    sz_inc_list = []
    wid_gauss = float(_t32(f32(npoint_half_ext) / f32(2.0)))
    rk_time = rk_rhs_time.to(torch.float32)
    is_local = 0
    for isrc in included:
        rec = src_cfg.sources[isrc]
        si = int(si_all[isrc])
        sk = int(sk_all[isrc])
        sx_inc = float(sx_inc_all[isrc])
        sz_inc = float(sz_inc_all[isrc])
        si_list.append(si)
        sk_list.append(sk)
        sx_inc_list.append(sx_inc)
        sz_inc_list.append(sz_inc)

        delta = []
        total = _t32(0.0)
        for kk in range(-npoint_half_ext, npoint_half_ext + 1):
            for ii in range(-npoint_half_ext, npoint_half_ext + 1):
                d1 = _t32(_gauss(float(_t32(ii) - _t32(sx_inc)),
                                 wid_gauss, 0.0))
                d3 = _t32(_gauss(float(_t32(kk) - _t32(sz_inc)),
                                 wid_gauss, 0.0))
                val = d1 * d3
                delta.append(val)
                total = total + val
        if float(total) < 1e-20:
            raise RuntimeError("cal_norm_delt is zero")
        delta = [val / total for val in delta]

        iptr_ext = 0
        siz_iz = grid.siz_iz
        for k in range(sk - npoint_half_ext,
                       sk + npoint_half_ext + 1):
            for i in range(si - npoint_half_ext,
                           si + npoint_half_ext + 1):
                if l_i0 <= i <= l_i1 and l_k0 <= k <= l_k1:
                    i_local = i - grid.gi0
                    k_local = k - grid.gk0
                    iptr_grid = i_local + k_local * siz_iz
                    iptr_coef = (i - (si - npoint_half_ext)) + len_ext * (
                        k - (sk - npoint_half_ext)
                    )
                    ext_indx[is_local, iptr_ext] = iptr_grid
                    ext_coef[is_local, iptr_ext] = delta[iptr_coef]
                    iptr_ext += 1
        ext_num[is_local] = iptr_ext

        wavelet_tstart = float(rec["tstart"])
        it_b = int(float(_t32((_t32(wavelet_tstart) - _t32(t0)) / _t32(dt))))
        it_e = it_b + max_nt - 1
        it_begin[is_local] = it_b
        it_end[is_local] = it_e
        t_in = [
            float(_t32(wavelet_tstart) + _t32(it) * _t32(src_cfg.stf_dt))
            for it in range(src_cfg.stf_nt)
        ]
        z_arrays = {
            "f1": rec.get("f1"),
            "f3": rec.get("f3"),
            "m11": rec.get("m11"),
            "m33": rec.get("m33"),
            "m13": rec.get("m13"),
        }
        for it in range(it_b, it_e + 1):
            it_to_it1 = it - it_b
            t_shift = _t32(wavelet_tstart) - (
                _t32(it_b) * _t32(dt) + _t32(t0)
            )
            for istage in range(4):
                if src_cfg.stf_given == 0:
                    t = _t32(
                        _t32(it_to_it1) * _t32(dt)
                        + rk_time[istage] * _t32(dt)
                        - t_shift
                    )
                    stf_val = cal_wavelet(
                        float(t), rec["wavelet_name"], rec["coefs"]
                    )
                    if force_actived == 1:
                        Fx[is_local, it_to_it1, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["fx"]))
                        )
                        Fz[is_local, it_to_it1, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["fz"]))
                        )
                    if moment_actived == 1:
                        Mxx[is_local, it_to_it1, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["mxx"]))
                        )
                        Mzz[is_local, it_to_it1, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["mzz"]))
                        )
                        Mxz[is_local, it_to_it1, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["mxz"]))
                        )
                else:
                    t = _t32(
                        _t32(it) * _t32(dt)
                        + rk_time[istage] * _t32(dt)
                        - t_shift
                    )
                    ti = float(t)
                    if force_actived == 1:
                        Fx[is_local, it_to_it1, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["f1"].tolist(), 3,
                                wavelet_tstart, float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Fz[is_local, it_to_it1, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["f3"].tolist(), 3,
                                wavelet_tstart, float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                    if moment_actived == 1:
                        Mxx[is_local, it_to_it1, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m11"].tolist(), 3,
                                wavelet_tstart, float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Mzz[is_local, it_to_it1, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m33"].tolist(), 3,
                                wavelet_tstart, float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Mxz[is_local, it_to_it1, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m13"].tolist(), 3,
                                wavelet_tstart, float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
        is_local += 1

    return SourceData(
        total_number=num_here,
        max_nt=max_nt,
        max_stage=4,
        max_ext=max_ext,
        force_actived=force_actived,
        moment_actived=moment_actived,
        it_begin=it_begin,
        it_end=it_end,
        ext_num=ext_num,
        ext_indx=ext_indx.reshape(-1).contiguous(),
        ext_coef=ext_coef.reshape(-1).contiguous(),
        Fx=Fx.reshape(-1).contiguous(),
        Fz=Fz.reshape(-1).contiguous(),
        Mxx=Mxx.reshape(-1).contiguous(),
        Mzz=Mzz.reshape(-1).contiguous(),
        Mxz=Mxz.reshape(-1).contiguous(),
        skipped_source_indices=skipped,
        si=si_list,
        sk=sk_list,
        sx_inc=sx_inc_list,
        sz_inc=sz_inc_list,
    )
