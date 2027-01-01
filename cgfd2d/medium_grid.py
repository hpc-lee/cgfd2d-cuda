"""CPU PyTorch implementation of grid-media ``loc``/``har``/``ari``.

The regular-grid medium reader (``cgfd2d.io.media.read_grid_media_file``)
has already produced the selected elevation/property tensors.  This module
performs the pointwise interpolation (``loc``) and the boundary-cell
harmonic/arithmetic averaging (``har``/``ari``) on CPU torch tensors.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Sequence, Tuple

import torch

from .constants import is_viscoelastic_kind

MEDIA_TYPE_CODES = {
    "one_component": 0,
    "acoustic_isotropic": 10,
    "elastic_isotropic": 21,
    "elastic_vti_prem": 22,
    "elastic_vti_thomsen": 23,
    "elastic_vti_cij": 24,
    "elastic_tti_thomsen": 25,
    "elastic_tti_bond": 26,
    "elastic_aniso_cij": 27,
}
ONE_COMPONENT = 0
ACOUSTIC_ISOTROPIC = 10
ELASTIC_ISOTROPIC = 21
ELASTIC_VTI_PREM = 22
ELASTIC_VTI_THOMSEN = 23
ELASTIC_VTI_CIJ = 24
ELASTIC_TTI_THOMSEN = 25
ELASTIC_TTI_BOND = 26
ELASTIC_ANISO_CIJ = 27

FIELD_NAMES = {
    ONE_COMPONENT: ["var"],
    ACOUSTIC_ISOTROPIC: ["rho", "vp"],
    ELASTIC_ISOTROPIC: ["rho", "vp", "vs"],
    ELASTIC_VTI_PREM: ["rho", "vph", "vpv", "vsv", "eta"],
    ELASTIC_VTI_THOMSEN: ["rho", "vp0", "vs0", "epsilon", "delta"],
    ELASTIC_VTI_CIJ: ["rho", "c11", "c33", "c55", "c13"],
    ELASTIC_TTI_THOMSEN: ["rho", "vp0", "vs0", "epsilon", "delta", "dip"],
    ELASTIC_TTI_BOND: ["rho", "c11", "c33", "c55", "c13", "dip"],
    ELASTIC_ANISO_CIJ: ["rho", "c11", "c13", "c15", "c33", "c35", "c55"],
}


NG_SUB = 8
FLT_MAX = torch.finfo(torch.float32).max

# Chunk size for vectorized full-grid evaluation (points per chunk).
_LOC_CHUNK = 131072
# Chunk size for cells in har/ari submesh evaluation.
_CELL_CHUNK = 2048


def _f32_scalar(value: float) -> torch.Tensor:
    return torch.tensor(float(value), dtype=torch.float32)


def _is_vti_format(mt: int) -> bool:
    return mt in (ELASTIC_VTI_PREM, ELASTIC_VTI_THOMSEN, ELASTIC_VTI_CIJ)


def _media_field_names(mt: int) -> List[str]:
    try:
        return list(FIELD_NAMES[mt])
    except KeyError as exc:
        raise RuntimeError("Error: Unknow media!") from exc


def _xvec(gm: Dict[str, Any]) -> torch.Tensor:
    nx = int(gm["NX"])
    minx = _f32_scalar(gm["MINX"])
    dx = _f32_scalar(gm["DX"])
    idx = torch.arange(nx, dtype=torch.float32)
    # Match gm.MINX + gm.DX * i in float32.
    return (minx + dx * idx).contiguous()


def _interp_meta(xq: torch.Tensor, xvec: torch.Tensor):
    """Precompute lower_bound indices and interpolation coefficients."""
    n = xvec.numel()
    idx = torch.searchsorted(xvec, xq, right=False).to(torch.int64)
    idx_c = idx.clamp(max=n - 1)
    x_i = xvec[idx_c]
    near = (xq - x_i).abs() < 1.0
    linear = (idx > 0) & (idx < n) & (~near)
    im1 = (idx - 1).clamp(min=0)
    x0 = xvec[im1]
    x1 = xvec[idx_c]
    dx = x1 - x0
    dq = xq - x0
    # Avoid divide-by-zero on non-linear points; unused values are masked out.
    dx_safe = torch.where(linear, dx, torch.ones_like(dx))
    dq_safe = torch.where(linear, dq, torch.zeros_like(dq))
    return idx_c, im1, linear, dx_safe, dq_safe


def _interp_field_row(field: torch.Tensor, row_idx: torch.Tensor,
                      meta) -> torch.Tensor:
    """LinearInterpolation for per-point row indices on a (rows, NX) field."""
    idx_c, im1, linear, dx_safe, dq_safe = meta
    p = row_idx.numel()
    r = row_idx.clamp(min=0, max=field.shape[0] - 1)
    ar = torch.arange(p, dtype=torch.long)
    snap = field[r, idx_c]
    v0 = field[r, im1]
    v1 = field[r, idx_c]
    lin = v0 + (((v1 - v0) / dx_safe) * dq_safe)
    return torch.where(linear, lin, snap)


def _interp_all_rows(field: torch.Tensor, meta) -> torch.Tensor:
    """LinearInterpolation of all rows at xq; returns shape (rows, points)."""
    idx_c, im1, linear, dx_safe, dq_safe = meta
    snap = field[:, idx_c]
    v0 = field[:, im1]
    v1 = field[:, idx_c]
    lin = v0 + (((v1 - v0) / dx_safe[None, :]) * dq_safe[None, :])
    return torch.where(linear[None, :], lin, snap)


def _find_last_ge(value: torch.Tensor, elems: torch.Tensor) -> torch.Tensor:
    """Vectorized findLastGreaterEqualIndex for (rows, points) float values."""
    rows, p = elems.shape
    mi = torch.full((p,), -1, dtype=torch.long)
    dist = torch.full((p,), FLT_MAX, dtype=torch.float32)
    active = ~(value > elems[0])
    neg_flt_max = -FLT_MAX
    for i in range(rows):
        xi = elems[i]
        valid = active & (xi != neg_flt_max)
        nd = xi - value
        brk = nd < 0
        upd = valid & (~brk) & (nd <= dist)
        if bool(upd.any()):
            mi = torch.where(upd, torch.full_like(mi, i), mi)
            dist = torch.where(upd, nd, dist)
        active = active & ~(valid & brk)
    return mi


def _layer_membership(idx: torch.Tensor, layer_indx: Sequence[int]) -> torch.Tensor:
    out = torch.zeros(idx.shape, dtype=torch.bool)
    for v in layer_indx:
        out |= (idx == int(v))
    return out


def _layer_indices(gm: Dict[str, Any]) -> List[int]:
    ngz = [int(v) for v in gm["NGz"]]
    out = []
    cum = 0
    for i in range(int(gm["NL"]) - 1):
        cum += ngz[i]
        out.append(cum)
    return out


def _assign_grid_points(x64: torch.Tensor, z64: torch.Tensor,
                        gm: Dict[str, Any],
                        xvec: torch.Tensor,
                        fields: Dict[str, torch.Tensor],
                        prop_names: List[str],
                        layer_indx: List[int],
                        ix: torch.Tensor | None = None,
                        iz: torch.Tensor | None = None,
                        ) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Vectorized assign_grid_point over arbitrary double coordinates."""
    p = x64.numel()
    xq = x64.to(torch.float32)
    zq = z64.to(torch.float32)
    nx = int(gm["NX"])
    minx_f = _f32_scalar(gm["MINX"])
    dx_f = _f32_scalar(gm["DX"])
    maxx = (minx_f + _f32_scalar(float(nx - 1)) * dx_f).item()
    minx = minx_f.item()
    bad = (x64 < minx) | (x64 > maxx)
    if bool(bad.any()):
        loc = int(bad.nonzero(as_tuple=False)[0].item())
        if ix is not None and iz is not None:
            ci = int(ix[loc].item())
            ck = int(iz[loc].item())
        else:
            ci, ck = 0, 0
        raise RuntimeError(
            f"Error: Grid({ci}, {ck}) = ({x64[loc].item()}, "
            f"{z64[loc].item()}) is out of the MEDIA GRID MESH area."
        )

    meta = _interp_meta(xq, xvec)
    elevation = fields["elevation"]
    ni = int(gm["NI"])
    elev = _interp_all_rows(elevation, meta)
    mi = _find_last_ge(zq, elev)
    point_idx = torch.arange(p, dtype=torch.long)
    mi_safe = mi.clamp(min=0)
    if ni > 0:
        e_mi = elev[mi_safe, point_idx]
    else:
        e_mi = torch.zeros_like(zq)
    member = _layer_membership(mi, layer_indx)
    on = (mi >= 0) & member & ((e_mi - zq).abs() < 1.0)

    middle = (mi >= 0) & (mi < ni - 1)
    dis_r = torch.full((p,), 0.5, dtype=torch.float32)
    if ni > 1:
        mi1_safe = (mi_safe + 1).clamp(max=ni - 1)
        e_mi1 = elev[mi1_safe, point_idx]
        diff = e_mi1 - e_mi
        cond = middle & (diff.abs() > 1e-6)
        den = e_mi1.double() - e_mi.double()
        den_safe = torch.where(cond, den, torch.ones_like(den))
        ratio = ((z64 - e_mi.double()) / den_safe).to(torch.float32)
        dis_r = torch.where(cond, ratio, dis_r)
    else:
        e_mi1 = e_mi

    mi_work = mi.clone()
    if ni > 0:
        adj = (middle & (mi > 0) & member &
               ((e_mi - zq).abs() < 1.0))
        if bool(adj.any()):
            mi_work = torch.where(adj, mi - 1, mi_work)
            dis_r = torch.where(adj, torch.full_like(dis_r, 0.5), dis_r)

    # Special rows: mi == -1 (above top) and mi == NI-1 (last row).
    mi2 = _find_last_ge(elev[0], elev) if ni > 1 else torch.zeros_like(mi)
    above = (mi == -1)
    last = (mi == ni - 1)
    special_row = torch.where(above, mi2, mi)
    special_row = special_row.clamp(min=0, max=max(ni - 1, 0))

    var: List[torch.Tensor] = []
    for name in prop_names:
        field = fields[name]
        if ni <= 1:
            # One-row grid: mi is 0 or -1; special row 0.
            v = _interp_field_row(field, torch.zeros_like(mi), meta)
            var.append(v)
            continue
        # Rows for middle interpolation.
        r0 = mi_work.clamp(min=0, max=ni - 1)
        r1 = (r0 + 1).clamp(min=0, max=ni - 1)
        v0 = _interp_field_row(field, r0, meta)
        v1 = _interp_field_row(field, r1, meta)
        vm = v0 + (v1 - v0) * dis_r
        vs = _interp_field_row(field, special_row, meta)
        var.append(torch.where(middle, vm, vs))
    return var, on


def _to_f32_full(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(dtype=torch.float32).contiguous()


def _para2vti(var: List[torch.Tensor], media_type: int):
    rho = var[0]
    if media_type == ELASTIC_VTI_PREM:
        vph, vpv, vsv, eta = var[1], var[2], var[3], var[4]
        c11 = (vph * vph) * rho
        c33 = (vpv * vpv) * rho
        c55 = (vsv * vsv) * rho
        # eta * (c11 - 2.0 * c55), with double arithmetic from literal 2.0.
        c13 = (eta.double() * (c11.double() - 2.0 * c55.double())).float()
        return c11, c33, c55, c13, rho
    if media_type == ELASTIC_VTI_THOMSEN:
        vp0, vs0 = var[1], var[2]
        epsil, delta = var[3], var[4]
        c33 = (vp0 * vp0) * rho
        c55 = (vs0 * vs0) * rho
        c11 = (2.0 * epsil.double() * c33.double() + c33.double()).float()
        d = c33 - c55
        term1 = 2.0 * delta.double() * c33.double() * d.double()
        term2 = d * d
        c13 = (torch.sqrt(term1 + term2.double()) - c55.double()).float()
        return c11, c33, c55, c13, rho
    if media_type == ELASTIC_VTI_CIJ:
        c11, c33, c55, c13 = var[1], var[2], var[3], var[4]
        return c11, c33, c55, c13, rho
    raise RuntimeError("Error: Unknow VTI type")


def _matmul3_torch(A, B):
    # A, B: lists of 3x3 tensors (each point vectorized).
    C = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            acc = A[i][0] * B[0][j]
            acc = acc + A[i][1] * B[1][j]
            acc = acc + A[i][2] * B[2][j]
            C[i][j] = acc
    return C


def _bond_transform2d_torch(c11, c13, c15, c33, c35, c55, theta):
    # Match float cos/sin + float matrix multiplications of the C++ code.
    # C++ unqualified cos/sin on a float resolve to the double libm
    # functions in the reference build, then assign to float.
    a11 = torch.cos(theta.double()).float()
    a13 = (-torch.sin(theta.double())).float()
    a31 = torch.sin(theta.double()).float()
    a33 = torch.cos(theta.double()).float()
    R_tmp = [
        a11 * a11, a13 * a13, 2 * a13 * a11,
        a31 * a31, a33 * a33, 2 * a33 * a31,
        a31 * a11, a33 * a13, a13 * a31 + a11 * a33,
    ]
    C0_tmp = [c11, c13, c15, c13, c33, c35, c15, c35, c55]
    R = [[None] * 3 for _ in range(3)]
    C0 = [[None] * 3 for _ in range(3)]
    RT = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            R[i][j] = R_tmp[i * 3 + j]
            C0[i][j] = C0_tmp[i * 3 + j]
            RT[i][j] = R_tmp[j * 3 + i]
    C1 = _matmul3_torch(R, C0)
    C = _matmul3_torch(C1, RT)
    return (C[0][0], C[0][1], C[0][2],
            C[1][1], C[1][2], C[2][2])


def _thomsen_params_to_cij(var: List[torch.Tensor]):
    rho, vp0, vs0, epsil, delta = var[0], var[1], var[2], var[3], var[4]
    c33 = (vp0 * vp0) * rho
    c55 = (vs0 * vs0) * rho
    c11 = (2.0 * epsil.double() * c33.double() + c33.double()).float()
    d = c33 - c55
    term1 = 2.0 * delta.double() * c33.double() * d.double()
    term2 = d * d
    c13 = (torch.sqrt(term1 + term2.double()) - c55.double()).float()
    return c11, c13, c33, c55


def _para2tti(var: List[torch.Tensor], media_type: int):
    rho = var[0]
    if media_type == ELASTIC_TTI_THOMSEN:
        c11, c13, c33, c55 = _thomsen_params_to_cij(var)
        dip = var[5]
        theta = (dip.double() * (torch.pi / 180.0)).float()
        c11, c13, c15, c33, c35, c55 = _bond_transform2d_torch(
            c11, c13, torch.zeros_like(c11), c33,
            torch.zeros_like(c11), c55, theta)
        return c11, c13, c15, c33, c35, c55, rho
    if media_type == ELASTIC_TTI_BOND:
        c11, c33, c55, c13, dip = var[1], var[2], var[3], var[4], var[5]
        theta = (dip.double() * (torch.pi / 180.0)).float()
        c11, c13, c15, c33, c35, c55 = _bond_transform2d_torch(
            c11, c13, torch.zeros_like(c11), c33,
            torch.zeros_like(c11), c55, theta)
        return c11, c13, c15, c33, c35, c55, rho
    if media_type == ELASTIC_ANISO_CIJ:
        c11, c13, c15, c33, c35, c55 = (
            var[1], var[2], var[3], var[4], var[5], var[6])
        return c11, c13, c15, c33, c35, c55, rho
    raise RuntimeError("Error: Unknow TTI type")


def _component_names(kind: int) -> List[str]:
    if kind == 0:
        return ["var"]
    if kind == 1:
        return ["rho", "kappa"]
    if kind == 2:
        return ["rho", "lambda", "mu"]
    if kind == 3:
        return ["rho", "c11", "c13", "c33", "c55"]
    if kind == 4:
        return ["rho", "c11", "c13", "c15", "c33", "c35", "c55"]
    raise RuntimeError("unsupported medium kind for grid evaluation")


def _convert_var(var: List[torch.Tensor], kind: int, media_type: int,
                 comps: Dict[str, torch.Tensor]) -> None:
    """Convert raw property point values into medium components in place."""
    if kind == 0:
        comps["var"] = var[0]
        return
    if kind == 1:
        rho, vp = var[0], var[1]
        comps["rho"] = rho
        comps["kappa"] = (vp * vp) * rho
        return
    if kind == 2:
        rho, vp, vs = var[0], var[1], var[2]
        mu = (vs * vs) * rho
        vp2rho = (vp * vp) * rho
        lam = (vp2rho.double() - 2.0 * mu.double()).float()
        comps["rho"] = rho
        comps["lambda"] = lam
        comps["mu"] = mu
        return
    if kind == 3 or (kind == 4 and
                     (media_type == ELASTIC_ISOTROPIC or
                      _is_vti_format(media_type))):
        if media_type == ELASTIC_ISOTROPIC:
            rho, vp, vs = var[0], var[1], var[2]
            mu = (vs * vs) * rho
            vp2rho = (vp * vp) * rho
            lam = (vp2rho.double() - 2.0 * mu.double()).float()
            if kind == 4:
                comps["rho"] = rho
                comps["c13"] = lam
                comps["c55"] = mu
                comps["c11"] = (lam.double() +
                                2.0 * mu.double()).float()
                comps["c33"] = comps["c11"]
                comps["c15"] = torch.zeros_like(rho)
                comps["c35"] = torch.zeros_like(rho)
            else:
                comps["rho"] = rho
                comps["lambda"] = lam
                comps["mu"] = mu
            return
        c11, c33, c55, c13, rho = _para2vti(var, media_type)
        comps["rho"] = rho
        comps["c11"] = c11
        comps["c13"] = c13
        comps["c33"] = c33
        comps["c55"] = c55
        if kind == 4:
            comps["c15"] = torch.zeros_like(rho)
            comps["c35"] = torch.zeros_like(rho)
        return
    if kind == 4:
        c11, c13, c15, c33, c35, c55, rho = _para2tti(var, media_type)
        comps["rho"] = rho
        comps["c11"] = c11
        comps["c13"] = c13
        comps["c15"] = c15
        comps["c33"] = c33
        comps["c35"] = c35
        comps["c55"] = c55
        return
    raise RuntimeError("unsupported medium kind for grid evaluation")


def _prepare_model(params: Dict[str, Any]):
    if "grid_model" not in params:
        raise RuntimeError("medium.input 'grid' requires grid_model")
    gm = params["grid_model"]
    mt = int(gm["media_type_code"])
    kind = int(params["kind"])
    if is_viscoelastic_kind(kind):
        raise RuntimeError(
            "viscoelastic grid media is built from an elastic_isotropic "
            "main model plus one_component Qp/Qs auxiliary files")
    if kind == 0 and mt != ONE_COMPONENT:
        raise RuntimeError("grid media_type is not one_component")
    if kind == 1 and mt != ACOUSTIC_ISOTROPIC:
        raise RuntimeError("grid media_type is not acoustic_isotropic")
    if kind == 2 and mt != ELASTIC_ISOTROPIC:
        raise RuntimeError("grid media_type is not elastic_isotropic")
    if kind == 3 and not _is_vti_format(mt):
        raise RuntimeError("grid media_type is not a VTI format")
    if kind == 4 and mt not in (
            ELASTIC_ISOTROPIC, ELASTIC_VTI_PREM, ELASTIC_VTI_THOMSEN,
            ELASTIC_VTI_CIJ, ELASTIC_TTI_THOMSEN, ELASTIC_TTI_BOND,
            ELASTIC_ANISO_CIJ):
        raise RuntimeError("grid media_type is not supported for aniso")
    method = str(params.get("equivalent_method", "loc"))
    if method == "tti":
        raise RuntimeError("medium.equivalent_method 'tti' is not supported")
    if method not in ("loc", "har", "ari"):
        raise RuntimeError("Unknown equivalent_medium_method: " + method)
    if method in ("har", "ari") and int(gm["NL"]) < 2:
        warnings.warn(
            "medium.equivalent_method '" + method +
            "': grid media file has " + str(int(gm["NL"])) +
            " layer(s) and no interface between layers; no averaging will be "
            "applied",
            RuntimeWarning,
            stacklevel=2,
        )
    prop_names = _media_field_names(mt)
    fields = {}
    for name in ["elevation"] + prop_names:
        if name not in gm["fields"]:
            raise RuntimeError("missing grid media field: " + name)
        fields[name] = gm["fields"][name].detach().to(
            dtype=torch.float32).contiguous()
    return gm, kind, mt, method, prop_names, fields


def _compute_loc_full(x64: torch.Tensor, z64: torch.Tensor,
                      gm: Dict[str, Any], kind: int, mt: int,
                      prop_names: List[str],
                      fields: Dict[str, torch.Tensor],
                      xvec: torch.Tensor,
                      layer_indx: List[int]) -> Dict[str, torch.Tensor]:
    nz, nx = x64.shape
    total = nz * nx
    comps: Dict[str, torch.Tensor] = {}
    # Evaluate in flat row-major chunks, matching C++ k outer / i inner.
    xflat = x64.reshape(-1)
    zflat = z64.reshape(-1)
    out_flat: Dict[str, torch.Tensor] = {}
    for name in _component_names(kind):
        out_flat[name] = torch.zeros(total, dtype=torch.float32)
    for start in range(0, total, _LOC_CHUNK):
        end = min(total, start + _LOC_CHUNK)
        var, _ = _assign_grid_points(
            xflat[start:end], zflat[start:end], gm, xvec, fields,
            prop_names, layer_indx)
        part: Dict[str, torch.Tensor] = {}
        _convert_var(var, kind, mt, part)
        for name, val in part.items():
            out_flat[name][start:end] = val
    for name, val in out_flat.items():
        comps[name] = val.reshape(nz, nx)
    return comps


def _half_grid(gx: torch.Tensor, gz: torch.Tensor):
    nx = gx.shape[1]
    nz = gx.shape[0]
    hx = gx.clone()
    hz = gz.clone()
    # GenerateHalfGrid GRID_CURV: interior cell centers, left-associative sum.
    s = ((gx[:-1, :-1] + gx[:-1, 1:]) + gx[1:, 1:]) + gx[1:, :-1]
    t = ((gz[:-1, :-1] + gz[:-1, 1:]) + gz[1:, 1:]) + gz[1:, :-1]
    hx[:-1, :-1] = s / 4.0
    hz[:-1, :-1] = t / 4.0
    return hx, hz


def _layer_number_grid(hx: torch.Tensor, hz: torch.Tensor,
                       gm: Dict[str, Any], xvec: torch.Tensor,
                       fields: Dict[str, torch.Tensor]) -> torch.Tensor:
    nz, nx = hx.shape
    npts = nz * nx
    hxf = hx.reshape(-1)
    hzf = hz.reshape(-1)
    ngz = [int(v) for v in gm["NGz"]]
    nl = int(gm["NL"])
    elevation = fields["elevation"]
    # Layer boundary rows: cumulative NGz offsets.
    rows = []
    cum = 0
    for layer in range(nl):
        rows.append(cum)
        cum += ngz[layer]
    xq = hxf.to(torch.float32)
    meta = _interp_meta(xq, xvec)
    elev = torch.empty((nl, npts), dtype=torch.float32)
    for li, row in enumerate(rows):
        elev[li] = _interp_field_row(elevation, torch.full_like(
            xq, row, dtype=torch.long), meta)
    mi = _find_last_ge(hzf.to(torch.float32), elev)
    above = (mi == -1)
    if bool(above.any()):
        # findLastGreaterEqualIndex(elevation[0], elevation, NL)
        mi2 = _find_last_ge(elev[0], elev)
        mi = torch.where(above, mi2, mi)
    return mi.reshape(nz, nx)


def _cell_subpoints(hx: torch.Tensor, hz: torch.Tensor,
                    cells_i: torch.Tensor, cells_k: torch.Tensor):
    """Return double submesh coordinates shape (ncells, 81)."""
    # Mesh vertices for cell (k,i): idx0=(k-1,i-1), idx1=(k-1,i),
    # idx2=(k,i), idx3=(k,i-1).
    i0 = cells_i - 1
    k0 = cells_k - 1
    v0x = hx[k0, i0].double()
    v0z = hz[k0, i0].double()
    v1x = hx[k0, cells_i].double()
    v1z = hz[k0, cells_i].double()
    v2x = hx[cells_k, cells_i].double()
    v2z = hz[cells_k, cells_i].double()
    v3x = hx[cells_k, i0].double()
    v3z = hz[cells_k, i0].double()
    iv = torch.arange(NG_SUB + 1, dtype=torch.float64)
    kv = torch.arange(NG_SUB + 1, dtype=torch.float64)
    # Double arithmetic mirroring MeshSubdivide's operation order.
    lx0 = v0x[:, None] + ((v1x - v0x) / float(NG_SUB))[:, None] * iv[None, :]
    lz0 = v0z[:, None] + ((v1z - v0z) / float(NG_SUB))[:, None] * iv[None, :]
    lx1 = v3x[:, None] + ((v2x - v3x) / float(NG_SUB))[:, None] * iv[None, :]
    lz1 = v3z[:, None] + ((v2z - v3z) / float(NG_SUB))[:, None] * iv[None, :]
    gx = lx0[:, None, :] + ((lx1 - lx0) / float(NG_SUB))[:, None, :] * kv[None, :, None]
    gz = lz0[:, None, :] + ((lz1 - lz0) / float(NG_SUB))[:, None, :] * kv[None, :, None]
    return gx.reshape(-1, (NG_SUB + 1) * (NG_SUB + 1)), \
        gz.reshape(-1, (NG_SUB + 1) * (NG_SUB + 1))


def _har_ari_submesh(comps: Dict[str, torch.Tensor], x64: torch.Tensor,
                     z64: torch.Tensor, gm: Dict[str, Any], kind: int,
                     mt: int, method: str, prop_names: List[str],
                     fields: Dict[str, torch.Tensor],
                     xvec: torch.Tensor, layer_indx: List[int],
                     *, mater: torch.Tensor | None = None,
                     assign_fn=None) -> None:
    if mater is None:
        nl = int(gm["NL"])
        if nl < 2:
            return
        xf = x64.to(torch.float32)
        zf = z64.to(torch.float32)
        hx, hz = _half_grid(xf, zf)
        mater = _layer_number_grid(hx, hz, gm, xvec, fields)
    else:
        hx, hz = _half_grid(x64.to(torch.float32), z64.to(torch.float32))
    nz, nx = mater.shape
    if nz < 3 or nx < 3:
        return
    v0 = mater[0:nz - 2, 0:nx - 2]
    v1 = mater[0:nz - 2, 1:nx - 1]
    v2 = mater[1:nz - 1, 1:nx - 1]
    v3 = mater[1:nz - 1, 0:nx - 2]
    valid = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
    diff = ~((v0 == v1) & (v1 == v2) & (v2 == v3))
    mask = valid & diff
    nz_i, nx_i = torch.where(mask)
    if nz_i.numel() == 0:
        return
    cells_k = nz_i + 1
    cells_i = nx_i + 1
    nb_total = cells_i.numel()

    iso_aniso = (kind == 4 and mt == ELASTIC_ISOTROPIC)
    vti_aniso = (kind == 4 and _is_vti_format(mt))
    if kind == 0:
        acc_names = ["var"]
    elif kind == 1:
        acc_names = ["rho", "kappa"]
    elif kind == 2 or iso_aniso:
        acc_names = ["rho", "lambda", "mu"]
    elif kind == 3 or vti_aniso:
        acc_names = ["rho", "c11", "c13", "c33", "c55"]
    else:
        acc_names = ["rho", "c11", "c13", "c15", "c33", "c35", "c55"]

    nsub = (NG_SUB + 1) ** 2
    for cstart in range(0, nb_total, _CELL_CHUNK):
        cend = min(nb_total, cstart + _CELL_CHUNK)
        ncell = cend - cstart
        sub_x, sub_z = _cell_subpoints(
            hx, hz, cells_i[cstart:cend], cells_k[cstart:cend])
        sx = sub_x.reshape(-1)
        sz = sub_z.reshape(-1)
        if assign_fn is None:
            var, on = _assign_grid_points(
                sx, sz, gm, xvec, fields, prop_names, layer_indx)
        else:
            var, on = assign_fn(sx, sz)
        # Store as (ncell, nsub) in C++ subpoint order.
        var_cell = [v.reshape(ncell, nsub) for v in var]
        on_cell = on.reshape(ncell, nsub)
        acc = {name: torch.zeros(ncell, dtype=torch.float32)
               for name in acc_names}
        num_dis = torch.full((ncell,), nsub, dtype=torch.int64)
        one64 = torch.tensor(1.0, dtype=torch.float64)

        def add_double(name, rhs_double, off):
            acc[name] = torch.where(
                off, (acc[name].double() + rhs_double).float(), acc[name])

        def add_float(name, rhs_float, off):
            acc[name] = torch.where(off, acc[name] + rhs_float, acc[name])

        for s in range(nsub):
            on_s = on_cell[:, s]
            off = ~on_s
            if bool(on_s.any()):
                num_dis = num_dis - on_s.to(torch.int64)
            vsub = [v[:, s] for v in var_cell]
            if kind == 0:
                val = vsub[0]
                if method == "ari":
                    add_float("var", val, off)
                else:
                    add_double("var", one64 / val.double(), off)
            elif kind == 1:
                rho, vp = vsub[0], vsub[1]
                if method == "ari":
                    add_float("rho", rho, off)
                    add_float("kappa", (vp * vp) * rho, off)
                else:
                    add_float("rho", rho, off)
                    rec = one64 / ((vp * vp * rho).double())
                    add_double("kappa", rec, off)
            elif kind == 2 or iso_aniso:
                rho, vp, vs = vsub[0], vsub[1], vsub[2]
                mu = (vs * vs) * rho
                lam = (((vp * vp) * rho).double() - 2.0 * mu.double()).float()
                if method == "ari":
                    add_float("rho", rho, off)
                    add_float("lambda", lam, off)
                    add_float("mu", mu, off)
                else:
                    add_float("rho", rho, off)
                    add_double("lambda", one64 / (lam + mu).double(), off)
                    add_double("mu", one64 / mu.double(), off)
            elif kind == 3 or vti_aniso:
                c11p, c33p, c55p, c13p, rhop = _para2vti(vsub, mt)
                if method == "ari":
                    add_float("rho", rhop, off)
                    add_float("c11", c11p, off)
                    add_float("c13", c13p, off)
                    add_float("c33", c33p, off)
                    add_float("c55", c55p, off)
                else:
                    add_float("rho", rhop, off)
                    add_double("c11", one64 / c11p.double(), off)
                    add_double("c13", one64 / c13p.double(), off)
                    add_double("c33", one64 / c33p.double(), off)
                    add_double("c55", one64 / c55p.double(), off)
            else:
                c11p, c13p, c15p, c33p, c35p, c55p, rhop = _para2tti(vsub, mt)
                if method == "ari":
                    add_float("rho", rhop, off)
                    add_float("c11", c11p, off)
                    add_float("c13", c13p, off)
                    add_float("c15", c15p, off)
                    add_float("c33", c33p, off)
                    add_float("c35", c35p, off)
                    add_float("c55", c55p, off)
                else:
                    add_float("rho", rhop, off)
                    add_double("c11", one64 / c11p.double(), off)
                    add_double("c13", one64 / c13p.double(), off)
                    add_double("c15", one64 / c15p.double(), off)
                    add_double("c33", one64 / c33p.double(), off)
                    add_double("c35", one64 / c35p.double(), off)
                    add_double("c55", one64 / c55p.double(), off)

        nd_d = num_dis.double()
        nd_f = num_dis.to(torch.float32)
        # Compute final values into temporary full-grid slices.
        if kind == 0:
            if method == "ari":
                val = acc["var"] / nd_f
            else:
                bad_num = num_dis < 1
                if bool(bad_num.any()):
                    raise RuntimeError(
                        "Too few sub-grid points for one-component har")
                val = (nd_d / acc["var"].double()).float()
            comps["var"][cells_k[cstart:cend], cells_i[cstart:cend]] = val
        elif kind == 1:
            if method == "ari":
                rho = acc["rho"] / nd_f
                kappa = acc["kappa"] / nd_f
            else:
                rho = (acc["rho"].double() / nd_d).float()
                kappa = (nd_d / acc["kappa"].double()).float()
            comps["rho"][cells_k[cstart:cend], cells_i[cstart:cend]] = rho
            comps["kappa"][cells_k[cstart:cend], cells_i[cstart:cend]] = kappa
        elif kind == 2 or iso_aniso:
            if method == "ari":
                lam = (acc["lambda"].double() / nd_d).float()
                mu = (acc["mu"].double() / nd_d).float()
                rho = (acc["rho"].double() / nd_d).float()
            else:
                har_mu = (nd_d / acc["mu"].double()).float()
                har_kappa = (nd_d / acc["lambda"].double()).float()
                lam = har_kappa - har_mu
                mu = har_mu
                rho = acc["rho"] / nd_f
            if iso_aniso:
                comps["rho"][cells_k[cstart:cend], cells_i[cstart:cend]] = rho
                comps["c13"][cells_k[cstart:cend], cells_i[cstart:cend]] = lam
                comps["c55"][cells_k[cstart:cend], cells_i[cstart:cend]] = mu
            else:
                comps["rho"][cells_k[cstart:cend], cells_i[cstart:cend]] = rho
                comps["lambda"][cells_k[cstart:cend], cells_i[cstart:cend]] = lam
                comps["mu"][cells_k[cstart:cend], cells_i[cstart:cend]] = mu
        elif kind == 3 or vti_aniso:
            names = ["c11", "c13", "c33", "c55"]
            for name in names:
                if method == "ari":
                    val = acc[name] / nd_f
                else:
                    val = (nd_d / acc[name].double()).float()
                comps[name][cells_k[cstart:cend], cells_i[cstart:cend]] = val
            if method == "ari":
                rho = acc["rho"] / nd_f
            else:
                rho = acc["rho"] / nd_f
            comps["rho"][cells_k[cstart:cend], cells_i[cstart:cend]] = rho
        else:
            names = ["c11", "c13", "c15", "c33", "c35", "c55"]
            for name in names:
                if method == "ari":
                    val = acc[name] / nd_f
                else:
                    val = (nd_d / acc[name].double()).float()
                comps[name][cells_k[cstart:cend], cells_i[cstart:cend]] = val
            rho = acc["rho"] / nd_f
            comps["rho"][cells_k[cstart:cend], cells_i[cstart:cend]] = rho

    if kind == 4 and mt == ELASTIC_ISOTROPIC:
        lam = comps["c13"]
        mu = comps["c55"]
        c11 = (lam.double() + 2.0 * mu.double()).float()
        comps["c11"] = c11
        comps["c33"] = c11
        comps["c15"] = torch.zeros_like(c11)
        comps["c35"] = torch.zeros_like(c11)
    elif kind == 4 and _is_vti_format(mt):
        comps["c15"] = torch.zeros_like(comps["rho"])
        comps["c35"] = torch.zeros_like(comps["rho"])


def build_grid_components(inputs, params: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Build grid medium components (full grid including ghosts) on CPU."""
    gm, kind, mt, method, prop_names, fields = _prepare_model(params)
    x64 = _to_f32_full(inputs.x).to(torch.float64)
    z64 = _to_f32_full(inputs.z).to(torch.float64)
    xvec = _xvec(gm)
    layer_indx = _layer_indices(gm)
    comps = _compute_loc_full(
        x64, z64, gm, kind, mt, prop_names, fields, xvec, layer_indx)
    if method in ("har", "ari"):
        _har_ari_submesh(
            comps, x64, z64, gm, kind, mt, method, prop_names, fields,
            xvec, layer_indx)
    # Ensure all returned tensors are detached contiguous float32 full-grid.
    return {name: comps[name].to(dtype=torch.float32).contiguous()
            for name in _component_names(kind)}
