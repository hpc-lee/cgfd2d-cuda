"""CPU PyTorch implementation of layered-media ``loc``/``har``/``ari``.

The algorithm follows the C++ reference implementation (and the GPU C
``media_layer2model.cpp``): every interface is an arbitrary elevation curve
with base/gradient/power property profiles, points above the first interface
take the first active interface, and ``har``/``ari`` average the 9x9
submesh of cells cut by an interface.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from . import medium_grid as mg
from .constants import is_viscoelastic_kind
from .io.media import read_layer_media_file

FLT_MAX = torch.finfo(torch.float32).max
_LAYER_CHUNK = 65536


def _find_first_ge(value: torch.Tensor, elems: torch.Tensor) -> torch.Tensor:
    """Vectorized findFirstGreaterEqualIndex over (rows, points) arrays."""
    rows, p = elems.shape
    idx = torch.full((p,), -1, dtype=torch.long)
    dist = torch.full((p,), FLT_MAX, dtype=torch.float32)
    done = torch.zeros(p, dtype=torch.bool)
    neg_flt_max = -FLT_MAX
    for i in range(rows):
        xi = elems[i]
        valid = (~done) & (xi != neg_flt_max)
        nd = xi - value
        cond = valid & (nd >= 0) & (nd <= dist)
        exact = cond & (nd <= 1e-6)
        if bool(exact.any()):
            idx = torch.where(exact, torch.full_like(idx, i), idx)
            done = done | exact
        upd = cond & (~exact)
        if bool(upd.any()):
            dist = torch.where(upd, nd, dist)
            idx = torch.where(upd, torch.full_like(idx, i), idx)
    return idx


def _compact_active(active: torch.Tensor, elevs: torch.Tensor,
                    internum: torch.Tensor):
    """Compact per-point active interfaces (top-to-bottom order)."""
    ni, p = active.shape
    rank = torch.cumsum(active.to(torch.long), dim=0) - 1
    compact_elev = torch.full((ni, p), -FLT_MAX, dtype=torch.float32)
    compact_num = torch.full((ni, p), -1, dtype=torch.long)
    if bool(active.any()):
        pidx = torch.arange(p, dtype=torch.long).unsqueeze(0).expand(ni, p)
        target = (rank[active] * p + pidx[active])
        compact_elev.view(-1)[target] = elevs[active]
        compact_num.view(-1)[target] = internum.expand(ni, p)[active]
    return compact_elev, compact_num


def _interpolate_elevation(itf: Dict[str, torch.Tensor], xq: torch.Tensor,
                           x64: torch.Tensor):
    xloc = itf["xloc"]
    active = (x64 >= xloc[0].double()) & (x64 <= xloc[-1].double())
    meta = mg._interp_meta(xq, xloc)
    elev = mg._interp_all_rows(itf["elevation"].unsqueeze(0), meta)[0]
    return active, elev, meta


def _eval_layer_points(x64: torch.Tensor, z64: torch.Tensor,
                       lm: Dict[str, Any], prop_names: List[str],
                       ix: torch.Tensor | None = None,
                       iz: torch.Tensor | None = None,
                       ) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Vectorized assign_layer_point over double coordinates."""
    ni = int(lm["NI"])
    interfaces = lm["interfaces"]
    p = x64.numel()
    xq = x64.to(torch.float32)
    zq = z64.to(torch.float32)

    active_rows = []
    elev_rows = []
    metas = []
    for itf in interfaces:
        active, elev, meta = _interpolate_elevation(itf, xq, x64)
        active_rows.append(active)
        elev_rows.append(elev)
        metas.append(meta)
    active_mat = torch.stack(active_rows, 0)
    count = active_mat.sum(0)
    bad = count == 0
    if bool(bad.any()):
        loc = int(bad.nonzero(as_tuple=False)[0].item())
        ci = int(ix[loc].item()) if ix is not None else 0
        ck = int(iz[loc].item()) if iz is not None else 0
        raise RuntimeError(
            f"Error: Grid({ci}, {ck})=({x64[loc].item()}, "
            f"{z64[loc].item()}) is out of every interface, please check "
            "the in_lay_file and give a larger interface range in x!"
        )
    internum = torch.arange(ni, dtype=torch.long).unsqueeze(1)
    compact_elev, compact_num = _compact_active(
        active_mat, torch.stack(elev_rows, 0), internum)

    ar = torch.arange(p, dtype=torch.long)
    mi = mg._find_last_ge(zq, compact_elev)
    mi_safe = mi.clamp(min=0)
    e_mi = compact_elev[mi_safe, ar]
    on = (mi > -1) & ((zq - e_mi).abs() < 1.0)

    dz = torch.zeros(p, dtype=torch.float32)
    has_mi = mi >= 0
    if bool(has_mi.any()):
        dz = torch.where(has_mi, (e_mi.double() - z64).float(), dz)

    above = mi == -1
    mi2 = mg._find_last_ge(compact_elev[0], compact_elev)
    mi2_safe = mi2.clamp(min=0)
    k_above = compact_num[mi2_safe, ar]
    k_mi = compact_num[mi_safe, ar]

    avg_cond = has_mi & (dz.abs() < 1.0)
    fi = _find_first_ge(zq, compact_elev) - 1
    # C++ only uses fi when isEqual(dz, 0.0); guard the gather for other rows.
    fi_safe = fi.clamp(min=0)
    k_fi = compact_num[fi_safe, ar]
    e_fi = compact_elev[fi_safe, ar]
    dz2 = (e_fi.double() - z64).float()
    avg_mask = avg_cond & (fi >= 0)

    var_main = [torch.zeros(p, dtype=torch.float32) for _ in prop_names]
    var_top = [torch.zeros(p, dtype=torch.float32) for _ in prop_names]

    for idx_ni, itf in enumerate(interfaces):
        mask_below = has_mi & (k_mi == idx_ni)
        mask_above = above & (k_above == idx_ni)
        mask_avg = avg_mask & (k_fi == idx_ni)
        if not (bool(mask_below.any()) or bool(mask_above.any()) or
                bool(mask_avg.any())):
            continue
        meta = metas[idx_ni]
        rows = []
        for name in prop_names:
            rows.extend([itf[name], itf[name + "_grad"],
                         itf[name + "_pow"]])
        vals = mg._interp_all_rows(torch.stack(rows, 0), meta)
        for pi, name in enumerate(prop_names):
            b = vals[3 * pi]
            g = vals[3 * pi + 1]
            pw = vals[3 * pi + 2]
            if bool(mask_below.any()):
                base_dz = torch.where(mask_below, dz,
                                      torch.ones_like(dz))
                exp = torch.where(mask_below, pw, torch.ones_like(pw))
                val = (b.double() +
                       torch.pow(base_dz.double(), exp.double()) *
                       g.double()).float()
                var_main[pi] = torch.where(mask_below, val, var_main[pi])
            if bool(mask_above.any()):
                var_main[pi] = torch.where(mask_above, b, var_main[pi])
            if bool(mask_avg.any()):
                base_dz2 = torch.where(mask_avg, dz2,
                                       torch.ones_like(dz2))
                exp2 = torch.where(mask_avg, pw, torch.ones_like(pw))
                top = (b.double() +
                       torch.pow(base_dz2.double(), exp2.double()) *
                       g.double()).float()
                var_top[pi] = torch.where(mask_avg, top, var_top[pi])

    var: List[torch.Tensor] = []
    for pi in range(len(prop_names)):
        avg_val = ((var_main[pi].double() + var_top[pi].double()) /
                   2.0).float()
        var.append(torch.where(avg_mask, avg_val, var_main[pi]))
    return var, on


def _prepare_model(params: Dict[str, Any]):
    if "layer_model" in params:
        lm = params["layer_model"]
    elif "layer_file" in params:
        lm = read_layer_media_file(str(params["layer_file"]))
    else:
        raise RuntimeError("medium.input 'layer' requires layer_model or layer_file")
    mt = int(lm["media_type_code"])
    kind = int(params["kind"])
    if is_viscoelastic_kind(kind):
        raise RuntimeError(
            "viscoelastic layer media is built from an elastic_isotropic "
            "main model plus one_component Qp/Qs auxiliary files")
    if kind == 0 and mt != mg.ONE_COMPONENT:
        raise RuntimeError("layer media_type is not one_component")
    if kind == 1 and mt != mg.ACOUSTIC_ISOTROPIC:
        raise RuntimeError("layer media_type is not acoustic_isotropic")
    if kind == 2 and mt != mg.ELASTIC_ISOTROPIC:
        raise RuntimeError("layer media_type is not elastic_isotropic")
    if kind == 3 and not mg._is_vti_format(mt):
        raise RuntimeError("layer media_type is not a VTI format")
    if kind == 4 and mt not in (
            mg.ELASTIC_ISOTROPIC, mg.ELASTIC_VTI_PREM,
            mg.ELASTIC_VTI_THOMSEN, mg.ELASTIC_VTI_CIJ,
            mg.ELASTIC_TTI_THOMSEN, mg.ELASTIC_TTI_BOND,
            mg.ELASTIC_ANISO_CIJ):
        raise RuntimeError("layer media_type is not supported for aniso")
    method = str(params.get("equivalent_method", "loc"))
    if method == "tti":
        raise RuntimeError("medium.equivalent_method 'tti' is not supported")
    if method not in ("loc", "har", "ari"):
        raise RuntimeError("Unknown equivalent_medium_method: " + method)
    prop_names = mg._media_field_names(mt)
    return lm, kind, mt, method, prop_names


def _compute_loc_full(x64: torch.Tensor, z64: torch.Tensor,
                      lm: Dict[str, Any], kind: int, mt: int,
                      prop_names: List[str]) -> Dict[str, torch.Tensor]:
    nz, nx = x64.shape
    total = nz * nx
    xflat = x64.reshape(-1)
    zflat = z64.reshape(-1)
    out_flat: Dict[str, torch.Tensor] = {}
    for name in mg._component_names(kind):
        out_flat[name] = torch.zeros(total, dtype=torch.float32)
    for start in range(0, total, _LAYER_CHUNK):
        end = min(total, start + _LAYER_CHUNK)
        idx = torch.arange(start, end, dtype=torch.long)
        var, _ = _eval_layer_points(
            xflat[start:end], zflat[start:end], lm, prop_names,
            ix=idx % nx, iz=idx // nx)
        part: Dict[str, torch.Tensor] = {}
        mg._convert_var(var, kind, mt, part)
        for name, val in part.items():
            out_flat[name][start:end] = val
    return {name: val.reshape(nz, nx) for name, val in out_flat.items()}


def _mark_interface_number(hx: torch.Tensor, hz: torch.Tensor,
                           lm: Dict[str, Any]) -> torch.Tensor:
    nz, nx = hx.shape
    npts = nz * nx
    hxf = hx.reshape(-1)
    hzf = hz.reshape(-1)
    interfaces = lm["interfaces"]
    active_rows = []
    elev_rows = []
    metas = []
    for itf in interfaces:
        xloc = itf["xloc"]
        active = (hxf >= xloc[0]) & (hxf <= xloc[-1])
        meta = mg._interp_meta(hxf, xloc)
        elev = mg._interp_all_rows(itf["elevation"].unsqueeze(0), meta)[0]
        active_rows.append(active)
        elev_rows.append(elev)
        metas.append(meta)
    active_mat = torch.stack(active_rows, 0)
    bad = active_mat.sum(0) == 0
    if bool(bad.any()):
        loc = int(bad.nonzero(as_tuple=False)[0].item())
        raise RuntimeError(
            f"Error: Grid({loc % nx}, {loc // nx})="
            f"({hxf[loc].item()}, {hzf[loc].item()}) is out of every "
            "interface, please check the in_lay_file and give a larger "
            "interface range in x!"
        )
    internum = torch.arange(int(lm["NI"]), dtype=torch.long).unsqueeze(1)
    compact_elev, compact_num = _compact_active(
        active_mat, torch.stack(elev_rows, 0), internum)
    ar = torch.arange(npts, dtype=torch.long)
    mi = mg._find_last_ge(hzf, compact_elev)
    above = mi == -1
    if bool(above.any()):
        mi2 = mg._find_last_ge(compact_elev[0], compact_elev)
        mi = torch.where(above, mi2, mi)
    mater = compact_num[mi.clamp(min=0), ar]
    return mater.reshape(nz, nx)


def build_layer_components(inputs, params: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Build layered-medium components (full grid including ghosts) on CPU."""
    lm, kind, mt, method, prop_names = _prepare_model(params)
    x64 = mg._to_f32_full(inputs.x).to(torch.float64)
    z64 = mg._to_f32_full(inputs.z).to(torch.float64)
    comps = _compute_loc_full(x64, z64, lm, kind, mt, prop_names)
    if method in ("har", "ari"):
        xf = x64.to(torch.float32)
        zf = z64.to(torch.float32)
        hx, hz = mg._half_grid(xf, zf)
        mater = _mark_interface_number(hx, hz, lm)

        def assign_fn(sx, sz):
            return _eval_layer_points(sx, sz, lm, prop_names)

        mg._har_ari_submesh(
            comps, x64, z64, None, kind, mt, method, prop_names, None,
            None, None, mater=mater, assign_fn=assign_fn)
    return {name: comps[name].to(dtype=torch.float32).contiguous()
            for name in mg._component_names(kind)}
