"""Media type and field metadata shared with the standalone converter."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import torch

from ..constants import (
    MEDIUM_ACOUSTIC_ISO,
    MEDIUM_ELASTIC_ANISO,
    MEDIUM_ELASTIC_ISO,
    MEDIUM_ELASTIC_VTI,
    MEDIUM_VISCOELASTIC_ISO,
    is_gmb,
)
from ..numeric import f32, f32_add, f32_div, f32_mul, f32_sub
from .text import iter_media_tokens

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

# Grid fields per row; elevation is always the first column.
GRID_FIELDS = {
    "one_component": ["elevation", "var"],
    "acoustic_isotropic": ["elevation", "rho", "vp"],
    "elastic_isotropic": ["elevation", "rho", "vp", "vs"],
    "elastic_vti_prem": ["elevation", "rho", "vph", "vpv", "vsv", "eta"],
    "elastic_vti_thomsen": ["elevation", "rho", "vp0", "vs0", "epsilon", "delta"],
    "elastic_vti_cij": ["elevation", "rho", "c11", "c33", "c55", "c13"],
    "elastic_tti_thomsen": [
        "elevation", "rho", "vp0", "vs0", "epsilon", "delta", "dip",
    ],
    "elastic_tti_bond": [
        "elevation", "rho", "c11", "c33", "c55", "c13", "dip",
    ],
    "elastic_aniso_cij": [
        "elevation", "rho", "c11", "c13", "c15", "c33", "c35", "c55",
    ],
}

# Base property names without the leading elevation column.
MEDIA_FIELDS = {
    name: columns[1:] for name, columns in GRID_FIELDS.items()
}



def medium_component_names(kind: int, visco_kind: int = 0,
                           nmaxwell: int = 0) -> list:
    """Return the component variables stored for a medium kind."""
    kind = int(kind)
    names = ["rho"]
    if kind == MEDIUM_ACOUSTIC_ISO:
        names.append("kappa")
    elif kind == MEDIUM_ELASTIC_ISO:
        names.extend(["lambda", "mu"])
    elif kind == MEDIUM_ELASTIC_VTI:
        names.extend(["c11", "c13", "c33", "c55"])
    elif kind == MEDIUM_ELASTIC_ANISO:
        names.extend(["c11", "c13", "c15", "c33", "c35", "c55"])
    elif kind == MEDIUM_VISCOELASTIC_ISO:
        names.extend(["lambda", "mu"])
        if is_gmb(visco_kind):
            names.extend(["Qp", "Qs"])
            for n in range(int(nmaxwell)):
                names.append(f"Ylam{n + 1}")
                names.append(f"Ymu{n + 1}")
        else:
            names.append("Qs")
    else:
        raise ValueError(f"unsupported medium kind: {kind}")
    return names


def _parse_int_token(tok: str, path: str, what: str) -> int:
    if "_" in tok:
        raise ValueError(
            f"Error: invalid integer '{tok}' in {path} ({what})"
        )
    try:
        return int(tok, 10)
    except ValueError as exc:
        raise ValueError(
            f"Error: invalid integer '{tok}' in {path} ({what})"
        ) from exc


def _parse_float_token(tok: str, path: str, what: str) -> float:
    if "_" in tok:
        raise ValueError(
            f"Error: invalid number '{tok}' in {path} ({what})"
        )
    try:
        value = float(tok)
    except ValueError as exc:
        raise ValueError(
            f"Error: invalid number '{tok}' in {path} ({what})"
        ) from exc
    try:
        return f32(value)
    except ValueError as exc:
        raise ValueError(
            f"Error: invalid number '{tok}' in {path} ({what})"
        ) from exc


def read_grid_media_file(path: str, xmin_req: float, xmax_req: float,
                         global_xmin: float = 0.0,
                         global_xmax: float = 0.0) -> Dict[str, Any]:
    """Read and range-select a regular-grid ``.md2grd`` table in Python.

    This reproduces the former C++ reader's FP32 range selection and format
    validation exactly; the selected field tensors are passed to the CPU
    torch ``loc``/``har``/``ari`` evaluator in ``cgfd2d.medium_grid``.
    """
    try:
        tokens = iter(iter_media_tokens(path))
    except OSError as exc:
        raise ValueError(f"Error: cannot open media file: {path}") from exc

    def require(what: str) -> str:
        try:
            return next(tokens)
        except StopIteration as exc:
            raise ValueError(
                f"Error: insufficient data in {path} while reading {what}"
            ) from exc

    media_type = require("media type")
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(
            f"Error: media_type={media_type} is not supported, please check "
            f"{path}"
        )
    mt = MEDIA_TYPE_CODES[media_type]
    NL = _parse_int_token(require("number of layers"), path,
                          "number of layers")
    if NL < 1:
        raise ValueError("Error: No enough layers (minimum is 1)!")
    NGz: List[int] = []
    ni_sum = 0
    for i in range(NL):
        n = _parse_int_token(
            require(f"number of grids in layer {i}"), path,
            "layer row count",
        )
        if n < 1:
            raise ValueError(
                f"Error: each layer must have at least one row ({path})"
            )
        NGz.append(n)
        ni_sum += n
    if ni_sum > 0x7FFFFFFF:
        raise ValueError("Error: grid media table is too large")
    NI = ni_sum
    NX = _parse_int_token(require("NX"), path, "NX")
    if NX < 2:
        raise ValueError("Error: No enough point (NX >= 2)!")
    MINX = _parse_float_token(require("MINX"), path, "MINX")
    DX = _parse_float_token(require("DX"), path, "DX")
    if DX <= 0.0:
        raise ValueError("Error: grid media DX must be > 0!")

    xmin_req = f32(float(xmin_req))
    xmax_req = f32(float(xmax_req))
    global_xmin = f32(float(global_xmin))
    global_xmax = f32(float(global_xmax))
    diff0 = f32_sub(xmin_req, MINX)
    ratio0 = f32_div(diff0, DX)
    ix0 = int(ratio0)
    diff1 = f32_sub(xmax_req, MINX)
    ratio1 = f32_div(diff1, DX)
    ix1 = int(math.ceil(ratio1))
    nx = ix1 - ix0 + 1
    minx = f32_add(
        f32_mul(f32(float(ix0)), DX),
        MINX,
    )
    if ix0 < 0 or ix1 >= NX or nx <= 0:
        raise ValueError(
            "Error: The given media range is smaller than the calculation "
            "grid range in x-direction!"
        )
    ix0_glob = ix0
    if global_xmax > global_xmin:
        gdiff0 = f32_sub(global_xmin, MINX)
        gr0 = f32_div(gdiff0, DX)
        ix0_glob = int(gr0)
    minx_glob = f32_add(
        f32_mul(f32(float(ix0_glob)), DX),
        MINX,
    )
    field_names = list(GRID_FIELDS[media_type])
    ncol = len(field_names)
    flat: Dict[str, List[float]] = {name: [] for name in field_names}
    next_boundary = NGz[0] if NL >= 2 else -1
    boundary_layer = 0
    prev_elev = [0.0] * NX
    curr_elev = [0.0] * NX
    for ni in range(NI):
        row_selected = [[] for _ in range(ncol)]
        for ix in range(NX):
            for c in range(ncol):
                try:
                    tok = next(tokens)
                except StopIteration as exc:
                    raise ValueError(
                        f"Error: Insufficient data in {path}"
                    ) from exc
                value = _parse_float_token(tok, path, "grid value")
                if c == 0:
                    curr_elev[ix] = value
                if ix0 <= ix <= ix1:
                    row_selected[c].append(value)
        for c, name in enumerate(field_names):
            flat[name].extend(row_selected[c])
        if ni == next_boundary:
            for ix in range(NX):
                if curr_elev[ix] != prev_elev[ix]:
                    raise ValueError(
                        "Error: The last elevations of #" +
                        str(boundary_layer) +
                        " layer should equal to the first elevations of #" +
                        str(boundary_layer + 1) +
                        " layer!, please check " + path + "!"
                    )
            boundary_layer += 1
            if boundary_layer < NL - 1:
                next_boundary += NGz[boundary_layer]
            else:
                next_boundary = -1
        prev_elev, curr_elev = curr_elev, prev_elev
    fields = {
        name: torch.tensor(flat[name], dtype=torch.float32).reshape(NI, nx)
        for name in field_names
    }
    return {
        "media_type_code": int(mt),
        "NL": int(NL),
        "NGz": [int(n) for n in NGz],
        "NI": int(NI),
        "NX": int(nx),
        "COL0": int(ix0),
        "MINX": float(minx),
        "DX": float(DX),
        "CONTEXT_IX0": int(ix0_glob),
        "CONTEXT_MINX": float(minx_glob),
        "fields": fields,
    }


def read_layer_media_file(path: str) -> Dict[str, Any]:
    """Read a layered ``.md2lay`` file into CPU torch tensors.

    Each interface stores ``xloc``, ``elevation`` and, for every property in
    ``MEDIA_FIELDS[media_type]``, the base, ``_grad`` and ``_pow`` curves.
    """
    tokens = list(iter_media_tokens(path))
    if not tokens:
        raise ValueError(f"Error: Please give a media_type in {path}")
    media_type = tokens[0]
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(
            f"Error: media_type={media_type} is not supported, please check "
            f"{path}"
        )
    pos = 1
    if pos >= len(tokens):
        raise ValueError(f"Error: please give a number of layers in {path}")
    try:
        NI = int(tokens[pos])
    except ValueError as exc:
        raise ValueError(
            f"Error: please give a number of layers in {path}"
        ) from exc
    pos += 1
    if NI < 1:
        raise ValueError(
            f"Error: No enough interfaces (minimum is 1), please check file "
            f"{path}"
        )

    base_fields = MEDIA_FIELDS[media_type]
    all_fields: List[str] = []
    for name in base_fields:
        all_fields.extend([name, name + "_grad", name + "_pow"])
    ncol = 2 + len(all_fields)

    interfaces: List[Dict[str, torch.Tensor]] = []
    for ni in range(NI):
        if pos >= len(tokens):
            raise ValueError(
                f"Error: please check the given interfaces mesh in {path}"
            )
        try:
            npoint = int(tokens[pos])
        except ValueError as exc:
            raise ValueError(
                f"Error: please check the given interfaces mesh in {path}"
            ) from exc
        pos += 1
        if npoint < 2:
            raise ValueError(
                f"Error: No enough point (minimum is 2), please check file "
                f"{path}"
            )
        end = pos + npoint * ncol
        if end > len(tokens):
            raise ValueError(f"Error: Insufficient data in {path}")
        values = torch.tensor(
            [float(tok) for tok in tokens[pos:end]], dtype=torch.float32
        ).reshape(npoint, ncol)
        pos = end
        xloc = values[:, 0]
        if npoint > 1 and bool((xloc[1:] < xloc[:-1]).any()):
            bad = int(torch.nonzero(xloc[1:] < xloc[:-1])[0, 0]) + 1
            raise ValueError(
                "Error: interface point must be sorted in increasing X, "
                f"please check #{bad} point of #{ni} interface in {path}"
            )
        elev = values[:, 1]
        fields: Dict[str, torch.Tensor] = {
            "xloc": xloc.contiguous(),
            "elevation": elev.contiguous(),
        }
        for j, name in enumerate(all_fields):
            fields[name] = values[:, 2 + j].contiguous()
        interfaces.append(fields)

    return {
        "media_type": media_type,
        "media_type_code": MEDIA_TYPE_CODES[media_type],
        "NI": NI,
        "interfaces": interfaces,
    }
