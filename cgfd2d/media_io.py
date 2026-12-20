"""Parsers for the 2D layer (.md2lay) and grid (.md2grd) media ASCII files."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterator, List

import numpy as np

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

# Layer base property names (each has *_grad and *_pow columns following it).
LAYER_FIELDS = {
    "one_component": ["var"],
    "acoustic_isotropic": ["rho", "vp"],
    "elastic_isotropic": ["rho", "vp", "vs"],
    "elastic_vti_prem": ["rho", "vph", "vpv", "vsv", "eta"],
    "elastic_vti_thomsen": ["rho", "vp0", "vs0", "epsilon", "delta"],
    "elastic_vti_cij": ["rho", "c11", "c33", "c55", "c13"],
    "elastic_tti_thomsen": ["rho", "vp0", "vs0", "epsilon", "delta", "dip"],
    "elastic_tti_bond": ["rho", "c11", "c33", "c55", "c13", "dip"],
    "elastic_aniso_cij": ["rho", "c11", "c13", "c15", "c33", "c35", "c55"],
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


def _f32(token: str) -> np.float32:
    return np.float32(token)


def _tokens(path: str) -> Iterator[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("\n"):
                continue
            for tok in line.split():
                yield tok


def _next_tokens(it: Iterator[str], n: int, what: str) -> List[str]:
    out = []
    for _ in range(n):
        try:
            out.append(next(it))
        except StopIteration:
            raise ValueError(f"Error: Insufficient data in {what}")
    return out


def _check_media_type(media_type: str, path: str) -> None:
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(
            f"Error: media_type={media_type} is not supported, please check "
            f"{path}"
        )


def parse_layer_file(path: str) -> Dict[str, Any]:
    """Parse a 2D layer file (.md2lay) for any supported media type."""
    it = _tokens(path)
    try:
        media_type = next(it)
    except StopIteration:
        raise ValueError(f"Error: Please give a media_type in {path}")
    _check_media_type(media_type, path)

    try:
        NI = int(next(it))
    except (StopIteration, ValueError):
        raise ValueError(f"Error: please give a number of layers in {path}")
    if NI < 1:
        raise ValueError(
            f"Error: No enough interfaces (minimum is 1), please check file "
            f"{path}"
        )

    base_fields = LAYER_FIELDS[media_type]
    all_fields: List[str] = []
    for name in base_fields:
        all_fields.extend([name, name + "_grad", name + "_pow"])
    ncol = 2 + len(all_fields)

    interfaces = []
    for ni in range(NI):
        try:
            npoint = int(next(it))
        except (StopIteration, ValueError):
            raise ValueError(
                f"Error: please check the given interfaces mesh in {path}"
            )
        if npoint < 2:
            raise ValueError(
                f"Error: No enough point (minimum is 2), please check file "
                f"{path}"
            )

        xloc = np.zeros(npoint, dtype=np.float32)
        elevation = np.zeros(npoint, dtype=np.float32)
        arrays = {
            name: np.zeros(npoint, dtype=np.float32) for name in all_fields
        }
        for ip in range(npoint):
            vals = _next_tokens(it, ncol, path)
            xloc[ip] = _f32(vals[0])
            elevation[ip] = _f32(vals[1])
            for j, name in enumerate(all_fields):
                arrays[name][ip] = _f32(vals[2 + j])
            if ip > 0 and xloc[ip] < xloc[ip - 1]:
                raise ValueError(
                    f"Error: interface point must be sorted in increasing X, "
                    f"please check #{ip} point of #{ni} interface in {path}"
                )

        entry: Dict[str, Any] = {
            "npoint": npoint,
            "xloc": xloc,
            "elevation": elevation,
        }
        entry.update(arrays)
        interfaces.append(entry)

    return {
        "media_type": media_type,
        "media_type_code": MEDIA_TYPE_CODES[media_type],
        "NI": NI,
        "interfaces": interfaces,
    }


def parse_grid_file(path: str, Xmin: float, Xmax: float) -> Dict[str, Any]:
    """Parse a 2D grid media file (.md2grd) restricted to [Xmin, Xmax]."""
    it = _tokens(path)
    try:
        media_type = next(it)
    except StopIteration:
        raise ValueError(
            f"Error: The GRID MEDIA FILE is wrong, please give a media_type! "
            f"({path})"
        )
    _check_media_type(media_type, path)

    try:
        NL = int(next(it))
    except (StopIteration, ValueError):
        raise ValueError(
            f"Error: The GRID MEDIA FILE is wrong, please give a number of "
            f"layers! ({path})"
        )
    if NL < 1:
        raise ValueError("Error: No enough layers (minimum is 1)!")

    NGz = []
    for i in range(NL):
        try:
            NGz.append(int(next(it)))
        except (StopIteration, ValueError):
            raise ValueError(
                f"Error: please give the number of grids in the {i}-th layer! "
                f"({path})"
            )
    NI = int(sum(NGz))

    try:
        NX = int(next(it))
        MINX = _f32(next(it))
        DX = _f32(next(it))
    except (StopIteration, ValueError):
        raise ValueError(
            f"Error: please check the given interfaces mesh in {path}!"
        )
    if NX < 2:
        raise ValueError("Error: No enough point (NX >= 2)!")

    Xmin32 = _f32(Xmin)
    Xmax32 = _f32(Xmax)
    ratio0 = _f32(_f32(Xmin32 - MINX) / DX)
    ix0 = int(float(ratio0))
    ratio1 = _f32(_f32(Xmax32 - MINX) / DX)
    ix1 = int(math.ceil(float(ratio1)))
    nx = ix1 - ix0 + 1
    minx = _f32(_f32(_f32(ix0) * DX) + MINX)

    if ix0 < 0 or ix1 > NX or nx <= 0:
        raise ValueError(
            "Error: The given media range is smaller than the calculation "
            "grid range in x-direction!"
        )

    columns = GRID_FIELDS[media_type]
    ncol = len(columns)
    inter_line = nx
    inter_slice = inter_line * NI
    arrays = {
        name: np.zeros(inter_slice, dtype=np.float32) for name in columns
    }

    for ni in range(NI):
        for ix in range(NX):
            vals = _next_tokens(it, ncol, path)
            if ix0 <= ix <= ix1:
                ip = (ix - ix0) + ni * inter_line
                for j, name in enumerate(columns):
                    arrays[name][ip] = _f32(vals[j])

    # checkGridData: adjacent layer boundary elevations must match
    if NL >= 2:
        elevation = arrays["elevation"]
        ipoint = 0
        for i in range(NL - 1):
            ipoint += NGz[i]
            for indx in range(nx):
                indx_top = indx + (ipoint - 1) * nx
                indx_bot = indx + ipoint * nx
                if elevation[indx_top] != elevation[indx_bot]:
                    raise ValueError(
                        f"Error: The last elevations of #{i} layer should "
                        f"equal to the first elevations of #{i + 1} layer!, "
                        f"please check {path}!"
                    )

    result: Dict[str, Any] = {
        "media_type": media_type,
        "media_type_code": MEDIA_TYPE_CODES[media_type],
        "NL": NL,
        "NGz": NGz,
        "NI": NI,
        "NX": nx,
        "MINX": float(minx),
        "DX": float(DX),
    }
    result.update(arrays)
    return result
