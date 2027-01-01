"""Raw binary (float32) medium input with pointwise bilinear interpolation.

The binary layout follows the original GPU/C ``binfile`` medium path: each
property is stored in a separate raw FP32 file whose first coordinate is
``dim1`` (fastest varying) and second coordinate is ``dim2``.  Values are
interpolated pointwise to the computation grid (``loc`` only); raw binary
arrays contain no layer/interface information, so interface equivalent-medium
averaging is not applied.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from .constants import is_gmb, is_graves, is_viscoelastic_kind
from .numeric import f32


def _read_binary(path: str, count: int) -> torch.Tensor:
    try:
        arr = np.fromfile(path, dtype=np.float32)
    except OSError as exc:
        raise RuntimeError(
            f"cannot read binary medium file {path}: {exc}"
        ) from exc
    if arr.size != count:
        raise RuntimeError(
            f"binary medium file {path} has {arr.size} float32 values, "
            f"expected {count}"
        )
    return torch.from_numpy(arr.astype(np.float32, copy=False)).contiguous()


def _layout(bin_cfg) -> Tuple[torch.Tensor, torch.Tensor, int, int, str, str]:
    size1, size2 = int(bin_cfg.size[0]), int(bin_cfg.size[1])
    spacing1 = f32(float(bin_cfg.spacing[0]))
    spacing2 = f32(float(bin_cfg.spacing[1]))
    origin1 = f32(float(bin_cfg.origin[0]))
    origin2 = f32(float(bin_cfg.origin[1]))
    idx1 = torch.arange(size1, dtype=torch.float32)
    idx2 = torch.arange(size2, dtype=torch.float32)
    vec1 = torch.tensor(origin1, dtype=torch.float32) + (
        torch.tensor(spacing1, dtype=torch.float32) * idx1
    )
    vec2 = torch.tensor(origin2, dtype=torch.float32) + (
        torch.tensor(spacing2, dtype=torch.float32) * idx2
    )
    dim1 = str(bin_cfg.dim1)
    dim2 = str(bin_cfg.dim2)
    if dim1 == "x" and dim2 == "z":
        xvec, zvec = vec1, vec2
    elif dim1 == "z" and dim2 == "x":
        xvec, zvec = vec2, vec1
    else:
        raise RuntimeError("binfile dim1/dim2 must be 'x' and 'z'")
    return xvec, zvec, size1, size2, dim1, dim2


def _load_field(bin_cfg, path: str, input_name: str):
    xvec, zvec, size1, size2, dim1, dim2 = _layout(bin_cfg)
    raw = _read_binary(path, size1 * size2)
    arr = raw.reshape(size2, size1)
    if dim1 == "x":
        # arr is [z, x]
        return xvec, zvec, arr
    # arr is [x, z]; transpose to canonical [z, x]
    return xvec, zvec, arr.transpose(0, 1).contiguous()


def _interpolate_field(xq: torch.Tensor, zq: torch.Tensor,
                       xvec: torch.Tensor, zvec: torch.Tensor,
                       data: torch.Tensor) -> torch.Tensor:
    # xvec/zvec are uniform; match the original C 2D interpolation order.
    shape = xq.shape
    xf = xq.reshape(-1).to(torch.float32)
    zf = zq.reshape(-1).to(torch.float32)
    dx = xvec[1] - xvec[0]
    dz = zvec[1] - zvec[0]
    rx = (xf - xvec[0]) / dx
    rz = (zf - zvec[0]) / dz
    nx = xvec.numel()
    nz = zvec.numel()
    ix0 = torch.floor(rx).to(torch.long).clamp(min=0, max=nx - 1)
    ix2 = torch.ceil(rx).to(torch.long).clamp(min=0, max=nx - 1)
    iz0 = torch.floor(rz).to(torch.long).clamp(min=0, max=nz - 1)
    iz2 = torch.ceil(rz).to(torch.long).clamp(min=0, max=nz - 1)

    v00 = data[iz0, ix0]
    v02 = data[iz2, ix0]
    v20 = data[iz0, ix2]
    v22 = data[iz2, ix2]

    same_x = ix0 == ix2
    x0 = xvec[ix0]
    x1 = xvec[ix2]
    den_x = torch.where(same_x, torch.ones_like(x0), x1 - x0)
    wx = torch.where(same_x, torch.zeros_like(xf), (xf - x0) / den_x)
    v10 = torch.where(same_x, v00, v00 + wx * (v20 - v00))
    v12 = torch.where(same_x, v02, v02 + wx * (v22 - v02))

    same_z = iz0 == iz2
    z0 = zvec[iz0]
    z1 = zvec[iz2]
    den_z = torch.where(same_z, torch.ones_like(z0), z1 - z0)
    wz = torch.where(same_z, torch.zeros_like(zf), (zf - z0) / den_z)
    val = torch.where(same_z, v10, v10 + wz * (v12 - v10))
    return val.reshape(shape)


def build_bin_components(inputs, bin_cfg, kind: int, visco_kind: int = 0):
    """Interpolate raw binary medium fields to the full computation grid."""
    xq = inputs.x.detach().to(dtype=torch.float32).contiguous()
    zq = inputs.z.detach().to(dtype=torch.float32).contiguous()
    xvec, zvec, rho_raw = _load_field(bin_cfg, bin_cfg.rho, "rho")
    rho = _interpolate_field(xq, zq, xvec, zvec, rho_raw)
    _, _, vp_raw = _load_field(bin_cfg, bin_cfg.vp, "Vp")
    vp = _interpolate_field(xq, zq, xvec, zvec, vp_raw)
    _, _, vs_raw = _load_field(bin_cfg, bin_cfg.vs, "Vs")
    vs = _interpolate_field(xq, zq, xvec, zvec, vs_raw)
    mu = (vs * vs) * rho
    vp2rho = (vp * vp) * rho
    lam = (vp2rho.double() - 2.0 * mu.double()).float()
    comps: Dict[str, torch.Tensor] = {
        "rho": rho.contiguous(),
        "lambda": lam.contiguous(),
        "mu": mu.contiguous(),
    }
    if is_viscoelastic_kind(kind):
        if is_gmb(visco_kind):
            if not bin_cfg.qp or not bin_cfg.qs:
                raise RuntimeError(
                    "GMB viscoelastic bin medium requires Qp and Qs files"
                )
        elif is_graves(visco_kind):
            if not bin_cfg.qs:
                raise RuntimeError(
                    "Graves viscoelastic bin medium requires a Qs file"
                )
        if is_gmb(visco_kind):
            _, _, qp_raw = _load_field(bin_cfg, bin_cfg.qp, "Qp")
            _, _, qs_raw = _load_field(bin_cfg, bin_cfg.qs, "Qs")
            comps["Qp"] = _interpolate_field(
                xq, zq, xvec, zvec, qp_raw).contiguous()
            comps["Qs"] = _interpolate_field(
                xq, zq, xvec, zvec, qs_raw).contiguous()
        elif is_graves(visco_kind):
            _, _, qs_raw = _load_field(bin_cfg, bin_cfg.qs, "Qs")
            comps["Qs"] = _interpolate_field(
                xq, zq, xvec, zvec, qs_raw).contiguous()
    return comps
