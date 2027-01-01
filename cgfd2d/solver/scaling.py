"""GPU tensor upload and FP16 storage scaling helpers."""

from __future__ import annotations

import math
from typing import Any

import torch

from ..constants import (
    BASE_WAVE_CMP,
    GMB_MEMORY_COMPONENTS,
    MAX_MAXWELL,
)

MAX_WAVE_CMP = BASE_WAVE_CMP + GMB_MEMORY_COMPONENTS * MAX_MAXWELL
METRIC_SCALE_INDEX = {"xi_x": 0, "xi_z": 1, "zeta_x": 2,
                      "zeta_z": 3, "jac": 4}
MEDIUM_SCALE_INDEX = {
    "rho": 0, "kappa": 1, "lambda": 2, "mu": 3,
    "c11": 4, "c13": 5, "c15": 6, "c33": 7, "c35": 8, "c55": 9,
    "Qp": 10, "Qs": 11,
}
MEDIUM_SCALE_ORDER = tuple(
    name for name, _ in sorted(MEDIUM_SCALE_INDEX.items(),
                               key=lambda item: item[1])
)
MEDIUM_SCALE_BASE = MAX_WAVE_CMP + len(METRIC_SCALE_INDEX)
SCALE_VECTOR_LEN = MEDIUM_SCALE_BASE + len(MEDIUM_SCALE_ORDER)
MEDIUM_SCALE_FP32_NAMES = ("Ylam", "Ymu", "wl")
WAVE_PEAK_EXPONENT = 14
WAVE_STORAGE_TARGET_EXPONENT = 8


def _to_gpu(value: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=dtype, copy=True).contiguous()
    return torch.as_tensor(value, dtype=dtype).to(device=device).contiguous()


def scale_from_max(max_abs: float) -> float:
    """Return a power-of-two scale mapping max_abs to <= 2^14."""
    max_abs = float(max_abs)
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return 1.0
    return math.ldexp(1.0, math.ceil(math.log2(max_abs)) - WAVE_PEAK_EXPONENT)


def scale_from_estimate(estimate: float,
                        target_exponent: int = WAVE_STORAGE_TARGET_EXPONENT
                        ) -> float:
    """Return a power-of-two storage scale mapping an amplitude estimate.

    The estimate is intentionally allowed to be approximate: the target
    exponent (default 8, i.e. stored peak around 2^7..2^8) leaves a wide
    overflow/underflow margin in FP16 while keeping full relative precision.
    """
    value = float(estimate)
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    return math.ldexp(1.0,
                      math.ceil(math.log2(value)) - int(target_exponent))


def tensor_scale(tensor: torch.Tensor) -> float:
    if int(tensor.numel()) == 0:
        return 1.0
    cpu = tensor.detach().to(device="cpu", dtype=torch.float32)
    return scale_from_max(float(cpu.abs().amax().item()))


def quantize_half_cpu(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    inv_scale = torch.tensor(1.0 / float(scale), dtype=torch.float32)
    return (cpu * inv_scale).to(torch.float16).contiguous()
