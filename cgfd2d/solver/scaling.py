"""GPU tensor upload and FP16 storage scaling helpers."""

from __future__ import annotations

import math
from typing import Any, List

import torch

SCALE_VECTOR_LEN = 20
METRIC_SCALE_INDEX = {"xi_x": 0, "xi_z": 1, "zeta_x": 2,
                      "zeta_z": 3, "jac": 4}
MEDIUM_SCALE_ORDER = (
    "rho", "kappa", "lambda", "mu",
    "c11", "c13", "c15", "c33", "c35", "c55",
)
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


def wave_scales_from_peaks(peaks: List[float]) -> List[float]:
    return [scale_from_max(p) for p in peaks]
