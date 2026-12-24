"""GPU tensor upload and storage-format conversion helpers."""

from __future__ import annotations

from typing import Any

import torch


def _to_gpu(value: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=dtype, copy=True).contiguous()
    return torch.as_tensor(value, dtype=dtype).to(device=device).contiguous()
