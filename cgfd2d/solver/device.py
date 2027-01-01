"""Compatibility facade for buffer allocation and setup helpers."""

from .allocation import _select_device, allocate_device_buffers
from .interface import ABI_VERSION, simulation_setup
from .scaling import _to_gpu

__all__ = [
    "ABI_VERSION",
    "_select_device",
    "_to_gpu",
    "allocate_device_buffers",
    "simulation_setup",
]
