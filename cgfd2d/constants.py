"""Shared medium and GMB wavefield layout constants.

These constants are the single Python source of truth for medium-kind
numbers, GMB memory-variable layout, and the supported Maxwell-body range.
The C++/CUDA extension mirrors the layout constants in its own headers.
"""

from __future__ import annotations

MEDIUM_ACOUSTIC_ISO = 1
MEDIUM_ELASTIC_ISO = 2
MEDIUM_ELASTIC_VTI = 3
MEDIUM_ELASTIC_ANISO = 4
MEDIUM_VISCOELASTIC_ISO = 5

VISCO_NONE = 0
VISCO_GRAVES = 1
VISCO_GMB = 2

BASE_WAVE_CMP = 5       # Vx, Vz, Txx, Tzz, Txz
ACOUSTIC_WAVE_CMP = 3   # Vx, Vz, P
GMB_MEMORY_COMPONENTS = 3  # Jxx, Jzz, Jxz per Maxwell mechanism
MAX_MAXWELL = 10
MIN_MAXWELL = 2         # 2N-1 frequency samples need N >= 2


def is_viscoelastic_kind(kind: int) -> bool:
    return int(kind) == MEDIUM_VISCOELASTIC_ISO


def is_gmb(visco_kind: int) -> bool:
    return int(visco_kind) == VISCO_GMB


def is_graves(visco_kind: int) -> bool:
    return int(visco_kind) == VISCO_GRAVES


def solver_ncmp_for(kind: int, visco_kind: int = 0,
                    nmaxwell: int = 0) -> int:
    """Return the number of wavefield components for a medium."""
    kind = int(kind)
    if kind == MEDIUM_ACOUSTIC_ISO:
        return ACOUSTIC_WAVE_CMP
    if is_viscoelastic_kind(kind) and is_gmb(visco_kind):
        return BASE_WAVE_CMP + GMB_MEMORY_COMPONENTS * int(nmaxwell)
    return BASE_WAVE_CMP


def atten_component(mechanism: int, component: int) -> int:
    """Index of a GMB memory component in the wavefield."""
    return (BASE_WAVE_CMP + GMB_MEMORY_COMPONENTS * int(mechanism)
            + int(component))
