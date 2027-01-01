"""Finite-difference operator tables (torch tensors)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch

KMAX_STENCIL = 5
NUM_RK_STAGES = 4
NUM_RK_PAIRS = 4
NUM_FDZ_OP = 4

_MAC_ALL_INDX = [
    [[0, 1, 0, 0, 0], [-1, 0, 0, 0, 0]],
    [[0, 1, 0, 0, 0], [-1, 0, 0, 0, 0]],
    [[0, 1, 2, 0, 0], [-2, -1, 0, 0, 0]],
    [[-1, 0, 1, 2, 3], [-3, -2, -1, 0, 1]],
]
_MAC_ALL_COEF = [
    [[-1.0, 1.0, 0.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0, 0.0]],
    [[-1.0, 1.0, 0.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0, 0.0]],
    [[-7.0 / 6.0, 8.0 / 6.0, -1.0 / 6.0, 0.0, 0.0],
     [1.0 / 6.0, -8.0 / 6.0, 7.0 / 6.0, 0.0, 0.0]],
    [[-0.29164704779069994, -0.66674514216519998, 1.2501177132452999,
      -0.33341180882999999, 0.041686285540599999],
     [-0.041686285540599999, 0.33341180882999999, -1.2501177132452999,
      0.66674514216519998, 0.29164704779069994]],
]
_MAC_ALL_TOTAL_LEN = [[2, 2], [2, 2], [3, 3], [5, 5]]
_FD_FLAGS = [[0, 0], [1, 0], [1, 1], [0, 1]]
_FDC_INDX = [-3, -2, -1, 0, 1, 2, 3]
_FDC_COEF = [-0.02084, 0.1667, -0.7709, 0.0, 0.7709, -0.1667, 0.02084]


@dataclass
class FdTables:
    rk_a: torch.Tensor
    rk_b: torch.Tensor
    rk_rhs_time: torch.Tensor
    pair_fdx_indx: torch.Tensor
    pair_fdx_coef: torch.Tensor
    pair_fdx_len: torch.Tensor
    pair_fdz_indx: torch.Tensor
    pair_fdz_coef: torch.Tensor
    pair_fdz_len: torch.Tensor
    fdc_indx: torch.Tensor
    fdc_coef: torch.Tensor
    fdc_len: int = 7
    fdc_half_len: int = 3
    num_of_pairs: int = NUM_RK_PAIRS
    num_rk_stages: int = NUM_RK_STAGES
    num_of_fdz_op: int = NUM_FDZ_OP

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rk_a": self.rk_a,
            "rk_b": self.rk_b,
            "rk_rhs_time": self.rk_rhs_time,
            "pair_fdx_indx": self.pair_fdx_indx,
            "pair_fdx_coef": self.pair_fdx_coef,
            "pair_fdx_len": self.pair_fdx_len,
            "pair_fdz_indx": self.pair_fdz_indx,
            "pair_fdz_coef": self.pair_fdz_coef,
            "pair_fdz_len": self.pair_fdz_len,
            "fdc_indx": self.fdc_indx,
            "fdc_coef": self.fdc_coef,
            "fdc_len": self.fdc_len,
            "fdc_half_len": self.fdc_half_len,
            "num_of_pairs": self.num_of_pairs,
            "num_rk_stages": self.num_rk_stages,
            "num_of_fdz_op": self.num_of_fdz_op,
        }


def build_fd_tables() -> FdTables:
    fdx_indx = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, 1, KMAX_STENCIL), dtype=torch.int32
    )
    fdx_coef = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, 1, KMAX_STENCIL), dtype=torch.float32
    )
    fdx_len = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, 1), dtype=torch.int32
    )
    fdz_indx = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, NUM_FDZ_OP, KMAX_STENCIL),
        dtype=torch.int32,
    )
    fdz_coef = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, NUM_FDZ_OP, KMAX_STENCIL),
        dtype=torch.float32,
    )
    fdz_len = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, NUM_FDZ_OP), dtype=torch.int32
    )
    for ipair in range(NUM_RK_PAIRS):
        idir0, kdir0 = _FD_FLAGS[ipair]
        for istage in range(NUM_RK_STAGES):
            idir = (idir0 + istage) % 2
            kdir = (kdir0 + istage) % 2
            n = _MAC_ALL_TOTAL_LEN[3][idir]
            fdx_len[ipair, istage, 0] = n
            for k in range(n):
                fdx_indx[ipair, istage, 0, k] = _MAC_ALL_INDX[3][idir][k]
                fdx_coef[ipair, istage, 0, k] = _MAC_ALL_COEF[3][idir][k]
            for ilay in range(NUM_FDZ_OP):
                n = _MAC_ALL_TOTAL_LEN[ilay][kdir]
                fdz_len[ipair, istage, ilay] = n
                for k in range(n):
                    fdz_indx[ipair, istage, ilay, k] = (
                        _MAC_ALL_INDX[ilay][kdir][k]
                    )
                    fdz_coef[ipair, istage, ilay, k] = (
                        _MAC_ALL_COEF[ilay][kdir][k]
                    )
    return FdTables(
        rk_a=torch.tensor([0.5, 0.5, 1.0], dtype=torch.float32),
        rk_b=torch.tensor(
            [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
            dtype=torch.float32,
        ),
        rk_rhs_time=torch.tensor(
            [0.0, 0.5, 0.5, 1.0], dtype=torch.float32
        ),
        pair_fdx_indx=fdx_indx,
        pair_fdx_coef=fdx_coef,
        pair_fdx_len=fdx_len,
        pair_fdz_indx=fdz_indx,
        pair_fdz_coef=fdz_coef,
        pair_fdz_len=fdz_len,
        fdc_indx=torch.tensor(_FDC_INDX, dtype=torch.int32),
        fdc_coef=torch.tensor(_FDC_COEF, dtype=torch.float32),
    )


def centered_operator() -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(_FDC_COEF, dtype=torch.float32),
        torch.tensor(_FDC_INDX, dtype=torch.int32),
    )
