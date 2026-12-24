"""PyTorch-owned wavefield and PML auxiliary time levels.

Each of the four layers (pre, tmp, rhs, end) is a contiguous row of the
``wave`` tensor.  A layer contains the wavefield component blocks followed by
the auxiliary blocks of every active PML face.  RK combination and ABLEXP
damping operate on the whole row with PyTorch kernels.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch


class WaveLevels:
    """Four-layer wave/PML state with Python-side RK and ABLEXP operations."""

    def __init__(
        self,
        wave: torch.Tensor,
        ncmp: int,
        nz: int,
        nx: int,
        ablexp_ex: torch.Tensor,
        ablexp_ez: torch.Tensor,
        ablexp_blocks: Sequence[Tuple[int, int, int, int]] = (),
    ) -> None:
        if wave.ndim != 2 or int(wave.shape[0]) != 4:
            raise ValueError("wave state must have shape (4, layer_len)")
        self.wave = wave
        self.pre = wave[0]
        self.tmp = wave[1]
        self.rhs = wave[2]
        self.end = wave[3]
        self.ncmp = int(ncmp)
        self.nz = int(nz)
        self.nx = int(nx)
        self.wave_numel = self.ncmp * self.nz * self.nx
        self._ablexp_ex = ablexp_ex
        self._ablexp_ez = ablexp_ez
        self._ablexp_blocks = [
            tuple(int(v) for v in blk) for blk in ablexp_blocks
        ]

    @classmethod
    def from_buffers(
        cls,
        buffers: Dict[str, torch.Tensor],
        boundary_data: Dict[str, Any],
        boundary_params: Dict[str, Any],
        ncmp: int,
        nz: int,
        nx: int,
    ) -> "WaveLevels":
        sides = ("x_left", "x_right", "z_bottom", "z_top")
        ablexp_enabled = any(
            int(boundary_params.get(name, {}).get("ablexp", 0)) == 1
            for name in sides
        )
        blocks: List[Tuple[int, int, int, int]] = []
        if ablexp_enabled:
            for blk in boundary_data.get("blk", []):
                if int(blk.get("enable", 0)) == 1:
                    blocks.append((
                        int(blk["ni1"]), int(blk["ni2"]),
                        int(blk["nk1"]), int(blk["nk2"]),
                    ))
        return cls(
            buffers["wave"], ncmp, nz, nx,
            buffers["boundary_ablexp_Ex"],
            buffers["boundary_ablexp_Ez"],
            blocks,
        )

    def rk_combine(self, coef_a: float, coef_b: float, stage_kind: int) -> None:
        if stage_kind == 0:
            torch.add(self.pre, self.rhs, alpha=float(coef_a), out=self.tmp)
            torch.add(self.pre, self.rhs, alpha=float(coef_b), out=self.end)
        elif stage_kind == 1:
            torch.add(self.pre, self.rhs, alpha=float(coef_a), out=self.tmp)
            torch.add(self.end, self.rhs, alpha=float(coef_b), out=self.end)
        elif stage_kind == 2:
            torch.add(self.end, self.rhs, alpha=float(coef_b), out=self.end)
        else:
            raise RuntimeError("rk_combine invalid stage_kind")

    def rk_combine_tmp(self, coef_a: float) -> None:
        torch.add(self.pre, self.rhs, alpha=float(coef_a), out=self.tmp)

    def apply_ablexp(self) -> None:
        if not self._ablexp_blocks:
            return
        wave = self.end[:self.wave_numel].view(self.ncmp, self.nz, self.nx)
        for i1, i2, k1, k2 in self._ablexp_blocks:
            ex = self._ablexp_ex[i1:i2 + 1]
            ez = self._ablexp_ez[k1:k2 + 1]
            mask = torch.minimum(ex.unsqueeze(0), ez.unsqueeze(1))
            wave[:, k1:k2 + 1, i1:i2 + 1] *= mask

    def rotate_levels(self) -> None:
        self.pre, self.end = self.end, self.pre
