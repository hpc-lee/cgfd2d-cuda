"""PyTorch-owned wavefield and PML auxiliary time levels.

Each of the four layers (pre, tmp, rhs, end) is a contiguous row of the
``wave`` tensor; when active PML faces exist, their auxiliary blocks live in
the matching rows of the separate ``pml_aux`` tensor.  RK combination happens
inside the CUDA kernels; ABLEXP damping operates on wavefield rows in Python.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch

_LOWMEM_CHUNK_ELEMS = 1 << 22
_LOWMEM_ABLEXP_ROWS = 32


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
        aux: torch.Tensor = None,
    ) -> None:
        if wave.ndim != 2 or int(wave.shape[0]) != 4:
            raise ValueError("wave state must have shape (4, layer_len)")
        self.wave = wave
        self._lowmem = bool(wave.dtype == torch.float16)
        self.pre = wave[0]
        self.tmp = wave[1]
        self.rhs = wave[2]
        self.end = wave[3]
        self.aux = aux if (aux is not None and aux.ndim == 2 and
                           int(aux.shape[0]) == 4) else None
        if self.aux is not None:
            self.aux_pre = self.aux[0]
            self.aux_tmp = self.aux[1]
            self.aux_rhs = self.aux[2]
            self.aux_end = self.aux[3]
        else:
            self.aux_pre = self.aux_tmp = None
            self.aux_rhs = self.aux_end = None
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
        wave = buffers["wave"]
        aux = buffers.get("pml_aux")
        return cls(
            wave, ncmp, nz, nx,
            buffers["boundary_ablexp_Ex"],
            buffers["boundary_ablexp_Ez"],
            blocks,
            aux=aux,
        )

    def _lowmem_component_chunks(self):
        comp_size = self.nz * self.nx
        for c in range(self.ncmp):
            base = c * comp_size
            for off in range(0, comp_size, _LOWMEM_CHUNK_ELEMS):
                yield slice(
                    base + off,
                    base + min(off + _LOWMEM_CHUNK_ELEMS, comp_size),
                )

    def rk_combine_tmp(self, coef_a: float) -> None:
        if not self._lowmem:
            torch.add(self.pre, self.rhs, alpha=float(coef_a), out=self.tmp)
            return
        a = float(coef_a)
        for sl in self._lowmem_component_chunks():
            pre32 = self.pre[sl].to(torch.float32)
            rhs32 = self.rhs[sl].to(torch.float32)
            self.tmp[sl].copy_(
                torch.add(pre32, rhs32, alpha=a).to(torch.float16)
            )
        if self.aux is not None:
            torch.add(self.aux_pre, self.aux_rhs, alpha=a, out=self.aux_tmp)

    def apply_ablexp(self) -> None:
        if not self._ablexp_blocks:
            return
        nbase = 3 if self.ncmp == 3 else min(5, self.ncmp)
        wave = self.end[:nbase * self.nz * self.nx].view(
            nbase, self.nz, self.nx
        )
        for i1, i2, k1, k2 in self._ablexp_blocks:
            ex = self._ablexp_ex[i1:i2 + 1]
            ez = self._ablexp_ez[k1:k2 + 1]
            mask = torch.minimum(ex.unsqueeze(0), ez.unsqueeze(1))
            if not self._lowmem:
                wave[:, k1:k2 + 1, i1:i2 + 1] *= mask
            else:
                for c in range(nbase):
                    for kk in range(k1, k2 + 1, _LOWMEM_ABLEXP_ROWS):
                        ke = min(kk + _LOWMEM_ABLEXP_ROWS, k2 + 1)
                        region = wave[c, kk:ke, i1:i2 + 1]
                        sub_mask = mask[kk - k1:ke - k1, :]
                        vals = region.to(torch.float32) * sub_mask
                        region.copy_(vals.to(torch.float16))

    def swap_tmp_rhs(self) -> None:
        self.tmp, self.rhs = self.rhs, self.tmp
        if self.aux is not None:
            self.aux_tmp, self.aux_rhs = self.aux_rhs, self.aux_tmp

    def rotate_levels(self) -> None:
        self.pre, self.end = self.end, self.pre
        if self.aux is not None:
            self.aux_pre, self.aux_end = self.aux_end, self.aux_pre
