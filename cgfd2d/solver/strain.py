"""Elastic-isotropic station strain trace conversion."""

from __future__ import annotations

import numpy as np
import torch


def compute_strain_traces(seismo, lam0: float, mu0: float):
    # The CPU package evaluates this conversion with torch tensor operations.
    # Here the NumPy scalar FP32 expression is kept, including the float64
    # Exz intermediate, to preserve the reference GPU station strain traces
    # bit for bit.
    if isinstance(seismo, torch.Tensor):
        arr = seismo.detach().cpu().numpy()
    else:
        arr = np.asarray(seismo)
    lam = np.float32(lam0)
    mu = np.float32(mu0)
    num = np.float32(lam + mu)
    den = float(mu) * (3.0 * float(lam) + 2.0 * float(mu))
    E1 = np.float32(float(num) / den)
    E2 = np.float32(
        -float(lam) / (2.0 * float(mu) * (3.0 * float(lam) + 2.0 * float(mu)))
    )
    E3 = np.float32(1.0 / float(mu))

    Txx = np.asarray(arr[2], dtype=np.float32)
    Tzz = np.asarray(arr[3], dtype=np.float32)
    Txz = np.asarray(arr[4], dtype=np.float32)

    E0 = np.asarray(E2 * np.asarray(Txx + Tzz, dtype=np.float32),
                    dtype=np.float32)
    diff = np.float32(E2 - E1)
    Exx = np.asarray(E0 - np.asarray(diff * Txx, dtype=np.float32),
                     dtype=np.float32)
    Ezz = np.asarray(E0 - np.asarray(diff * Tzz, dtype=np.float32),
                     dtype=np.float32)
    Exz = np.asarray(0.5 * float(E3) * Txz.astype(np.float64),
                     dtype=np.float32)
    return (
        torch.from_numpy(np.ascontiguousarray(Exx)),
        torch.from_numpy(np.ascontiguousarray(Ezz)),
        torch.from_numpy(np.ascontiguousarray(Exz)),
    )
