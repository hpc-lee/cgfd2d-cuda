"""Python computation of GMB viscoelastic relaxation coefficients.

This mirrors the former C++ Medium::cal_gmb_coeffs one-time setup in FP32
with double-precision intermediate formulas, using torch tensors for the
grid arrays.  The resulting lambda/mu/Ylam/Ymu/wl arrays are installed into
the C++ Medium container via set_gmb_coeffs.
"""

from __future__ import annotations

import math

import torch

from .numeric import f32, f32_add, f32_div, f32_mul, f32_sub

PI_D = 3.14159265358979323846264338327950288419716939937510


def _ls_mat_inv(matrix, inverse, n):
    j = 0
    for k in range(n):
        if matrix[k][k] == 0.0:
            for jj in range(k + 1, n):
                j = jj
                if matrix[j][k] != 0.0:
                    break
            if j == n:
                raise RuntimeError(
                    "Error: Matrix is not inversible(Cal of visco coef)"
                )
            for i in range(n):
                tmp = matrix[k][i]
                matrix[k][i] = matrix[j][i]
                matrix[j][i] = tmp
                tmp = inverse[k][i]
                inverse[k][i] = inverse[j][i]
                inverse[j][i] = tmp
        tmp = matrix[k][k]
        for j2 in range(n):
            matrix[k][j2] = f32_div(matrix[k][j2], tmp)
            inverse[k][j2] = f32_div(inverse[k][j2], tmp)
        for i in range(n):
            tmp = matrix[i][k]
            for j2 in range(n):
                if i == k:
                    break
                matrix[i][j2] = f32_sub(
                    matrix[i][j2], f32_mul(matrix[k][j2], tmp)
                )
                inverse[i][j2] = f32_sub(
                    inverse[i][j2], f32_mul(inverse[k][j2], tmp)
                )


def _visco_ls(input_m, d: float, m: int, n: int):
    # matrix dimensions match the former C++ helper: input is m x n,
    # result length n.
    inver = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    trans = [[input_m[j][i] for j in range(m)] for i in range(n)]
    multi = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            val = 0.0
            for k in range(m):
                val = f32_add(val, f32_mul(trans[i][k], input_m[k][j]))
            multi[i][j] = val
    _ls_mat_inv(multi, inver, n)
    prod = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            val = 0.0
            for k in range(n):
                val = f32_add(val, f32_mul(inver[i][k], trans[k][j]))
            prod[i][j] = val
    out = []
    for i in range(n):
        total = 0.0
        for j in range(m):
            total = f32_add(total, f32_mul(prod[i][j], d))
        out.append(total)
    return out


def compute_gmb_coefficients(md, freq: float, fmin: float, fmax: float):
    """Return GMB coefficient dict for Medium.set_gmb_coeffs."""
    nmaxwell = int(md.nmaxwell)
    if nmaxwell <= 0:
        raise ValueError("GMB medium requires nmaxwell > 0")
    lam_old = md.raw_component("lambda").tolist()
    mu_old = md.raw_component("mu").tolist()
    qp_old = md.raw_component("Qp").tolist()
    qs_old = md.raw_component("Qs").tolist()
    nz = len(lam_old)
    nx = len(lam_old[0])
    kmax = 2 * nmaxwell - 1
    wr = f32(2.0 * PI_D * f32(freq))
    wmin = f32(2.0 * PI_D * f32(fmin))
    wmax = f32(2.0 * PI_D * f32(fmax))
    wratio = f32_div(wmax, wmin)
    wk = []
    for k in range(kmax):
        expo = f32_div(float(k), float(kmax - 1))
        wk.append(f32(float(wmin) * math.pow(float(wratio), float(expo))))
    wl = [wk[2 * n] for n in range(nmaxwell)]

    lam_new = [[0.0] * nx for _ in range(nz)]
    mu_new = [[0.0] * nx for _ in range(nz)]
    ylam_all = [[[0.0] * nx for _ in range(nz)] for _ in range(nmaxwell)]
    ymu_all = [[[0.0] * nx for _ in range(nz)] for _ in range(nmaxwell)]

    # Precompute frequency-dependent terms shared by every grid point.
    wl2 = [math.pow(float(wl[n]), 2.0) for n in range(nmaxwell)]
    wk2 = [math.pow(float(wk[m]), 2.0) for m in range(kmax)]
    prod_f = [[f32_mul(wl[n], wk[m]) for n in range(nmaxwell)]
              for m in range(kmax)]
    den = [[wl2[n] + wk2[m] for n in range(nmaxwell)] for m in range(kmax)]
    ratio_r = [f32_div(wr, wl[n]) for n in range(nmaxwell)]
    denom_r = [1.0 + math.pow(float(ratio_r[n]), 2.0)
               for n in range(nmaxwell)]

    gp = [[0.0] * nmaxwell for _ in range(kmax)]
    gs = [[0.0] * nmaxwell for _ in range(kmax)]
    for k in range(nz):
        for i in range(nx):
            QP1 = f32(1.0 / float(qp_old[k][i]))
            QS1 = f32(1.0 / float(qs_old[k][i]))
            lam = f32(lam_old[k][i])
            muu = f32(mu_old[k][i])
            for m in range(kmax):
                for n in range(nmaxwell):
                    num_p = (float(prod_f[m][n]) +
                             wl2[n] * float(QP1)) / den[m][n]
                    num_s = (float(prod_f[m][n]) +
                             wl2[n] * float(QS1)) / den[m][n]
                    gp[m][n] = f32(num_p)
                    gs[m][n] = f32(num_s)
            yp = _visco_ls(gp, QP1, kmax, nmaxwell)
            ys = _visco_ls(gs, QS1, kmax, nmaxwell)

            # P branch
            thetatmp = 0.0
            for n in range(nmaxwell):
                term = float(yp[n]) / denom_r[n]
                thetatmp = f32(float(thetatmp) + term)
            theta1 = f32_sub(1.0, thetatmp)
            thetatmp = 0.0
            for n in range(nmaxwell):
                # prod_f = YP[n] * wr / wl[n] in FP32
                prod_r = f32_div(f32_mul(yp[n], wr), wl[n])
                term = float(prod_r) / denom_r[n]
                thetatmp = f32(float(thetatmp) + term)
            theta2 = thetatmp
            R = f32(math.sqrt(
                math.pow(float(theta1), 2.0) +
                math.pow(float(theta2), 2.0)
            ))
            num_k = f32_mul(f32_add(lam, f32_mul(2.0, muu)), f32_add(R, theta1))
            kappa_l = f32(float(num_k) /
                           (2.0 * math.pow(float(R), 2.0)))

            # S branch
            thetatmp = 0.0
            for n in range(nmaxwell):
                term = float(ys[n]) / denom_r[n]
                thetatmp = f32(float(thetatmp) + term)
            theta1 = f32_sub(1.0, thetatmp)
            thetatmp = 0.0
            for n in range(nmaxwell):
                prod_r = f32_div(f32_mul(ys[n], wr), wl[n])
                term = float(prod_r) / denom_r[n]
                thetatmp = f32(float(thetatmp) + term)
            theta2 = thetatmp
            R = f32(math.sqrt(
                math.pow(float(theta1), 2.0) +
                math.pow(float(theta2), 2.0)
            ))
            num_m = f32_mul(muu, f32_add(R, theta1))
            muunrelax = f32(float(num_m) /
                             (2.0 * math.pow(float(R), 2.0)))

            mu_v = muunrelax
            lam_v = f32_sub(kappa_l, f32_mul(2.0, muunrelax))
            lam_new[k][i] = lam_v
            mu_new[k][i] = mu_v
            ratio_coef = f32_div(f32_mul(2.0, mu_v), lam_v)
            for n in range(nmaxwell):
                ylam_v = f32_sub(
                    f32_mul(f32_add(1.0, ratio_coef), yp[n]),
                    f32_mul(ratio_coef, ys[n]),
                )
                ymu_v = ys[n]
                ylam_all[n][k][i] = ylam_v
                ymu_all[n][k][i] = ymu_v

    return {
        "lambda": torch.tensor(lam_new, dtype=torch.float32).contiguous(),
        "mu": torch.tensor(mu_new, dtype=torch.float32).contiguous(),
        "Ylam": [
            torch.tensor(ylam_all[n], dtype=torch.float32).contiguous()
            for n in range(nmaxwell)
        ],
        "Ymu": [
            torch.tensor(ymu_all[n], dtype=torch.float32).contiguous()
            for n in range(nmaxwell)
        ],
        "wl": torch.tensor(wl, dtype=torch.float32).contiguous(),
    }


def apply_gmb_coefficients(md, freq: float, fmin: float, fmax: float) -> None:
    md.set_gmb_coeffs(compute_gmb_coefficients(md, freq, fmin, fmax))
