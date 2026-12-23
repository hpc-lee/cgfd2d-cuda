"""Python boundary coefficient preparation (CFSPML, ABLEXP, free surface).

All coefficients are one-time setup data computed in Python (torch FP32 /
double formulas matching the former C++ implementation).  C++ retains only
the per-step boundary kernels and the ABLEXP damping operator.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import torch

from .numeric import f32, f32_add, f32_div, f32_mul

_SIDE_NAMES = (
    ("x_left", "x_right"),
    ("z_bottom", "z_top"),
)


def _t(value) -> torch.Tensor:
    return torch.tensor(float(value), dtype=torch.float32)


def _side(boundary_params, idim, iside):
    d = boundary_params[_SIDE_NAMES[idim][iside]]
    return (
        int(d["pml"]),
        int(d["ablexp"]),
        int(d["free_surf"]),
        int(d["num_layers"]),
        f32(d["alpha_max"]),
        f32(d["beta_max"]),
        f32(d["ref_vel"]),
    )


def _geom_len_sum(xs, zs, qni1, qni2, qnk1, qnk2, idim):
    L = 0.0
    num = 0
    width = qni2 - qni1 + 1
    height = qnk2 - qnk1 + 1
    if width <= 0 or height <= 0:
        return L, num
    xsub = xs[qnk1:qnk2 + 1, qni1:qni2 + 1].tolist()
    zsub = zs[qnk1:qnk2 + 1, qni1:qni2 + 1].tolist()
    if idim == 0:
        for r in range(height):
            xrow = xsub[r]
            zrow = zsub[r]
            x0 = xrow[0]
            z0 = zrow[0]
            for c in range(1, width):
                x1 = xrow[c]
                z1 = zrow[c]
                dx = x1 - x0
                dz = z1 - z0
                L += math.sqrt(dx * dx + dz * dz)
                x0 = x1
                z0 = z1
                num += 1
    else:
        for c in range(width):
            x0 = xsub[0][c]
            z0 = zsub[0][c]
            for r in range(1, height):
                x1 = xsub[r][c]
                z1 = zsub[r][c]
                dx = x1 - x0
                dz = z1 - z0
                L += math.sqrt(dx * dx + dz * dz)
                x0 = x1
                z0 = z1
                num += 1
    return L, num


def _geom_len(xs, zs, qni1, qni2, qnk1, qnk2, idim, active,
              parallel):
    L = 0.0
    num = 0
    if active and qni2 >= qni1 and qnk2 >= qnk1:
        L, num = _geom_len_sum(xs, zs, qni1, qni2, qnk1, qnk2, idim)
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        from mpi4py import MPI
        L = float(parallel.comm.allreduce(float(L), op=MPI.SUM))
        num = int(parallel.comm.allreduce(int(num), op=MPI.SUM))
    if num > 0:
        dh = f32(L / float(num))
        if idim == 0:
            L0 = f32_mul(dh, float(qni2 - qni1))
        else:
            L0 = f32_mul(dh, float(qnk2 - qnk1))
    else:
        dh = 0.0
        L0 = 0.0
    return L0, dh


def _pml_R(num_lay):
    val = math.pow(
        10.0,
        -((math.log10(float(num_lay)) - 1.0) / math.log10(2.0) + 4.0),
    )
    return f32(val)


def _pml_dmax(L, Vp, Rpp):
    conspd = f32(2.0)
    val = (
        -float(Vp) / (2.0 * float(L)) * math.log(float(Rpp))
        * (float(conspd) + 1.0)
    )
    return f32(val)


def _pml_d(x, L, dmax):
    if x < 0.0:
        return 0.0
    ratio = f32_div(x, L)
    val = float(dmax) * math.pow(ratio, float(f32(2.0)))
    return f32(val)


def _pml_a(x, L, amax):
    if x < 0.0:
        return 0.0
    ratio = f32_div(x, L)
    val = float(amax) * (1.0 - math.pow(ratio, float(f32(1.0))))
    return f32(val)


def _pml_b(x, L, bmax):
    if x < 0.0:
        return 1.0
    ratio = f32_div(x, L)
    val = 1.0 + (float(bmax) - 1.0) * math.pow(
        ratio, float(f32(2.0))
    )
    return f32(val)


def _ablexp_alpha(vel, dt, num_lay, dh):
    length = f32_mul(float(num_lay), dh)
    num_step = int(f32_div(f32_div(length, vel), dt))
    total = 0.0
    for n in range(num_step):
        base = f32_div(f32_mul(f32_mul(float(n), dt), vel), length)
        total = f32_add(total, f32_mul(base, base))
    return f32(0.6 / float(total))


def _ablexp_masks(indices, vel, dt, num_lay, dh):
    """Return mask values for a sequence of integer distance indices."""
    alpha = _ablexp_alpha(vel, dt, num_lay, dh)
    vals = []
    for i in indices:
        ratio = f32_div(float(i), float(num_lay))
        vals.append(f32(math.exp(float(f32_mul(-alpha, f32_mul(ratio, ratio))))))
    return torch.tensor(vals, dtype=torch.float32)


def _fmaf_impl():
    import ctypes
    libm = ctypes.CDLL("libm.so.6")
    fn = libm.fmaf
    fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    fn.restype = ctypes.c_float
    return fn


_FMAF = _fmaf_impl()


def _fmaf(a, b, c):
    return float(_FMAF(float(a), float(b), float(c)))


def _free_surface_matrix(inputs, md, nx):
    """Compute vecVx2Vz for the top physical row (elastic media)."""
    names = set(md.component_names())
    if "kappa" in names:
        return torch.zeros(nx * 4, dtype=torch.float32)
    ni1, ni2, nk2 = int(inputs.ni1), int(inputs.ni2), int(inputs.nk2)
    xi_x = inputs.xi_x[nk2, ni1:ni2 + 1].tolist()
    xi_z = inputs.xi_z[nk2, ni1:ni2 + 1].tolist()
    zeta_x = inputs.zeta_x[nk2, ni1:ni2 + 1].tolist()
    zeta_z = inputs.zeta_z[nk2, ni1:ni2 + 1].tolist()

    def top_row(name):
        return md.row_component(name, nk2, ni1, ni2 + 1)

    if "lambda" in names and "c15" not in names:
        # Match the compiled CUDA kernel arithmetic (including FMA
        # contraction) bit for bit.
        lam_all = top_row("lambda")
        mu_all = top_row("mu")
        vals = []
        for idx in range(ni2 - ni1 + 1):
            e11 = float(xi_x[idx])
            e12 = float(xi_z[idx])
            e21 = float(zeta_x[idx])
            e22 = float(zeta_z[idx])
            lam = float(lam_all[idx])
            mu = float(mu_all[idx])
            lam2mu = _fmaf(mu, 2.0, lam)
            e21_lam2mu = f32(e21 * lam2mu)
            e21_e21_lam2mu = f32(e21 * e21_lam2mu)
            e22_mu = f32(e22 * mu)
            a00 = _fmaf(e22, e22_mu, e21_e21_lam2mu)
            e21_lam = f32(e21 * lam)
            e21_e22_mu = f32(e21 * e22_mu)
            a01 = _fmaf(e22, e21_lam, e21_e22_mu)
            e22_lam = f32(e22 * lam)
            e21_mu = f32(e21 * mu)
            e22_e21_mu = f32(e22 * e21_mu)
            a10 = _fmaf(e21, e22_lam, e22_e21_mu)
            e22_lam2mu = f32(e22 * lam2mu)
            e22_e22_lam2mu = f32(e22 * e22_lam2mu)
            a11 = _fmaf(e21, e21_mu, e22_e22_lam2mu)

            rcp_a00 = f32(1.0 / a00)
            a01_over_a00 = f32(a01 / a00)
            neg_a10_over_a00 = _fmaf(-a10, rcp_a00, 0.0)
            det = _fmaf(-a10, a01_over_a00, a11)
            inv10 = f32(neg_a10_over_a00 / det)
            inv11 = f32(1.0 / det)
            inv00 = _fmaf(inv10, -a01_over_a00, rcp_a00)
            inv01 = _fmaf(inv11, -a01_over_a00, 0.0)

            b00 = _fmaf(-e11, e21_lam2mu, -f32(e12 * e22_mu))
            b01 = _fmaf(-e12, e21_lam, -f32(e11 * e22_mu))
            b10 = _fmaf(-e11, e22_lam, -f32(e12 * e21_mu))
            b11 = _fmaf(-e12, e22_lam2mu, -f32(e11 * e21_mu))

            c00 = _fmaf(inv01, b10, _fmaf(inv00, b00, 0.0))
            c01 = _fmaf(inv01, b11, _fmaf(inv00, b01, 0.0))
            c10 = _fmaf(inv11, b10, _fmaf(inv10, b00, 0.0))
            c11 = _fmaf(inv11, b11, _fmaf(inv10, b01, 0.0))
            vals.extend((c00, c01, c10, c11))
        vec = torch.zeros(nx * 4, dtype=torch.float32)
        vec[ni1 * 4:(ni2 + 1) * 4] = torch.tensor(
            vals, dtype=torch.float32
        )
        return vec.contiguous()

    if "c15" in names:
        # Match the compiled CUDA kernel arithmetic (including FMA
        # contraction and Gauss-Jordan operation order) bit for bit.
        c11_all = top_row("c11")
        c13_all = top_row("c13")
        c15_all = top_row("c15")
        c33_all = top_row("c33")
        c35_all = top_row("c35")
        c55_all = top_row("c55")
        vals = []
        for idx in range(ni2 - ni1 + 1):
            e11 = float(xi_x[idx])
            e12 = float(xi_z[idx])
            e21 = float(zeta_x[idx])
            e22 = float(zeta_z[idx])
            c11 = float(c11_all[idx])
            c13 = float(c13_all[idx])
            c15 = float(c15_all[idx])
            c33 = float(c33_all[idx])
            c35 = float(c35_all[idx])
            c55 = float(c55_all[idx])

            e21_c15 = f32(e21 * c15)
            c15_e22 = f32(c15 * e22)
            e21_c15_plus_e22_c55 = _fmaf(e22, c55, e21_c15)
            c11_e21_plus_c15_e22 = _fmaf(c11, e21, c15_e22)
            e22_e21_c15_plus_e22_c55 = f32(e22 * e21_c15_plus_e22_c55)
            a00 = _fmaf(e21, c11_e21_plus_c15_e22,
                        e22_e21_c15_plus_e22_c55)

            e21_c55 = f32(e21 * c55)
            e21_c55_plus_e22_c35 = _fmaf(e22, c35, e21_c55)
            e22_c13_plus_e21_c15 = _fmaf(e22, c13, e21_c15)
            e22_e21_c55_plus_e22_c35 = f32(e22 * e21_c55_plus_e22_c35)
            a01 = _fmaf(e21, e22_c13_plus_e21_c15,
                        e22_e21_c55_plus_e22_c35)

            e21_c55_for_a11 = f32(e21 * c55)
            e21_c15_for_a10 = f32(e21 * c15)
            e22_c35 = f32(e22 * c35)
            e21_c55_plus_e22_c35_for_a11 = _fmaf(e22, c35, e21_c55_for_a11)
            e22_c35_plus_e21_c13 = _fmaf(e21, c13, e22_c35)
            e21_c35 = f32(e21 * c35)
            e22_c33_plus_e21_c35 = _fmaf(e22, c33, e21_c35)
            c55_e22_plus_c15_e21 = _fmaf(e22, c55, e21_c15_for_a10)
            e21_times_e21_c55_plus_e22_c35 = f32(e21 * e21_c55_plus_e22_c35_for_a11)
            e21_times_c55_e22_plus_c15_e21 = f32(e21 * c55_e22_plus_c15_e21)
            a11 = _fmaf(e22, e22_c33_plus_e21_c35,
                        e21_times_e21_c55_plus_e22_c35)
            a10 = _fmaf(e22, e22_c35_plus_e21_c13,
                        e21_times_c55_e22_plus_c15_e21)

            inv_a00 = f32(1.0 / a00)
            a01_over_a00 = f32(a01 / a00)
            det = _fmaf(a01_over_a00, -a10, a11)
            neg_a10_over_a00 = _fmaf(inv_a00, -a10, 0.0)
            inv10 = f32(neg_a10_over_a00 / det)
            inv11 = f32(1.0 / det)
            inv00 = _fmaf(inv10, -a01_over_a00, inv_a00)
            inv01 = _fmaf(inv11, -a01_over_a00, 0.0)

            c15_e11 = f32(c15 * e11)
            c55_e11 = f32(c55 * e11)
            c35_e11 = f32(c35 * e11)
            c15_e12 = f32(c15 * e12)
            c35_e12 = f32(c35 * e12)
            c55_e12_plus_c15_e11 = _fmaf(c55, e12, c15_e11)
            c35_e12_plus_c55_e11 = _fmaf(c35, e12, c55_e11)
            c11_e11_plus_c15_e12 = _fmaf(c11, e11, c15_e12)
            c13_e11_plus_c35_e12 = _fmaf(c13, e11, c35_e12)
            e22_c55_e12_plus_c15_e11 = f32(e22 * c55_e12_plus_c15_e11)
            c13_e12_plus_c15_e11 = _fmaf(c13, e12, c15_e11)
            e22_c35_e12_plus_c55_e11 = f32(e22 * c35_e12_plus_c55_e11)
            e21_c55_e12_plus_c15_e11 = f32(e21 * c55_e12_plus_c15_e11)
            b00 = _fmaf(e21, c11_e11_plus_c15_e12,
                        e22_c55_e12_plus_c15_e11)
            e21_c35_e12_plus_c55_e11 = f32(e21 * c35_e12_plus_c55_e11)
            b01 = _fmaf(e21, c13_e12_plus_c15_e11,
                        e22_c35_e12_plus_c55_e11)
            c33_e12_plus_c35_e11 = _fmaf(c33, e12, c35_e11)
            inv00_b00 = _fmaf(inv00, b00, 0.0)
            b10 = _fmaf(e22, c13_e11_plus_c35_e12,
                        e21_c55_e12_plus_c15_e11)
            inv00_b01 = _fmaf(inv00, b01, 0.0)
            b11 = _fmaf(e22, c33_e12_plus_c35_e11,
                        e21_c35_e12_plus_c55_e11)
            inv10_b00 = _fmaf(b00, inv10, 0.0)
            inv10_b01 = _fmaf(b01, inv10, 0.0)
            c00 = _fmaf(inv01, b10, inv00_b00)
            c01 = _fmaf(inv01, b11, inv00_b01)
            c10 = _fmaf(b10, inv11, inv10_b00)
            c11 = _fmaf(b11, inv11, inv10_b01)
            vals.extend(
                (
                    f32(-c00),
                    f32(-c01),
                    f32(-c10),
                    f32(-c11),
                )
            )
        vec = torch.zeros(nx * 4, dtype=torch.float32)
        vec[ni1 * 4:(ni2 + 1) * 4] = torch.tensor(
            vals, dtype=torch.float32
        )
        return vec.contiguous()

    e11 = torch.tensor(xi_x, dtype=torch.float32)
    e12 = torch.tensor(xi_z, dtype=torch.float32)
    e21 = torch.tensor(zeta_x, dtype=torch.float32)
    e22 = torch.tensor(zeta_z, dtype=torch.float32)
    c11 = torch.tensor(top_row("c11"), dtype=torch.float32)
    c13 = torch.tensor(top_row("c13"), dtype=torch.float32)
    c33 = torch.tensor(top_row("c33"), dtype=torch.float32)
    c55 = torch.tensor(top_row("c55"), dtype=torch.float32)
    A00 = (c11 * e21) * e21 + (c55 * e22) * e22
    A10 = (c55 * e22) * e21 + (c13 * e21) * e22
    A01 = (c13 * e22) * e21 + (c55 * e21) * e22
    A11 = (c55 * e21) * e21 + (c33 * e22) * e22
    B00 = (c11 * e11) * e21 + (c55 * e12) * e22
    B10 = (c55 * e12) * e21 + (c13 * e11) * e22
    B01 = (c13 * e12) * e21 + (c55 * e11) * e22
    B11 = (c55 * e11) * e21 + (c33 * e12) * e22
    sign = _t(-1.0)

    A = [[A00, A01], [A10, A11]]
    B = [[B00, B01], [B10, B11]]
    for k in range(2):
        con = A[k][k]
        A[k][k] = torch.ones_like(con)
        for i in range(2):
            A[k][i] = A[k][i] / con
        for i in range(2):
            if i != k:
                con = A[i][k]
                A[i][k] = torch.zeros_like(con)
                for j in range(2):
                    A[i][j] = A[i][j] - A[k][j] * con
    AB = [[None, None], [None, None]]
    for i in range(2):
        for j in range(2):
            val = torch.zeros_like(A[0][0])
            for k in range(2):
                val = val + A[i][k] * B[k][j]
            AB[i][j] = sign * val

    vec = torch.zeros(nx * 4, dtype=torch.float32)
    mat = torch.stack(
        [AB[0][0], AB[0][1], AB[1][0], AB[1][1]], dim=1
    ).reshape(-1)
    vec[ni1 * 4:(ni2 + 1) * 4] = mat
    return vec.contiguous()

def prepare_boundary(boundary_params: Dict[str, Any], inputs, md, dt: float,
                     parallel=None):
    """Compute all boundary coefficient arrays for one Simulation."""
    dt = f32(dt)
    sides = {}
    is_enable_free = 0
    is_enable_ablexp = 0
    for idim in range(2):
        for iside in range(2):
            pml, ablexp, free, num_layers, amax, bmax, ref_vel = _side(
                boundary_params, idim, iside
            )
            sides[(idim, iside)] = (
                pml, ablexp, free, num_layers, amax, bmax, ref_vel
            )
            if free == 1:
                is_enable_free = 1
            if ablexp == 1:
                is_enable_ablexp = 1

    xs = inputs.x
    zs = inputs.z
    ni1, ni2 = int(inputs.ni1), int(inputs.ni2)
    nk1, nk2 = int(inputs.nk1), int(inputs.nk2)
    nx, nz = int(inputs.nx), int(inputs.nz)

    use_mpi = parallel is not None and int(getattr(parallel, "size", 1)) > 1

    # CFSPML profiles and bounds.
    pml_bounds = [[None, None], [None, None]]
    for idim in range(2):
        for iside in range(2):
            num_layers = sides[(idim, iside)][3]
            p_ni1, p_ni2, p_nk1, p_nk2 = ni1, ni2, nk1, nk2
            if idim == 0 and iside == 0:
                p_ni2 = p_ni1 + num_layers
            if idim == 0 and iside == 1:
                p_ni1 = p_ni2 - num_layers
            if idim == 1 and iside == 0:
                p_nk2 = p_nk1 + num_layers
            if idim == 1 and iside == 1:
                p_nk1 = p_nk2 - num_layers
            pml_bounds[idim][iside] = (p_ni1, p_ni2, p_nk1, p_nk2)
    pml_geom = [[None, None], [None, None]]
    if use_mpi:
        # All ranks must enter the same collective reductions in the same
        # order, even for inactive sides.
        for idim in range(2):
            for iside in range(2):
                p_ni1, p_ni2, p_nk1, p_nk2 = pml_bounds[idim][iside]
                active = sides[(idim, iside)][0] == 1
                pml_geom[idim][iside] = _geom_len(
                    xs, zs, p_ni1, p_ni2, p_nk1, p_nk2, idim, active,
                    parallel,
                )
    pml_data = [[None, None], [None, None]]
    for idim in range(2):
        for iside in range(2):
            pml, ablexp, free, num_layers, amax, bmax, ref_vel = sides[
                (idim, iside)
            ]
            p_ni1, p_ni2, p_nk1, p_nk2 = pml_bounds[idim][iside]
            A = torch.zeros(0, dtype=torch.float32)
            B = torch.zeros(0, dtype=torch.float32)
            D = torch.zeros(0, dtype=torch.float32)
            if pml == 1:
                npoints = num_layers + 1
                if use_mpi:
                    L0, dh = pml_geom[idim][iside]
                else:
                    L0, dh = _geom_len(
                        xs, zs, p_ni1, p_ni2, p_nk1, p_nk2, idim, True,
                        parallel,
                    )
                num_lay = f32(float(npoints - 1))
                Rpp = _pml_R(num_lay)
                dmax = _pml_dmax(L0, ref_vel, Rpp)
                a_list = [0.0] * npoints
                b_list = [0.0] * npoints
                d_list = [0.0] * npoints
                for n in range(npoints):
                    L = f32_mul(float(n), dh)
                    idx = npoints - 1 - n if iside == 0 else n
                    d_list[idx] = _pml_d(L, L0, dmax)
                    a_list[idx] = _pml_a(L, L0, amax)
                    b_list[idx] = _pml_b(L, L0, bmax)
                    d_list[idx] = f32_div(d_list[idx], b_list[idx])
                    a_list[idx] = f32_add(a_list[idx], d_list[idx])
                    b_list[idx] = f32(1.0 / float(b_list[idx]))
                A = torch.tensor(a_list, dtype=torch.float32)
                B = torch.tensor(b_list, dtype=torch.float32)
                D = torch.tensor(d_list, dtype=torch.float32)
            pml_data[idim][iside] = {
                "is_pml": int(pml),
                "num_layers": int(num_layers),
                "ni1": int(p_ni1), "ni2": int(p_ni2),
                "nk1": int(p_nk1), "nk2": int(p_nk2),
                "A": A.contiguous(),
                "B": B.contiguous(),
                "D": D.contiguous(),
            }

    # ABLEXP blocks and mask profiles.
    ni = int(inputs.ni)
    nk = int(inputs.nk)
    blk = [None] * 4
    blk[0] = {
        "ni": int(sides[(0, 0)][3]),
        "ni1": ni1,
        "nk": nk,
        "nk1": nk1,
    }
    blk[0]["ni2"] = blk[0]["ni1"] + blk[0]["ni"] - 1
    blk[0]["nk2"] = blk[0]["nk1"] + blk[0]["nk"] - 1
    blk[1] = {
        "ni": int(sides[(0, 1)][3]),
        "nk": nk,
        "nk1": nk1,
    }
    blk[1]["ni1"] = ni2 - blk[1]["ni"] + 1
    blk[1]["ni2"] = blk[1]["ni1"] + blk[1]["ni"] - 1
    blk[1]["nk2"] = blk[1]["nk1"] + blk[1]["nk"] - 1
    ni_x = int(sides[(0, 0)][3]) + int(sides[(0, 1)][3])
    blk[2] = {
        "ni": ni - ni_x,
        "ni1": ni1 + int(sides[(0, 0)][3]),
        "nk": int(sides[(1, 0)][3]),
        "nk1": nk1,
    }
    blk[2]["ni2"] = blk[2]["ni1"] + blk[2]["ni"] - 1
    blk[2]["nk2"] = blk[2]["nk1"] + blk[2]["nk"] - 1
    blk[3] = {
        "ni": ni - ni_x,
        "ni1": ni1 + int(sides[(0, 0)][3]),
        "nk": int(sides[(1, 1)][3]),
    }
    blk[3]["ni2"] = blk[3]["ni1"] + blk[3]["ni"] - 1
    blk[3]["nk1"] = nk2 - blk[3]["nk"] + 1
    blk[3]["nk2"] = blk[3]["nk1"] + blk[3]["nk"] - 1
    for n in range(4):
        blk[n]["enable"] = 1 if (
            blk[n]["ni"] > 0 and blk[n]["nk"] > 0
        ) else 0

    abl_dh = [0.0, 0.0, 0.0, 0.0]
    if use_mpi:
        for n in range(4):
            idim = 0 if n < 2 else 1
            _, dh = _geom_len(
                xs, zs,
                blk[n]["ni1"], blk[n]["ni2"],
                blk[n]["nk1"], blk[n]["nk2"],
                idim, blk[n]["enable"] == 1, parallel,
            )
            abl_dh[n] = dh

    ex = torch.ones(nx, dtype=torch.float32)
    ez = torch.ones(nz, dtype=torch.float32)
    if is_enable_ablexp == 1:
        for n in range(4):
            if blk[n]["enable"] != 1:
                continue
            idim = 0 if n < 2 else 1
            if use_mpi:
                dh = abl_dh[n]
            else:
                _, dh = _geom_len(
                    xs, zs,
                    blk[n]["ni1"], blk[n]["ni2"],
                    blk[n]["nk1"], blk[n]["nk2"],
                    idim, True, None,
                )
            if n == 0:
                indices = [
                    blk[n]["ni"] - (i - blk[n]["ni1"])
                    for i in range(blk[n]["ni1"], blk[n]["ni2"] + 1)
                ]
                vals = _ablexp_masks(
                    indices, sides[(0, 0)][6], dt, blk[n]["ni"], dh
                )
                ex[blk[n]["ni1"]:blk[n]["ni2"] + 1] = vals
            elif n == 1:
                indices = [
                    i - blk[n]["ni1"] + 1
                    for i in range(blk[n]["ni1"], blk[n]["ni2"] + 1)
                ]
                vals = _ablexp_masks(
                    indices, sides[(0, 1)][6], dt, blk[n]["ni"], dh
                )
                ex[blk[n]["ni1"]:blk[n]["ni2"] + 1] = vals
            elif n == 2:
                indices = [
                    blk[n]["nk"] - (k - blk[n]["nk1"])
                    for k in range(blk[n]["nk1"], blk[n]["nk2"] + 1)
                ]
                vals = _ablexp_masks(
                    indices, sides[(1, 0)][6], dt, blk[n]["nk"], dh
                )
                ez[blk[n]["nk1"]:blk[n]["nk2"] + 1] = vals
            else:
                indices = [
                    k - blk[n]["nk1"] + 1
                    for k in range(blk[n]["nk1"], blk[n]["nk2"] + 1)
                ]
                vals = _ablexp_masks(
                    indices, sides[(1, 1)][6], dt, blk[n]["nk"], dh
                )
                ez[blk[n]["nk1"]:blk[n]["nk2"] + 1] = vals

    if is_enable_free == 1:
        if sides[(1, 1)][2] == 1:
            vec = _free_surface_matrix(inputs, md, nx)
        else:
            vec = torch.zeros(nx * 4, dtype=torch.float32)
    else:
        vec = torch.zeros(0, dtype=torch.float32)

    return {
        "pml": pml_data,
        "blk": blk,
        "ablexp_Ex": ex.contiguous(),
        "ablexp_Ez": ez.contiguous(),
        "vecVx2Vz": vec.contiguous(),
    }
