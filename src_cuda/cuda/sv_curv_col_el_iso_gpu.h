#ifndef SV_CURV_COL_EL_ISO_GPU_H
#define SV_CURV_COL_EL_ISO_GPU_H

#include "fd_t.h"

void
sv_curv_col_el_iso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* lam, const float* mu, const float* rho,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free, int vel_fs_min, int stress_fs_min,
    int quantized, const float* scales);

#endif
