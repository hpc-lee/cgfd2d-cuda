#ifndef SV_CURV_COL_EL_ANISO_GPU_H
#define SV_CURV_COL_EL_ANISO_GPU_H

#include "fd_t.h"

void
sv_curv_col_el_aniso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* c11, const float* c13, const float* c15, const float* c33, const float* c35, const float* c55, const float* rho,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free, int vel_fs_min, int stress_fs_min,
    int quantized, const float* scales);

#endif
