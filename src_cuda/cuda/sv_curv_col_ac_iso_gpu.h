#ifndef SV_CURV_COL_AC_ISO_GPU_H
#define SV_CURV_COL_AC_ISO_GPU_H

#include "fd_t.h"

void
sv_curv_col_ac_iso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* kappa, const float* rho,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free, int vel_fs_min, int stress_fs_min);

template <int XDIR, int ZDIR, int PTS>
__global__ void __launch_bounds__(256)
sv_curv_col_ac_iso_rhs_inner_kernel(
              const float * __restrict__ Vx,
              const float * __restrict__ Vz,
              const float * __restrict__ P,
              float * __restrict__ hVx,
              float * __restrict__ hVz,
              float * __restrict__ hP,
              const float * __restrict__ xi_x,
              const float * __restrict__ xi_z,
              const float * __restrict__ zt_x,
              const float * __restrict__ zt_z,
              const float * __restrict__ kappa3d,
              const float * __restrict__ slw3d,
              int ni1, int ni, int nk1, int nk, size_t siz_iz,
              rk_combine_t comb, size_t siz_icmp,
              int top_free, int vel_fs_min, int stress_fs_min);

#endif
