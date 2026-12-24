#ifndef SV_CURV_COL_EL_ANISO_GPU_H
#define SV_CURV_COL_EL_ANISO_GPU_H

#include "fd_t.h"

void
sv_curv_col_el_aniso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* cart_x_xi, const float* cart_x_zt,
    const float* cart_z_xi, const float* cart_z_zt,
    int metric_cart,
    const float* c11, const float* c13, const float* c15, const float* c33, const float* c35, const float* c55, const float* rho,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free, int vel_fs_min, int stress_fs_min);

template <int XDIR, int ZDIR, int PTS, bool CART>
__global__ void
sv_curv_col_el_aniso_rhs_inner_kernel(
                const float * __restrict__ Vx,
                const float * __restrict__ Vz,
                const float * __restrict__ Txx,
                const float * __restrict__ Tzz,
                const float * __restrict__ Txz,
                float * __restrict__ hVx,
                float * __restrict__ hVz,
                float * __restrict__ hTxx,
                float * __restrict__ hTzz,
                float * __restrict__ hTxz,
                const float * __restrict__ xi_x,
                const float * __restrict__ xi_z,
                const float * __restrict__ zt_x,
                const float * __restrict__ zt_z,
                const float * __restrict__ c11d,
                const float * __restrict__ c13d,
                const float * __restrict__ c15d,
                const float * __restrict__ c33d,
                const float * __restrict__ c35d,
                const float * __restrict__ c55d,
                const float * __restrict__ slw3d,
                int ni1, int ni, int nk1, int nk, size_t siz_iz,
                rk_combine_t comb, size_t siz_icmp,
                int top_free, int vel_fs_min, int stress_fs_min,
                const float* __restrict__ cart_x_xi,
                const float* __restrict__ cart_x_zt,
                const float* __restrict__ cart_z_xi,
                const float* __restrict__ cart_z_zt);

#endif
