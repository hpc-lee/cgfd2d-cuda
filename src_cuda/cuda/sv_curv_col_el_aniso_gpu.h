#ifndef SV_CURV_COL_EL_ANISO_GPU_H
#define SV_CURV_COL_EL_ANISO_GPU_H

#include "fd_t.h"
#include "gd_t.h"
#include "md_t.h"
#include "wav_t.h"
#include "src_t.h"
#include "bdry_t.h"

int
sv_curv_col_el_aniso_onestage(
               float * w_cur_d,
               float * w_rhs_d, 
               wav_t  wav_d,
               fd_stage_ops_t fd_ops,
                  gd_t   gd_d,
               gdcurv_metric_t  metric_d,
               md_t md_d,
               bdry_t bdry_d,
               src_t src_d);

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
                float cart_xix, float cart_ztz);

#endif
