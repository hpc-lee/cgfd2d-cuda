/*******************************************************************************
 * solver of isotropic elastic 1st-order eqn using curv grid and macdrp schem
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sv_curv_col_el_aniso_gpu.h"
#include "cuda_common.h"
#include "inner_drp.cuh"
#include "sv_curv_col_boundary_gpu.cuh"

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
               src_t src_d)
{
  float * Vx    = w_cur_d + wav_d.Vx_pos ;
  float * Vz    = w_cur_d + wav_d.Vz_pos ;
  float * Txx   = w_cur_d + wav_d.Txx_pos;
  float * Tzz   = w_cur_d + wav_d.Tzz_pos;
  float * Txz   = w_cur_d + wav_d.Txz_pos;
  float * hVx   = w_rhs_d + wav_d.Vx_pos ;
  float * hVz   = w_rhs_d + wav_d.Vz_pos ;
  float * hTxx  = w_rhs_d + wav_d.Txx_pos;
  float * hTzz  = w_rhs_d + wav_d.Tzz_pos;
  float * hTxz  = w_rhs_d + wav_d.Txz_pos;
  float * xi_x  = metric_d.xi_x;
  float * xi_z  = metric_d.xi_z;
  float * zt_x  = metric_d.zeta_x;
  float * zt_z  = metric_d.zeta_z;
  float * c11   = md_d.c11;
  float * c13   = md_d.c13;
  float * c15   = md_d.c15;
  float * c33   = md_d.c33;
  float * c35   = md_d.c35;
  float * c55   = md_d.c55;
  float * slw3d = md_d.rho;
  int ni1 = gd_d.ni1;
  int ni = gd_d.ni;
  int nk1 = gd_d.nk1;
  int nk = gd_d.nk;
  size_t siz_iz = gd_d.siz_iz;

  dim3 block(INNER_BLOCK_X, INNER_BLOCK_Y);
  dim3 grid;
  grid.x = (ni + INNER_BLOCK_X * INNER_PTS - 1) /
           (INNER_BLOCK_X * INNER_PTS);
  grid.y = (nk + INNER_BLOCK_Y - 1) / INNER_BLOCK_Y;
  static bool carveout_set = false;
  if (!carveout_set) {
    INNER_SET_MAX_L1(sv_curv_col_el_aniso_rhs_inner_kernel);
    carveout_set = true;
  }
  const int dir = fd_ops.fdx_dir * 2 + fd_ops.fdz_dir;
  if (fd_ops.metric_cart) {
    LAUNCH_INNER_DRP_CART(sv_curv_col_el_aniso_rhs_inner_kernel, grid, block, dir,
                     Vx, Vz, Txx, Tzz, Txz,
                     hVx, hVz, hTxx, hTzz, hTxz,
                     xi_x, xi_z, zt_x, zt_z,
                     c11, c13, c15, c33, c35, c55, slw3d,
                     ni1, ni, nk1, nk, siz_iz,
                     fd_ops.comb, gd_d.siz_icmp,
                     fd_ops.cart_xix, fd_ops.cart_ztz);
  } else {
    LAUNCH_INNER_DRP(sv_curv_col_el_aniso_rhs_inner_kernel, grid, block, dir,
                     Vx, Vz, Txx, Tzz, Txz,
                     hVx, hVz, hTxx, hTzz, hTxz,
                     xi_x, xi_z, zt_x, zt_z,
                     c11, c13, c15, c33, c35, c55, slw3d,
                     ni1, ni, nk1, nk, siz_iz,
                     fd_ops.comb, gd_d.siz_icmp,
                     fd_ops.cart_xix, fd_ops.cart_ztz);
  }

  sv_curv_col_boundary_post_inner(
      CONST_MEDIUM_ELASTIC_ANISO, w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d,
      metric_d, md_d, bdry_d, src_d);
  return 0;
}

/*******************************************************************************
 * calculate all points without boundaries treatment
 ******************************************************************************/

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
                float cart_xix, float cart_ztz)
{
  constexpr int TILE_X = INNER_BLOCK_X * INNER_PTS;
  const int x0 = blockIdx.x * TILE_X;
  const int z0 = blockIdx.y * INNER_BLOCK_Y;

  const int iz = z0 + threadIdx.y;
  if (iz >= nk) return;

  #pragma unroll
  for (int p = 0; p < PTS; ++p) {
    const int loc_x = threadIdx.x + p * INNER_BLOCK_X;
    const int ix = x0 + loc_x;
    if (ix < ni) {
      const size_t iptr = static_cast<size_t>(ix + ni1) +
                          static_cast<size_t>(iz + nk1) * siz_iz;

      // Vx derivatives
      const float DxVx = fd_drp_dx<XDIR>(Vx, iptr);
      const float DzVx = fd_drp_dz<ZDIR>(Vx, iptr, siz_iz);

      // Vz derivatives
      const float DxVz = fd_drp_dx<XDIR>(Vz, iptr);
      const float DzVz = fd_drp_dz<ZDIR>(Vz, iptr, siz_iz);

      // Txx derivatives
      const float DxTxx = fd_drp_dx<XDIR>(Txx, iptr);
      const float DzTxx = fd_drp_dz<ZDIR>(Txx, iptr, siz_iz);

      // Tzz derivatives
      const float DxTzz = fd_drp_dx<XDIR>(Tzz, iptr);
      const float DzTzz = fd_drp_dz<ZDIR>(Tzz, iptr, siz_iz);

      // Txz derivatives
      const float DxTxz = fd_drp_dx<XDIR>(Txz, iptr);
      const float DzTxz = fd_drp_dz<ZDIR>(Txz, iptr, siz_iz);

      // metric
      float xix, xiz, ztx, ztz;
      if constexpr (CART) {
        const float xxi = comb.cart_x_xi[ix];
        const float xzt = comb.cart_x_zt[ix];
        const float zxi = comb.cart_z_xi[iz];
        const float zzt = comb.cart_z_zt[iz];
        const float cross = __fsub_rn(__fmul_rn(xxi, zzt),
                                       __fmul_rn(zxi, xzt));
        const float jac = fabsf(cross);
        xix = zzt / jac;
        xiz = -xzt / jac;
        ztx = -zxi / jac;
        ztz = xxi / jac;
      } else {
        xix = xi_x[iptr];
        xiz = xi_z[iptr];
        ztx = zt_x[iptr];
        ztz = zt_z[iptr];
      }

      // medium
      const float slw = slw3d[iptr];
      const float c11 = c11d[iptr];
      const float c13 = c13d[iptr];
      const float c15 = c15d[iptr];
      const float c33 = c33d[iptr];
      const float c35 = c35d[iptr];
      const float c55 = c55d[iptr];

      // moment equation
      float outVx = slw*( xix*DxTxx + xiz*DxTxz
                       +ztx*DzTxx + ztz*DzTxz );
      float outVz = slw*( xix*DxTxz + xiz*DxTzz
                       +ztx*DzTxz + ztz*DzTzz );
      float outTxx = (c11*xix + c15*xiz) * DxVx + (c15*xix + c13*xiz) * DxVz
                 + (c11*ztx + c15*ztz) * DzVx + (c15*ztx + c13*ztz) * DzVz;
      float outTzz = (c13*xix + c35*xiz) * DxVx + (c35*xix + c33*xiz) * DxVz
                 + (c13*ztx + c35*ztz) * DzVx + (c35*ztx + c33*ztz) * DzVz;
      float outTxz = (c15*xix + c55*xiz) * DxVx + (c55*xix + c35*xiz) * DxVz
                 + (c15*ztx + c55*ztz) * DzVx + (c55*ztx + c35*ztz) * DzVz;
      hVx[iptr] = outVx;
      hVz[iptr] = outVz;
      hTxx[iptr] = outTxx;
      hTzz[iptr] = outTzz;
      hTxz[iptr] = outTxz;
      rk_combine_five(comb, siz_icmp, iptr, iz + nk1, outVx, outVz,
                      outTxx, outTzz, outTxz);
    }
  }
}
