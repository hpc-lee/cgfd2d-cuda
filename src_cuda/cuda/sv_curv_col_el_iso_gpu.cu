/*******************************************************************************
 * solver of isotropic elastic 1st-order eqn using curv grid and collocated scheme
 ******************************************************************************/

#include "sv_curv_col_el_iso_gpu.h"
#include "cuda_common.h"
#include "inner_drp.cuh"

void
sv_curv_col_el_iso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* cart_x_xi, const float* cart_x_zt,
    const float* cart_z_xi, const float* cart_z_zt,
    int metric_cart,
    const float* lam, const float* mu, const float* rho,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free, int vel_fs_min, int stress_fs_min)
{
  const float* Vx = w_cur;
  const float* Vz = w_cur + siz_icmp;
  const float* Txx = w_cur + 2 * siz_icmp;
  const float* Tzz = w_cur + 3 * siz_icmp;
  const float* Txz = w_cur + 4 * siz_icmp;
  float* hVx = w_rhs;
  float* hVz = w_rhs + siz_icmp;
  float* hTxx = w_rhs + 2 * siz_icmp;
  float* hTzz = w_rhs + 3 * siz_icmp;
  float* hTxz = w_rhs + 4 * siz_icmp;
  const float* lam3d = lam;
  const float* mu3d = mu;
  const float* slw3d = rho;
  dim3 block(INNER_BLOCK_X, INNER_BLOCK_Y);
  dim3 grid;
  grid.x = (ni + INNER_BLOCK_X * INNER_PTS - 1) /
           (INNER_BLOCK_X * INNER_PTS);
  grid.y = (nk + INNER_BLOCK_Y * INNER_ZPTS - 1) /
           (INNER_BLOCK_Y * INNER_ZPTS);
  static bool carveout_set = false;
  if (!carveout_set) {
    INNER_SET_MAX_L1(sv_curv_col_el_iso_rhs_inner_kernel);
    carveout_set = true;
  }
  const int dir = fd_ops.fdx_dir * 2 + fd_ops.fdz_dir;
  if (metric_cart) {
    LAUNCH_INNER_DRP_CART(sv_curv_col_el_iso_rhs_inner_kernel, grid, block, dir,
                     Vx, Vz, Txx, Tzz, Txz,
                     hVx, hVz, hTxx, hTzz, hTxz,
                     xi_x, xi_z, zeta_x, zeta_z,
                     lam3d, mu3d, slw3d,
                     ni1, ni, nk1, nk, siz_iz,
                     comb, siz_icmp, top_free, vel_fs_min, stress_fs_min,
                     cart_x_xi, cart_x_zt, cart_z_xi, cart_z_zt);
  } else {
    LAUNCH_INNER_DRP(sv_curv_col_el_iso_rhs_inner_kernel, grid, block, dir,
                     Vx, Vz, Txx, Tzz, Txz,
                     hVx, hVz, hTxx, hTzz, hTxz,
                     xi_x, xi_z, zeta_x, zeta_z,
                     lam3d, mu3d, slw3d,
                     ni1, ni, nk1, nk, siz_iz,
                     comb, siz_icmp, top_free, vel_fs_min, stress_fs_min,
                     cart_x_xi, cart_x_zt, cart_z_xi, cart_z_zt);
  }
}

/*******************************************************************************
 * calculate all points without boundaries treatment
 ******************************************************************************/

template <int XDIR, int ZDIR, int PTS, bool CART>
__global__ void
sv_curv_col_el_iso_rhs_inner_kernel(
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
                const float * __restrict__ lam3d,
                const float * __restrict__ mu3d,
                const float * __restrict__ slw3d,
                int ni1, int ni, int nk1, int nk, size_t siz_iz,
                rk_combine_t comb, size_t siz_icmp,
                int top_free, int vel_fs_min, int stress_fs_min,
                const float* __restrict__ cart_x_xi,
                const float* __restrict__ cart_x_zt,
                const float* __restrict__ cart_z_xi,
                const float* __restrict__ cart_z_zt)
{
  constexpr int TILE_X = INNER_BLOCK_X * INNER_PTS;
  const int x0 = blockIdx.x * TILE_X;
  const int z0 = blockIdx.y * (INNER_BLOCK_Y * INNER_ZPTS);
  const int iz0 = z0 + threadIdx.y * INNER_ZPTS;
  if (iz0 >= nk) return;
  const int active = (nk - iz0 < INNER_ZPTS) ? (nk - iz0) : INNER_ZPTS;

  #pragma unroll
  for (int p = 0; p < PTS; ++p) {
    const int loc_x = threadIdx.x + p * INNER_BLOCK_X;
    const int ix = x0 + loc_x;
    if (ix < ni) {
      const size_t iptr0 = static_cast<size_t>(ix + ni1) +
                           static_cast<size_t>(iz0 + nk1) * siz_iz;
      InnerZWindow<ZDIR, INNER_ZPTS> wVx, wVz, wTxx, wTzz, wTxz;
      wVx.load(Vx, iptr0, siz_iz, active);
      wVz.load(Vz, iptr0, siz_iz, active);
      wTxx.load(Txx, iptr0, siz_iz, active);
      wTzz.load(Tzz, iptr0, siz_iz, active);
      wTxz.load(Txz, iptr0, siz_iz, active);

      #pragma unroll
      for (int r = 0; r < INNER_ZPTS; ++r) {
        if (r >= active) continue;
        const size_t iptr = iptr0 + static_cast<size_t>(r) * siz_iz;
        const int iz = iz0 + r;

        const float DxVx = fd_drp_dx<XDIR>(Vx, iptr);
        const float DzVx = wVx.deriv(r);
        const float DxVz = fd_drp_dx<XDIR>(Vz, iptr);
        const float DzVz = wVz.deriv(r);
        const float DxTxx = fd_drp_dx<XDIR>(Txx, iptr);
        const float DzTxx = wTxx.deriv(r);
        const float DxTzz = fd_drp_dx<XDIR>(Tzz, iptr);
        const float DzTzz = wTzz.deriv(r);
        const float DxTxz = fd_drp_dx<XDIR>(Txz, iptr);
        const float DzTxz = wTxz.deriv(r);

        // metric
        float xix, xiz, ztx, ztz;
        if constexpr (CART) {
          const float xxi = cart_x_xi[ix];
          const float xzt = cart_x_zt[ix];
          const float zxi = cart_z_xi[iz];
          const float zzt = cart_z_zt[iz];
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
        const float lam = lam3d[iptr];
        const float mu  = mu3d[iptr];
        const float slw = slw3d[iptr];
        const float lam2mu = lam + 2.0 * mu;

        // moment equation
        float outVx = slw*( xix*DxTxx + xiz*DxTxz
                         +ztx*DzTxx + ztz*DzTxz );
        float outVz = slw*( xix*DxTxz + xiz*DxTzz
                         +ztx*DzTxz + ztz*DzTzz );
        float outTxx =  lam2mu * ( xix*DxVx + ztx*DzVx)
                    + lam    * ( xiz*DxVz + ztz*DzVz);
        float outTzz = lam2mu * ( xiz*DxVz  + ztz*DzVz)
                    +lam    * ( xix*DxVx  + ztx*DzVx);
        float outTxz;
        if constexpr (CART) {
          float acc = __fmul_rn(xiz, DxVx);
          acc = __fmaf_rn(xix, DxVz, acc);
          acc = __fmaf_rn(ztz, DzVx, acc);
          acc = __fmaf_rn(ztx, DzVz, acc);
          outTxz = __fmul_rn(mu, acc);
        } else {
          outTxz = mu *(
                          xiz*DxVx + xix*DxVz
                         +ztz*DzVx + ztx*DzVz);
        }
        hVx[iptr] = outVx;
        hVz[iptr] = outVz;
        hTxx[iptr] = outTxx;
        hTzz[iptr] = outTzz;
        hTxz[iptr] = outTxz;
        rk_combine_five(comb, siz_icmp, iptr, iz + nk1,
                      top_free, vel_fs_min, stress_fs_min,
                      outVx, outVz,
                        outTxx, outTzz, outTxz);
      }
    }
  }
}
