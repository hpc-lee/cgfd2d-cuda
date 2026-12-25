/*******************************************************************************
 * solver of isotropic elastic 1st-order eqn using curv grid and collocated scheme
 ******************************************************************************/

#include "sv_curv_col_el_iso_gpu.h"
#include "cuda_common.h"
#include "inner_drp.cuh"

template <int XDIR, int ZDIR, int PTS, bool UseFP16>
__device__ __forceinline__ void
el_iso_inner_body(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* lam, const float* mu, const float* rho,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min, const float* scales)
{
  auto Vx = wave_cview<UseFP16>(w_cur, 0, siz_icmp, scales);
  auto Vz = wave_cview<UseFP16>(w_cur, 1, siz_icmp, scales);
  auto Txx = wave_cview<UseFP16>(w_cur, 2, siz_icmp, scales);
  auto Tzz = wave_cview<UseFP16>(w_cur, 3, siz_icmp, scales);
  auto Txz = wave_cview<UseFP16>(w_cur, 4, siz_icmp, scales);
  auto hVx = wave_view<UseFP16>(w_rhs, 0, siz_icmp, scales);
  auto hVz = wave_view<UseFP16>(w_rhs, 1, siz_icmp, scales);
  auto hTxx = wave_view<UseFP16>(w_rhs, 2, siz_icmp, scales);
  auto hTzz = wave_view<UseFP16>(w_rhs, 3, siz_icmp, scales);
  auto hTxz = wave_view<UseFP16>(w_rhs, 4, siz_icmp, scales);
  auto xi_x_a = make_cview<UseFP16>(xi_x, scales_metric(scales, 0));
  auto xi_z_a = make_cview<UseFP16>(xi_z, scales_metric(scales, 1));
  auto zt_x_a = make_cview<UseFP16>(zeta_x, scales_metric(scales, 2));
  auto zt_z_a = make_cview<UseFP16>(zeta_z, scales_metric(scales, 3));
  auto lam3d = make_cview<UseFP16>(lam, scales_medium(scales, 2));
  auto mu3d = make_cview<UseFP16>(mu, scales_medium(scales, 3));
  auto slw3d = make_cview<UseFP16>(rho, scales_medium(scales, 0));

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

        const float xix = xi_x_a[iptr];
        const float xiz = xi_z_a[iptr];
        const float ztx = zt_x_a[iptr];
        const float ztz = zt_z_a[iptr];

        const float lam = lam3d[iptr];
        const float mu = mu3d[iptr];
        const float slw = slw3d[iptr];
        const float lam2mu = lam + 2.0 * mu;

        float outVx = slw*( xix*DxTxx + xiz*DxTxz
                         +ztx*DzTxx + ztz*DzTxz );
        float outVz = slw*( xix*DxTxz + xiz*DxTzz
                         +ztx*DzTxz + ztz*DzTzz );
        float outTxx =  lam2mu * ( xix*DxVx + ztx*DzVx)
                    + lam    * ( xiz*DxVz + ztz*DzVz);
        float outTzz = lam2mu * ( xiz*DxVz  + ztz*DzVz)
                    +lam    * ( xix*DxVx  + ztx*DzVx);
        float outTxz = mu *(
                          xiz*DxVx + xix*DxVz
                         +ztz*DzVx + ztx*DzVz);
        if constexpr (!UseFP16) {
          const bool fuse = comb.fuse_middle && comb.stage_kind == 1;
          const int ak = iz + nk1;
          if (fuse && (comb.source_mask[iptr] & 3) == 0 &&
              !(top_free && ak >= vel_fs_min) &&
              !(top_free && ak >= stress_fs_min)) {
            // The combine helper writes the next-stage input into rhs.
          } else if (fuse && (comb.source_mask[iptr] & 3) == 0) {
            if (top_free && ak >= vel_fs_min) {
              hVx[iptr] = outVx;
              hVz[iptr] = outVz;
            }
            if (top_free && ak >= stress_fs_min) {
              hTxx[iptr] = outTxx;
              hTzz[iptr] = outTzz;
              hTxz[iptr] = outTxz;
            }
          } else {
            hVx[iptr] = outVx;
            hVz[iptr] = outVz;
            hTxx[iptr] = outTxx;
            hTzz[iptr] = outTzz;
            hTxz[iptr] = outTxz;
          }
        } else {
          hVx[iptr] = outVx;
          hVz[iptr] = outVz;
          hTxx[iptr] = outTxx;
          hTzz[iptr] = outTzz;
          hTxz[iptr] = outTxz;
        }
        rk_combine_five_wave<UseFP16>(comb, scales, siz_icmp, iptr,
                                 iz + nk1, top_free, vel_fs_min,
                                 stress_fs_min, outVx, outVz,
                                 outTxx, outTzz, outTxz);
      }
    }
  }
}

template <int XDIR, int ZDIR, int PTS>
__global__ void __launch_bounds__(256)
sv_curv_col_el_iso_rhs_inner_kernel(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* lam, const float* mu, const float* rho,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min, int quantized, const float* scales)
{
  if (quantized) {
    el_iso_inner_body<XDIR, ZDIR, PTS, true>(
        w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
        xi_x, xi_z, zeta_x, zeta_z, lam, mu, rho,
        comb, top_free, vel_fs_min, stress_fs_min, scales);
  } else {
    el_iso_inner_body<XDIR, ZDIR, PTS, false>(
        w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
        xi_x, xi_z, zeta_x, zeta_z, lam, mu, rho,
        comb, top_free, vel_fs_min, stress_fs_min, scales);
  }
}

void
sv_curv_col_el_iso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* lam, const float* mu, const float* rho,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free, int vel_fs_min, int stress_fs_min,
    int quantized, const float* scales)
{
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
  LAUNCH_INNER_DRP(sv_curv_col_el_iso_rhs_inner_kernel, grid, block, dir,
                   w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
                   xi_x, xi_z, zeta_x, zeta_z, lam, mu, rho,
                   comb, top_free, vel_fs_min, stress_fs_min,
                   quantized, scales);
}
