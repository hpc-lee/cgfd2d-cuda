/*******************************************************************************
 * solver of anisotropic elastic 1st-order eqn using curv grid
 ******************************************************************************/

#include "sv_curv_col_el_aniso_gpu.h"
#include "cuda_common.h"
#include "inner_drp.cuh"

template <int XDIR, int ZDIR, int PTS, bool UseFP16>
__device__ __forceinline__ void
el_aniso_inner_body(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* c11, const float* c13, const float* c15,
    const float* c33, const float* c35, const float* c55,
    const float* rho, rk_combine_t comb, int top_free,
    int vel_fs_min, int stress_fs_min, const float* scales)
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
  auto c11d = make_cview<UseFP16>(c11, scales_medium(scales, 4));
  auto c13d = make_cview<UseFP16>(c13, scales_medium(scales, 5));
  auto c15d = make_cview<UseFP16>(c15, scales_medium(scales, 6));
  auto c33d = make_cview<UseFP16>(c33, scales_medium(scales, 7));
  auto c35d = make_cview<UseFP16>(c35, scales_medium(scales, 8));
  auto c55d = make_cview<UseFP16>(c55, scales_medium(scales, 9));
  auto slw3d = make_cview<UseFP16>(rho, scales_medium(scales, 0));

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

      const float DxVx = fd_drp_dx<XDIR>(Vx, iptr);
      const float DzVx = fd_drp_dz<ZDIR>(Vx, iptr, siz_iz);
      const float DxVz = fd_drp_dx<XDIR>(Vz, iptr);
      const float DzVz = fd_drp_dz<ZDIR>(Vz, iptr, siz_iz);
      const float DxTxx = fd_drp_dx<XDIR>(Txx, iptr);
      const float DzTxx = fd_drp_dz<ZDIR>(Txx, iptr, siz_iz);
      const float DxTzz = fd_drp_dx<XDIR>(Tzz, iptr);
      const float DzTzz = fd_drp_dz<ZDIR>(Tzz, iptr, siz_iz);
      const float DxTxz = fd_drp_dx<XDIR>(Txz, iptr);
      const float DzTxz = fd_drp_dz<ZDIR>(Txz, iptr, siz_iz);

      const float xix = xi_x_a[iptr];
      const float xiz = xi_z_a[iptr];
      const float ztx = zt_x_a[iptr];
      const float ztz = zt_z_a[iptr];

      const float slw = slw3d[iptr];
      const float c11v = c11d[iptr];
      const float c13v = c13d[iptr];
      const float c15v = c15d[iptr];
      const float c33v = c33d[iptr];
      const float c35v = c35d[iptr];
      const float c55v = c55d[iptr];

      float outVx = slw*( xix*DxTxx + xiz*DxTxz
                       +ztx*DzTxx + ztz*DzTxz );
      float outVz = slw*( xix*DxTxz + xiz*DxTzz
                       +ztx*DzTxz + ztz*DzTzz );
      float outTxx = (c11v*xix + c15v*xiz) * DxVx + (c15v*xix + c13v*xiz) * DxVz
                 + (c11v*ztx + c15v*ztz) * DzVx + (c15v*ztx + c13v*ztz) * DzVz;
      float outTzz = (c13v*xix + c35v*xiz) * DxVx + (c35v*xix + c33v*xiz) * DxVz
                 + (c13v*ztx + c35v*ztz) * DzVx + (c35v*ztx + c33v*ztz) * DzVz;
      float outTxz = (c15v*xix + c55v*xiz) * DxVx + (c55v*xix + c35v*xiz) * DxVz
                 + (c15v*ztx + c55v*ztz) * DzVx + (c55v*ztx + c35v*ztz) * DzVz;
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

template <int XDIR, int ZDIR, int PTS>
__global__ void __launch_bounds__(256)
sv_curv_col_el_aniso_rhs_inner_kernel(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* c11, const float* c13, const float* c15,
    const float* c33, const float* c35, const float* c55,
    const float* rho, rk_combine_t comb, int top_free,
    int vel_fs_min, int stress_fs_min, int quantized,
    const float* scales)
{
  if (quantized) {
    el_aniso_inner_body<XDIR, ZDIR, PTS, true>(
        w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
        xi_x, xi_z, zeta_x, zeta_z, c11, c13, c15, c33, c35, c55,
        rho, comb, top_free, vel_fs_min, stress_fs_min, scales);
  } else {
    el_aniso_inner_body<XDIR, ZDIR, PTS, false>(
        w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
        xi_x, xi_z, zeta_x, zeta_z, c11, c13, c15, c33, c35, c55,
        rho, comb, top_free, vel_fs_min, stress_fs_min, scales);
  }
}

void
sv_curv_col_el_aniso_rhs_inner(
    const float* w_cur, float* w_rhs, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* c11, const float* c13, const float* c15, const float* c33, const float* c35, const float* c55, const float* rho,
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
    INNER_SET_MAX_L1(sv_curv_col_el_aniso_rhs_inner_kernel);
    carveout_set = true;
  }
  const int dir = fd_ops.fdx_dir * 2 + fd_ops.fdz_dir;
  LAUNCH_INNER_DRP(sv_curv_col_el_aniso_rhs_inner_kernel, grid, block, dir,
                   w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
                   xi_x, xi_z, zeta_x, zeta_z,
                   c11, c13, c15, c33, c35, c55, rho,
                   comb, top_free, vel_fs_min, stress_fs_min,
                   quantized, scales);
}
