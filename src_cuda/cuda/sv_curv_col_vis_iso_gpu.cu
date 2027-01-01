/*******************************************************************************
 * 2D viscoelastic isotropic operators: GMB memory variables, Graves-Q
 * attenuation, and the final free-surface GMB stress projection.
 ******************************************************************************/

#include "sv_curv_col_vis_iso_gpu.h"

#include <cmath>
#include <cstdio>

#include "constants.h"
#include "cuda_common.h"
#include "inner_drp.cuh"
#include "lowmem.cuh"

namespace {

template <bool UseFP16>
__device__ __forceinline__ void vis_iso_atten_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* __restrict__ lam_raw,
    const float* __restrict__ mu_raw,
    ViscoMediumView vmv, const float* scales) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total = ni * nk;
  if (idx >= total) return;
  const int ix = idx % ni;
  const int iz = idx / ni;
  const size_t iptr = static_cast<size_t>(ix + ni1) +
                      static_cast<size_t>(iz + nk1) * siz_iz;

  auto lam_a = make_cview<UseFP16>(
      lam_raw, scales_medium(scales, cgfd2d::kMediumScaleLambda));
  auto mu_a = make_cview<UseFP16>(
      mu_raw, scales_medium(scales, cgfd2d::kMediumScaleMu));
  auto hTxx = wave_view<UseFP16>(w_rhs, 2, siz_icmp, scales);
  auto hTzz = wave_view<UseFP16>(w_rhs, 3, siz_icmp, scales);
  auto hTxz = wave_view<UseFP16>(w_rhs, 4, siz_icmp, scales);

  const float lam = lam_a[iptr];
  const float mu = mu_a[iptr];
  const float hxx = hTxx[iptr];
  const float hzz = hTzz[iptr];
  const float hxz = hTxz[iptr];

  const float sum_hxz = (hxx + hzz) / (3.0f * lam + 2.0f * mu);
  const float evxx = ((2.0f * hxx - hzz) / (2.0f * mu) + sum_hxz) / 3.0f;
  const float evzz = ((2.0f * hzz - hxx) / (2.0f * mu) + sum_hxz) / 3.0f;
  const float evxz = hxz / mu * 0.5f;

  float sum_jxxzz = 0.0f;
  float sum_jxx = 0.0f, sum_jzz = 0.0f, sum_jxz = 0.0f;
  for (int m = 0; m < vmv.nmaxwell; ++m) {
    const int jxx = cgfd2d::NCMP +
        cgfd2d::kGmbMemoryComponents * m + cgfd2d::kGmbJxx;
    const int jzz = cgfd2d::NCMP +
        cgfd2d::kGmbMemoryComponents * m + cgfd2d::kGmbJzz;
    const int jxz = cgfd2d::NCMP +
        cgfd2d::kGmbMemoryComponents * m + cgfd2d::kGmbJxz;
    auto Jxx = wave_cview<UseFP16>(w_cur, jxx, siz_icmp, scales);
    auto Jzz = wave_cview<UseFP16>(w_cur, jzz, siz_icmp, scales);
    auto Jxz = wave_cview<UseFP16>(w_cur, jxz, siz_icmp, scales);
    auto hJxx = wave_view<UseFP16>(w_rhs, jxx, siz_icmp, scales);
    auto hJzz = wave_view<UseFP16>(w_rhs, jzz, siz_icmp, scales);
    auto hJxz = wave_view<UseFP16>(w_rhs, jxz, siz_icmp, scales);

    const float wlm = vmv.wl[m];
    const float nxx = wlm * (evxx - Jxx[iptr]);
    const float nzz = wlm * (evzz - Jzz[iptr]);
    const float nxz = wlm * (evxz - Jxz[iptr]);
    hJxx[iptr] = nxx;
    hJzz[iptr] = nzz;
    hJxz[iptr] = nxz;

    sum_jxxzz += vmv.Ylam[m][iptr] * (Jxx[iptr] + Jzz[iptr]);
    sum_jxx += vmv.Ymu[m][iptr] * Jxx[iptr];
    sum_jzz += vmv.Ymu[m][iptr] * Jzz[iptr];
    sum_jxz += vmv.Ymu[m][iptr] * Jxz[iptr];
  }

  const float mem_txx = lam * sum_jxxzz + 2.0f * mu * sum_jxx;
  const float mem_tzz = lam * sum_jxxzz + 2.0f * mu * sum_jzz;
  const float mem_txz = 2.0f * mu * sum_jxz;
  hTxx[iptr] = hxx - mem_txx;
  hTzz[iptr] = hzz - mem_tzz;
  hTxz[iptr] = hxz - mem_txz;
}

template <bool UseFP16>
__device__ __forceinline__ void vis_iso_atten_launch_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* __restrict__ lam_raw,
    const float* __restrict__ mu_raw,
    ViscoMediumView vmv, const float* scales) {
  vis_iso_atten_body<UseFP16>(
      w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
      lam_raw, mu_raw, vmv, scales);
}

__global__ void __launch_bounds__(256) vis_iso_atten_kernel(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* __restrict__ lam_raw,
    const float* __restrict__ mu_raw,
    ViscoMediumView vmv,
    int quantized, const float* scales) {
  if (quantized) {
    vis_iso_atten_launch_body<true>(
        w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
        lam_raw, mu_raw, vmv, scales);
  } else {
    vis_iso_atten_launch_body<false>(
        w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
        lam_raw, mu_raw, vmv, scales);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void graves_atten_body(
    float* w_end, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk, int ncmp,
    const float* __restrict__ Qs_raw, float coef,
    const float* scales) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total = ni * nk;
  if (idx >= total) return;
  const int ix = idx % ni;
  const int iz = idx / ni;
  const size_t iptr = static_cast<size_t>(ix + ni1) +
                      static_cast<size_t>(iz + nk1) * siz_iz;
  auto Qs_a = make_cview<UseFP16>(
      Qs_raw, scales_medium(scales, cgfd2d::kMediumScaleQs));
  const float qatt = expf(coef / Qs_a[iptr]);
  for (int comp = 0; comp < ncmp; ++comp) {
    auto arr = wave_view<UseFP16>(w_end, comp, siz_icmp, scales);
    arr[iptr] = static_cast<float>(arr[iptr]) * qatt;
  }
}

__global__ void __launch_bounds__(256) graves_atten_kernel(
    float* w_end, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk, int ncmp,
    const float* __restrict__ Qs_raw, float coef,
    int quantized, const float* scales) {
  if (quantized) {
    graves_atten_body<true>(
        w_end, siz_icmp, siz_iz, ni1, ni, nk1, nk, ncmp,
        Qs_raw, coef, scales);
  } else {
    graves_atten_body<false>(
        w_end, siz_icmp, siz_iz, ni1, ni, nk1, nk, ncmp,
        Qs_raw, coef, scales);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void vis_iso_free_rotate_body(
    float* w_end, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* __restrict__ zt_x_raw,
    const float* __restrict__ zt_z_raw,
    const float* scales) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ix >= ni) return;
  const size_t iptr = static_cast<size_t>(ix + ni1) +
                      static_cast<size_t>(nk2) * siz_iz;
  auto zt_x = make_cview<UseFP16>(
      zt_x_raw, scales_metric(scales, cgfd2d::kMetricScaleZetaX));
  auto zt_z = make_cview<UseFP16>(
      zt_z_raw, scales_metric(scales, cgfd2d::kMetricScaleZetaZ));
  auto Txx = wave_view<UseFP16>(w_end, 2, siz_icmp, scales);
  auto Tzz = wave_view<UseFP16>(w_end, 3, siz_icmp, scales);
  auto Txz = wave_view<UseFP16>(w_end, 4, siz_icmp, scales);

  const float ex = static_cast<float>(zt_x[iptr]);
  const float ez = static_cast<float>(zt_z[iptr]);
  const float m = sqrtf(ex * ex + ez * ez);
  if (!(m > 0.0f)) return;
  const float nx = ex / m;
  const float nz = ez / m;
  const float tx = -nz;
  const float tz = nx;
  const float txx = Txx[iptr];
  const float tzz = Tzz[iptr];
  const float txz = Txz[iptr];
  const float s = tx * tx * txx + 2.0f * tx * tz * txz + tz * tz * tzz;
  Txx[iptr] = tx * tx * s;
  Tzz[iptr] = tz * tz * s;
  Txz[iptr] = tx * tz * s;
}

__global__ void __launch_bounds__(256) vis_iso_free_rotate_kernel(
    float* w_end, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* __restrict__ zt_x_raw,
    const float* __restrict__ zt_z_raw,
    int quantized, const float* scales) {
  if (quantized) {
    vis_iso_free_rotate_body<true>(
        w_end, siz_icmp, siz_iz, ni1, ni, nk2,
        zt_x_raw, zt_z_raw, scales);
  } else {
    vis_iso_free_rotate_body<false>(
        w_end, siz_icmp, siz_iz, ni1, ni, nk2,
        zt_x_raw, zt_z_raw, scales);
  }
}

} // namespace

void sv_curv_col_vis_iso_atten(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* lam_raw, const float* mu_raw,
    ViscoMediumView vmv,
    int quantized, const float* scales) {
  const int total = ni * nk;
  if (total <= 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  vis_iso_atten_kernel<<<grid, block>>>(
      w_cur, w_rhs, siz_icmp, siz_iz, ni1, ni, nk1, nk,
      lam_raw, mu_raw, vmv, quantized, scales);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_vis_iso_graves_atten(
    float* w_end, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    int ncmp, const float* Qs_raw, float coef,
    int quantized, const float* scales) {
  if (Qs_raw == nullptr) return;
  const int total = ni * nk;
  if (total <= 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  graves_atten_kernel<<<grid, block>>>(
      w_end, siz_icmp, siz_iz, ni1, ni, nk1, nk, ncmp,
      Qs_raw, coef, quantized, scales);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_vis_iso_free_rotate(
    float* w_end, size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* zt_x_raw, const float* zt_z_raw,
    int quantized, const float* scales) {
  if (ni <= 0 || zt_x_raw == nullptr || zt_z_raw == nullptr) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((ni + 255) / 256));
  vis_iso_free_rotate_kernel<<<grid, block>>>(
      w_end, siz_icmp, siz_iz, ni1, ni, nk2,
      zt_x_raw, zt_z_raw, quantized, scales);
  CUDACHECK(cudaGetLastError());
}
