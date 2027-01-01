#pragma once

#include <stddef.h>

#include "fd_const.cuh"
#include "fd_t.h"
#include "lowmem.cuh"

__device__ __forceinline__ void rk_combine_elem(
    const rk_combine_t& c, const float* pre, float* tmp, float* end,
    float* next, size_t iptr, float rhs) {
  if (c.stage_kind < 0) return;
  if (c.stage_kind == 0) {
    const float pv = pre[iptr];
    tmp[iptr] = pv + c.coef_a * rhs;
    end[iptr] = pv + c.coef_b * rhs;
  } else if (c.stage_kind == 1 || c.stage_kind == 2) {
    end[iptr] = end[iptr] + c.coef_b * rhs;
    if (c.write_next) {
      next[iptr] = pre[iptr] + c.coef_a * rhs;
    }
  }
}

template <bool UseFP16>
__device__ __forceinline__ void rk_combine_elem_wave(
    const rk_combine_t& c, const float* scales, int comp,
    size_t siz_icmp, size_t iptr, float rhs) {
  if (c.stage_kind < 0) return;
  auto pre = wave_cview<UseFP16>(c.pre, comp, siz_icmp, scales);
  auto tmp = wave_view<UseFP16>(c.tmp, comp, siz_icmp, scales);
  auto end = wave_view<UseFP16>(c.end, comp, siz_icmp, scales);
  if (c.stage_kind == 0) {
    const float pv = pre[iptr];
    tmp[iptr] = pv + c.coef_a * rhs;
    end[iptr] = pv + c.coef_b * rhs;
  } else if (c.stage_kind == 1 || c.stage_kind == 2) {
    end[iptr] = end[iptr] + c.coef_b * rhs;
    if (c.write_next) {
      auto next = wave_view<UseFP16>(c.rhs, comp, siz_icmp, scales);
      if constexpr (UseFP16) {
        const float scale = scales[comp];
        const float inv_scale = 1.0f / scale;
        const float pv = __half2float(pre.base[iptr]) * scale;
        const float rv = __half2float(
            __float2half_rn(rhs * inv_scale)) * scale;
        next.base[iptr] = __float2half_rn(
            (pv + c.coef_a * rv) * inv_scale);
      } else {
        next[iptr] = pre[iptr] + c.coef_a * rhs;
      }
    }
  }
}

template <bool UseFP16>
__device__ __forceinline__ void rk_combine_five_wave(
    const rk_combine_t& c, const float* scales, size_t siz_icmp,
    size_t iptr, int ak, int top_free, int vel_fs_min,
    int stress_fs_min, float vx, float vz, float txx, float tzz,
    float txz) {
  if (c.stage_kind < 0) return;
  if (c.source_mask[iptr] & 3) return;
  if (!(top_free && ak >= vel_fs_min)) {
    rk_combine_elem_wave<UseFP16>(c, scales, 0, siz_icmp, iptr, vx);
    rk_combine_elem_wave<UseFP16>(c, scales, 1, siz_icmp, iptr, vz);
  }
  if (!(top_free && ak >= stress_fs_min)) {
    rk_combine_elem_wave<UseFP16>(c, scales, 2, siz_icmp, iptr, txx);
    rk_combine_elem_wave<UseFP16>(c, scales, 3, siz_icmp, iptr, tzz);
    rk_combine_elem_wave<UseFP16>(c, scales, 4, siz_icmp, iptr, txz);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void rk_combine_three_wave(
    const rk_combine_t& c, const float* scales, size_t siz_icmp,
    size_t iptr, int ak, int top_free, int vel_fs_min,
    int stress_fs_min, float vx, float vz, float p) {
  if (c.stage_kind < 0) return;
  if (c.source_mask[iptr] & 3) return;
  rk_combine_elem_wave<UseFP16>(c, scales, 0, siz_icmp, iptr, vx);
  rk_combine_elem_wave<UseFP16>(c, scales, 1, siz_icmp, iptr, vz);
  if (!(top_free && ak >= stress_fs_min)) {
    rk_combine_elem_wave<UseFP16>(c, scales, 2, siz_icmp, iptr, p);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void rk_finish_five_wave(
    const rk_combine_t& c, const float* scales, size_t siz_icmp,
    size_t iptr, int ak, int top_free, int vel_fs_min, int stress_fs_min,
    ScaledArray<UseFP16, false> hVx, ScaledArray<UseFP16, false> hVz,
    ScaledArray<UseFP16, false> hTxx, ScaledArray<UseFP16, false> hTzz,
    ScaledArray<UseFP16, false> hTxz,
    float vx, float vz, float txx, float tzz, float txz) {
  const bool masked = (c.source_mask[iptr] & 3) != 0;
  if (c.stage_kind < 0 || masked) {
    // External GMB combine and boundary/source footprints need raw RHS.
    hVx[iptr] = vx;
    hVz[iptr] = vz;
    hTxx[iptr] = txx;
    hTzz[iptr] = tzz;
    hTxz[iptr] = txz;
  } else {
    // Active points are combined inline in registers on every RK stage;
    // only free-surface layers consumed by later boundary kernels need RHS.
    if (top_free && ak >= vel_fs_min) {
      hVx[iptr] = vx;
      hVz[iptr] = vz;
    }
    if (top_free && ak >= stress_fs_min) {
      hTxx[iptr] = txx;
      hTzz[iptr] = tzz;
      hTxz[iptr] = txz;
    }
  }
  rk_combine_five_wave<UseFP16>(
      c, scales, siz_icmp, iptr, ak, top_free, vel_fs_min, stress_fs_min,
      vx, vz, txx, tzz, txz);
}

template <bool UseFP16>
__device__ __forceinline__ void rk_finish_three_wave(
    const rk_combine_t& c, const float* scales, size_t siz_icmp,
    size_t iptr, int ak, int top_free, int vel_fs_min, int stress_fs_min,
    ScaledArray<UseFP16, false> hVx, ScaledArray<UseFP16, false> hVz,
    ScaledArray<UseFP16, false> hP, float vx, float vz, float p) {
  const bool masked = (c.source_mask[iptr] & 3) != 0;
  if (c.stage_kind < 0 || masked) {
    hVx[iptr] = vx;
    hVz[iptr] = vz;
    hP[iptr] = p;
  } else if (top_free && ak >= stress_fs_min) {
    hP[iptr] = p;
  }
  rk_combine_three_wave<UseFP16>(
      c, scales, siz_icmp, iptr, ak, top_free, vel_fs_min, stress_fs_min,
      vx, vz, p);
}

// Inner-region finite-difference configuration.
// The selected configuration after benchmarking is 64 x 4 threads processing
// one x point per thread; INNER_PTS keeps the multi-x loop available.
#ifndef INNER_PTS
#define INNER_PTS 1
#endif
#ifndef INNER_BLOCK_X
#define INNER_BLOCK_X 64
#endif
#ifndef INNER_BLOCK_Y
#define INNER_BLOCK_Y 4
#endif

// Fixed 5-point DRP derivative along x. DIR=0 uses indices [-1,0,1,2,3],
// DIR=1 uses [-3,-2,-1,0,1]. The coefficient blocks match c_fdx_coef.
template <int DIR, typename Arr>
__device__ __forceinline__ float fd_drp_dx(
    const Arr& f, size_t iptr) {
  const float* c = c_fdx_coef + DIR * 5;
  if constexpr (DIR == 0) {
    return c[0] * f[iptr - 1] + c[1] * f[iptr]
         + c[2] * f[iptr + 1] + c[3] * f[iptr + 2]
         + c[4] * f[iptr + 3];
  } else {
    return c[0] * f[iptr - 3] + c[1] * f[iptr - 2]
         + c[2] * f[iptr - 1] + c[3] * f[iptr]
         + c[4] * f[iptr + 1];
  }
}

// Fixed 5-point DRP derivative along z. DIR selects the same two
// orientations; c_fdz_coef blocks 3 and 4 hold the DRP coefficients.
template <int DIR, typename Arr>
__device__ __forceinline__ float fd_drp_dz(
    const Arr& f, size_t iptr, size_t siz_iz) {
  const float* c = c_fdz_coef + (3 + DIR) * 5;
  if constexpr (DIR == 0) {
    return c[0] * f[iptr - siz_iz] + c[1] * f[iptr]
         + c[2] * f[iptr + siz_iz] + c[3] * f[iptr + 2 * siz_iz]
         + c[4] * f[iptr + 3 * siz_iz];
  } else {
    return c[0] * f[iptr - 3 * siz_iz] + c[1] * f[iptr - 2 * siz_iz]
         + c[2] * f[iptr - siz_iz] + c[3] * f[iptr]
         + c[4] * f[iptr + siz_iz];
  }
}

#ifndef INNER_ZPTS
#define INNER_ZPTS 1
#endif

template <int ZDIR, int ZR>
struct InnerZWindow {
  float v[ZR + 4];
  template <typename Arr>
  __device__ __forceinline__ void load(const Arr& f,
                                       size_t iptr, size_t siz_iz,
                                       int active) {
    constexpr int start = (ZDIR == 0) ? -1 : -3;
    #pragma unroll
    for (int q = 0; q < ZR + 4; ++q) {
      if (q < active + 4) v[q] = f[iptr + (start + q) * siz_iz];
    }
  }
  __device__ __forceinline__ float deriv(int r) const {
    const float* c = c_fdz_coef + (3 + ZDIR) * 5;
    return c[0] * v[r] + c[1] * v[r + 1] + c[2] * v[r + 2]
         + c[3] * v[r + 3] + c[4] * v[r + 4];
  }
};

// Prefer the largest L1 carveout for all direction/medium specializations.
#define INNER_SET_MAX_L1(kernel) \
  do { \
    cudaFuncSetAttribute(kernel<0, 0, INNER_PTS>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<0, 1, INNER_PTS>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<1, 0, INNER_PTS>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<1, 1, INNER_PTS>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
  } while (0)

// Launch the inner kernel for one of the four DRP direction combinations.
#define LAUNCH_INNER_DRP(kernel, grid, block, dir, ...) \
  do { \
    switch (dir) { \
      case 0: kernel<0, 0, INNER_PTS><<<grid, block>>>(__VA_ARGS__); break; \
      case 1: kernel<0, 1, INNER_PTS><<<grid, block>>>(__VA_ARGS__); break; \
      case 2: kernel<1, 0, INNER_PTS><<<grid, block>>>(__VA_ARGS__); break; \
      case 3: kernel<1, 1, INNER_PTS><<<grid, block>>>(__VA_ARGS__); break; \
    } \
  } while (0)
