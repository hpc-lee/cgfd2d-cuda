#pragma once

#include <stddef.h>

#include "fd_const.cuh"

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
template <int DIR>
__device__ __forceinline__ float fd_drp_dx(
    const float* __restrict__ f, size_t iptr) {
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
template <int DIR>
__device__ __forceinline__ float fd_drp_dz(
    const float* __restrict__ f, size_t iptr, size_t siz_iz) {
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
