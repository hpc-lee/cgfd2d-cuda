/*
 * CUDA kernels and host launchers for MPI ghost-layer halo exchange.
 */

#include "halo_exchange.cuh"
#include <cuda_fp16.h>

__global__ void __launch_bounds__(256)
halo_pack_x_gpu(const float* w, int ncmp, int nz, size_t siz_iz,
                size_t siz_icmp, int ni1, int ni2, float* left, float* right,
                int has_left, int has_right, int quantized,
                const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  size_t r = idx % 3;
  size_t t = idx / 3;
  int k = static_cast<int>(t % static_cast<size_t>(nz));
  int ic = static_cast<int>(t / static_cast<size_t>(nz));
  if (quantized) {
    const __half* base = reinterpret_cast<const __half*>(w) +
        static_cast<size_t>(ic) * siz_icmp +
        static_cast<size_t>(k) * siz_iz;
    const float sc = scales[ic];
    if (has_left) {
      left[idx] = __half2float(base[ni1 + static_cast<int>(r)]) * sc;
    }
    if (has_right) {
      right[idx] = __half2float(base[ni2 - 2 + static_cast<int>(r)]) * sc;
    }
  } else {
    const float* base = w + static_cast<size_t>(ic) * siz_icmp +
                        static_cast<size_t>(k) * siz_iz;
    if (has_left) left[idx] = base[ni1 + static_cast<int>(r)];
    if (has_right) right[idx] = base[ni2 - 2 + static_cast<int>(r)];
  }
}

__global__ void __launch_bounds__(256)
halo_unpack_x_gpu(float* w, int ncmp, int nx, int nz, size_t siz_iz,
                  size_t siz_icmp, const float* left, const float* right,
                  int has_left, int has_right, int quantized,
                  const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  size_t r = idx % 3;
  size_t t = idx / 3;
  int k = static_cast<int>(t % static_cast<size_t>(nz));
  int ic = static_cast<int>(t / static_cast<size_t>(nz));
  if (quantized) {
    __half* base = reinterpret_cast<__half*>(w) +
        static_cast<size_t>(ic) * siz_icmp +
        static_cast<size_t>(k) * siz_iz;
    const float inv_sc = 1.0f / scales[ic];
    if (has_left) {
      base[r] = __float2half_rn(left[idx] * inv_sc);
    }
    if (has_right) {
      base[nx - 3 + static_cast<int>(r)] =
          __float2half_rn(right[idx] * inv_sc);
    }
  } else {
    float* base = w + static_cast<size_t>(ic) * siz_icmp +
                  static_cast<size_t>(k) * siz_iz;
    if (has_left) base[r] = left[idx];
    if (has_right) base[nx - 3 + static_cast<int>(r)] = right[idx];
  }
}

__global__ void __launch_bounds__(256)
halo_pack_z_gpu(const float* w, int ncmp, int nx, size_t siz_iz,
                size_t siz_icmp, int nk1, int nk2, float* low, float* high,
                int has_low, int has_high, int quantized,
                const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int i = static_cast<int>(idx % static_cast<size_t>(nx));
  size_t t = idx / static_cast<size_t>(nx);
  int r = static_cast<int>(t % 3);
  int ic = static_cast<int>(t / 3);
  if (quantized) {
    const __half* base = reinterpret_cast<const __half*>(w) +
        static_cast<size_t>(ic) * siz_icmp;
    const float sc = scales[ic];
    if (has_low) {
      low[idx] = __half2float(
          base[static_cast<size_t>(nk1 + r) * siz_iz + i]) * sc;
    }
    if (has_high) {
      high[idx] = __half2float(
          base[static_cast<size_t>(nk2 - 2 + r) * siz_iz + i]) * sc;
    }
  } else {
    const float* base = w + static_cast<size_t>(ic) * siz_icmp;
    if (has_low) {
      low[idx] = base[static_cast<size_t>(nk1 + r) * siz_iz + i];
    }
    if (has_high) {
      high[idx] = base[static_cast<size_t>(nk2 - 2 + r) * siz_iz + i];
    }
  }
}

__global__ void __launch_bounds__(256)
halo_unpack_z_gpu(float* w, int ncmp, int nx, int nz, size_t siz_iz,
                  size_t siz_icmp, const float* low, const float* high,
                  int has_low, int has_high, int quantized,
                  const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int i = static_cast<int>(idx % static_cast<size_t>(nx));
  size_t t = idx / static_cast<size_t>(nx);
  int r = static_cast<int>(t % 3);
  int ic = static_cast<int>(t / 3);
  if (quantized) {
    __half* base = reinterpret_cast<__half*>(w) +
        static_cast<size_t>(ic) * siz_icmp;
    const float inv_sc = 1.0f / scales[ic];
    if (has_low) {
      base[static_cast<size_t>(r) * siz_iz + i] =
          __float2half_rn(low[idx] * inv_sc);
    }
    if (has_high) {
      base[static_cast<size_t>(nz - 3 + r) * siz_iz + i] =
          __float2half_rn(high[idx] * inv_sc);
    }
  } else {
    float* base = w + static_cast<size_t>(ic) * siz_icmp;
    if (has_low) base[static_cast<size_t>(r) * siz_iz + i] = low[idx];
    if (has_high) {
      base[static_cast<size_t>(nz - 3 + r) * siz_iz + i] = high[idx];
    }
  }
}

void halo_pack_x_apply_device(const float* w, int ncmp, int nz,
                              size_t siz_iz, size_t siz_icmp, int ni1,
                              int ni2, float* left, float* right,
                              int has_left, int has_right,
                              cudaStream_t stream, int quantized,
                              const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_pack_x_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, siz_iz, siz_icmp, ni1, ni2, left, right,
      has_left, has_right, quantized, scales);
}

void halo_unpack_x_apply_device(float* w, int ncmp, int nx, int nz,
                                size_t siz_iz, size_t siz_icmp,
                                const float* left, const float* right,
                                int has_left, int has_right,
                                cudaStream_t stream, int quantized,
                                const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_unpack_x_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nx, nz, siz_iz, siz_icmp, left, right,
      has_left, has_right, quantized, scales);
}

void halo_pack_z_apply_device(const float* w, int ncmp, int nx,
                              size_t siz_iz, size_t siz_icmp, int nk1,
                              int nk2, float* low, float* high,
                              int has_low, int has_high,
                              cudaStream_t stream, int quantized,
                              const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_pack_z_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nx, siz_iz, siz_icmp, nk1, nk2, low, high,
      has_low, has_high, quantized, scales);
}

void halo_unpack_z_apply_device(float* w, int ncmp, int nx, int nz,
                                size_t siz_iz, size_t siz_icmp,
                                const float* low, const float* high,
                                int has_low, int has_high,
                                cudaStream_t stream, int quantized,
                                const float* scales) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_unpack_z_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nx, nz, siz_iz, siz_icmp, low, high,
      has_low, has_high, quantized, scales);
}
