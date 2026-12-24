/*
 * CUDA kernel and host launcher for compact receiver/line sampling.
 */

#include "sample_gather.cuh"

__global__ void __launch_bounds__(256)
gather_sample_gpu(const float* w, const int* idx, float* out, size_t total) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  out[i] = w[static_cast<size_t>(idx[i])];
}

void gather_sample_apply_device(const float* w, const int* idx, float* out,
                                size_t total) {
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  gather_sample_gpu<<<grid, block>>>(w, idx, out, total);
}
