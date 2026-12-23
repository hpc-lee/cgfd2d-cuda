/*
 * CUDA kernels for RK level updates.
 */

#include "rk_update.cuh"

__global__ void
wav_update(size_t size, float coef, float *w_update, float *w_input1,
           float *w_input2)
{
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  if (ix < size) {
    w_update[ix] = w_input1[ix] + coef * w_input2[ix];
  }
}

__global__ void
wav_update_end(size_t size, float coef, float *w_update, float *w_input2)
{
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  if (ix < size) {
    w_update[ix] = w_update[ix] + coef * w_input2[ix];
  }
}
