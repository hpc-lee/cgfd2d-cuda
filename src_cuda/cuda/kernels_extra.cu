/*
 * Additional CUDA kernels for RK level updates and ABLEXP damping.
 */

#include <stdio.h>
#include <stddef.h>

#include "constants.h"
#include "gd_t.h"
#include "bdry_t.h"
#include "wav_t.h"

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

__global__ void
bdry_ablexp_apply_gpu(float *Ex, float *Ez, float *w_end, int ncmp,
                      int ni1, int nk1, int ni, int nk,
                      size_t siz_iz, size_t siz_icmp)
{
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  size_t iz = blockIdx.y * blockDim.y + threadIdx.y;
  float mask;
  size_t iptr;
  if (ix < ni && iz < nk) {
    iptr = (iz + nk1) * siz_iz + (ix + ni1);
    mask = (Ex[ix + ni1] < Ez[iz + nk1]) ? Ex[ix + ni1] : Ez[iz + nk1];
    for (int icmp = 0; icmp < ncmp; icmp++) {
      w_end[iptr + (size_t)icmp * siz_icmp] *= mask;
    }
  }
}

int
bdry_ablexp_apply_device(bdry_t bdry, gd_t *gd, float *w_end, int ncmp)
{
  float *Ex = bdry.ablexp_Ex;
  float *Ez = bdry.ablexp_Ez;

  size_t siz_iz = gd->siz_iz;
  size_t siz_icmp = gd->siz_icmp;
  bdry_block_t *D = bdry.bdry_blk;

  for (int n = 0; n < CONST_NDIM_2; n++) {
    int ni = D[n].ni;
    int nk = D[n].nk;
    int ni1 = D[n].ni1;
    int nk1 = D[n].nk1;
    if (D[n].enable == 1) {
      dim3 block(8, 8);
      dim3 grid;
      grid.x = (ni + block.x - 1) / block.x;
      grid.y = (nk + block.y - 1) / block.y;
      bdry_ablexp_apply_gpu<<<grid, block>>>(
          Ex, Ez, w_end, ncmp, ni1, nk1, ni, nk, siz_iz, siz_icmp);
    }
  }
  return 0;
}

__global__ void
zero_edge_gpu(float* w, int ncmp, int nx, int nz, int ni1, int ni2,
              int nk1, int nk2) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(nz);
  size_t total = static_cast<size_t>(ncmp) * plane;
  if (idx >= total) return;
  size_t rem = idx % plane;
  int k = static_cast<int>(rem / static_cast<size_t>(nx));
  int i = static_cast<int>(rem % static_cast<size_t>(nx));
  if (k < nk1 || k > nk2 || i < ni1 || i > ni2) {
    w[idx] = 0.0f;
  }
}

void zero_edge_apply_device(float* w, int ncmp, int nx, int nz, int ni1,
                            int ni2, int nk1, int nk2) {
  size_t total = static_cast<size_t>(ncmp) *
                 static_cast<size_t>(nx) * static_cast<size_t>(nz);
  dim3 block(256);
  dim3 grid;
  grid.x = (total + block.x - 1) / block.x;
  zero_edge_gpu<<<grid, block>>>(w, ncmp, nx, nz, ni1, ni2, nk1, nk2);
}
