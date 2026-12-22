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

__global__ void
halo_pack_x_gpu(const float* w, int ncmp, int nz, size_t siz_iz,
                size_t siz_icmp, int ni1, int ni2, float* left, float* right,
                int has_left, int has_right) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  size_t r = idx % 3;
  size_t t = idx / 3;
  int k = static_cast<int>(t % static_cast<size_t>(nz));
  int ic = static_cast<int>(t / static_cast<size_t>(nz));
  const float* base = w + static_cast<size_t>(ic) * siz_icmp +
                      static_cast<size_t>(k) * siz_iz;
  if (has_left) left[idx] = base[ni1 + static_cast<int>(r)];
  if (has_right) right[idx] = base[ni2 - 2 + static_cast<int>(r)];
}

__global__ void
halo_unpack_x_gpu(float* w, int ncmp, int nx, int nz, size_t siz_iz,
                  size_t siz_icmp, const float* left, const float* right,
                  int has_left, int has_right) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  size_t r = idx % 3;
  size_t t = idx / 3;
  int k = static_cast<int>(t % static_cast<size_t>(nz));
  int ic = static_cast<int>(t / static_cast<size_t>(nz));
  float* base = w + static_cast<size_t>(ic) * siz_icmp +
                static_cast<size_t>(k) * siz_iz;
  if (has_left) base[r] = left[idx];
  if (has_right) base[nx - 3 + static_cast<int>(r)] = right[idx];
}

__global__ void
halo_pack_z_gpu(const float* w, int ncmp, int nx, size_t siz_iz,
                size_t siz_icmp, int nk1, int nk2, float* low, float* high,
                int has_low, int has_high) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int i = static_cast<int>(idx % static_cast<size_t>(nx));
  size_t t = idx / static_cast<size_t>(nx);
  int r = static_cast<int>(t % 3);
  int ic = static_cast<int>(t / 3);
  const float* base = w + static_cast<size_t>(ic) * siz_icmp;
  if (has_low) {
    low[idx] = base[static_cast<size_t>(nk1 + r) * siz_iz + i];
  }
  if (has_high) {
    high[idx] = base[static_cast<size_t>(nk2 - 2 + r) * siz_iz + i];
  }
}

__global__ void
halo_unpack_z_gpu(float* w, int ncmp, int nx, int nz, size_t siz_iz,
                  size_t siz_icmp, const float* low, const float* high,
                  int has_low, int has_high) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int i = static_cast<int>(idx % static_cast<size_t>(nx));
  size_t t = idx / static_cast<size_t>(nx);
  int r = static_cast<int>(t % 3);
  int ic = static_cast<int>(t / 3);
  float* base = w + static_cast<size_t>(ic) * siz_icmp;
  if (has_low) base[static_cast<size_t>(r) * siz_iz + i] = low[idx];
  if (has_high) {
    base[static_cast<size_t>(nz - 3 + r) * siz_iz + i] = high[idx];
  }
}

void halo_pack_x_apply_device(const float* w, int ncmp, int nz,
                              size_t siz_iz, size_t siz_icmp, int ni1,
                              int ni2, float* left, float* right,
                              int has_left, int has_right) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_pack_x_gpu<<<grid, block>>>(w, ncmp, nz, siz_iz, siz_icmp, ni1,
                                   ni2, left, right, has_left, has_right);
}

void halo_unpack_x_apply_device(float* w, int ncmp, int nx, int nz,
                                size_t siz_iz, size_t siz_icmp,
                                const float* left, const float* right,
                                int has_left, int has_right) {
  size_t total = static_cast<size_t>(ncmp) * static_cast<size_t>(nz) * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_unpack_x_gpu<<<grid, block>>>(w, ncmp, nx, nz, siz_iz, siz_icmp,
                                     left, right, has_left, has_right);
}

void halo_pack_z_apply_device(const float* w, int ncmp, int nx,
                              size_t siz_iz, size_t siz_icmp, int nk1,
                              int nk2, float* low, float* high,
                              int has_low, int has_high) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_pack_z_gpu<<<grid, block>>>(w, ncmp, nx, siz_iz, siz_icmp, nk1,
                                   nk2, low, high, has_low, has_high);
}

void halo_unpack_z_apply_device(float* w, int ncmp, int nx, int nz,
                                size_t siz_iz, size_t siz_icmp,
                                const float* low, const float* high,
                                int has_low, int has_high) {
  size_t total = static_cast<size_t>(ncmp) * 3 * static_cast<size_t>(nx);
  if (total == 0) return;
  dim3 block(256);
  dim3 grid((total + block.x - 1) / block.x);
  halo_unpack_z_gpu<<<grid, block>>>(w, ncmp, nx, nz, siz_iz, siz_icmp,
                                     low, high, has_low, has_high);
}

__global__ void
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
