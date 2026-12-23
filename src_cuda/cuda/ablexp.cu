/*
 * ABLEXP absorbing-boundary damping kernels and host launcher.
 */

#include "ablexp.cuh"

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
