/*
 * Shared boundary kernels for all media: free surface (timg/vlow), source
 * injection, and the merged four-face CFS-PML correction.
 */

#include <stddef.h>

#include "constants.h"
#include "fd_t.h"
#include "gd_t.h"
#include "md_t.h"
#include "src_t.h"
#include "wav_t.h"
#include "bdry_t.h"
#include "sv_curv_col_boundary_gpu.cuh"
#include "fd_const.cuh"
#include "inner_drp.cuh"

namespace {

struct MedVals {
  float slw;
  float lam, mu, lam2mu;
  float kappa;
  float c11, c13, c15, c33, c35, c55;
};

template <int MEDIUM>
struct Policy {
  static constexpr bool acoustic = (MEDIUM == CONST_MEDIUM_ACOUSTIC_ISO);

  __device__ __forceinline__ static void load_medium(
      const md_t& md, size_t iptr, MedVals& v) {
    if constexpr (MEDIUM == CONST_MEDIUM_ACOUSTIC_ISO) {
      v.kappa = md.kappa[iptr];
      v.slw = md.rho[iptr];
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO) {
      v.lam = md.lambda[iptr];
      v.mu = md.mu[iptr];
      v.slw = md.rho[iptr];
      v.lam2mu = v.lam + 2.0 * v.mu;
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_VTI) {
      v.slw = md.rho[iptr];
      v.c11 = md.c11[iptr];
      v.c13 = md.c13[iptr];
      v.c33 = md.c33[iptr];
      v.c55 = md.c55[iptr];
    } else {
      v.slw = md.rho[iptr];
      v.c11 = md.c11[iptr];
      v.c13 = md.c13[iptr];
      v.c15 = md.c15[iptr];
      v.c33 = md.c33[iptr];
      v.c35 = md.c35[iptr];
      v.c55 = md.c55[iptr];
    }
  }

  __device__ __forceinline__ static void momentum_dir(
      const MedVals& v, float ax, float az,
      float D1Txx, float D1Txz, float D1Tzz,
      float& hVx_rhs, float& hVz_rhs) {
    if constexpr (acoustic) {
      hVx_rhs = - v.slw * ( ax * D1Txx );
      hVz_rhs = - v.slw * ( az * D1Txx );
    } else {
      hVx_rhs = v.slw * ( ax * D1Txx + az * D1Txz );
      hVz_rhs = v.slw * ( ax * D1Txz + az * D1Tzz );
    }
  }

  __device__ __forceinline__ static void hooke_full(
      const MedVals& v,
      float xix, float xiz, float ztx, float ztz,
      float DxVx, float DxVz, float DzVx, float DzVz,
      float& hxx, float& hzz, float& hxz) {
    if constexpr (MEDIUM == CONST_MEDIUM_ACOUSTIC_ISO) {
      hxx = -v.kappa * ( xix*DxVx + ztx*DzVx
                        +xiz*DxVz + ztz*DzVz);
      hzz = 0.0f;
      hxz = 0.0f;
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO) {
      hxx = v.lam2mu * ( xix*DxVx + ztx*DzVx)
          + v.lam    * ( xiz*DxVz + ztz*DzVz);
      hzz = v.lam2mu * ( xiz*DxVz + ztz*DzVz)
          + v.lam    * ( xix*DxVx + ztx*DzVx);
      hxz = v.mu * ( xiz*DxVx + xix*DxVz
                    +ztz*DzVx + ztx*DzVz);
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_VTI) {
      hxx = (v.c11*xix) * DxVx + (v.c13*xiz) * DxVz
          + (v.c11*ztx) * DzVx + (v.c13*ztz) * DzVz;
      hzz = (v.c13*xix) * DxVx + (v.c33*xiz) * DxVz
          + (v.c13*ztx) * DzVx + (v.c33*ztz) * DzVz;
      hxz = (v.c55*xiz) * DxVx + (v.c55*xix) * DxVz
          + (v.c55*ztz) * DzVx + (v.c55*ztx) * DzVz;
    } else {
      hxx = (v.c11*xix + v.c15*xiz) * DxVx + (v.c15*xix + v.c13*xiz) * DxVz
          + (v.c11*ztx + v.c15*ztz) * DzVx + (v.c15*ztx + v.c13*ztz) * DzVz;
      hzz = (v.c13*xix + v.c35*xiz) * DxVx + (v.c35*xix + v.c33*xiz) * DxVz
          + (v.c13*ztx + v.c35*ztz) * DzVx + (v.c35*ztx + v.c33*ztz) * DzVz;
      hxz = (v.c15*xix + v.c55*xiz) * DxVx + (v.c55*xix + v.c35*xiz) * DxVz
          + (v.c15*ztx + v.c55*ztz) * DzVx + (v.c55*ztx + v.c35*ztz) * DzVz;
    }
  }

  __device__ __forceinline__ static void hooke_dir(
      const MedVals& v, float ax, float az,
      float D1Vx, float D1Vz,
      float& hxx, float& hzz, float& hxz) {
    if constexpr (MEDIUM == CONST_MEDIUM_ACOUSTIC_ISO) {
      hxx = -v.kappa * ( ax*D1Vx + az*D1Vz );
      hzz = 0.0f;
      hxz = 0.0f;
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO) {
      hxx = v.lam2mu * ax * D1Vx + v.lam * az * D1Vz;
      hzz = v.lam * ax * D1Vx + v.lam2mu * az * D1Vz;
      hxz = v.mu * ( az*D1Vx + ax*D1Vz );
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_VTI) {
      hxx = (v.c11*ax) * D1Vx + (v.c13*az) * D1Vz;
      hzz = (v.c13*ax) * D1Vx + (v.c33*az) * D1Vz;
      hxz = (v.c55*az) * D1Vx + (v.c55*ax) * D1Vz;
    } else {
      hxx = (v.c11*ax + v.c15*az) * D1Vx + (v.c15*ax + v.c13*az) * D1Vz;
      hzz = (v.c13*ax + v.c35*az) * D1Vx + (v.c35*ax + v.c33*az) * D1Vz;
      hxz = (v.c15*ax + v.c55*az) * D1Vx + (v.c55*ax + v.c35*az) * D1Vz;
    }
  }

  __device__ __forceinline__ static void hooke_fs_x(
      const MedVals& v, float ztx, float ztz,
      float Dx_DzVx, float Dx_DzVz,
      float& hxx, float& hzz, float& hxz) {
    if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO) {
      hxx = v.lam2mu * (ztx*Dx_DzVx) + v.lam * (ztz*Dx_DzVz);
      hzz = v.lam2mu * (ztz*Dx_DzVz) + v.lam * (ztx*Dx_DzVx);
      hxz = v.mu * ( ztz*Dx_DzVx + ztx*Dx_DzVz );
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_VTI) {
      hxx = (v.c11*ztx) * Dx_DzVx + (v.c13*ztz) * Dx_DzVz;
      hzz = (v.c13*ztx) * Dx_DzVx + (v.c33*ztz) * Dx_DzVz;
      hxz = (v.c55*ztz) * Dx_DzVx + (v.c55*ztx) * Dx_DzVz;
    } else {
      hxx = (v.c11*ztx + v.c15*ztz) * Dx_DzVx + (v.c15*ztx + v.c13*ztz) * Dx_DzVz;
      hzz = (v.c13*ztx + v.c35*ztz) * Dx_DzVx + (v.c35*ztx + v.c33*ztz) * Dx_DzVz;
      hxz = (v.c15*ztx + v.c55*ztz) * Dx_DzVx + (v.c55*ztx + v.c35*ztz) * Dx_DzVz;
    }
  }
};

template <int MEDIUM>
__device__ __forceinline__ void run_timg_elastic(
    const wav_t& wav_d, const gdcurv_metric_t& metric_d, const md_t& md_d,
    const fd_stage_ops_t& fd_ops, const gd_t& gd_d,
    float* w_cur_d, float* w_rhs_d) {
  float* Txx = w_cur_d + wav_d.Txx_pos;
  float* Tzz = w_cur_d + wav_d.Tzz_pos;
  float* Txz = w_cur_d + wav_d.Txz_pos;
  float* hVx = w_rhs_d + wav_d.Vx_pos;
  float* hVz = w_rhs_d + wav_d.Vz_pos;
  float* xi_x = metric_d.xi_x;
  float* xi_z = metric_d.xi_z;
  float* zt_x = metric_d.zeta_x;
  float* zt_z = metric_d.zeta_z;
  float* jac3d = metric_d.jac;
  float* slw3d = md_d.rho;

  const float* lfdx_coef = c_fdx_coef + fd_ops.fdx_coef_off;
  const float* lfdz_coef = c_fdz_coef + fd_ops.fdz_coef_off;
  int n_fd;
  float DxTx, DzTz;
  float slwjac;
  float xix, xiz, ztx, ztz;
  float vecxi[5] = {0.0};
  float veczt[5] = {0.0};
  int n, iptr4vec;

  int ni1 = gd_d.ni1;
  int ni = gd_d.ni;
  int nk2 = gd_d.nk2;
  size_t siz_iz = gd_d.siz_iz;
  int fdx_len = fd_ops.fdx_len;
  int* lfdx_indx = fd_ops.fdx_indx;
  int fdz_len = fd_ops.fdz_len;
  int* lfdz_indx = fd_ops.fdz_indx;

  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  int k_min = nk2 - lfdz_indx[fdz_len - 1];

  for (size_t k = k_min; k <= static_cast<size_t>(nk2); k++) {
    int n_free = nk2 - static_cast<int>(k) - lfdz_indx[0];
    if (ix < static_cast<size_t>(ni)) {
      size_t iptr = (ix + ni1) + k * siz_iz;
      xix = xi_x[iptr];
      xiz = xi_z[iptr];
      ztx = zt_x[iptr];
      ztz = zt_z[iptr];
      slwjac = slw3d[iptr] / jac3d[iptr];

      for (n = 0; n < fdx_len; n++) {
        iptr4vec = iptr + lfdx_indx[n];
        vecxi[n] = jac3d[iptr4vec] * ( xi_x[iptr4vec] * Txx[iptr4vec]
                                      + xi_z[iptr4vec] * Txz[iptr4vec] );
      }
      for (n = 0; n < n_free; n++) {
        iptr4vec = iptr + lfdz_indx[n] * siz_iz;
        veczt[n] = jac3d[iptr4vec] * ( zt_x[iptr4vec] * Txx[iptr4vec]
                                      + zt_z[iptr4vec] * Txz[iptr4vec] );
      }
      veczt[n_free] = 0.0;
      for (n = n_free + 1; n < fdz_len; n++) {
        int n_img = lfdz_indx[n] - 2 * (n - n_free);
        iptr4vec = iptr + n_img * siz_iz;
        veczt[n] = -jac3d[iptr4vec] * ( zt_x[iptr4vec] * Txx[iptr4vec]
                                       + zt_z[iptr4vec] * Txz[iptr4vec] );
      }
      M_FD_NOINDX(DxTx, vecxi, fdx_len, lfdx_coef, n_fd);
      M_FD_NOINDX(DzTz, veczt, fdz_len, lfdz_coef, n_fd);
      const float outVx = ( DxTx + DzTz ) * slwjac;
      hVx[iptr] = outVx;
      if (fd_ops.comb.stage_kind >= 0 &&
          (fd_ops.comb.source_mask[iptr] & 3) == 0) {
        rk_combine_elem(fd_ops.comb, fd_ops.comb.pre + wav_d.Vx_pos,
                        fd_ops.comb.tmp + wav_d.Vx_pos,
                        fd_ops.comb.end + wav_d.Vx_pos, iptr, outVx);
      }

      for (n = 0; n < fdx_len; n++) {
        iptr4vec = iptr + lfdx_indx[n];
        vecxi[n] = jac3d[iptr4vec] * ( xi_x[iptr4vec] * Txz[iptr4vec]
                                      + xi_z[iptr4vec] * Tzz[iptr4vec] );
      }
      for (n = 0; n < n_free; n++) {
        iptr4vec = iptr + lfdz_indx[n] * siz_iz;
        veczt[n] = jac3d[iptr4vec] * ( zt_x[iptr4vec] * Txz[iptr4vec]
                                      + zt_z[iptr4vec] * Tzz[iptr4vec] );
      }
      veczt[n_free] = 0.0;
      for (n = n_free + 1; n < fdz_len; n++) {
        int n_img = lfdz_indx[n] - 2 * (n - n_free);
        iptr4vec = iptr + n_img * siz_iz;
        veczt[n] = -jac3d[iptr4vec] * ( zt_x[iptr4vec] * Txz[iptr4vec]
                                       + zt_z[iptr4vec] * Tzz[iptr4vec] );
      }
      M_FD_NOINDX(DxTx, vecxi, fdx_len, lfdx_coef, n_fd);
      M_FD_NOINDX(DzTz, veczt, fdz_len, lfdz_coef, n_fd);
      const float outVz = ( DxTx + DzTz ) * slwjac;
      hVz[iptr] = outVz;
      if (fd_ops.comb.stage_kind >= 0 &&
          (fd_ops.comb.source_mask[iptr] & 3) == 0) {
        rk_combine_elem(fd_ops.comb, fd_ops.comb.pre + wav_d.Vz_pos,
                        fd_ops.comb.tmp + wav_d.Vz_pos,
                        fd_ops.comb.end + wav_d.Vz_pos, iptr, outVz);
      }
    }
  }
}

template <int MEDIUM>
__device__ __forceinline__ void run_vlow(
    const wav_t& wav_d, const gdcurv_metric_t& metric_d, const md_t& md_d,
    const fd_stage_ops_t& fd_ops, const gd_t& gd_d,
    float* w_cur_d, float* w_rhs_d, float* vecVx2Vz) {
  constexpr bool acoustic = Policy<MEDIUM>::acoustic;
  float* Vx = w_cur_d + wav_d.Vx_pos;
  float* Vz = w_cur_d + wav_d.Vz_pos;
  float* hTxx = w_rhs_d + wav_d.Txx_pos;
  float* hTzz = nullptr;
  float* hTxz = nullptr;
  if constexpr (!acoustic) {
    hTzz = w_rhs_d + wav_d.Tzz_pos;
    hTxz = w_rhs_d + wav_d.Txz_pos;
  }
  const float* lfdx_coef = c_fdx_coef + fd_ops.fdx_coef_off;
  int k;
  int n_fd;
  int lfdz_len;
  float DxVx, DxVz;
  float DzVx, DzVz;
  float xix, xiz, ztx, ztz;
  float lfdz_coef[5] = {0.0};
  size_t lfdz_shift[5] = {0};
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;

  int ni1 = gd_d.ni1;
  int ni = gd_d.ni;
  int nk2 = gd_d.nk2;
  size_t siz_iz = gd_d.siz_iz;
  int fdx_len = fd_ops.fdx_len;
  size_t* lfdx_shift = fd_ops.fdx_shift;
  int* fdz_len = fd_ops.fdz_len_all;
  size_t* lfdz_shift_all = fd_ops.fdz_shift_all;
  int num_of_fdz_op = fd_ops.num_of_fdz_op;
  int fdz_max_len = fd_ops.fdz_max_len;
  int lfdz_coef_low_off = fd_ops.fdz_coef_low_off;

  for (int n = 0; n < num_of_fdz_op - 1; n++) {
    k = nk2 - n;
    lfdz_len = fdz_len[n];
    for (n_fd = 0; n_fd < lfdz_len; n_fd++) {
      lfdz_shift[n_fd] = lfdz_shift_all[n * fdz_max_len + n_fd];
      lfdz_coef[n_fd] = c_fdz_coef[
          ((n == num_of_fdz_op - 2) ? lfdz_coef_low_off : 0) + n_fd];
    }
    if (ix < static_cast<size_t>(ni)) {
      size_t iptr = (ix + ni1) + k * siz_iz;
      xix = metric_d.xi_x[iptr];
      xiz = metric_d.xi_z[iptr];
      ztx = metric_d.zeta_x[iptr];
      ztz = metric_d.zeta_z[iptr];
      MedVals mv;
      Policy<MEDIUM>::load_medium(md_d, iptr, mv);
      M_FD_SHIFT(DxVx, Vx, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
      M_FD_SHIFT(DxVz, Vz, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
      if constexpr (acoustic) {
        float outTxx;
        if (k == nk2) {
          outTxx = 0.0;
        } else {
          M_FD_SHIFT(DzVx, Vx, iptr, lfdz_len, lfdz_shift, lfdz_coef, n_fd);
          M_FD_SHIFT(DzVz, Vz, iptr, lfdz_len, lfdz_shift, lfdz_coef, n_fd);
          float hxx, hzz, hxz;
          Policy<MEDIUM>::hooke_full(mv, xix, xiz, ztx, ztz,
                                     DxVx, DxVz, DzVx, DzVz, hxx, hzz, hxz);
          outTxx = hxx;
        }
        hTxx[iptr] = outTxx;
        if (fd_ops.comb.stage_kind >= 0 &&
          (fd_ops.comb.source_mask[iptr] & 3) == 0) {
          rk_combine_elem(fd_ops.comb, fd_ops.comb.pre + wav_d.Txx_pos,
                          fd_ops.comb.tmp + wav_d.Txx_pos,
                          fd_ops.comb.end + wav_d.Txx_pos, iptr, outTxx);
        }
      } else {
        if (k == nk2) {
          size_t ij = (ix + ni1) * 4;
          DzVx = vecVx2Vz[ij + 2 * 0 + 0] * DxVx
               + vecVx2Vz[ij + 2 * 0 + 1] * DxVz;
          DzVz = vecVx2Vz[ij + 2 * 1 + 0] * DxVx
               + vecVx2Vz[ij + 2 * 1 + 1] * DxVz;
        } else {
          M_FD_SHIFT(DzVx, Vx, iptr, lfdz_len, lfdz_shift, lfdz_coef, n_fd);
          M_FD_SHIFT(DzVz, Vz, iptr, lfdz_len, lfdz_shift, lfdz_coef, n_fd);
        }
        float hxx, hzz, hxz;
        Policy<MEDIUM>::hooke_full(mv, xix, xiz, ztx, ztz,
                                   DxVx, DxVz, DzVx, DzVz, hxx, hzz, hxz);
        hTxx[iptr] = hxx;
        hTzz[iptr] = hzz;
        hTxz[iptr] = hxz;
        if (fd_ops.comb.stage_kind >= 0 &&
          (fd_ops.comb.source_mask[iptr] & 3) == 0) {
          rk_combine_elem(fd_ops.comb, fd_ops.comb.pre + wav_d.Txx_pos,
                          fd_ops.comb.tmp + wav_d.Txx_pos,
                          fd_ops.comb.end + wav_d.Txx_pos, iptr, hxx);
          rk_combine_elem(fd_ops.comb, fd_ops.comb.pre + wav_d.Tzz_pos,
                          fd_ops.comb.tmp + wav_d.Tzz_pos,
                          fd_ops.comb.end + wav_d.Tzz_pos, iptr, hzz);
          rk_combine_elem(fd_ops.comb, fd_ops.comb.pre + wav_d.Txz_pos,
                          fd_ops.comb.tmp + wav_d.Txz_pos,
                          fd_ops.comb.end + wav_d.Txz_pos, iptr, hxz);
        }
      }
    }
  }
}

template <int MEDIUM>
__device__ __forceinline__ void run_source(
    const wav_t& wav_d, const gdcurv_metric_t& metric_d, const md_t& md_d,
    float* w_rhs_d, const src_t& src_d, size_t source_thread) {
  constexpr bool acoustic = Policy<MEDIUM>::acoustic;
  float* hVx = w_rhs_d + wav_d.Vx_pos;
  float* hVz = w_rhs_d + wav_d.Vz_pos;
  float* hTxx = w_rhs_d + wav_d.Txx_pos;
  float* hTzz = nullptr;
  float* hTxz = nullptr;
  if constexpr (!acoustic) {
    hTzz = w_rhs_d + wav_d.Tzz_pos;
    hTxz = w_rhs_d + wav_d.Txz_pos;
  }
  float* jac3d = metric_d.jac;
  float* slw3d = md_d.rho;
  int max_ext = src_d.max_ext;
  float fx, fz;
  float Mxx, Mzz, Mxz;
  int it = src_d.it;
  int istage = src_d.istage;
  size_t ix = source_thread;
  if (ix < static_cast<size_t>(src_d.total_number)) {
    int it_start = src_d.it_begin[ix];
    int it_end = src_d.it_end[ix];
    if (it >= it_start && it <= it_end) {
      int* ptr_ext_indx = src_d.ext_indx + ix * max_ext;
      float* ptr_ext_coef = src_d.ext_coef + ix * max_ext;
      int it_to_it_start = it - it_start;
      int iptr_cur_stage = ix * src_d.max_nt * src_d.max_stage
                         + it_to_it_start * src_d.max_stage
                         + istage;
      if (src_d.force_actived == 1) {
        fx = src_d.Fx[iptr_cur_stage];
        fz = src_d.Fz[iptr_cur_stage];
      }
      if (src_d.moment_actived == 1) {
        Mxx = src_d.Mxx[iptr_cur_stage];
        if constexpr (acoustic) {
          Mzz = 0.0f;
          Mxz = 0.0f;
        } else {
          Mzz = src_d.Mzz[iptr_cur_stage];
          Mxz = src_d.Mxz[iptr_cur_stage];
        }
      }
      for (int i_ext = 0; i_ext < src_d.ext_num[ix]; i_ext++) {
        int iptr = ptr_ext_indx[i_ext];
        float coef = ptr_ext_coef[i_ext];
        if (src_d.force_actived == 1) {
          float V = coef * slw3d[iptr] / jac3d[iptr];
          atomicAdd(&hVx[iptr], fx * V);
          atomicAdd(&hVz[iptr], fz * V);
        }
        if (src_d.moment_actived == 1) {
          float rjac = coef / jac3d[iptr];
          atomicAdd(&hTxx[iptr], -Mxx * rjac);
          if constexpr (!acoustic) {
            atomicAdd(&hTzz[iptr], -Mzz * rjac);
            atomicAdd(&hTxz[iptr], -Mxz * rjac);
          }
        }
      }
    }
  }
}

template <int MEDIUM>
__global__ void boundary_post_kernel(
    float* w_cur_d, float* w_rhs_d, wav_t wav_d,
    gdcurv_metric_t metric_d, md_t md_d, fd_stage_ops_t fd_ops,
    gd_t gd_d, src_t src_d, float* vecVx2Vz, int top_free,
    int free_blocks) {
  if (blockIdx.x < static_cast<unsigned int>(free_blocks)) {
    if (!top_free) return;
    if constexpr (!Policy<MEDIUM>::acoustic) {
      run_timg_elastic<MEDIUM>(wav_d, metric_d, md_d, fd_ops, gd_d,
                               w_cur_d, w_rhs_d);
    }
    run_vlow<MEDIUM>(wav_d, metric_d, md_d, fd_ops, gd_d,
                     w_cur_d, w_rhs_d, vecVx2Vz);
  } else {
    size_t source_thread =
        (static_cast<size_t>(blockIdx.x) - free_blocks) * blockDim.x +
        threadIdx.x;
    run_source<MEDIUM>(wav_d, metric_d, md_d, w_rhs_d, src_d, source_thread);
  }
}

__global__ void boundary_acoustic_timg_kernel(
    float* w_cur_d, wav_t wav_d, gd_t gd_d) {
  float* P = w_cur_d + wav_d.Txx_pos;
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  int ni1 = gd_d.ni1;
  int ni = gd_d.ni;
  int nk2 = gd_d.nk2;
  int nz = gd_d.nz;
  size_t siz_iz = gd_d.siz_iz;
  for (int k = nk2; k < nz; k++) {
    if (ix < static_cast<size_t>(ni)) {
      size_t iptr = (ix + ni1) + k * siz_iz;
      if (k == nk2) {
        P[iptr] = 0.0;
      }
      int k_phy = nk2 - (k - nk2);
      size_t iptr_phy = (ix + ni1) + k_phy * siz_iz;
      P[iptr] = -P[iptr_phy];
    }
  }
}

struct PmlFaceDesc {
  int idim, iside;
  int abs_ni1, abs_ni2, abs_nk1, abs_nk2;
  int abs_ni, abs_nk;
  int grid_x, grid_y;
  int block_start;
  float* A;
  float* B;
  float* D;
  float* aux_cur;
  float* aux_rhs;
  size_t Vx_pos;
  size_t Vz_pos;
  size_t Txx_pos;
  size_t Tzz_pos;
  size_t Txz_pos;
  size_t layer_offset;
};

struct PmlLaunchDesc {
  PmlFaceDesc faces[4];
  int nfaces;
  int total_blocks;
};

template <int MEDIUM>
__device__ __forceinline__ void apply_pml_face_point(
    const PmlFaceDesc& fd, size_t ix, size_t iz,
    float* w_cur_d, float* w_rhs_d, const wav_t& wav_d,
    const gdcurv_metric_t& metric_d, const md_t& md_d,
    const fd_stage_ops_t& fd_ops, size_t siz_iz,
    float* vecVx2Vz, int top_free, int nk2) {
  constexpr bool acoustic = Policy<MEDIUM>::acoustic;
  float* Vx = w_cur_d + wav_d.Vx_pos;
  float* Vz = w_cur_d + wav_d.Vz_pos;
  float* Txx = w_cur_d + wav_d.Txx_pos;
  float* Tzz = nullptr;
  float* Txz = nullptr;
  float* hVx = w_rhs_d + wav_d.Vx_pos;
  float* hVz = w_rhs_d + wav_d.Vz_pos;
  float* hTxx = w_rhs_d + wav_d.Txx_pos;
  float* hTzz = nullptr;
  float* hTxz = nullptr;
  if constexpr (!acoustic) {
    Tzz = w_cur_d + wav_d.Tzz_pos;
    Txz = w_cur_d + wav_d.Txz_pos;
    hTzz = w_rhs_d + wav_d.Tzz_pos;
    hTxz = w_rhs_d + wav_d.Txz_pos;
  }
  float* xi_x = metric_d.xi_x;
  float* xi_z = metric_d.xi_z;
  float* zt_x = metric_d.zeta_x;
  float* zt_z = metric_d.zeta_z;
  const float* lfdx_coef = c_fdx_coef + fd_ops.fdx_coef_off;
  const float* lfdz_coef = c_fdz_coef + fd_ops.fdz_coef_off;
  int fdx_len = fd_ops.fdx_len;
  size_t* lfdx_shift = fd_ops.fdx_shift;
  int fdz_len = fd_ops.fdz_len;
  size_t* lfdz_shift = fd_ops.fdz_shift;

  float* pml_Vx = fd.aux_cur + fd.Vx_pos;
  float* pml_Vz = fd.aux_cur + fd.Vz_pos;
  float* pml_Txx = fd.aux_cur + fd.Txx_pos;
  float* pml_Tzz = nullptr;
  float* pml_Txz = nullptr;
  float* pml_hVx = fd.aux_rhs + fd.Vx_pos;
  float* pml_hVz = fd.aux_rhs + fd.Vz_pos;
  float* pml_hTxx = fd.aux_rhs + fd.Txx_pos;
  float* pml_hTzz = nullptr;
  float* pml_hTxz = nullptr;
  if constexpr (!acoustic) {
    pml_Tzz = fd.aux_cur + fd.Tzz_pos;
    pml_Txz = fd.aux_cur + fd.Txz_pos;
    pml_hTzz = fd.aux_rhs + fd.Tzz_pos;
    pml_hTxz = fd.aux_rhs + fd.Txz_pos;
  }

  size_t iptr_a = iz * fd.abs_ni + ix;
  size_t iptr = (ix + fd.abs_ni1) + (iz + fd.abs_nk1) * siz_iz;
  float coef_A, coef_B, coef_D, coef_B_minus_1;
  int n_fd;
  float xix, xiz, ztx, ztz;
  float hVx_rhs, hVz_rhs;
  float hTxx_rhs, hTzz_rhs, hTxz_rhs;

  if (fd.idim == 0) {
    coef_D = fd.D[ix];
    coef_A = fd.A[ix];
    coef_B = fd.B[ix];
    coef_B_minus_1 = coef_B - 1.0;
    xix = xi_x[iptr];
    xiz = xi_z[iptr];
    MedVals mv;
    Policy<MEDIUM>::load_medium(md_d, iptr, mv);
    float DxVx, DxVz;
    M_FD_SHIFT(DxVx, Vx, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
    M_FD_SHIFT(DxVz, Vz, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
    float DxTxx, DxTzz, DxTxz;
    M_FD_SHIFT(DxTxx, Txx, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
    if constexpr (acoustic) {
      DxTzz = 0.0f;
      DxTxz = 0.0f;
    } else {
      M_FD_SHIFT(DxTzz, Tzz, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
      M_FD_SHIFT(DxTxz, Txz, iptr, fdx_len, lfdx_shift, lfdx_coef, n_fd);
    }
    Policy<MEDIUM>::momentum_dir(mv, xix, xiz,
                                 DxTxx, DxTxz, DxTzz, hVx_rhs, hVz_rhs);
    Policy<MEDIUM>::hooke_dir(mv, xix, xiz, DxVx, DxVz,
                              hTxx_rhs, hTzz_rhs, hTxz_rhs);
    if constexpr (acoustic) {
      hTzz_rhs = 0.0f;
      hTxz_rhs = 0.0f;
    }
    hVx[iptr] += coef_B_minus_1 * hVx_rhs - coef_B * pml_Vx[iptr_a];
    hVz[iptr] += coef_B_minus_1 * hVz_rhs - coef_B * pml_Vz[iptr_a];
    hTxx[iptr] += coef_B_minus_1 * hTxx_rhs - coef_B * pml_Txx[iptr_a];
    if constexpr (!acoustic) {
      hTzz[iptr] += coef_B_minus_1 * hTzz_rhs - coef_B * pml_Tzz[iptr_a];
      hTxz[iptr] += coef_B_minus_1 * hTxz_rhs - coef_B * pml_Txz[iptr_a];
    }
    pml_hVx[iptr_a] = coef_D * hVx_rhs - coef_A * pml_Vx[iptr_a];
    pml_hVz[iptr_a] = coef_D * hVz_rhs - coef_A * pml_Vz[iptr_a];
    pml_hTxx[iptr_a] = coef_D * hTxx_rhs - coef_A * pml_Txx[iptr_a];
    if constexpr (!acoustic) {
      pml_hTzz[iptr_a] = coef_D * hTzz_rhs - coef_A * pml_Tzz[iptr_a];
      pml_hTxz[iptr_a] = coef_D * hTxz_rhs - coef_A * pml_Txz[iptr_a];
    }
    if constexpr (!acoustic) {
      if (top_free == 1 && (iz + fd.abs_nk1) == nk2) {
        int ij = (ix + fd.abs_ni1) * 4;
        float Dx_DzVx = vecVx2Vz[ij + 2 * 0 + 0] * DxVx
                      + vecVx2Vz[ij + 2 * 0 + 1] * DxVz;
        float Dx_DzVz = vecVx2Vz[ij + 2 * 1 + 0] * DxVx
                      + vecVx2Vz[ij + 2 * 1 + 1] * DxVz;
        ztx = zt_x[iptr];
        ztz = zt_z[iptr];
        Policy<MEDIUM>::hooke_fs_x(mv, ztx, ztz,
                                   Dx_DzVx, Dx_DzVz,
                                   hTxx_rhs, hTzz_rhs, hTxz_rhs);
        hTxx[iptr] += (coef_B - 1.0) * hTxx_rhs;
        hTzz[iptr] += (coef_B - 1.0) * hTzz_rhs;
        hTxz[iptr] += (coef_B - 1.0) * hTxz_rhs;
        pml_hTxx[iptr_a] += coef_D * hTxx_rhs;
        pml_hTzz[iptr_a] += coef_D * hTzz_rhs;
        pml_hTxz[iptr_a] += coef_D * hTxz_rhs;
      }
    }
  } else {
    coef_D = fd.D[iz];
    coef_A = fd.A[iz];
    coef_B = fd.B[iz];
    coef_B_minus_1 = coef_B - 1.0;
    ztx = zt_x[iptr];
    ztz = zt_z[iptr];
    MedVals mv;
    Policy<MEDIUM>::load_medium(md_d, iptr, mv);
    float DzVx, DzVz;
    M_FD_SHIFT(DzVx, Vx, iptr, fdz_len, lfdz_shift, lfdz_coef, n_fd);
    M_FD_SHIFT(DzVz, Vz, iptr, fdz_len, lfdz_shift, lfdz_coef, n_fd);
    float DzTxx, DzTzz, DzTxz;
    M_FD_SHIFT(DzTxx, Txx, iptr, fdz_len, lfdz_shift, lfdz_coef, n_fd);
    if constexpr (acoustic) {
      DzTzz = 0.0f;
      DzTxz = 0.0f;
    } else {
      M_FD_SHIFT(DzTzz, Tzz, iptr, fdz_len, lfdz_shift, lfdz_coef, n_fd);
      M_FD_SHIFT(DzTxz, Txz, iptr, fdz_len, lfdz_shift, lfdz_coef, n_fd);
    }
    Policy<MEDIUM>::momentum_dir(mv, ztx, ztz,
                                 DzTxx, DzTxz, DzTzz, hVx_rhs, hVz_rhs);
    Policy<MEDIUM>::hooke_dir(mv, ztx, ztz, DzVx, DzVz,
                              hTxx_rhs, hTzz_rhs, hTxz_rhs);
    if constexpr (acoustic) {
      hTzz_rhs = 0.0f;
      hTxz_rhs = 0.0f;
    }
    hVx[iptr] += coef_B_minus_1 * hVx_rhs - coef_B * pml_Vx[iptr_a];
    hVz[iptr] += coef_B_minus_1 * hVz_rhs - coef_B * pml_Vz[iptr_a];
    hTxx[iptr] += coef_B_minus_1 * hTxx_rhs - coef_B * pml_Txx[iptr_a];
    if constexpr (!acoustic) {
      hTzz[iptr] += coef_B_minus_1 * hTzz_rhs - coef_B * pml_Tzz[iptr_a];
      hTxz[iptr] += coef_B_minus_1 * hTxz_rhs - coef_B * pml_Txz[iptr_a];
    }
    pml_hVx[iptr_a] = coef_D * hVx_rhs - coef_A * pml_Vx[iptr_a];
    pml_hVz[iptr_a] = coef_D * hVz_rhs - coef_A * pml_Vz[iptr_a];
    pml_hTxx[iptr_a] = coef_D * hTxx_rhs - coef_A * pml_Txx[iptr_a];
    if constexpr (!acoustic) {
      pml_hTzz[iptr_a] = coef_D * hTzz_rhs - coef_A * pml_Tzz[iptr_a];
      pml_hTxz[iptr_a] = coef_D * hTxz_rhs - coef_A * pml_Txz[iptr_a];
    }
  }

  if (fd_ops.comb.stage_kind >= 0) {
    const rk_combine_t& comb = fd_ops.comb;
    const float* pre_aux = comb.pre + fd.layer_offset;
    float* tmp_aux = comb.tmp + fd.layer_offset;
    float* end_aux = comb.end + fd.layer_offset;
    rk_combine_elem(comb, pre_aux + fd.Vx_pos, tmp_aux + fd.Vx_pos,
                    end_aux + fd.Vx_pos, iptr_a, pml_hVx[iptr_a]);
    rk_combine_elem(comb, pre_aux + fd.Vz_pos, tmp_aux + fd.Vz_pos,
                    end_aux + fd.Vz_pos, iptr_a, pml_hVz[iptr_a]);
    rk_combine_elem(comb, pre_aux + fd.Txx_pos, tmp_aux + fd.Txx_pos,
                    end_aux + fd.Txx_pos, iptr_a, pml_hTxx[iptr_a]);
    if constexpr (!acoustic) {
      rk_combine_elem(comb, pre_aux + fd.Tzz_pos, tmp_aux + fd.Tzz_pos,
                      end_aux + fd.Tzz_pos, iptr_a, pml_hTzz[iptr_a]);
      rk_combine_elem(comb, pre_aux + fd.Txz_pos, tmp_aux + fd.Txz_pos,
                      end_aux + fd.Txz_pos, iptr_a, pml_hTxz[iptr_a]);
    }
  }
}

template <int MEDIUM>
__global__ void boundary_pml_kernel(
    float* w_cur_d, float* w_rhs_d, wav_t wav_d,
    gdcurv_metric_t metric_d, md_t md_d, fd_stage_ops_t fd_ops,
    gd_t gd_d, PmlLaunchDesc pml, float* vecVx2Vz, int top_free, int nk2) {
  int bid = blockIdx.x;
  int f = 0;
  while (f < pml.nfaces &&
         bid >= pml.faces[f].block_start +
                    pml.faces[f].grid_x * pml.faces[f].grid_y) {
    ++f;
  }
  if (f >= pml.nfaces) return;
  const PmlFaceDesc& owner = pml.faces[f];
  int local = bid - owner.block_start;
  int bx = local % owner.grid_x;
  int by = local / owner.grid_x;
  size_t ix = bx * blockDim.x + threadIdx.x;
  size_t iz = by * blockDim.y + threadIdx.y;
  if (!(ix < static_cast<size_t>(owner.abs_ni) &&
        iz < static_cast<size_t>(owner.abs_nk))) {
    return;
  }
  int ai = static_cast<int>(ix) + owner.abs_ni1;
  int ak = static_cast<int>(iz) + owner.abs_nk1;
  // Only the first face containing a point owns it; overlapping PML corners
  // are then evaluated for all containing faces in the original x-then-z
  // order within this single thread.
  for (int g = 0; g < f; ++g) {
    const PmlFaceDesc& e = pml.faces[g];
    if (ai >= e.abs_ni1 && ai <= e.abs_ni2 &&
        ak >= e.abs_nk1 && ak <= e.abs_nk2) {
      return;
    }
  }
  size_t siz_iz = gd_d.siz_iz;
  for (int g = 0; g < pml.nfaces; ++g) {
    const PmlFaceDesc& e = pml.faces[g];
    if (ai >= e.abs_ni1 && ai <= e.abs_ni2 &&
        ak >= e.abs_nk1 && ak <= e.abs_nk2) {
      size_t lx = static_cast<size_t>(ai - e.abs_ni1);
      size_t lz = static_cast<size_t>(ak - e.abs_nk1);
      apply_pml_face_point<MEDIUM>(
          e, lx, lz, w_cur_d, w_rhs_d, wav_d, metric_d, md_d, fd_ops,
          siz_iz, vecVx2Vz, top_free, nk2);
    }
  }
  const rk_combine_t& comb = fd_ops.comb;
  if (comb.stage_kind >= 0) {
    size_t iptr = static_cast<size_t>(ai) +
                  static_cast<size_t>(ak) * siz_iz;
    if ((comb.source_mask[iptr] & 1) == 0) {
      const float* hVx = w_rhs_d + wav_d.Vx_pos;
      const float* hVz = w_rhs_d + wav_d.Vz_pos;
      const float* hTxx = w_rhs_d + wav_d.Txx_pos;
      rk_combine_elem(comb, comb.pre + wav_d.Vx_pos,
                      comb.tmp + wav_d.Vx_pos, comb.end + wav_d.Vx_pos,
                      iptr, hVx[iptr]);
      rk_combine_elem(comb, comb.pre + wav_d.Vz_pos,
                      comb.tmp + wav_d.Vz_pos, comb.end + wav_d.Vz_pos,
                      iptr, hVz[iptr]);
      rk_combine_elem(comb, comb.pre + wav_d.Txx_pos,
                      comb.tmp + wav_d.Txx_pos, comb.end + wav_d.Txx_pos,
                      iptr, hTxx[iptr]);
      if constexpr (!Policy<MEDIUM>::acoustic) {
        const float* hTzz = w_rhs_d + wav_d.Tzz_pos;
        const float* hTxz = w_rhs_d + wav_d.Txz_pos;
        rk_combine_elem(comb, comb.pre + wav_d.Tzz_pos,
                        comb.tmp + wav_d.Tzz_pos, comb.end + wav_d.Tzz_pos,
                        iptr, hTzz[iptr]);
        rk_combine_elem(comb, comb.pre + wav_d.Txz_pos,
                        comb.tmp + wav_d.Txz_pos, comb.end + wav_d.Txz_pos,
                        iptr, hTxz[iptr]);
      }
    }
  }
}

template <int MEDIUM>
__global__ void boundary_source_combine_kernel(
    float* w_rhs_d, wav_t wav_d, rk_combine_t comb) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= comb.source_combine_count) return;
  size_t iptr = static_cast<size_t>(comb.source_combine_index[idx]);
  const float* hVx = w_rhs_d + wav_d.Vx_pos;
  const float* hVz = w_rhs_d + wav_d.Vz_pos;
  const float* hTxx = w_rhs_d + wav_d.Txx_pos;
  rk_combine_elem(comb, comb.pre + wav_d.Vx_pos,
                  comb.tmp + wav_d.Vx_pos, comb.end + wav_d.Vx_pos,
                  iptr, hVx[iptr]);
  rk_combine_elem(comb, comb.pre + wav_d.Vz_pos,
                  comb.tmp + wav_d.Vz_pos, comb.end + wav_d.Vz_pos,
                  iptr, hVz[iptr]);
  rk_combine_elem(comb, comb.pre + wav_d.Txx_pos,
                  comb.tmp + wav_d.Txx_pos, comb.end + wav_d.Txx_pos,
                  iptr, hTxx[iptr]);
  if constexpr (!Policy<MEDIUM>::acoustic) {
    const float* hTzz = w_rhs_d + wav_d.Tzz_pos;
    const float* hTxz = w_rhs_d + wav_d.Txz_pos;
    rk_combine_elem(comb, comb.pre + wav_d.Tzz_pos,
                    comb.tmp + wav_d.Tzz_pos, comb.end + wav_d.Tzz_pos,
                    iptr, hTzz[iptr]);
    rk_combine_elem(comb, comb.pre + wav_d.Txz_pos,
                    comb.tmp + wav_d.Txz_pos, comb.end + wav_d.Txz_pos,
                    iptr, hTxz[iptr]);
  }
}

template <int MEDIUM>
void launch_pre_inner(float* w_cur_d, wav_t wav_d, gd_t gd_d,
                      bdry_t bdry_d) {
  if constexpr (Policy<MEDIUM>::acoustic) {
    if (bdry_d.is_sides_free[CONST_NDIM - 1][1] != 1) return;
    dim3 block(64);
    dim3 grid;
    grid.x = (gd_d.ni + block.x - 1) / block.x;
    boundary_acoustic_timg_kernel<<<grid, block>>>(w_cur_d, wav_d, gd_d);
  }
}

template <int MEDIUM>
void launch_post_inner(float* w_cur_d, float* w_rhs_d, wav_t wav_d,
                       fd_stage_ops_t fd_ops, gd_t gd_d,
                       gdcurv_metric_t metric_d, md_t md_d,
                       bdry_t bdry_d, src_t src_d) {
  const int top_free = (bdry_d.is_sides_free[CONST_NDIM - 1][1] == 1) ? 1 : 0;
  dim3 block(64);
  int free_blocks = 0;
  if (top_free) {
    free_blocks = (gd_d.ni + block.x - 1) / block.x;
  }
  int src_blocks = 0;
  if (src_d.total_number > 0) {
    src_blocks = (src_d.total_number + block.x - 1) / block.x;
  }
  if (free_blocks + src_blocks > 0) {
    dim3 grid(free_blocks + src_blocks);
    boundary_post_kernel<MEDIUM><<<grid, block>>>(
        w_cur_d, w_rhs_d, wav_d, metric_d, md_d, fd_ops, gd_d, src_d,
        bdry_d.vecVx2Vz2, top_free, free_blocks);
  }

  if (bdry_d.is_enable_pml == 1) {
    PmlLaunchDesc pml{};
    pml.nfaces = 0;
    pml.total_blocks = 0;
    const int pml_bx = 16;
    const int pml_by = 16;
    for (int idim = 0; idim < CONST_NDIM; idim++) {
      for (int iside = 0; iside < 2; iside++) {
        if (bdry_d.is_sides_pml[idim][iside] != 1) continue;
        PmlFaceDesc& f = pml.faces[pml.nfaces++];
        const bdrypml_auxvar_t& av = bdry_d.auxvar[idim][iside];
        f.idim = idim;
        f.iside = iside;
        f.abs_ni1 = bdry_d.ni1[idim][iside];
        f.abs_ni2 = bdry_d.ni2[idim][iside];
        f.abs_nk1 = bdry_d.nk1[idim][iside];
        f.abs_nk2 = bdry_d.nk2[idim][iside];
        f.abs_ni = f.abs_ni2 - f.abs_ni1 + 1;
        f.abs_nk = f.abs_nk2 - f.abs_nk1 + 1;
        f.grid_x = (f.abs_ni + pml_bx - 1) / pml_bx;
        f.grid_y = (f.abs_nk + pml_by - 1) / pml_by;
        f.block_start = pml.total_blocks;
        pml.total_blocks += f.grid_x * f.grid_y;
        f.A = bdry_d.A[idim][iside];
        f.B = bdry_d.B[idim][iside];
        f.D = bdry_d.D[idim][iside];
        f.aux_cur = av.cur;
        f.aux_rhs = av.rhs;
        f.Vx_pos = av.Vx_pos;
        f.Vz_pos = av.Vz_pos;
        f.Txx_pos = av.Txx_pos;
        f.Tzz_pos = av.Tzz_pos;
        f.Txz_pos = av.Txz_pos;
        f.layer_offset = av.layer_offset;
      }
    }
    if (pml.total_blocks > 0) {
      dim3 pblock(pml_bx, pml_by);
      dim3 pgrid(pml.total_blocks);
      boundary_pml_kernel<MEDIUM><<<pgrid, pblock>>>(
          w_cur_d, w_rhs_d, wav_d, metric_d, md_d, fd_ops, gd_d, pml,
          bdry_d.vecVx2Vz2, top_free, gd_d.nk2);
    }
  }

  if (fd_ops.comb.stage_kind >= 0 &&
      fd_ops.comb.source_combine_count > 0 &&
      fd_ops.comb.source_combine_index != nullptr) {
    dim3 sblock(256);
    int n = fd_ops.comb.source_combine_count;
    dim3 sgrid((n + sblock.x - 1) / sblock.x);
    boundary_source_combine_kernel<MEDIUM><<<sgrid, sblock>>>(
        w_rhs_d, wav_d, fd_ops.comb);
  }
}

template <int MEDIUM>
void dispatch_post_inner(float* w_cur_d, float* w_rhs_d, wav_t wav_d,
                         fd_stage_ops_t fd_ops, gd_t gd_d,
                         gdcurv_metric_t metric_d, md_t md_d,
                         bdry_t bdry_d, src_t src_d) {
  launch_post_inner<MEDIUM>(w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d,
                            metric_d, md_d, bdry_d, src_d);
}

} // namespace

void sv_curv_col_boundary_pre_inner(int medium_type, float* w_cur_d,
                                    wav_t wav_d, gd_t gd_d, bdry_t bdry_d) {
  switch (medium_type) {
    case CONST_MEDIUM_ACOUSTIC_ISO:
      launch_pre_inner<CONST_MEDIUM_ACOUSTIC_ISO>(w_cur_d, wav_d, gd_d,
                                                  bdry_d);
      break;
    default:
      break;
  }
}

void sv_curv_col_boundary_post_inner(
    int medium_type, float* w_cur_d, float* w_rhs_d, wav_t wav_d,
    fd_stage_ops_t fd_ops, gd_t gd_d, gdcurv_metric_t metric_d,
    md_t md_d, bdry_t bdry_d, src_t src_d) {
  switch (medium_type) {
    case CONST_MEDIUM_ACOUSTIC_ISO:
      dispatch_post_inner<CONST_MEDIUM_ACOUSTIC_ISO>(
          w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d,
          bdry_d, src_d);
      break;
    case CONST_MEDIUM_ELASTIC_ISO:
      dispatch_post_inner<CONST_MEDIUM_ELASTIC_ISO>(
          w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d,
          bdry_d, src_d);
      break;
    case CONST_MEDIUM_ELASTIC_VTI:
      dispatch_post_inner<CONST_MEDIUM_ELASTIC_VTI>(
          w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d,
          bdry_d, src_d);
      break;
    case CONST_MEDIUM_ELASTIC_ANISO:
      dispatch_post_inner<CONST_MEDIUM_ELASTIC_ANISO>(
          w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d,
          bdry_d, src_d);
      break;
    default:
      break;
  }
}
