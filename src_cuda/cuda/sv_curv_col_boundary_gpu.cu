/*
 * Shared boundary kernels for all media: free surface (timg/vlow), source
 * injection, and the merged four-face CFS-PML correction.
 */

#include <stddef.h>

#include "constants.h"
#include "fd_t.h"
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

  template <bool UseFP16>
  __device__ __forceinline__ static void load_medium(
      const ScaledArray<UseFP16, true>& rho,
      const ScaledArray<UseFP16, true>& a,
      const ScaledArray<UseFP16, true>& b,
      const ScaledArray<UseFP16, true>& c,
      const ScaledArray<UseFP16, true>& d,
      const ScaledArray<UseFP16, true>& e,
      const ScaledArray<UseFP16, true>& f,
      size_t iptr, MedVals& v) {
    if constexpr (MEDIUM == CONST_MEDIUM_ACOUSTIC_ISO) {
      v.kappa = a[iptr];
      v.slw = rho[iptr];
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO ||
                         MEDIUM == CONST_MEDIUM_VISCOELASTIC_ISO) {
      v.lam = a[iptr];
      v.mu = b[iptr];
      v.slw = rho[iptr];
      v.lam2mu = v.lam + 2.0 * v.mu;
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_VTI) {
      v.slw = rho[iptr];
      v.c11 = a[iptr];
      v.c13 = b[iptr];
      v.c33 = c[iptr];
      v.c55 = d[iptr];
    } else {
      v.slw = rho[iptr];
      v.c11 = a[iptr];
      v.c13 = b[iptr];
      v.c15 = c[iptr];
      v.c33 = d[iptr];
      v.c35 = e[iptr];
      v.c55 = f[iptr];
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
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO ||
                         MEDIUM == CONST_MEDIUM_VISCOELASTIC_ISO) {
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
    } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO ||
                         MEDIUM == CONST_MEDIUM_VISCOELASTIC_ISO) {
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
    if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO ||
                  MEDIUM == CONST_MEDIUM_VISCOELASTIC_ISO) {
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
__device__ __forceinline__ int med_scale_slot(int role) {
  if constexpr (MEDIUM == CONST_MEDIUM_ACOUSTIC_ISO) {
    return role == 0 ? 0 : 1;
  } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_ISO ||
                       MEDIUM == CONST_MEDIUM_VISCOELASTIC_ISO) {
    if (role == 0) return 0;
    if (role == 1) return 2;
    return 3;
  } else if constexpr (MEDIUM == CONST_MEDIUM_ELASTIC_VTI) {
    if (role == 0) return 0;
    if (role == 1) return 4;
    if (role == 2) return 5;
    if (role == 3) return 7;
    return 9;
  } else {
    if (role == 0) return 0;
    if (role == 1) return 4;
    if (role == 2) return 5;
    if (role == 3) return 6;
    if (role == 4) return 7;
    if (role == 5) return 8;
    return 9;
  }
}

template <int MEDIUM, bool UseFP16>
struct MedView {
  ScaledArray<UseFP16, true> rho, a, b, c, d, e, f;
  __device__ __forceinline__ MedView(
      const float* rho_raw, const float* a_raw, const float* b_raw,
      const float* c_raw, const float* d_raw, const float* e_raw,
      const float* f_raw, const float* scales) :
      rho(make_cview<UseFP16>(rho_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(0)))),
      a(make_cview<UseFP16>(a_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(1)))),
      b(make_cview<UseFP16>(b_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(2)))),
      c(make_cview<UseFP16>(c_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(3)))),
      d(make_cview<UseFP16>(d_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(4)))),
      e(make_cview<UseFP16>(e_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(5)))),
      f(make_cview<UseFP16>(f_raw, scales_medium(
          scales, med_scale_slot<MEDIUM>(6)))) {}
};

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void run_timg_elastic(
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* xi_x_raw, const float* xi_z_raw,
    const float* zt_x_raw, const float* zt_z_raw,
    const float* jac3d_raw, const float* rho_raw,
    const fd_stage_ops_t& fd_ops, const rk_combine_t& comb,
    float* w_cur_d, float* w_rhs_d, const float* scales) {
  auto Txx = wave_cview<UseFP16>(w_cur_d, 2, siz_icmp, scales);
  auto Tzz = wave_cview<UseFP16>(w_cur_d, 3, siz_icmp, scales);
  auto Txz = wave_cview<UseFP16>(w_cur_d, 4, siz_icmp, scales);
  auto hVx = wave_view<UseFP16>(w_rhs_d, 0, siz_icmp, scales);
  auto hVz = wave_view<UseFP16>(w_rhs_d, 1, siz_icmp, scales);
  auto xi_x = make_cview<UseFP16>(xi_x_raw, scales_metric(scales, 0));
  auto xi_z = make_cview<UseFP16>(xi_z_raw, scales_metric(scales, 1));
  auto zt_x = make_cview<UseFP16>(zt_x_raw, scales_metric(scales, 2));
  auto zt_z = make_cview<UseFP16>(zt_z_raw, scales_metric(scales, 3));
  auto jac3d = make_cview<UseFP16>(jac3d_raw, scales_metric(scales, 4));
  auto slw3d = make_cview<UseFP16>(rho_raw, scales_medium(
      scales, med_scale_slot<MEDIUM>(0)));

  const float* lfdx_coef = c_fdx_coef + fd_ops.fdx_coef_off;
  const float* lfdz_coef = c_fdz_coef + fd_ops.fdz_coef_off;
  int n_fd;
  float DxTx, DzTz;
  float slwjac;
  float xix, xiz, ztx, ztz;
  float vecxi[5] = {0.0};
  float veczt[5] = {0.0};
  int n, iptr4vec;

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
      if (comb.stage_kind >= 0 &&
          (comb.source_mask[iptr] & 3) == 0) {
        rk_combine_elem_wave<UseFP16>(comb, scales, 0, siz_icmp, iptr, outVx);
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
      if (comb.stage_kind >= 0 &&
          (comb.source_mask[iptr] & 3) == 0) {
        rk_combine_elem_wave<UseFP16>(comb, scales, 1, siz_icmp, iptr, outVz);
      }
    }
  }
}

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void run_vlow(
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* xi_x_raw, const float* xi_z_raw,
    const float* zt_x_raw, const float* zt_z_raw,
    const float* rho_raw, const float* md_a_raw, const float* md_b_raw,
    const float* md_c_raw, const float* md_d_raw, const float* md_e_raw,
    const float* md_f_raw,
    const fd_stage_ops_t& fd_ops, const rk_combine_t& comb,
    float* w_cur_d, float* w_rhs_d, float* vecVx2Vz,
    const float* scales) {
  constexpr bool acoustic = Policy<MEDIUM>::acoustic;
  auto Vx = wave_cview<UseFP16>(w_cur_d, 0, siz_icmp, scales);
  auto Vz = wave_cview<UseFP16>(w_cur_d, 1, siz_icmp, scales);
  auto hTxx = wave_view<UseFP16>(w_rhs_d, 2, siz_icmp, scales);
  auto xi_x = make_cview<UseFP16>(xi_x_raw, scales_metric(scales, 0));
  auto xi_z = make_cview<UseFP16>(xi_z_raw, scales_metric(scales, 1));
  auto zt_x = make_cview<UseFP16>(zt_x_raw, scales_metric(scales, 2));
  auto zt_z = make_cview<UseFP16>(zt_z_raw, scales_metric(scales, 3));
  MedView<MEDIUM, UseFP16> med(rho_raw, md_a_raw, md_b_raw, md_c_raw,
                          md_d_raw, md_e_raw, md_f_raw, scales);
  auto hTzz = wave_view<UseFP16>(w_rhs_d, 3, siz_icmp, scales);
  auto hTxz = wave_view<UseFP16>(w_rhs_d, 4, siz_icmp, scales);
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
      xix = xi_x[iptr];
      xiz = xi_z[iptr];
      ztx = zt_x[iptr];
      ztz = zt_z[iptr];
      MedVals mv;
      Policy<MEDIUM>::load_medium(med.rho, med.a, med.b, med.c,
                                  med.d, med.e, med.f, iptr, mv);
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
        if (comb.stage_kind >= 0 &&
          (comb.source_mask[iptr] & 3) == 0) {
          rk_combine_elem_wave<UseFP16>(comb, scales, 2, siz_icmp, iptr, outTxx);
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
        if (comb.stage_kind >= 0 &&
          (comb.source_mask[iptr] & 3) == 0) {
          rk_combine_elem_wave<UseFP16>(comb, scales, 2, siz_icmp, iptr, hxx);
          rk_combine_elem_wave<UseFP16>(comb, scales, 3, siz_icmp, iptr, hzz);
          rk_combine_elem_wave<UseFP16>(comb, scales, 4, siz_icmp, iptr, hxz);
        }
      }
    }
  }
}

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void run_source(
    size_t siz_icmp, const float* jac3d_raw, const float* rho_raw,
    float* w_rhs_d,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fz,
    const float* src_Mxx, const float* src_Mzz, const float* src_Mxz,
    size_t source_thread, const float* scales) {
  constexpr bool acoustic = Policy<MEDIUM>::acoustic;
  auto hVx = wave_view<UseFP16>(w_rhs_d, 0, siz_icmp, scales);
  auto hVz = wave_view<UseFP16>(w_rhs_d, 1, siz_icmp, scales);
  auto hTxx = wave_view<UseFP16>(w_rhs_d, 2, siz_icmp, scales);
  auto hTzz = wave_view<UseFP16>(w_rhs_d, 3, siz_icmp, scales);
  auto hTxz = wave_view<UseFP16>(w_rhs_d, 4, siz_icmp, scales);
  auto jac3d = make_cview<UseFP16>(jac3d_raw, scales_metric(scales, 4));
  auto slw3d = make_cview<UseFP16>(rho_raw, scales_medium(
      scales, med_scale_slot<MEDIUM>(0)));
  int max_ext = src_max_ext;
  float fx, fz;
  float Mxx, Mzz, Mxz;
  int it = src_it;
  int istage = src_istage;
  size_t ix = source_thread;
  if (ix < static_cast<size_t>(src_total_number)) {
    int it_start = src_it_begin[ix];
    int it_end = src_it_end[ix];
    if (it >= it_start && it <= it_end) {
      const int* ptr_ext_indx = src_ext_indx + ix * max_ext;
      const float* ptr_ext_coef = src_ext_coef + ix * max_ext;
      int it_to_it_start = it - it_start;
      int iptr_cur_stage = ix * src_max_nt * src_max_stage
                         + it_to_it_start * src_max_stage
                         + istage;
      if (src_force_actived == 1) {
        fx = src_Fx[iptr_cur_stage];
        fz = src_Fz[iptr_cur_stage];
      }
      if (src_moment_actived == 1) {
        Mxx = src_Mxx[iptr_cur_stage];
        if constexpr (acoustic) {
          Mzz = 0.0f;
          Mxz = 0.0f;
        } else {
          Mzz = src_Mzz[iptr_cur_stage];
          Mxz = src_Mxz[iptr_cur_stage];
        }
      }
      for (int i_ext = 0; i_ext < src_ext_num[ix]; i_ext++) {
        int iptr = ptr_ext_indx[i_ext];
        float coef = ptr_ext_coef[i_ext];
        if (src_force_actived == 1) {
          float V = coef * slw3d[iptr] / jac3d[iptr];
          scaled_atomic_add<UseFP16>(hVx, iptr, fx * V);
          scaled_atomic_add<UseFP16>(hVz, iptr, fz * V);
        }
        if (src_moment_actived == 1) {
          float rjac = coef / jac3d[iptr];
          scaled_atomic_add<UseFP16>(hTxx, iptr, -Mxx * rjac);
          if constexpr (!acoustic) {
            scaled_atomic_add<UseFP16>(hTzz, iptr, -Mzz * rjac);
            scaled_atomic_add<UseFP16>(hTxz, iptr, -Mxz * rjac);
          }
        }
      }
    }
  }
}

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void boundary_post_body(
    float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* xi_x, const float* xi_z,
    const float* zt_x, const float* zt_z,
    const float* jac3d,
    const float* rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    float* vecVx2Vz, int top_free, int free_blocks,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fz,
    const float* src_Mxx, const float* src_Mzz,
    const float* src_Mxz, const float* scales) {
  if (blockIdx.x < static_cast<unsigned int>(free_blocks)) {
    if (!top_free) return;
    if constexpr (!Policy<MEDIUM>::acoustic) {
      run_timg_elastic<MEDIUM, UseFP16>(
          siz_icmp, siz_iz, ni1, ni, nk2,
          xi_x, xi_z, zt_x, zt_z, jac3d, rho, fd_ops, comb,
          w_cur_d, w_rhs_d, scales);
    }
    run_vlow<MEDIUM, UseFP16>(
        siz_icmp, siz_iz, ni1, ni, nk2,
        xi_x, xi_z, zt_x, zt_z,
        rho, md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, w_cur_d, w_rhs_d, vecVx2Vz, scales);
  } else {
    size_t source_thread =
        (static_cast<size_t>(blockIdx.x) - free_blocks) * blockDim.x +
        threadIdx.x;
    run_source<MEDIUM, UseFP16>(
        siz_icmp, jac3d, rho, w_rhs_d,
        src_total_number, src_max_nt, src_max_stage, src_max_ext,
        src_it, src_istage, src_force_actived, src_moment_actived,
        src_it_begin, src_it_end, src_ext_num, src_ext_indx,
        src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
        source_thread, scales);
  }
}

template <int MEDIUM>
__global__ void __launch_bounds__(64) boundary_post_kernel(
    float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* xi_x, const float* xi_z,
    const float* zt_x, const float* zt_z,
    const float* jac3d,
    const float* rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    float* vecVx2Vz, int top_free, int free_blocks,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fz,
    const float* src_Mxx, const float* src_Mzz,
    const float* src_Mxz, int quantized, const float* scales) {
  if (quantized) {
    boundary_post_body<MEDIUM, true>(
        w_cur_d, w_rhs_d, siz_icmp, siz_iz, ni1, ni, nk2,
        xi_x, xi_z, zt_x, zt_z, jac3d,
        rho, md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, vecVx2Vz, top_free, free_blocks,
        src_total_number, src_max_nt, src_max_stage, src_max_ext,
        src_it, src_istage, src_force_actived, src_moment_actived,
        src_it_begin, src_it_end, src_ext_num, src_ext_indx,
        src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
        scales);
  } else {
    boundary_post_body<MEDIUM, false>(
        w_cur_d, w_rhs_d, siz_icmp, siz_iz, ni1, ni, nk2,
        xi_x, xi_z, zt_x, zt_z, jac3d,
        rho, md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, vecVx2Vz, top_free, free_blocks,
        src_total_number, src_max_nt, src_max_stage, src_max_ext,
        src_it, src_istage, src_force_actived, src_moment_actived,
        src_it_begin, src_it_end, src_ext_num, src_ext_indx,
        src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
        scales);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void boundary_acoustic_timg_body(
    float* w_cur_d, size_t siz_icmp,
    int ni1, int ni, int nk2, int nz, size_t siz_iz,
    const float* scales) {
  auto P = wave_view<UseFP16>(w_cur_d, 2, siz_icmp, scales);
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = nk2; k < nz; k++) {
    if (ix < static_cast<size_t>(ni)) {
      size_t iptr = (ix + ni1) + k * siz_iz;
      if (k == nk2) {
        P[iptr] = 0.0f;
      }
      int k_phy = nk2 - (k - nk2);
      size_t iptr_phy = (ix + ni1) + k_phy * siz_iz;
      P[iptr] = -static_cast<float>(P[iptr_phy]);
    }
  }
}

__global__ void __launch_bounds__(64) boundary_acoustic_timg_kernel(
    float* w_cur_d, size_t siz_icmp,
    int ni1, int ni, int nk2, int nz, size_t siz_iz,
    int quantized, const float* scales) {
  if (quantized) {
    boundary_acoustic_timg_body<true>(
        w_cur_d, siz_icmp, ni1, ni, nk2, nz, siz_iz, scales);
  } else {
    boundary_acoustic_timg_body<false>(
        w_cur_d, siz_icmp, ni1, ni, nk2, nz, siz_iz, scales);
  }
}

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void apply_pml_face_point(
    const PmlFaceDesc& fd, size_t ix, size_t iz,
    float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz,
    const float* xi_x_raw, const float* xi_z_raw,
    const float* zt_x_raw, const float* zt_z_raw,
    const float* rho_raw, const float* md_a_raw,
    const float* md_b_raw, const float* md_c_raw,
    const float* md_d_raw, const float* md_e_raw,
    const float* md_f_raw,
    const fd_stage_ops_t& fd_ops, const rk_combine_t& comb,
    float* vecVx2Vz, int top_free, int nk2,
    const float* scales) {
  constexpr bool acoustic = Policy<MEDIUM>::acoustic;
  auto xi_x = make_cview<UseFP16>(xi_x_raw, scales_metric(scales, 0));
  auto xi_z = make_cview<UseFP16>(xi_z_raw, scales_metric(scales, 1));
  auto zt_x = make_cview<UseFP16>(zt_x_raw, scales_metric(scales, 2));
  auto zt_z = make_cview<UseFP16>(zt_z_raw, scales_metric(scales, 3));
  MedView<MEDIUM, UseFP16> med(rho_raw, md_a_raw, md_b_raw, md_c_raw,
                          md_d_raw, md_e_raw, md_f_raw, scales);
  auto Vx = wave_cview<UseFP16>(w_cur_d, 0, siz_icmp, scales);
  auto Vz = wave_cview<UseFP16>(w_cur_d, 1, siz_icmp, scales);
  auto Txx = wave_cview<UseFP16>(w_cur_d, 2, siz_icmp, scales);
  auto Tzz = wave_cview<UseFP16>(w_cur_d, 3, siz_icmp, scales);
  auto Txz = wave_cview<UseFP16>(w_cur_d, 4, siz_icmp, scales);
  auto hVx = wave_view<UseFP16>(w_rhs_d, 0, siz_icmp, scales);
  auto hVz = wave_view<UseFP16>(w_rhs_d, 1, siz_icmp, scales);
  auto hTxx = wave_view<UseFP16>(w_rhs_d, 2, siz_icmp, scales);
  auto hTzz = wave_view<UseFP16>(w_rhs_d, 3, siz_icmp, scales);
  auto hTxz = wave_view<UseFP16>(w_rhs_d, 4, siz_icmp, scales);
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
    Policy<MEDIUM>::load_medium(med.rho, med.a, med.b, med.c, med.d, med.e, med.f, iptr, mv);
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
    Policy<MEDIUM>::load_medium(med.rho, med.a, med.b, med.c, med.d, med.e, med.f, iptr, mv);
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

  if (comb.stage_kind >= 0) {
    size_t aux_off = fd.layer_offset - comb.aux_base_offset;
    const float* pre_aux = comb.aux_pre + aux_off;
    float* tmp_aux = comb.aux_tmp + aux_off;
    float* end_aux = comb.aux_end + aux_off;
    float* next_aux = nullptr;
    if (comb.write_next) {
      next_aux = comb.aux_rhs + aux_off;
    }
    rk_combine_elem(comb, pre_aux + fd.Vx_pos, tmp_aux + fd.Vx_pos,
                    end_aux + fd.Vx_pos,
                    next_aux ? next_aux + fd.Vx_pos : nullptr,
                    iptr_a, pml_hVx[iptr_a]);
    rk_combine_elem(comb, pre_aux + fd.Vz_pos, tmp_aux + fd.Vz_pos,
                    end_aux + fd.Vz_pos,
                    next_aux ? next_aux + fd.Vz_pos : nullptr,
                    iptr_a, pml_hVz[iptr_a]);
    rk_combine_elem(comb, pre_aux + fd.Txx_pos, tmp_aux + fd.Txx_pos,
                    end_aux + fd.Txx_pos,
                    next_aux ? next_aux + fd.Txx_pos : nullptr,
                    iptr_a, pml_hTxx[iptr_a]);
    if constexpr (!acoustic) {
      rk_combine_elem(comb, pre_aux + fd.Tzz_pos, tmp_aux + fd.Tzz_pos,
                      end_aux + fd.Tzz_pos,
                      next_aux ? next_aux + fd.Tzz_pos : nullptr,
                      iptr_a, pml_hTzz[iptr_a]);
      rk_combine_elem(comb, pre_aux + fd.Txz_pos, tmp_aux + fd.Txz_pos,
                      end_aux + fd.Txz_pos,
                      next_aux ? next_aux + fd.Txz_pos : nullptr,
                      iptr_a, pml_hTxz[iptr_a]);
    }
  }
}

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void boundary_pml_body(
    float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz,
    const float* xi_x, const float* xi_z,
    const float* zt_x, const float* zt_z,
    const float* rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    PmlLaunchDesc pml, float* vecVx2Vz, int top_free, int nk2,
    const float* scales) {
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
  for (int g = 0; g < f; ++g) {
    const PmlFaceDesc& e = pml.faces[g];
    if (ai >= e.abs_ni1 && ai <= e.abs_ni2 &&
        ak >= e.abs_nk1 && ak <= e.abs_nk2) {
      return;
    }
  }
  for (int g = 0; g < pml.nfaces; ++g) {
    const PmlFaceDesc& e = pml.faces[g];
    if (ai >= e.abs_ni1 && ai <= e.abs_ni2 &&
        ak >= e.abs_nk1 && ak <= e.abs_nk2) {
      size_t lx = static_cast<size_t>(ai - e.abs_ni1);
      size_t lz = static_cast<size_t>(ak - e.abs_nk1);
      apply_pml_face_point<MEDIUM, UseFP16>(
          e, lx, lz, w_cur_d, w_rhs_d, siz_icmp, siz_iz,
          xi_x, xi_z, zt_x, zt_z,
          rho, md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb, vecVx2Vz, top_free, nk2, scales);
    }
  }
  if (comb.stage_kind >= 0) {
    size_t iptr = static_cast<size_t>(ai) +
                  static_cast<size_t>(ak) * siz_iz;
    if ((comb.source_mask[iptr] & 1) == 0) {
      auto hVx = wave_cview<UseFP16>(w_rhs_d, 0, siz_icmp, scales);
      auto hVz = wave_cview<UseFP16>(w_rhs_d, 1, siz_icmp, scales);
      auto hTxx = wave_cview<UseFP16>(w_rhs_d, 2, siz_icmp, scales);
      rk_combine_elem_wave<UseFP16>(comb, scales, 0, siz_icmp, iptr,
                               static_cast<float>(hVx[iptr]));
      rk_combine_elem_wave<UseFP16>(comb, scales, 1, siz_icmp, iptr,
                               static_cast<float>(hVz[iptr]));
      rk_combine_elem_wave<UseFP16>(comb, scales, 2, siz_icmp, iptr,
                               static_cast<float>(hTxx[iptr]));
      if constexpr (!Policy<MEDIUM>::acoustic) {
        auto hTzz = wave_cview<UseFP16>(w_rhs_d, 3, siz_icmp, scales);
        auto hTxz = wave_cview<UseFP16>(w_rhs_d, 4, siz_icmp, scales);
        rk_combine_elem_wave<UseFP16>(comb, scales, 3, siz_icmp, iptr,
                                 static_cast<float>(hTzz[iptr]));
        rk_combine_elem_wave<UseFP16>(comb, scales, 4, siz_icmp, iptr,
                                 static_cast<float>(hTxz[iptr]));
      }
    }
  }
}

template <int MEDIUM>
__global__ void __launch_bounds__(256) boundary_pml_kernel(
    float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz,
    const float* xi_x, const float* xi_z,
    const float* zt_x, const float* zt_z,
    const float* rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    PmlLaunchDesc pml, float* vecVx2Vz, int top_free, int nk2,
    int quantized, const float* scales) {
  if (quantized) {
    boundary_pml_body<MEDIUM, true>(
        w_cur_d, w_rhs_d, siz_icmp, siz_iz,
        xi_x, xi_z, zt_x, zt_z, rho,
        md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, pml, vecVx2Vz, top_free, nk2, scales);
  } else {
    boundary_pml_body<MEDIUM, false>(
        w_cur_d, w_rhs_d, siz_icmp, siz_iz,
        xi_x, xi_z, zt_x, zt_z, rho,
        md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, pml, vecVx2Vz, top_free, nk2, scales);
  }
}

template <int MEDIUM, bool UseFP16>
__device__ __forceinline__ void boundary_source_combine_body(
    float* w_rhs_d, size_t siz_icmp, rk_combine_t comb,
    const float* scales) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= comb.source_combine_count) return;
  size_t iptr = static_cast<size_t>(comb.source_combine_index[idx]);
  auto hVx = wave_cview<UseFP16>(w_rhs_d, 0, siz_icmp, scales);
  auto hVz = wave_cview<UseFP16>(w_rhs_d, 1, siz_icmp, scales);
  auto hTxx = wave_cview<UseFP16>(w_rhs_d, 2, siz_icmp, scales);
  rk_combine_elem_wave<UseFP16>(comb, scales, 0, siz_icmp, iptr,
                           static_cast<float>(hVx[iptr]));
  rk_combine_elem_wave<UseFP16>(comb, scales, 1, siz_icmp, iptr,
                           static_cast<float>(hVz[iptr]));
  rk_combine_elem_wave<UseFP16>(comb, scales, 2, siz_icmp, iptr,
                           static_cast<float>(hTxx[iptr]));
  if constexpr (!Policy<MEDIUM>::acoustic) {
    auto hTzz = wave_cview<UseFP16>(w_rhs_d, 3, siz_icmp, scales);
    auto hTxz = wave_cview<UseFP16>(w_rhs_d, 4, siz_icmp, scales);
    rk_combine_elem_wave<UseFP16>(comb, scales, 3, siz_icmp, iptr,
                             static_cast<float>(hTzz[iptr]));
    rk_combine_elem_wave<UseFP16>(comb, scales, 4, siz_icmp, iptr,
                             static_cast<float>(hTxz[iptr]));
  }
}

template <int MEDIUM>
__global__ void __launch_bounds__(256) boundary_source_combine_kernel(
    float* w_rhs_d, size_t siz_icmp, rk_combine_t comb,
    int quantized, const float* scales) {
  if (quantized) {
    boundary_source_combine_body<MEDIUM, true>(
        w_rhs_d, siz_icmp, comb, scales);
  } else {
    boundary_source_combine_body<MEDIUM, false>(
        w_rhs_d, siz_icmp, comb, scales);
  }
}

template <int MEDIUM>
void launch_pre_inner(float* w_cur_d, size_t siz_icmp,
                      int ni1, int ni, int nk2, int nz, size_t siz_iz,
                      int top_free, int quantized, const float* scales) {
  if constexpr (Policy<MEDIUM>::acoustic) {
    if (!top_free) return;
    dim3 block(64);
    dim3 grid;
    grid.x = (ni + block.x - 1) / block.x;
    boundary_acoustic_timg_kernel<<<grid, block>>>(
        w_cur_d, siz_icmp, ni1, ni, nk2, nz, siz_iz,
        quantized, scales);
  }
}

template <int MEDIUM>
void launch_post_inner(
    float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz, int ncmp,
    int ni1, int ni, int nk1, int nk2, int nx, int nz,
    const float* xi_x, const float* xi_z,
    const float* zt_x, const float* zt_z,
    const float* jac3d,
    const float* md_rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free,
    float* vecVx2Vz, PmlLaunchDesc pml,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fz, const float* src_Mxx,
    const float* src_Mzz, const float* src_Mxz,
    int quantized, const float* scales) {
  (void)ncmp;
  (void)nk1;
  (void)nx;
  (void)nz;
  dim3 block(64);
  int free_blocks = 0;
  if (top_free) {
    free_blocks = (ni + block.x - 1) / block.x;
  }
  int src_blocks = 0;
  if (src_total_number > 0) {
    src_blocks = (src_total_number + block.x - 1) / block.x;
  }
  if (free_blocks + src_blocks > 0) {
    dim3 grid(free_blocks + src_blocks);
    boundary_post_kernel<MEDIUM><<<grid, block>>>(
        w_cur_d, w_rhs_d, siz_icmp, siz_iz, ni1, ni, nk2,
        xi_x, xi_z, zt_x, zt_z, jac3d,
        md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, vecVx2Vz, top_free, free_blocks,
        src_total_number, src_max_nt, src_max_stage, src_max_ext,
        src_it, src_istage, src_force_actived, src_moment_actived,
        src_it_begin, src_it_end, src_ext_num, src_ext_indx,
        src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
        quantized, scales);
  }

  if (pml.total_blocks > 0) {
    dim3 pblock(16, 16);
    dim3 pgrid(pml.total_blocks);
    boundary_pml_kernel<MEDIUM><<<pgrid, pblock>>>(
        w_cur_d, w_rhs_d, siz_icmp, siz_iz,
        xi_x, xi_z, zt_x, zt_z,
        md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
        fd_ops, comb, pml, vecVx2Vz, top_free, nk2,
        quantized, scales);
  }

  if (comb.stage_kind >= 0 &&
      comb.source_combine_count > 0 &&
      comb.source_combine_index != nullptr) {
    dim3 sblock(256);
    int n = comb.source_combine_count;
    dim3 sgrid((n + sblock.x - 1) / sblock.x);
    boundary_source_combine_kernel<MEDIUM><<<sgrid, sblock>>>(
        w_rhs_d, siz_icmp, comb, quantized, scales);
  }
}

} // namespace

void sv_curv_col_boundary_pre_inner(
    int medium_type, float* w_cur_d, size_t siz_icmp,
    int ni1, int ni, int nk2, int nz, size_t siz_iz, int top_free,
    int quantized, const float* scales) {
  switch (medium_type) {
    case CONST_MEDIUM_ACOUSTIC_ISO:
      launch_pre_inner<CONST_MEDIUM_ACOUSTIC_ISO>(
          w_cur_d, siz_icmp, ni1, ni, nk2, nz, siz_iz, top_free,
          quantized, scales);
      break;
    default:
      break;
  }
}

void sv_curv_col_boundary_post_inner(
    int medium_type, float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz, int ncmp,
    int ni1, int ni, int nk1, int nk2, int nx, int nz,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* jac3d,
    const float* md_rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free,
    float* vecVx2Vz, PmlLaunchDesc pml,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fz, const float* src_Mxx,
    const float* src_Mzz, const float* src_Mxz,
    int quantized, const float* scales) {
  switch (medium_type) {
    case CONST_MEDIUM_ACOUSTIC_ISO:
      launch_post_inner<CONST_MEDIUM_ACOUSTIC_ISO>(
          w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          ni1, ni, nk1, nk2, nx, nz,
          xi_x, xi_z, zeta_x, zeta_z, jac3d,
          md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb, top_free, vecVx2Vz, pml,
          src_total_number, src_max_nt, src_max_stage, src_max_ext,
          src_it, src_istage, src_force_actived, src_moment_actived,
          src_it_begin, src_it_end, src_ext_num, src_ext_indx,
          src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
          quantized, scales);
      break;
    case CONST_MEDIUM_ELASTIC_ISO:
      launch_post_inner<CONST_MEDIUM_ELASTIC_ISO>(
          w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          ni1, ni, nk1, nk2, nx, nz,
          xi_x, xi_z, zeta_x, zeta_z, jac3d,
          md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb, top_free, vecVx2Vz, pml,
          src_total_number, src_max_nt, src_max_stage, src_max_ext,
          src_it, src_istage, src_force_actived, src_moment_actived,
          src_it_begin, src_it_end, src_ext_num, src_ext_indx,
          src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
          quantized, scales);
      break;
    case CONST_MEDIUM_VISCOELASTIC_ISO:
      launch_post_inner<CONST_MEDIUM_VISCOELASTIC_ISO>(
          w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          ni1, ni, nk1, nk2, nx, nz,
          xi_x, xi_z, zeta_x, zeta_z, jac3d,
          md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb, top_free, vecVx2Vz, pml,
          src_total_number, src_max_nt, src_max_stage, src_max_ext,
          src_it, src_istage, src_force_actived, src_moment_actived,
          src_it_begin, src_it_end, src_ext_num, src_ext_indx,
          src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
          quantized, scales);
      break;
    case CONST_MEDIUM_ELASTIC_VTI:
      launch_post_inner<CONST_MEDIUM_ELASTIC_VTI>(
          w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          ni1, ni, nk1, nk2, nx, nz,
          xi_x, xi_z, zeta_x, zeta_z, jac3d,
          md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb, top_free, vecVx2Vz, pml,
          src_total_number, src_max_nt, src_max_stage, src_max_ext,
          src_it, src_istage, src_force_actived, src_moment_actived,
          src_it_begin, src_it_end, src_ext_num, src_ext_indx,
          src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
          quantized, scales);
      break;
    case CONST_MEDIUM_ELASTIC_ANISO:
      launch_post_inner<CONST_MEDIUM_ELASTIC_ANISO>(
          w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          ni1, ni, nk1, nk2, nx, nz,
          xi_x, xi_z, zeta_x, zeta_z, jac3d,
          md_rho, md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb, top_free, vecVx2Vz, pml,
          src_total_number, src_max_nt, src_max_stage, src_max_ext,
          src_it, src_istage, src_force_actived, src_moment_actived,
          src_it_begin, src_it_end, src_ext_num, src_ext_indx,
          src_ext_coef, src_Fx, src_Fz, src_Mxx, src_Mzz, src_Mxz,
          quantized, scales);
      break;
    default:
      break;
  }
}
