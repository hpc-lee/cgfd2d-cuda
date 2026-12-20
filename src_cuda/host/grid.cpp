#include "grid.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace cgfd2d {

namespace {

inline void cross_product(const float* a, const float* b, float* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}

inline float dot_product(const float* a, const float* b) {
  float result = 0.0f;
  for (int i = 0; i < 3; i++) result += a[i] * b[i];
  return result;
}

inline int isPoint2InQuad(float px, float py, const float* vertx,
                          const float* verty) {
  float vx[4] = {vertx[0], vertx[1], vertx[3], vertx[2]};
  float vy[4] = {verty[0], verty[1], verty[3], verty[2]};
  float cross[4];
  float sum1 = 0.0f;
  float sum2 = 0.0f;
  for (int i = 0; i < 4; i++) {
    float vecte_x = (i == 3) ? (vx[0] - vx[3]) : (vx[i + 1] - vx[i]);
    float vecte_y = (i == 3) ? (vy[0] - vy[3]) : (vy[i + 1] - vy[i]);
    float vectp_x = px - vx[i];
    float vectp_y = py - vy[i];
    cross[i] = vecte_x * vectp_y - vecte_y * vectp_x;
    sum1 += cross[i];
    sum2 = static_cast<float>(static_cast<double>(sum2) + std::fabs(static_cast<double>(cross[i])));
  }
  if (std::fabs(static_cast<double>(sum1)) - static_cast<double>(sum2) >
      1e-6) {
    return 0;
  }
  return 1;
}

inline void coord2index_sample(float sx, float sz, const float* points_x,
                               const float* points_z, const float* points_i,
                               const float* points_k, int nx_sample,
                               int nz_sample, float& si_curv,
                               float& sk_curv) {
  float Lx[2], Lz[2];

  float min_dist = sqrtf((sx - points_x[0]) * (sx - points_x[0]) +
                           (sz - points_z[0]) * (sz - points_z[0]));
  int min_dist_i = 0;
  int min_dist_k = 0;

  for (int n3 = 0; n3 < nz_sample + 1; n3++) {
    Lz[1] = static_cast<float>(n3) / static_cast<float>(nz_sample);
    Lz[0] = 1.0f - Lz[1];
    for (int n1 = 0; n1 < nx_sample + 1; n1++) {
      Lx[1] = static_cast<float>(n1) / static_cast<float>(nx_sample);
      Lx[0] = 1.0f - Lx[1];

      float x_pt = 0.0f;
      float z_pt = 0.0f;
      for (int kk = 0; kk < 2; kk++) {
        for (int ii = 0; ii < 2; ii++) {
          int iptr_cube = ii + kk * 2;
          x_pt += Lx[ii] * Lz[kk] * points_x[iptr_cube];
          z_pt += Lx[ii] * Lz[kk] * points_z[iptr_cube];
        }
      }

      float DistInt = sqrtf((sx - x_pt) * (sx - x_pt) +
                              (sz - z_pt) * (sz - z_pt));
      if (min_dist > DistInt) {
        min_dist = DistInt;
        min_dist_i = n1;
        min_dist_k = n3;
      }
    }
  }

  si_curv = points_i[0] + static_cast<float>(min_dist_i) /
                             static_cast<float>(nx_sample);
  sk_curv = points_k[0] + static_cast<float>(min_dist_k) /
                             static_cast<float>(nz_sample);
}

inline float linear_interp_1d(float ix, const float* x, const float* z) {
  float iz;
  iz = (ix - x[1]) / (x[0] - x[1]) * z[0] +
       (ix - x[0]) / (x[1] - x[0]) * z[1];
  return iz;
}

} // namespace

Grid::Grid(int ni_, int nk_) : ni(ni_), nk(nk_) {
  nx = ni + 2 * fdx_nghosts;
  nz = nk + 2 * fdz_nghosts;
  ni1 = fdx_nghosts;
  ni2 = ni1 + ni - 1;
  nk1 = fdz_nghosts;
  nk2 = nk1 + nk - 1;
  npoint_ghosts = fdz_nghosts;
  siz_iz = static_cast<size_t>(nx);
  siz_icmp = static_cast<size_t>(nx) * static_cast<size_t>(nz);

  x2d.assign(siz_icmp, 0.0f);
  z2d.assign(siz_icmp, 0.0f);
}

void Grid::geometric_symmetry(std::vector<float>& v) const {
  auto at = [&](int i, int k) -> float& {
    return v[static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz];
  };
  // x1
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < ni1; i++) {
      at(i, k) = 2.0f * at(ni1, k) - at(2 * ni1 - i, k);
    }
  }
  // x2
  for (int k = 0; k < nz; k++) {
    for (int i = ni2 + 1; i < nx; i++) {
      at(i, k) = 2.0f * at(ni2, k) - at(2 * ni2 - i, k);
    }
  }
  // z1
  for (int k = 0; k < nk1; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = 2.0f * at(i, nk1) - at(i, 2 * nk1 - k);
    }
  }
  // z2
  for (int k = nk2 + 1; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = 2.0f * at(i, nk2) - at(i, 2 * nk2 - k);
    }
  }
}

void Grid::mirror_symmetry(std::vector<float>& v) const {
  auto at = [&](int i, int k) -> float& {
    return v[static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz];
  };
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < ni1; i++) {
      at(i, k) = at(2 * ni1 - i, k);
    }
  }
  for (int k = 0; k < nz; k++) {
    for (int i = ni2 + 1; i < nx; i++) {
      at(i, k) = at(2 * ni2 - i, k);
    }
  }
  for (int k = 0; k < nk1; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = at(i, 2 * nk1 - k);
    }
  }
  for (int k = nk2 + 1; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = at(i, 2 * nk2 - k);
    }
  }
}

void Grid::generate_cartesian(float dx, float dz, float x0_glob,
                              float z0_glob) {
  float x0 = x0_glob + (0 - fdx_nghosts) * dx;
  float z0 = z0_glob + (0 - fdz_nghosts) * dz;
  size_t iptr = 0;
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      x2d[iptr] = x0 + i * dx;
      z2d[iptr] = z0 + k * dz;
      iptr++;
    }
  }
}

void Grid::import_coords(const float* x_phys, const float* z_phys) {
  for (int k = nk1; k <= nk2; k++) {
    for (int i = ni1; i <= ni2; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      size_t iptr1 = static_cast<size_t>(i - 3) +
                     static_cast<size_t>(ni) * static_cast<size_t>(k - 3);
      x2d[iptr] = x_phys[iptr1];
      z2d[iptr] = z_phys[iptr1];
    }
  }
  geometric_symmetry(x2d);
  geometric_symmetry(z2d);
}

void Grid::set_minmax() {
  float xmin_l = x2d[0], xmax_l = x2d[0];
  float zmin_l = z2d[0], zmax_l = z2d[0];
  for (size_t i = 0; i < siz_icmp; i++) {
    xmin_l = xmin_l < x2d[i] ? xmin_l : x2d[i];
    xmax_l = xmax_l > x2d[i] ? xmax_l : x2d[i];
    zmin_l = zmin_l < z2d[i] ? zmin_l : z2d[i];
    zmax_l = zmax_l > z2d[i] ? zmax_l : z2d[i];
  }
  xmin = xmin_l;
  xmax = xmax_l;
  zmin = zmin_l;
  zmax = zmax_l;
}

void Grid::calc_metric(const FdScheme& fd) {
  jac.assign(siz_icmp, 0.0f);
  xi_x.assign(siz_icmp, 0.0f);
  xi_z.assign(siz_icmp, 0.0f);
  zeta_x.assign(siz_icmp, 0.0f);
  zeta_z.assign(siz_icmp, 0.0f);

  const int fd_len = fd.fdc_len;
  float lfd_coef[7];
  int lfdx_shift[7];
  int lfdz_shift[7];
  for (int k = 0; k < fd_len; k++) {
    lfd_coef[k] = fd.fdc_coef[k];
    lfdx_shift[k] = fd.fdc_indx[k];
    lfdz_shift[k] = static_cast<int>(
        static_cast<long>(fd.fdc_indx[k]) * static_cast<long>(siz_iz));
  }

  float vec1[3], vec2[3], vec3[3], vecg[3];

  for (int k = nk1; k <= nk2; k++) {
    for (int i = ni1; i <= ni2; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;

      float x_xi, x_zt, z_xi, z_zt;

      // Macro M_FD_SHIFT: first assignment then += for remaining.
      x_xi = lfd_coef[0] * x2d[static_cast<long>(iptr) + lfdx_shift[0]];
      z_xi = lfd_coef[0] * z2d[static_cast<long>(iptr) + lfdx_shift[0]];
      x_zt = lfd_coef[0] * x2d[static_cast<long>(iptr) + lfdz_shift[0]];
      z_zt = lfd_coef[0] * z2d[static_cast<long>(iptr) + lfdz_shift[0]];
      for (int n_fd = 1; n_fd < fd_len; n_fd++) {
        x_xi += lfd_coef[n_fd] *
                x2d[static_cast<long>(iptr) + lfdx_shift[n_fd]];
        z_xi += lfd_coef[n_fd] *
                z2d[static_cast<long>(iptr) + lfdx_shift[n_fd]];
        x_zt += lfd_coef[n_fd] *
                x2d[static_cast<long>(iptr) + lfdz_shift[n_fd]];
        z_zt += lfd_coef[n_fd] *
                z2d[static_cast<long>(iptr) + lfdz_shift[n_fd]];
      }

      vec1[0] = x_xi;
      vec1[1] = z_xi;
      vec1[2] = 0.0f;
      vec2[0] = x_zt;
      vec2[1] = z_zt;
      vec2[2] = 0.0f;
      vec3[0] = 0.0f;
      vec3[1] = 0.0f;
      vec3[2] = 1.0f;

      cross_product(vec1, vec2, vecg);
      float jac_l = dot_product(vecg, vecg);
      jac_l = static_cast<float>(std::sqrt(static_cast<double>(jac_l)));
      jac[iptr] = jac_l;

      cross_product(vec2, vec3, vecg);
      xi_x[iptr] = vecg[0] / jac_l;
      xi_z[iptr] = vecg[1] / jac_l;

      cross_product(vec3, vec1, vecg);
      zeta_x[iptr] = vecg[0] / jac_l;
      zeta_z[iptr] = vecg[1] / jac_l;
    }
  }

  mirror_symmetry(jac);
  mirror_symmetry(xi_x);
  mirror_symmetry(xi_z);
  mirror_symmetry(zeta_x);
  mirror_symmetry(zeta_z);
}

void Grid::import_metric(const float* jac_p, const float* xix_p,
                         const float* xiz_p, const float* ztx_p,
                         const float* ztz_p) {
  auto copy_in = [&](std::vector<float>& dst, const float* src) {
    dst.assign(siz_icmp, 0.0f);
    for (int k = nk1; k <= nk2; k++) {
      for (int i = ni1; i <= ni2; i++) {
        size_t iptr = static_cast<size_t>(i) +
                      static_cast<size_t>(k) * siz_iz;
        size_t iptr1 = static_cast<size_t>(i - 3) +
                       static_cast<size_t>(ni) * static_cast<size_t>(k - 3);
        dst[iptr] = src[iptr1];
      }
    }
    geometric_symmetry(dst);
  };
  copy_in(jac, jac_p);
  copy_in(xi_x, xix_p);
  copy_in(xi_z, xiz_p);
  copy_in(zeta_x, ztx_p);
  copy_in(zeta_z, ztz_p);
}

std::vector<float> Grid::export_physical(const std::vector<float>& v) const {
  std::vector<float> out(static_cast<size_t>(ni) * static_cast<size_t>(nk));
  for (int k = nk1; k <= nk2; k++) {
    for (int i = ni1; i <= ni2; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      size_t iptr1 = static_cast<size_t>(i - 3) +
                     static_cast<size_t>(ni) * static_cast<size_t>(k - 3);
      out[iptr1] = v[iptr];
    }
  }
  return out;
}

int Grid::coord_to_local_indx(float sx, float sz, int& si, int& sk,
                              float& sx_inc, float& sz_inc) const {
  if (sx < xmin || sx > xmax || sz < zmin || sz > zmax) {
    si = -1000;
    sk = -1000;
    sx_inc = 0.0f;
    sz_inc = 0.0f;
    return 0;
  }

  float min_dist = sqrtf((sx - x2d[0]) * (sx - x2d[0]) +
                         (sz - z2d[0]) * (sz - z2d[0]));
  int min_dist_i = 0;
  int min_dist_k = 0;

  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      float x = x2d[iptr];
      float z = z2d[iptr];
      float DistInt =
          sqrtf((sx - x) * (sx - x) + (sz - z) * (sz - z));
      if (min_dist > DistInt) {
        min_dist = DistInt;
        min_dist_i = i;
        min_dist_k = k;
      }
    }
  }

  if (min_dist_i < ni1 || min_dist_i > ni2 || min_dist_k < nk1 ||
      min_dist_k > nk2) {
    si = -1000;
    sk = -1000;
    sx_inc = 0.0f;
    sz_inc = 0.0f;
    return 0;
  }

  float points_x[4];
  float points_z[4];
  float points_i[4];
  float points_k[4];

  for (int kk = 0; kk < 2; kk++) {
    for (int ii = 0; ii < 2; ii++) {
      int cur_i = min_dist_i - 1 + ii;
      int cur_k = min_dist_k - 1 + kk;
      for (int n3 = 0; n3 < 2; n3++) {
        for (int n1 = 0; n1 < 2; n1++) {
          int iptr_cube = n1 + n3 * 2;
          size_t iptr = static_cast<size_t>(cur_i + n1) +
                        static_cast<size_t>(cur_k + n3) * siz_iz;
          points_x[iptr_cube] = x2d[iptr];
          points_z[iptr_cube] = z2d[iptr];
          points_i[iptr_cube] = static_cast<float>(cur_i + n1);
          points_k[iptr_cube] = static_cast<float>(cur_k + n3);
        }
      }
      if (isPoint2InQuad(sx, sz, points_x, points_z) == 1) {
        float si_curv, sk_curv;
        coord2index_sample(sx, sz, points_x, points_z, points_i, points_k,
                           100, 100, si_curv, sk_curv);
        si = min_dist_i;
        sk = min_dist_k;
        sx_inc = si_curv - min_dist_i;
        sz_inc = sk_curv - min_dist_k;
        return 1;
      }
    }
  }

  si = -1000;
  sk = -1000;
  sx_inc = 0.0f;
  sz_inc = 0.0f;
  return 1;
}

void Grid::depth_to_axis(float sx, float& sz) const {
  if (sx < xmin || sx > xmax) {
    return;
  }
  float points_x[2] = {0.0f, 0.0f};
  float points_z[2] = {0.0f, 0.0f};
  for (int i = ni1; i < ni2; i++) {
    size_t iptr = static_cast<size_t>(i) +
                  static_cast<size_t>(nk2) * siz_iz;
    float xmin_l = x2d[iptr];
    float xmax_l = x2d[iptr + 1];
    if (sx >= xmin_l && sx < xmax_l) {
      for (int n1 = 0; n1 < 2; n1++) {
        size_t iptr_pt = static_cast<size_t>(i + n1) +
                         static_cast<size_t>(nk2) * siz_iz;
        points_x[n1] = x2d[iptr_pt];
        points_z[n1] = z2d[iptr_pt];
      }
    }
  }
  float ztopo = linear_interp_1d(sx, points_x, points_z);
  sz = ztopo - sz;
}

} // namespace cgfd2d
