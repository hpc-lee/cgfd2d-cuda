#pragma once

#include <cstddef>
#include <vector>

#include "constants.hpp"
#include "fd_operators.hpp"

namespace cgfd2d {

struct Grid {
  int ni = 0, nk = 0;
  int nx = 0, nz = 0;
  int ni1 = 3, ni2 = 0;
  int nk1 = 3, nk2 = 0;
  int fdx_nghosts = 3;
  int fdz_nghosts = 3;
  int npoint_ghosts = 3;

  size_t siz_iz = 0;
  size_t siz_icmp = 0;

  // Coordinates including ghost points, flat index i + k * siz_iz.
  std::vector<float> x2d;
  std::vector<float> z2d;

  // Metric arrays including ghost points.
  std::vector<float> jac;
  std::vector<float> xi_x;
  std::vector<float> xi_z;
  std::vector<float> zeta_x;
  std::vector<float> zeta_z;

  float xmin = 0.0f, xmax = 0.0f;
  float zmin = 0.0f, zmax = 0.0f;

  Grid(int ni_, int nk_);

  void generate_cartesian(float dx, float dz, float x0, float z0);
  // physical arrays are (nk, ni) row-major, i fastest
  void import_coords(const float* x_phys, const float* z_phys);
  void set_minmax();
  void calc_metric(const FdScheme& fd);
  void import_metric(const float* jac_p, const float* xix_p, const float* xiz_p,
                     const float* ztx_p, const float* ztz_p);

  // Geometric symmetry for a single component over the full grid.
  void geometric_symmetry(std::vector<float>& v) const;
  // Mirror symmetry for a single component over the full grid.
  void mirror_symmetry(std::vector<float>& v) const;

  // Export physical interior (nk * ni) flat arrays.
  std::vector<float> export_physical(const std::vector<float>& v) const;
  std::vector<float> export_coord_x() const { return export_physical(x2d); }
  std::vector<float> export_coord_z() const { return export_physical(z2d); }
  std::vector<float> export_metric_jac() const { return export_physical(jac); }
  std::vector<float> export_metric_xi_x() const { return export_physical(xi_x); }
  std::vector<float> export_metric_xi_z() const { return export_physical(xi_z); }
  std::vector<float> export_metric_zeta_x() const { return export_physical(zeta_x); }
  std::vector<float> export_metric_zeta_z() const { return export_physical(zeta_z); }

  bool lindx_is_inner(int i, int k) const {
    return (i >= ni1 && i <= ni2 && k >= nk1 && k <= nk2);
  }
  bool pindx_is_inner(int i_phy, int k_phy) const {
    int i = i_phy + fdx_nghosts;
    int k = k_phy + fdz_nghosts;
    return (i >= ni1 && i <= ni2 && k >= nk1 && k <= nk2);
  }
  bool pindx_is_inner_i(int i_phy) const {
    int i = i_phy + fdx_nghosts;
    return (i >= ni1 && i <= ni2);
  }
  bool pindx_is_inner_k(int k_phy) const {
    int k = k_phy + fdz_nghosts;
    return (k >= nk1 && k <= nk2);
  }

  float coord_get_x(int i, int k) const {
    return x2d[static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz];
  }
  float coord_get_z(int i, int k) const {
    return z2d[static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz];
  }

  // Convert physical coordinate to local grid index and fractional offset.
  // Returns 1 if inside, 0 otherwise (same semantics as original code).
  int coord_to_local_indx(float sx, float sz, int& si, int& sk,
                          float& sx_inc, float& sz_inc) const;

  // Convert depth (positive down) to z-axis using top surface row.
  void depth_to_axis(float sx, float& sz) const;
};

} // namespace cgfd2d
