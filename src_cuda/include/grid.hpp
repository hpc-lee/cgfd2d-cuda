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

  // Global partition metadata (serial: global sizes equal local sizes).
  int global_ni = 0, global_nk = 0;
  int gi0 = 0, gk0 = 0;
  bool physical_left = true, physical_right = true;
  bool physical_bottom = true, physical_top = true;
  int mpi_rank = 0, mpi_size = 1;
  bool mpi_launched = false;
  int npx = 1, npz = 1;
  int neigh_x_low = -1, neigh_x_high = -1;
  int neigh_z_low = -1, neigh_z_high = -1;
  std::vector<int> x_part_starts, x_part_sizes;
  std::vector<int> z_part_starts, z_part_sizes;

  Grid() = default;
  Grid(int ni_, int nk_);


  // Geometric symmetry for a single component over the full grid.
  void geometric_symmetry(std::vector<float>& v) const;
  // Mirror symmetry for a single component over the full grid.
  void mirror_symmetry(std::vector<float>& v) const;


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

};

} // namespace cgfd2d
