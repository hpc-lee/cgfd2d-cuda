#pragma once

#include <cstddef>

namespace cgfd2d {

struct Grid {
  int ni = 0, nk = 0;
  int nx = 0, nz = 0;
  int ni1 = 3, ni2 = 0;
  int nk1 = 3, nk2 = 0;
  int fdx_nghosts = 3;
  int fdz_nghosts = 3;

  size_t siz_iz = 0;
  size_t siz_icmp = 0;

  // Global partition metadata (serial: global sizes equal local sizes).
  int global_ni = 0, global_nk = 0;
  int gi0 = 0, gk0 = 0;
  int mpi_rank = 0, mpi_size = 1;
  bool mpi_launched = false;
  int neigh_x_low = -1, neigh_x_high = -1;
  int neigh_z_low = -1, neigh_z_high = -1;

  Grid() = default;
  Grid(int ni_, int nk_);


};

} // namespace cgfd2d
