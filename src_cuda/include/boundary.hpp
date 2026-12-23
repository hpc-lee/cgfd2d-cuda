#pragma once

#include <cstddef>

#include "constants.hpp"
#include "grid.hpp"
#include "medium.hpp"

namespace cgfd2d {

struct SideBoundaryConfig {
  int pml = 0;
  int ablexp = 0;
  int free_surf = 0;
};

struct BoundaryConfig {
  // sides[0][*] = x left/right, sides[1][*] = z bottom/top
  SideBoundaryConfig sides[2][2];
};

struct PmlSide {
  int is_pml = 0;
  int ni1 = 0, ni2 = 0, nk1 = 0, nk2 = 0;

  size_t aux_siz_ilevel = 0;
  size_t aux_pos[5] = {0, 0, 0, 0, 0};
};

struct AblexpBlock {
  int enable = 0;
  int ni1 = 0, ni2 = -1, ni = 0;
  int nk1 = 0, nk2 = -1, nk = 0;
};

struct PmlData {
  int is_pml = 0;
  int num_layers = 0;
  int ni1 = 0, ni2 = 0, nk1 = 0, nk2 = 0;
};

struct BoundaryData {
  PmlData pml[2][2];
  AblexpBlock blk[4];
};

struct Boundary {
  int is_sides_pml[2][2] = {{0, 0}, {0, 0}};
  int is_sides_free[2][2] = {{0, 0}, {0, 0}};

  int is_enable_pml = 0;
  int is_enable_ablexp = 0;

  PmlSide pml[2][2];
  AblexpBlock blk[4];

  void load(const Grid& gd, const BoundaryConfig& cfg,
            const BoundaryData& data, int aux_ncmp = NCMP);
};

} // namespace cgfd2d
