#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "constants.hpp"
#include "grid.hpp"
#include "medium.hpp"

namespace cgfd2d {

struct SideBoundaryConfig {
  int pml = 0;
  int ablexp = 0;
  int free_surf = 0;
  int num_layers = 0;
  float alpha_max = 0.0f;
  float beta_max = 0.0f;
  float ref_vel = 0.0f;
};

struct BoundaryConfig {
  // sides[0][*] = x left/right, sides[1][*] = z bottom/top
  SideBoundaryConfig sides[2][2];
};

struct PmlSide {
  int is_pml = 0;
  int num_layers = 0;
  int ni1 = 0, ni2 = 0, nk1 = 0, nk2 = 0;
  std::vector<float> A, B, D;

  int aux_nx = 0, aux_nz = 0;
  size_t aux_siz_iz = 0;
  size_t aux_siz_icmp = 0;
  size_t aux_siz_ilevel = 0;
  int aux_ncmp = NCMP;
  std::vector<float> aux_var; // 4 levels, aux_ncmp components
  size_t aux_pos[5] = {0, 0, 0, 0, 0};
  int pre_lvl = 0;
  int end_lvl = 3;

  float* aux_level(int lvl) {
    return aux_var.data() + static_cast<size_t>(lvl) * aux_siz_ilevel;
  }
  const float* aux_level(int lvl) const {
    return aux_var.data() + static_cast<size_t>(lvl) * aux_siz_ilevel;
  }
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
  std::vector<float> A, B, D;
};

struct BoundaryData {
  PmlData pml[2][2];
  AblexpBlock blk[4];
  std::vector<float> ablexp_Ex;
  std::vector<float> ablexp_Ez;
  std::vector<float> vecVx2Vz;
};

struct Boundary {
  int nx = 0, nz = 0;

  int is_sides_pml[2][2] = {{0, 0}, {0, 0}};
  int is_sides_free[2][2] = {{0, 0}, {0, 0}};
  int is_sides_ablexp[2][2] = {{0, 0}, {0, 0}};

  int is_enable_pml = 0;
  int is_enable_free = 0;
  int is_enable_ablexp = 0;

  PmlSide pml[2][2];
  AblexpBlock blk[4];
  std::vector<float> ablexp_Ex;
  std::vector<float> ablexp_Ez;
  std::vector<float> vecVx2Vz;
  std::vector<float> vecA;

  void load(const Grid& gd, const BoundaryConfig& cfg,
            const BoundaryData& data, int aux_ncmp = NCMP);
};

} // namespace cgfd2d
