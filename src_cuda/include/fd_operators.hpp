#pragma once

#include <array>
#include <vector>

#include "constants.hpp"

namespace cgfd2d {

// Maximum number of points in a one-dimensional finite-difference stencil.
constexpr int kMaxStencil = 5;

// One-dimensional finite-difference operator used by the DRP/MacCormack
// scheme. indx holds offsets relative to the current point; coef holds the
// corresponding weights.
struct FdOp {
  int total_len = 0;
  int half_len = 0;
  int left_len = 0;
  int right_len = 0;
  std::array<int, kMaxStencil> indx{};
  std::array<float, kMaxStencil> coef{};
};

// All operators of the collocated DRP/MacCormack scheme.
struct FdScheme {
  static constexpr int num_rk_stages = NUM_RK_STAGES;
  float CFL = 1.3f;
  std::array<float, 3> rk_a{};
  std::array<float, 4> rk_b{};
  std::array<float, 4> rk_rhs_time{};

  int fdx_nghosts = 3;
  int fdz_nghosts = 3;
  int fdx_max_len = 5;
  int fdz_max_len = 5;
  int fdx_max_half_len = 3;
  int fdz_max_half_len = 3;

  int num_of_pairs = 4;
  int num_of_fdx_op = 1;
  int num_of_fdz_op = 4;

  // [pair][stage][nlay]
  FdOp pair_fdx_op[NUM_RK_PAIRS][NUM_RK_STAGES][1];
  FdOp pair_fdz_op[NUM_RK_PAIRS][NUM_RK_STAGES][4];

  // Centered operator used for metric calculation and diagnostics.
  int fdc_len = 7;
  int fdc_half_len = 3;
  std::array<int, 7> fdc_indx{};
  std::array<float, 7> fdc_coef{};

  FdScheme();
};

} // namespace cgfd2d
