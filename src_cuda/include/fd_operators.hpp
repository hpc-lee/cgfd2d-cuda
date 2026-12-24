#pragma once

#include "constants.hpp"

namespace cgfd2d {

// Maximum number of points in a one-dimensional finite-difference stencil.
constexpr int kMaxStencil = 5;

// Stencil length and direction of one operator (coefficients live in CUDA
// constant memory; offsets are derived from the direction).
struct FdOp {
  int total_len = 0;
  int dir = 0;
  int last_indx = 0;
};

// All operators of the collocated DRP/MacCormack scheme.
struct FdScheme {
  static constexpr int num_rk_stages = NUM_RK_STAGES;

  int fdz_max_len = 5;

  int num_of_pairs = 4;
  int num_of_fdz_op = 4;

  // [pair][stage][nlay]
  FdOp pair_fdx_op[NUM_RK_PAIRS][NUM_RK_STAGES][1];
  FdOp pair_fdz_op[NUM_RK_PAIRS][NUM_RK_STAGES][4];
};

} // namespace cgfd2d
