#pragma once

// Compile-time finite-difference coefficients (constant memory).
// Only unique stencil coefficient blocks are stored:
//   c_fdx_coef: [dir 0/1], each 5 floats
//   c_fdz_coef: [2-point, 3-point fwd, 3-point bwd, DRP fwd, DRP bwd],
//               each 5 floats (padded to kMaxStencil)
// Direction 0/1 selects the forward/backward stencil orientation used by the
// corresponding pair/stage of cgfd2d/fd.py.

#include <cuda_runtime.h>

static __constant__ float c_fdx_coef[10] = {
    // DRP forward: indx [-1, 0, 1, 2, 3]
    -0.291647047f, -0.666745126f, 1.25011766f, -0.333411813f, 0.0416862853f,
    // DRP backward: indx [-3, -2, -1, 0, 1]
    -0.0416862853f, 0.333411813f, -1.25011766f, 0.666745126f, 0.291647047f,
};

static __constant__ float c_fdz_coef[25] = {
    // 2-point one-sided (near-surface layers 0 and 1)
    -1.0f, 1.0f, 0.0f, 0.0f, 0.0f,
    // 3-point forward (near-surface layer 2, dir 0)
    -1.16666663f, 1.33333337f, -0.166666672f, 0.0f, 0.0f,
    // 3-point backward (near-surface layer 2, dir 1)
    0.166666672f, -1.33333337f, 1.16666663f, 0.0f, 0.0f,
    // DRP forward (interior / layer 3, dir 0)
    -0.291647047f, -0.666745126f, 1.25011766f, -0.333411813f, 0.0416862853f,
    // DRP backward (interior / layer 3, dir 1)
    -0.0416862853f, 0.333411813f, -1.25011766f, 0.666745126f, 0.291647047f,
};
