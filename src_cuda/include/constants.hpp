#pragma once

#include <cstddef>

namespace cgfd2d {

constexpr int NDIM = 2;
constexpr int NDIM2 = 4;
constexpr int NGHOST = 3;
constexpr int NCMP = 5; // Vx, Vz, Txx, Tzz, Txz
constexpr int NUM_RK_STAGES = 4;
constexpr int NUM_RK_PAIRS = 4;

constexpr double PI_D = 3.14159265358979323846264338327950288419716939937510;

} // namespace cgfd2d
