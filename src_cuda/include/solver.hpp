#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "boundary.hpp"
#include "fd_operators.hpp"
#include "grid.hpp"
#include "source.hpp"

namespace cgfd2d {

struct StationLocation {
  std::string name;
  float x = 0.0f, z = 0.0f;
  float di = 0.0f, dk = 0.0f;
  int i = 0, k = 0;
};

struct LineInput {
  std::string name;
  int start_i = 0, start_k = 0;
  int inc_i = 0, inc_k = 0;
  int count = 0;
  // Optional local point coordinates computed in Python (slot, x, z).
  std::vector<int> coord_slots;
  std::vector<float> coord_x;
  std::vector<float> coord_z;
};

struct SnapshotInput {
  std::string name;
  int start_i = 0, start_k = 0;
  int count_i = 0, count_k = 0;
  int inc_i = 1, inc_k = 1;
  int time_start = 0;
  int time_incre = 1;
  int save_velocity = 0;
  int save_stress = 0;
  int save_strain = 0;
};

struct SimulationParams {
  float dt = 0.0f;
  int steps = 0;
  float t0 = 0.0f;
  BoundaryConfig boundary;
  BoundaryData boundary_data;
  std::vector<StationLocation> stations;
  std::vector<LineInput> lines;
  std::vector<SnapshotInput> snapshots;
  int chunk_steps = 10;
  FdScheme fd;
};

} // namespace cgfd2d
