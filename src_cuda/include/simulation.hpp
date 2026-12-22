#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "solver.hpp"

namespace cgfd2d {

struct ReceiverInfo {
  std::string name;
  int global_index = 0;
  bool owned = false;
  float x = 0.0f, z = 0.0f;
  float di = 0.0f, dk = 0.0f;
  int i = 0, k = 0;
  std::array<int, 4> indx1d{};
  float lam0 = 0.0f;
  float mu0 = 0.0f;
};

struct LocalLineSample {
  int slot = 0;
  int iptr = 0;
};

struct LineInfo {
  std::string name;
  int seq = 0;
  int nr = 0;
  std::vector<int> recv_seq;
  std::vector<int> recv_iptr;
  std::vector<float> recv_x;
  std::vector<float> recv_z;
};

struct SnapshotInfo {
  std::string name;
  int i1 = 0, k1 = 0, ni = 0, nk = 0;
  int di = 1, dk = 1;
  int it1 = 0, dit = 1;
  int i1_to_glob = 0, k1_to_glob = 0;
  int out_vel = 0, out_stress = 0, out_strain = 0;
  int is_acoustic = 0;
};

struct LocalSnapBlock {
  int active = 0;
  int lni = 0, lnk = 0;
  int out_i0 = 0, out_k0 = 0;
  int i1 = 0, k1 = 0;
  int di = 1, dk = 1;
};

struct SnapshotChunk {
  int index = 0;
  int ni = 0, nk = 0;
  std::vector<float> times;
  std::vector<float> Vx, Vz;
  std::vector<float> Txx, Tzz, Txz;
  std::vector<float> Tii;
  std::vector<float> Exx, Ezz, Exz;
};

struct SimulationChunk {
  int start_step = 0;
  int nsteps = 0;
  int receiver_count = 0;
  std::vector<int> line_nr;
  std::vector<float> times;
  std::vector<float> receivers;
  std::vector<std::vector<float>> lines;
  std::vector<SnapshotChunk> snapshots;
};

class Simulation {
 public:
  Simulation(Grid gd, Medium& md, Source src,
             const SimulationParams& params);
  ~Simulation();

  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;

  int steps() const;
  int ncmp() const;
  int medium_type() const;
  int visco_type() const;
  bool is_acoustic() const;
  const std::vector<std::string>& cmp_names() const;
  const std::vector<ReceiverInfo>& receivers() const;
  const std::vector<LineInfo>& lines() const;
  const std::vector<SnapshotInfo>& snapshots() const;
  const Grid& grid() const;
  const std::vector<int>& owned_receiver_indices() const;
  const std::vector<std::vector<LocalLineSample>>& local_line_samples() const;
  const std::vector<LocalSnapBlock>& local_snap_blocks() const;
  bool halo_active() const;

  void halo_begin();
  void halo_send(int stage_kind);
  void halo_finish(int stage_kind);
  void halo_pack_x(int stage_kind, float* left, float* right) const;
  void halo_unpack_x(int stage_kind, const float* left, const float* right);
  void halo_pack_z(int stage_kind, float* low, float* high) const;
  void halo_unpack_z(int stage_kind, const float* low, const float* high);
  void onestage(int it, int istage);
  void rk_combine(float coef_a, float coef_b, int stage_kind);
  void apply_ablexp();
  void zero_edge();
  void rotate_levels();
  void sample_step(int it);
  const SimulationChunk& finish_chunk();
  std::vector<float> debug_wavefield(int level) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace cgfd2d
