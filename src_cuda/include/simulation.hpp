#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "solver.hpp"

namespace cgfd2d {

struct ReceiverInfo {
  std::string name;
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

struct DeviceBuffers {
  float* wave = nullptr;
  size_t wave_layer_len = 0;

  float* metric_jac = nullptr;
  float* metric_xi_x = nullptr;
  float* metric_xi_z = nullptr;
  float* metric_zeta_x = nullptr;
  float* metric_zeta_z = nullptr;
  float* metric_cart = nullptr;
  float* metric_cart_x_xi = nullptr;
  float* metric_cart_x_zt = nullptr;
  float* metric_cart_z_xi = nullptr;
  float* metric_cart_z_zt = nullptr;

  float* md_rho = nullptr;
  float* md_kappa = nullptr;
  float* md_lambda = nullptr;
  float* md_mu = nullptr;
  float* md_c11 = nullptr;
  float* md_c13 = nullptr;
  float* md_c15 = nullptr;
  float* md_c33 = nullptr;
  float* md_c35 = nullptr;
  float* md_c55 = nullptr;

  int* src_it_begin = nullptr;
  int* src_it_end = nullptr;
  int* src_ext_num = nullptr;
  int* src_ext_indx = nullptr;
  float* src_ext_coef = nullptr;
  float* src_Fx = nullptr;
  float* src_Fz = nullptr;
  float* src_Mxx = nullptr;
  float* src_Mzz = nullptr;
  float* src_Mxz = nullptr;

  float* boundary_vecVx2Vz = nullptr;
  float* boundary_ablexp_Ex = nullptr;
  float* boundary_ablexp_Ez = nullptr;
  float* pml_A[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  float* pml_B[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  float* pml_D[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};

  int* fd_fdx_indx = nullptr;
  int64_t* fd_fdx_shift = nullptr;
  int* fd_fdz_indx = nullptr;
  int64_t* fd_fdz_shift = nullptr;
  int* fd_fdz_len = nullptr;

  float* halo_send_x = nullptr;
  float* halo_recv_x = nullptr;
  float* halo_send_z = nullptr;
  float* halo_recv_z = nullptr;

  int* sample_index = nullptr;
  float* sample_raw = nullptr;
  size_t sample_capacity = 0;

  unsigned char* source_mask = nullptr;
  int* source_combine_index = nullptr;

};

class Simulation {
 public:
  Simulation(Grid gd, int medium_kind, Source src,
             const SimulationParams& params, const DeviceBuffers& devices);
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
  void onestage(int it, int istage, float coef_a = 0.0f,
                float coef_b = 0.0f, int stage_kind = -1);
  void set_levels(float* pre, float* tmp, float* rhs, float* end);
  void sample_step(int it);
  const SimulationChunk& finish_chunk();
  std::vector<float> debug_wavefield(int level) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace cgfd2d
