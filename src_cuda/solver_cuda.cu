/*
 * CUDA simulation object for cgfd2d: persistent device state plus
 * time-stepping operators and output sampling.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include "simulation.hpp"

#include "constants.h"
#include "gd_t.h"
#include "md_t.h"
#include "wav_t.h"
#include "src_t.h"
#include "bdry_t.h"
#include "fd_t.h"
#include "cuda_common.h"

#include "sv_curv_col_el_iso_gpu.h"
#include "sv_curv_col_el_vti_gpu.h"
#include "sv_curv_col_el_aniso_gpu.h"
#include "sv_curv_col_ac_iso_gpu.h"
#include "halo_exchange.cuh"
#include "sample_gather.cuh"

namespace cgfd2d {

namespace {

LocalSnapBlock compute_local_snap_block(const SnapshotInfo& snap,
                                         int gi0, int gk0, int ni, int nk) {
  LocalSnapBlock lb;
  if (snap.ni <= 0 || snap.nk <= 0) return lb;
  int cfirst = -1, clast = -1;
  for (int c = 0; c < snap.ni; c++) {
    int gi = (snap.i1 - 3) + c * snap.di;
    if (gi >= gi0 && gi < gi0 + ni) {
      if (cfirst < 0) cfirst = c;
      clast = c;
    }
  }
  int kfirst = -1, klast = -1;
  for (int c = 0; c < snap.nk; c++) {
    int gk = (snap.k1 - 3) + c * snap.dk;
    if (gk >= gk0 && gk < gk0 + nk) {
      if (kfirst < 0) kfirst = c;
      klast = c;
    }
  }
  if (cfirst < 0 || kfirst < 0) return lb;
  lb.active = 1;
  lb.lni = clast - cfirst + 1;
  lb.lnk = klast - kfirst + 1;
  lb.out_i0 = cfirst;
  lb.out_k0 = kfirst;
  lb.i1 = snap.i1 + cfirst * snap.di - gi0;
  lb.k1 = snap.k1 + kfirst * snap.dk - gk0;
  lb.di = snap.di;
  lb.dk = snap.dk;
  return lb;
}

__global__ void sample_accum_kernel(
    const float* __restrict__ w_end,
    const int* __restrict__ raw_idx,
    const float* __restrict__ recv_w,
    float* __restrict__ accum,
    int recv_slots, int line_slots, int cap, int local) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= recv_slots + line_slots) return;
  float val;
  if (slot < recv_slots) {
    const int ib = slot * 4;
    const int* p = raw_idx + ib;
    const float* w = recv_w + ib;
    const float s0 = w_end[p[0]];
    const float s1 = w_end[p[1]];
    const float s2 = w_end[p[2]];
    const float s3 = w_end[p[3]];
    const float lx1 = w[0], lx2 = w[1];
    const float lz1 = w[2], lz2 = w[3];
    const float t0 = __fmul_rn(__fmul_rn(s0, lx1), lz1);
    const float t1 = __fmul_rn(__fmul_rn(s1, lx2), lz1);
    const float t2 = __fmul_rn(__fmul_rn(s2, lx1), lz2);
    const float t3 = __fmul_rn(__fmul_rn(s3, lx2), lz2);
    val = __fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3);
  } else {
    const int ls = slot - recv_slots;
    const int idx = raw_idx[recv_slots * 4 + ls];
    val = w_end[idx];
  }
  accum[static_cast<size_t>(slot) * static_cast<size_t>(cap) +
        static_cast<size_t>(local)] = val;
}

__global__ void snapshot_frame_kernel(
    const float* __restrict__ w_end,
    const float* __restrict__ lam3d,
    const float* __restrict__ mu3d,
    float* __restrict__ out_buf,
    int frame_idx, int frame_elems, int lni, int lnk,
    int i1, int k1, int di, int dk,
    size_t siz_iz, size_t siz_icmp,
    int is_acoustic, int out_vel, int out_stress, int out_strain,
    int ncomp) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= frame_elems) return;
  const int n3 = idx / lni;
  const int n1 = idx - n3 * lni;
  const int i = i1 + n1 * di;
  const int k = k1 + n3 * dk;
  const size_t iptr = static_cast<size_t>(i) +
                      static_cast<size_t>(k) * siz_iz;
  const size_t fe = static_cast<size_t>(frame_elems);
  const size_t base =
      static_cast<size_t>(frame_idx) * static_cast<size_t>(ncomp) * fe +
      static_cast<size_t>(idx);
  int c = 0;
  if (out_vel) {
    out_buf[base + static_cast<size_t>(c++) * fe] =
        w_end[0 * siz_icmp + iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] =
        w_end[1 * siz_icmp + iptr];
  }
  if (out_stress) {
    if (is_acoustic) {
      out_buf[base + static_cast<size_t>(c++) * fe] =
          w_end[2 * siz_icmp + iptr];
    } else {
      out_buf[base + static_cast<size_t>(c++) * fe] =
          w_end[2 * siz_icmp + iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] =
          w_end[3 * siz_icmp + iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] =
          w_end[4 * siz_icmp + iptr];
    }
  }
  if (out_strain && !is_acoustic) {
    const float Txx = w_end[2 * siz_icmp + iptr];
    const float Tzz = w_end[3 * siz_icmp + iptr];
    const float Txz = w_end[4 * siz_icmp + iptr];
    const float lam_l = lam3d[iptr];
    const float mu_l = mu3d[iptr];
    const float term = __fadd_rn(__fmul_rn(3.0f, lam_l),
                                 __fmul_rn(2.0f, mu_l));
    const float denom = __fmul_rn(mu_l, term);
    const float E1 = __fdiv_rn(__fadd_rn(lam_l, mu_l), denom);
    const float E2 = __fdiv_rn(-lam_l,
                               __fmul_rn(__fmul_rn(2.0f, mu_l), term));
    const float E3 = __fdiv_rn(1.0f, mu_l);
    const float E0 = __fmul_rn(E2, __fadd_rn(Txx, Tzz));
    const float E2mE1 = __fsub_rn(E2, E1);
    out_buf[base + static_cast<size_t>(c++) * fe] =
        __fsub_rn(E0, __fmul_rn(E2mE1, Txx));
    out_buf[base + static_cast<size_t>(c++) * fe] =
        __fsub_rn(E0, __fmul_rn(E2mE1, Tzz));
    out_buf[base + static_cast<size_t>(c++) * fe] =
        __fmul_rn(__fmul_rn(0.5f, E3), Txz);
  }
}

int compute_snap_max_frames(const SnapshotInfo& snap, int nt_total,
                            int chunk_steps) {
  if (snap.dit <= 0) return 0;
  int max_frames = 0;
  for (int cs = 0; cs < nt_total; cs += chunk_steps) {
    const int ce = std::min(nt_total, cs + chunk_steps);
    int cnt = 0;
    for (int it = cs; it < ce; it++) {
      if (it < snap.it1) continue;
      const int mod = (it - snap.it1) % snap.dit;
      const int num = (it - snap.it1) / snap.dit;
      const int steps = (nt_total - snap.it1) / snap.dit;
      if (mod == 0 && num <= steps) cnt++;
    }
    if (cnt > max_frames) max_frames = cnt;
  }
  return max_frames;
}

} // namespace

struct Simulation::Impl {
  int ncmp = NCMP;
  int nt_total = 0;
  float dt = 0.0f;
  float t0 = 0.0f;
  int siz_iz = 0;
  size_t siz_icmp = 0;
  size_t siz_ilevel = 0;
  bool is_acoustic = false;
  int chunk_steps = 10;
  int step_cursor = 0;
  bool chunk_open = false;
  int chunk_start = 0;
  int chunk_len = 0;
  int local_ni = 0;
  int local_nk = 0;
  int gi0 = 0;
  int gk0 = 0;
  Grid gd_copy;

  FdScheme fd;
  std::vector<std::string> cmp_names;
  std::vector<ReceiverInfo> receivers;
  std::vector<int> owned_receiver_indices;
  std::vector<LineInfo> lines;
  std::vector<std::vector<LocalLineSample>> local_line_samples;
  std::vector<SnapshotInfo> snapshots;
  std::vector<LocalSnapBlock> local_snap_blocks;
  std::vector<SnapshotChunk> local_snap_chunks;
  SimulationChunk chunk;

  struct SnapGpu {
    int max_frames = 0;
    int ncomp = 0;
    int frames_used = 0;
    size_t frame_elems = 0;
    float* buf = nullptr;
  };

  DeviceBuffers dev;
  gd_t gd_d{};
  gdcurv_metric_t metric_d{};
  md_t md_d{};
  src_t src_d{};
  bdry_t bdry_d{};
  wav_t wav_d{};

  float* w_pre_d = nullptr;
  float* w_tmp_d = nullptr;
  float* w_rhs_d = nullptr;
  float* w_end_d = nullptr;
  int source_combine_count = 0;
  int metric_cart = 0;
  std::vector<int> sample_raw_index;
  int* sample_index_d = nullptr;
  size_t recv_slots = 0;
  size_t line_slots = 0;
  size_t total_slots = 0;
  float* sample_weights_d = nullptr;
  float* sample_accum_d = nullptr;
  std::vector<float> sample_accum_host;
  std::vector<size_t> line_slot_offsets;
  std::vector<SnapGpu> snap_gpu;

  bool halo_active_mpi = false;
  size_t halo_xcount = 0;
  size_t halo_zcount = 0;
  float* halo_send_x[2] = {nullptr, nullptr};
  float* halo_recv_x[2] = {nullptr, nullptr};
  float* halo_send_z[2] = {nullptr, nullptr};
  float* halo_recv_z[2] = {nullptr, nullptr};
  MPI_Request halo_x_rreq[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  MPI_Request halo_x_sreq[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  MPI_Request halo_z_rreq[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  MPI_Request halo_z_sreq[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  bool halo_x_rvalid[2] = {false, false};
  bool halo_x_svalid[2] = {false, false};
  bool halo_z_rvalid[2] = {false, false};
  bool halo_z_svalid[2] = {false, false};
  cudaStream_t halo_stream = nullptr;
  cudaEvent_t halo_compute_done = nullptr;
  cudaEvent_t halo_pack_done = nullptr;
  cudaEvent_t halo_unpack_done = nullptr;

  Impl(Grid& gd, int medium_kind_in, Source& src,
       const SimulationParams& params, const DeviceBuffers& devices) {
    dev = devices;
    gd_copy = gd;
    fd = params.fd;
    halo_active_mpi = gd.mpi_size > 1;
    if (gd.mpi_launched || gd.mpi_size > 1) {
      int mpi_initialized = 0;
      MPI_Initialized(&mpi_initialized);
      if (!mpi_initialized) {
        int provided = 0;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
      }
      int dev_count = 0;
      if (cudaGetDeviceCount(&dev_count) == cudaSuccess &&
          gd.mpi_rank >= 0 && gd.mpi_rank < dev_count) {
        cudaSetDevice(gd.mpi_rank);
      }
    }
    const MediumKind kind = static_cast<MediumKind>(medium_kind_in);
    const bool acoustic = (kind == MediumKind::AcousticIso);
    is_acoustic = acoustic;
    if (kind == MediumKind::ViscoelasticIso) {
      throw std::runtime_error(
          "GPU solver does not support viscoelastic media: no viscoelastic "
          "kernels are implemented");
    }
    if (kind != MediumKind::AcousticIso &&
        kind != MediumKind::ElasticIso &&
        kind != MediumKind::ElasticVti &&
        kind != MediumKind::ElasticAniso) {
      throw std::runtime_error("Unsupported medium kind for CUDA solver");
    }
    ncmp = acoustic ? 3 : 5;
    cmp_names.clear();
    cmp_names.push_back("Vx");
    cmp_names.push_back("Vz");
    if (acoustic) {
      cmp_names.push_back("P");
    } else {
      cmp_names.push_back("Txx");
      cmp_names.push_back("Tzz");
      cmp_names.push_back("Txz");
    }

    dt = params.dt;
    nt_total = params.steps;
    t0 = params.t0;
    chunk_steps = params.chunk_steps;
    if (chunk_steps < 1) {
      throw std::runtime_error("chunk_steps must be >= 1");
    }
    local_ni = gd.ni;
    local_nk = gd.nk;
    gi0 = gd.gi0;
    gk0 = gd.gk0;
    siz_iz = static_cast<int>(gd.siz_iz);
    siz_icmp = gd.siz_icmp;
    siz_ilevel = static_cast<size_t>(ncmp) * siz_icmp;

    //----------------------------------------------------------------------
    // Receiver setup (coordinates resolved in Python)
    //----------------------------------------------------------------------
    const size_t nsta = params.stations.size();
    for (size_t gi_st = 0; gi_st < nsta; gi_st++) {
      const StationLocation& loc = params.stations[gi_st];
      ReceiverInfo one;
      one.name = loc.name;
      one.x = loc.x;
      one.z = loc.z;
      one.i = loc.i;
      one.k = loc.k;
      one.di = loc.di;
      one.dk = loc.dk;
      one.owned = false;
      int gphy_i = loc.i - gd.fdx_nghosts;
      int gphy_k = loc.k - gd.fdz_nghosts;
      bool owned = (gphy_i >= gd.gi0 &&
                    gphy_i < gd.gi0 + gd.ni &&
                    gphy_k >= gd.gk0 &&
                    gphy_k < gd.gk0 + gd.nk);
      if (owned) {
        int li = loc.i - gd.gi0;
        int lk = loc.k - gd.gk0;
        one.owned = true;
        one.indx1d[0] = li + lk * static_cast<int>(gd.siz_iz);
        one.indx1d[1] = li + 1 + lk * static_cast<int>(gd.siz_iz);
        one.indx1d[2] = li + (lk + 1) * static_cast<int>(gd.siz_iz);
        one.indx1d[3] = li + 1 + (lk + 1) * static_cast<int>(gd.siz_iz);
        if (kind == MediumKind::ElasticIso) {
          if (dev.md_lambda == nullptr || dev.md_mu == nullptr) {
            throw std::runtime_error(
                "missing device elastic medium component for receiver setup");
          }
          CUDACHECK(cudaMemcpy(&one.lam0,
                               dev.md_lambda + one.indx1d[0],
                               sizeof(float), cudaMemcpyDeviceToHost));
          CUDACHECK(cudaMemcpy(&one.mu0,
                               dev.md_mu + one.indx1d[0],
                               sizeof(float), cudaMemcpyDeviceToHost));
        } else {
          one.lam0 = 0.0f;
          one.mu0 = 0.0f;
        }
        owned_receiver_indices.push_back(static_cast<int>(gi_st));
      }
      receivers.push_back(std::move(one));
    }

    //----------------------------------------------------------------------
    // Receiver lines setup
    //----------------------------------------------------------------------
    for (size_t n = 0; n < params.lines.size(); n++) {
      const LineInput& li = params.lines[n];
      std::vector<int> seqs, gi_list, gk_list;
      for (int ipt = 0; ipt < li.count; ipt++) {
        int gi = li.start_i + ipt * li.inc_i;
        int gk = li.start_k + ipt * li.inc_k;
        if (gi < 0 || gi >= gd.global_ni ||
            gk < 0 || gk >= gd.global_nk) {
          continue;
        }
        seqs.push_back(ipt);
        gi_list.push_back(gi);
        gk_list.push_back(gk);
      }
      int nr = static_cast<int>(seqs.size());
      if (nr == 0) continue;
      LineInfo line;
      line.name = li.name;
      line.seq = static_cast<int>(n);
      line.nr = nr;
      line.recv_seq = seqs;
      line.recv_x.assign(nr, 0.0f);
      line.recv_z.assign(nr, 0.0f);
      std::vector<char> has_coord(static_cast<size_t>(li.count), 0);
      std::vector<float> cx(static_cast<size_t>(li.count), 0.0f);
      std::vector<float> cz(static_cast<size_t>(li.count), 0.0f);
      for (size_t ic = 0; ic < li.coord_slots.size(); ic++) {
        int slot = li.coord_slots[ic];
        if (slot >= 0 && slot < li.count) {
          has_coord[static_cast<size_t>(slot)] = 1;
          cx[static_cast<size_t>(slot)] = li.coord_x[ic];
          cz[static_cast<size_t>(slot)] = li.coord_z[ic];
        }
      }
      std::vector<LocalLineSample> local;
      for (int s = 0; s < nr; s++) {
        int gi = gi_list[s];
        int gk = gk_list[s];
        if (gi >= gd.gi0 && gi < gd.gi0 + gd.ni &&
            gk >= gd.gk0 && gk < gd.gk0 + gd.nk) {
          int i = gi - gd.gi0 + gd.fdx_nghosts;
          int k = gk - gd.gk0 + gd.fdz_nghosts;
          int iptr = i + k * static_cast<int>(gd.siz_iz);
          int slot = seqs[static_cast<size_t>(s)];
          if (slot >= 0 && slot < li.count &&
              has_coord[static_cast<size_t>(slot)]) {
            line.recv_x[s] = cx[static_cast<size_t>(slot)];
            line.recv_z[s] = cz[static_cast<size_t>(slot)];
          }
          local.push_back(LocalLineSample{s, iptr});
        }
      }
      lines.push_back(std::move(line));
      local_line_samples.push_back(std::move(local));
    }

    //----------------------------------------------------------------------
    // Compact sample index list (receiver corners and line points)
    //----------------------------------------------------------------------
    sample_raw_index.clear();
    for (size_t ir = 0; ir < owned_receiver_indices.size(); ir++) {
      const ReceiverInfo& r =
          receivers[static_cast<size_t>(owned_receiver_indices[ir])];
      for (int icmp = 0; icmp < ncmp; icmp++) {
        size_t base = static_cast<size_t>(icmp) * siz_icmp;
        for (int q = 0; q < 4; q++) {
          sample_raw_index.push_back(
              static_cast<int>(base + static_cast<size_t>(r.indx1d[q])));
        }
      }
    }
    for (size_t ln = 0; ln < local_line_samples.size(); ln++) {
      for (const auto& sample : local_line_samples[ln]) {
        for (int icmp = 0; icmp < ncmp; icmp++) {
          sample_raw_index.push_back(static_cast<int>(
              static_cast<size_t>(icmp) * siz_icmp +
              static_cast<size_t>(sample.iptr)));
        }
      }
    }
    if (sample_raw_index.size() > dev.sample_capacity) {
      throw std::runtime_error(
          "device sample buffer capacity is smaller than the sample count");
    }
    sample_index_d = dev.sample_index;
    if (!sample_raw_index.empty()) {
      if (sample_index_d == nullptr) {
        throw std::runtime_error("device sample buffer is missing");
      }
      CUDACHECK(cudaMemcpy(sample_index_d, sample_raw_index.data(),
                           sample_raw_index.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    }
    recv_slots = owned_receiver_indices.size() * static_cast<size_t>(ncmp);
    line_slots = 0;
    line_slot_offsets.resize(lines.size() + 1, 0);
    for (size_t ln = 0; ln < lines.size(); ln++) {
      line_slot_offsets[ln] = line_slots;
      line_slots += local_line_samples[ln].size() *
                    static_cast<size_t>(ncmp);
    }
    line_slot_offsets[lines.size()] = line_slots;
    total_slots = recv_slots + line_slots;
    if (recv_slots > 0) {
      std::vector<float> weights(recv_slots * 4);
      for (size_t ir = 0; ir < owned_receiver_indices.size(); ir++) {
        const ReceiverInfo& r =
            receivers[static_cast<size_t>(owned_receiver_indices[ir])];
        float Lx2 = r.di;
        float Lx1 = 1.0f - Lx2;
        float Lz2 = r.dk;
        float Lz1 = 1.0f - Lz2;
        for (int icmp = 0; icmp < ncmp; icmp++) {
          size_t slot = ir * static_cast<size_t>(ncmp) +
                        static_cast<size_t>(icmp);
          float* w = weights.data() + slot * 4;
          w[0] = Lx1; w[1] = Lx2; w[2] = Lz1; w[3] = Lz2;
        }
      }
      CUDACHECK(cudaMalloc(&sample_weights_d, weights.size() * sizeof(float)));
      CUDACHECK(cudaMemcpy(sample_weights_d, weights.data(),
                           weights.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
    }
    if (total_slots > 0) {
      size_t elems = total_slots * static_cast<size_t>(chunk_steps);
      CUDACHECK(cudaMalloc(&sample_accum_d, elems * sizeof(float)));
      sample_accum_host.resize(elems);
    }

    //----------------------------------------------------------------------
    // Snapshot setup
    //----------------------------------------------------------------------
    for (size_t n = 0; n < params.snapshots.size(); n++) {
      const SnapshotInput& si = params.snapshots[n];
      if (si.save_strain == 1 &&
          (kind == MediumKind::ElasticVti ||
           kind == MediumKind::ElasticAniso)) {
        throw std::runtime_error(
            "snapshot save_strain is not supported for VTI/anisotropic media");
      }
      int gk1 = -1, ngk = 0, k_in_nc = 0;
      for (int n3 = 0; n3 < si.count_k; n3++) {
        int gk = si.start_k + n3 * si.inc_k;
        if (gk >= 0 && gk < gd.global_nk) {
          if (gk1 == -1) {
            gk1 = gk;
            k_in_nc = n3;
          }
          ngk++;
        }
        if (gk > gd.global_nk - 1) break;
      }
      int gi1 = -1, ngi = 0, i_in_nc = 0;
      for (int n1 = 0; n1 < si.count_i; n1++) {
        int gi = si.start_i + n1 * si.inc_i;
        if (gi >= 0 && gi < gd.global_ni) {
          if (gi1 == -1) {
            gi1 = gi;
            i_in_nc = n1;
          }
          ngi++;
        }
        if (gi > gd.global_ni - 1) break;
      }
      if (ngi > 0 && ngk > 0) {
        SnapshotInfo snap;
        snap.name = si.name;
        snap.i1 = gi1 + gd.fdx_nghosts;
        snap.k1 = gk1 + gd.fdz_nghosts;
        snap.ni = ngi;
        snap.nk = ngk;
        snap.di = si.inc_i;
        snap.dk = si.inc_k;
        snap.it1 = si.time_start;
        snap.dit = si.time_incre;
        snap.out_vel = si.save_velocity;
        snap.out_stress = si.save_stress;
        snap.out_strain = si.save_strain;
        snap.is_acoustic = acoustic ? 1 : 0;
        snap.i1_to_glob = i_in_nc;
        snap.k1_to_glob = k_in_nc;
        LocalSnapBlock lb =
            compute_local_snap_block(snap, gi0, gk0, local_ni, local_nk);
        snapshots.push_back(std::move(snap));
        local_snap_blocks.push_back(lb);
      }
    }
    local_snap_chunks.resize(snapshots.size());
    snap_gpu.resize(snapshots.size());
    for (size_t sn = 0; sn < snapshots.size(); sn++) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      SnapGpu& sg = snap_gpu[sn];
      int ncomp = 0;
      if (snap.out_vel == 1) ncomp += 2;
      if (snap.out_stress == 1) ncomp += (acoustic ? 1 : 3);
      if (snap.out_strain == 1 && !acoustic) ncomp += 3;
      sg.ncomp = ncomp;
      sg.max_frames = compute_snap_max_frames(snap, nt_total, chunk_steps);
      if (lb.active && lb.lni > 0 && lb.lnk > 0 && ncomp > 0 &&
          sg.max_frames > 0) {
        sg.frame_elems = static_cast<size_t>(lb.lni) *
                         static_cast<size_t>(lb.lnk);
        size_t elems = sg.frame_elems * static_cast<size_t>(sg.ncomp) *
                       static_cast<size_t>(sg.max_frames);
        CUDACHECK(cudaMalloc(&sg.buf, elems * sizeof(float)));
      }
    }

    //----------------------------------------------------------------------
    // Boundary setup on host
    //----------------------------------------------------------------------
    Boundary bdry_holder;
    bdry_holder.load(gd, params.boundary, params.boundary_data, ncmp);

    //----------------------------------------------------------------------
    // Populate device descriptor structs with pointers into the
    // PyTorch-owned GPU tensors.
    //----------------------------------------------------------------------
    gd_t gd_host;
    std::memset(&gd_host, 0, sizeof(gd_host));
    gd_host.ni = gd.ni;
    gd_host.nk = gd.nk;
    gd_host.nx = gd.nx;
    gd_host.nz = gd.nz;
    gd_host.ni1 = gd.ni1;
    gd_host.ni2 = gd.ni2;
    gd_host.nk1 = gd.nk1;
    gd_host.nk2 = gd.nk2;
    gd_host.siz_iz = gd.siz_iz;
    gd_host.siz_icmp = gd.siz_icmp;
    gd_d = gd_host;

    gdcurv_metric_t metric_host;
    std::memset(&metric_host, 0, sizeof(metric_host));
    metric_host.nx = gd.nx;
    metric_host.nz = gd.nz;
    metric_host.ncmp = 5;
    metric_host.siz_iz = gd.siz_iz;
    metric_host.siz_icmp = gd.siz_icmp;
    metric_host.jac = dev.metric_jac;
    metric_host.xi_x = dev.metric_xi_x;
    metric_host.xi_z = dev.metric_xi_z;
    metric_host.zeta_x = dev.metric_zeta_x;
    metric_host.zeta_z = dev.metric_zeta_z;
    metric_d = metric_host;

    if (dev.metric_cart != nullptr) {
      float cart_host[3] = {0.0f, 0.0f, 0.0f};
      cudaMemcpy(cart_host, dev.metric_cart, 3 * sizeof(float),
                 cudaMemcpyDeviceToHost);
      metric_cart = (cart_host[0] > 0.5f) ? 1 : 0;
    }

    md_t md_host_struct;
    std::memset(&md_host_struct, 0, sizeof(md_host_struct));
    md_host_struct.medium_type = medium_kind_in;
    md_host_struct.rho = dev.md_rho;
    if (kind == MediumKind::AcousticIso) {
      md_host_struct.kappa = dev.md_kappa;
    } else if (kind == MediumKind::ElasticIso) {
      md_host_struct.lambda = dev.md_lambda;
      md_host_struct.mu = dev.md_mu;
    } else if (kind == MediumKind::ElasticVti) {
      md_host_struct.c11 = dev.md_c11;
      md_host_struct.c13 = dev.md_c13;
      md_host_struct.c33 = dev.md_c33;
      md_host_struct.c55 = dev.md_c55;
    } else if (kind == MediumKind::ElasticAniso) {
      md_host_struct.c11 = dev.md_c11;
      md_host_struct.c13 = dev.md_c13;
      md_host_struct.c15 = dev.md_c15;
      md_host_struct.c33 = dev.md_c33;
      md_host_struct.c35 = dev.md_c35;
      md_host_struct.c55 = dev.md_c55;
    }
    md_d = md_host_struct;

    src_t src_host;
    std::memset(&src_host, 0, sizeof(src_host));
    src_host.total_number = src.total_number;
    src_host.max_nt = src.max_nt;
    src_host.max_stage = src.max_stage;
    src_host.max_ext = src.max_ext;
    src_host.it_begin = dev.src_it_begin;
    src_host.it_end = dev.src_it_end;
    src_host.ext_num = dev.src_ext_num;
    src_host.ext_indx = dev.src_ext_indx;
    src_host.ext_coef = dev.src_ext_coef;
    src_host.force_actived = src.force_actived;
    src_host.moment_actived = src.moment_actived;
    src_host.Fx = dev.src_Fx;
    src_host.Fz = dev.src_Fz;
    src_host.Mxx = dev.src_Mxx;
    src_host.Mzz = dev.src_Mzz;
    src_host.Mxz = dev.src_Mxz;
    src_d = src_host;

    source_combine_count = 0;
    if (dev.source_combine_index != nullptr && src.total_number > 0 &&
        src.max_ext > 0) {
      const size_t n = static_cast<size_t>(src.total_number) *
                       static_cast<size_t>(src.max_ext);
      std::vector<int> hidx(n);
      std::vector<int> hnum(static_cast<size_t>(src.total_number));
      cudaMemcpy(hidx.data(), dev.src_ext_indx, n * sizeof(int),
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(hnum.data(), dev.src_ext_num,
                 hnum.size() * sizeof(int), cudaMemcpyDeviceToHost);
      std::vector<int> uniq;
      uniq.reserve(n);
      for (int s = 0; s < src.total_number; s++) {
        int cnt = std::max(0, std::min(hnum[static_cast<size_t>(s)],
                                       src.max_ext));
        for (int j = 0; j < cnt; j++) {
          uniq.push_back(hidx[static_cast<size_t>(s) *
                                 static_cast<size_t>(src.max_ext) +
                             static_cast<size_t>(j)]);
        }
      }
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      if (!uniq.empty()) {
        cudaMemcpy(dev.source_combine_index, uniq.data(),
                   uniq.size() * sizeof(int), cudaMemcpyHostToDevice);
      }
      source_combine_count = static_cast<int>(uniq.size());
    }

    bdry_t bdry_host;
    std::memset(&bdry_host, 0, sizeof(bdry_host));
    bdry_host.is_enable_pml = bdry_holder.is_enable_pml;
    bdry_host.is_enable_ablexp = bdry_holder.is_enable_ablexp;
    size_t aux_layer_off = static_cast<size_t>(siz_ilevel);
    for (int idim = 0; idim < 2; idim++) {
      for (int iside = 0; iside < 2; iside++) {
        bdry_host.is_sides_pml[idim][iside] =
            bdry_holder.is_sides_pml[idim][iside];
        bdry_host.is_sides_free[idim][iside] =
            bdry_holder.is_sides_free[idim][iside];
        const PmlSide& ps = bdry_holder.pml[idim][iside];
        bdry_host.ni1[idim][iside] = ps.ni1;
        bdry_host.ni2[idim][iside] = ps.ni2;
        bdry_host.nk1[idim][iside] = ps.nk1;
        bdry_host.nk2[idim][iside] = ps.nk2;
        if (ps.is_pml == 1) {
          bdry_host.A[idim][iside] = dev.pml_A[idim][iside];
          bdry_host.B[idim][iside] = dev.pml_B[idim][iside];
          bdry_host.D[idim][iside] = dev.pml_D[idim][iside];
        }
        bdrypml_auxvar_t& av = bdry_host.auxvar[idim][iside];
        av.siz_ilevel = ps.aux_siz_ilevel;
        av.Vx_pos = ps.aux_pos[0];
        av.Vz_pos = ps.aux_pos[1];
        av.Txx_pos = ps.aux_pos[2];
        av.Tzz_pos = ps.aux_pos[3];
        av.Txz_pos = ps.aux_pos[4];
        if (ps.is_pml == 1) {
          av.layer_offset = aux_layer_off;
          const size_t aux_siz_icmp =
              static_cast<size_t>(ps.ni2 - ps.ni1 + 1) *
              static_cast<size_t>(ps.nk2 - ps.nk1 + 1);
          aux_layer_off += static_cast<size_t>(ncmp) * aux_siz_icmp;
        }
      }
    }
    for (int n = 0; n < 4; n++) {
      bdry_host.bdry_blk[n].enable = bdry_holder.blk[n].enable;
      bdry_host.bdry_blk[n].ni1 = bdry_holder.blk[n].ni1;
      bdry_host.bdry_blk[n].ni2 = bdry_holder.blk[n].ni2;
      bdry_host.bdry_blk[n].ni = bdry_holder.blk[n].ni;
      bdry_host.bdry_blk[n].nk1 = bdry_holder.blk[n].nk1;
      bdry_host.bdry_blk[n].nk2 = bdry_holder.blk[n].nk2;
      bdry_host.bdry_blk[n].nk = bdry_holder.blk[n].nk;
    }
    bdry_host.ablexp_Ex = dev.boundary_ablexp_Ex;
    bdry_host.ablexp_Ez = dev.boundary_ablexp_Ez;
    bdry_host.vecVx2Vz2 = dev.boundary_vecVx2Vz;
    bdry_d = bdry_host;

    wav_t wav_host;
    std::memset(&wav_host, 0, sizeof(wav_host));
    wav_host.ncmp = ncmp;
    wav_host.siz_ilevel = siz_icmp * ncmp;
    wav_host.Vx_pos = 0;
    wav_host.Vz_pos = siz_icmp;
    wav_host.Txx_pos = 2 * siz_icmp;
    wav_host.Tzz_pos = 3 * siz_icmp;
    wav_host.Txz_pos = 4 * siz_icmp;
    wav_host.v4d = dev.wave;
    wav_d = wav_host;
    if (wav_d.v4d == nullptr) {
      throw std::runtime_error("missing wavefield device buffer");
    }

    if (dev.wave_layer_len == 0) {
      throw std::runtime_error("missing unified wavefield layer length");
    }
    w_pre_d = wav_d.v4d + dev.wave_layer_len * 0;
    w_tmp_d = wav_d.v4d + dev.wave_layer_len * 1;
    w_rhs_d = wav_d.v4d + dev.wave_layer_len * 2;
    w_end_d = wav_d.v4d + dev.wave_layer_len * 3;

    if (halo_active_mpi) {
      halo_xcount = static_cast<size_t>(ncmp) *
                    static_cast<size_t>(gd.nz) * 3;
      halo_zcount = static_cast<size_t>(ncmp) * 3 *
                    static_cast<size_t>(gd.nx);
      if (dev.halo_send_x == nullptr || dev.halo_recv_x == nullptr ||
          dev.halo_send_z == nullptr || dev.halo_recv_z == nullptr) {
        throw std::runtime_error("missing MPI halo device buffers");
      }
      for (int i = 0; i < 2; i++) {
        halo_send_x[i] = dev.halo_send_x + i * halo_xcount;
        halo_recv_x[i] = dev.halo_recv_x + i * halo_xcount;
        halo_send_z[i] = dev.halo_send_z + i * halo_zcount;
        halo_recv_z[i] = dev.halo_recv_z + i * halo_zcount;
      }
      const int xc = static_cast<int>(halo_xcount);
      const int zc = static_cast<int>(halo_zcount);
      if (gd.neigh_x_low >= 0) {
        MPI_Recv_init(halo_recv_x[0], xc, MPI_FLOAT, gd.neigh_x_low, 101,
                      MPI_COMM_WORLD, &halo_x_rreq[0]);
        MPI_Send_init(halo_send_x[0], xc, MPI_FLOAT, gd.neigh_x_low, 102,
                      MPI_COMM_WORLD, &halo_x_sreq[0]);
        halo_x_rvalid[0] = halo_x_svalid[0] = true;
      }
      if (gd.neigh_x_high >= 0) {
        MPI_Recv_init(halo_recv_x[1], xc, MPI_FLOAT, gd.neigh_x_high, 102,
                      MPI_COMM_WORLD, &halo_x_rreq[1]);
        MPI_Send_init(halo_send_x[1], xc, MPI_FLOAT, gd.neigh_x_high, 101,
                      MPI_COMM_WORLD, &halo_x_sreq[1]);
        halo_x_rvalid[1] = halo_x_svalid[1] = true;
      }
      if (gd.neigh_z_low >= 0) {
        MPI_Recv_init(halo_recv_z[0], zc, MPI_FLOAT, gd.neigh_z_low, 104,
                      MPI_COMM_WORLD, &halo_z_rreq[0]);
        MPI_Send_init(halo_send_z[0], zc, MPI_FLOAT, gd.neigh_z_low, 103,
                      MPI_COMM_WORLD, &halo_z_sreq[0]);
        halo_z_rvalid[0] = halo_z_svalid[0] = true;
      }
      if (gd.neigh_z_high >= 0) {
        MPI_Recv_init(halo_recv_z[1], zc, MPI_FLOAT, gd.neigh_z_high, 103,
                      MPI_COMM_WORLD, &halo_z_rreq[1]);
        MPI_Send_init(halo_send_z[1], zc, MPI_FLOAT, gd.neigh_z_high, 104,
                      MPI_COMM_WORLD, &halo_z_sreq[1]);
        halo_z_rvalid[1] = halo_z_svalid[1] = true;
      }
      CUDACHECK(cudaStreamCreateWithFlags(&halo_stream, cudaStreamNonBlocking));
      CUDACHECK(cudaEventCreateWithFlags(&halo_compute_done,
                                         cudaEventDisableTiming));
      CUDACHECK(cudaEventCreateWithFlags(&halo_pack_done,
                                         cudaEventDisableTiming));
      CUDACHECK(cudaEventCreateWithFlags(&halo_unpack_done,
                                         cudaEventDisableTiming));
    }

    init_chunk_storage();
  }

  ~Impl() {
    if (halo_active_mpi) {
      for (int i = 0; i < 2; i++) {
        if (halo_x_rvalid[i]) MPI_Request_free(&halo_x_rreq[i]);
        if (halo_x_svalid[i]) MPI_Request_free(&halo_x_sreq[i]);
        if (halo_z_rvalid[i]) MPI_Request_free(&halo_z_rreq[i]);
        if (halo_z_svalid[i]) MPI_Request_free(&halo_z_sreq[i]);
      }
      if (halo_stream != nullptr) cudaStreamDestroy(halo_stream);
      if (halo_compute_done != nullptr) cudaEventDestroy(halo_compute_done);
      if (halo_pack_done != nullptr) cudaEventDestroy(halo_pack_done);
      if (halo_unpack_done != nullptr) cudaEventDestroy(halo_unpack_done);
    }
    if (sample_weights_d != nullptr) { cudaFree(sample_weights_d); }
    if (sample_accum_d != nullptr) { cudaFree(sample_accum_d); }
    for (auto& sg : snap_gpu) {
      if (sg.buf != nullptr) cudaFree(sg.buf);
    }
  }

  float* halo_level_d(int stage_kind) {
    if (stage_kind < 0 || stage_kind > 2) {
      throw std::runtime_error("halo invalid stage_kind");
    }
    return (stage_kind == 2) ? w_end_d : w_tmp_d;
  }

  void halo_begin() {
    if (!halo_active_mpi) return;
    const Grid& g = gd_copy;
    if (g.neigh_x_low >= 0) MPI_Start(&halo_x_rreq[0]);
    if (g.neigh_x_high >= 0) MPI_Start(&halo_x_rreq[1]);
    if (g.neigh_z_low >= 0) MPI_Start(&halo_z_rreq[0]);
    if (g.neigh_z_high >= 0) MPI_Start(&halo_z_rreq[1]);
  }

  void halo_send(int stage_kind) {
    if (!halo_active_mpi) return;
    const Grid& g = gd_copy;
    float* w = halo_level_d(stage_kind);
    CUDACHECK(cudaEventRecord(halo_compute_done, 0));
    CUDACHECK(cudaStreamWaitEvent(halo_stream, halo_compute_done, 0));
    halo_pack_x_apply_device(
        w, ncmp, g.nz, g.siz_iz, g.siz_icmp, g.ni1, g.ni2, halo_send_x[0],
        halo_send_x[1], g.neigh_x_low >= 0, g.neigh_x_high >= 0,
        halo_stream);
    CUDACHECK(cudaEventRecord(halo_pack_done, halo_stream));
    CUDACHECK(cudaEventSynchronize(halo_pack_done));
    if (g.neigh_x_low >= 0) MPI_Start(&halo_x_sreq[0]);
    if (g.neigh_x_high >= 0) MPI_Start(&halo_x_sreq[1]);
  }

  void halo_finish(int stage_kind) {
    if (!halo_active_mpi) return;
    const Grid& g = gd_copy;
    if (g.neigh_x_low >= 0) {
      MPI_Wait(&halo_x_rreq[0], MPI_STATUS_IGNORE);
      MPI_Wait(&halo_x_sreq[0], MPI_STATUS_IGNORE);
    }
    if (g.neigh_x_high >= 0) {
      MPI_Wait(&halo_x_rreq[1], MPI_STATUS_IGNORE);
      MPI_Wait(&halo_x_sreq[1], MPI_STATUS_IGNORE);
    }
    float* w = halo_level_d(stage_kind);
    halo_unpack_x_apply_device(
        w, ncmp, g.nx, g.nz, g.siz_iz, g.siz_icmp, halo_recv_x[0],
        halo_recv_x[1], g.neigh_x_low >= 0, g.neigh_x_high >= 0,
        halo_stream);
    halo_pack_z_apply_device(
        w, ncmp, g.nx, g.siz_iz, g.siz_icmp, g.nk1, g.nk2, halo_send_z[0],
        halo_send_z[1], g.neigh_z_low >= 0, g.neigh_z_high >= 0,
        halo_stream);
    CUDACHECK(cudaEventRecord(halo_pack_done, halo_stream));
    CUDACHECK(cudaEventSynchronize(halo_pack_done));
    if (g.neigh_z_low >= 0) MPI_Start(&halo_z_sreq[0]);
    if (g.neigh_z_high >= 0) MPI_Start(&halo_z_sreq[1]);
    if (g.neigh_z_low >= 0) {
      MPI_Wait(&halo_z_rreq[0], MPI_STATUS_IGNORE);
      MPI_Wait(&halo_z_sreq[0], MPI_STATUS_IGNORE);
    }
    if (g.neigh_z_high >= 0) {
      MPI_Wait(&halo_z_rreq[1], MPI_STATUS_IGNORE);
      MPI_Wait(&halo_z_sreq[1], MPI_STATUS_IGNORE);
    }
    halo_unpack_z_apply_device(
        w, ncmp, g.nx, g.nz, g.siz_iz, g.siz_icmp, halo_recv_z[0],
        halo_recv_z[1], g.neigh_z_low >= 0, g.neigh_z_high >= 0,
        halo_stream);
    CUDACHECK(cudaEventRecord(halo_unpack_done, halo_stream));
    CUDACHECK(cudaStreamWaitEvent(0, halo_unpack_done, 0));
  }

  void init_chunk_storage() {
    chunk.times.reserve(static_cast<size_t>(chunk_steps));
    chunk.receivers.reserve(owned_receiver_indices.size() *
                            static_cast<size_t>(ncmp) *
                            static_cast<size_t>(chunk_steps));
    chunk.lines.resize(lines.size());
    chunk.line_nr.resize(lines.size(), 0);
    for (size_t l = 0; l < lines.size(); l++) {
      size_t local_nr = local_line_samples[l].size();
      chunk.line_nr[l] = static_cast<int>(local_nr);
      chunk.lines[l].reserve(local_nr * static_cast<size_t>(ncmp) *
                             static_cast<size_t>(chunk_steps));
    }
    chunk.snapshots.resize(snapshots.size());
    for (size_t sn = 0; sn < snapshots.size(); sn++) {
      chunk.snapshots[sn].index = static_cast<int>(sn);
      chunk.snapshots[sn].ni = snapshots[sn].ni;
      chunk.snapshots[sn].nk = snapshots[sn].nk;
    }
  }

  void open_chunk(int start) {
    if (chunk_open) return;
    chunk_open = true;
    chunk_start = start;
    chunk_len = 0;
    const size_t cap = static_cast<size_t>(chunk_steps);
    chunk.start_step = start;
    chunk.nsteps = 0;
    chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());
    chunk.times.clear();
    chunk.times.reserve(cap);
    chunk.receivers.resize(owned_receiver_indices.size() *
                           static_cast<size_t>(ncmp) * cap);
    for (size_t l = 0; l < lines.size(); l++) {
      size_t local_nr = local_line_samples[l].size();
      chunk.line_nr[l] = static_cast<int>(local_nr);
      chunk.lines[l].resize(local_nr * static_cast<size_t>(ncmp) * cap);
    }
    auto clear_snapshot = [](SnapshotChunk& sc) {
      sc.times.clear();
      sc.Vx.clear();
      sc.Vz.clear();
      sc.Txx.clear();
      sc.Tzz.clear();
      sc.Txz.clear();
      sc.Tii.clear();
      sc.Exx.clear();
      sc.Ezz.clear();
      sc.Exz.clear();
    };
    for (size_t sn = 0; sn < snapshots.size(); sn++) {
      SnapshotChunk& sc = local_snap_chunks[sn];
      sc.index = static_cast<int>(sn);
      sc.ni = local_snap_blocks[sn].lni;
      sc.nk = local_snap_blocks[sn].lnk;
      clear_snapshot(sc);
      clear_snapshot(chunk.snapshots[sn]);
    }
    for (auto& sg : snap_gpu) sg.frames_used = 0;
  }

  void sample_step(int it) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("sample_step step index out of range");
    }
    if (it != step_cursor) {
      throw std::runtime_error("sample_step called out of sequence");
    }
    if (!chunk_open) open_chunk(it);
    if (it != chunk_start + chunk_len) {
      throw std::runtime_error("sample_step chunk sequence mismatch");
    }
    if (chunk_len >= chunk_steps) {
      throw std::runtime_error("sample_step exceeds preallocated chunk_steps");
    }
    const int local = chunk_len;
    const size_t cap = static_cast<size_t>(chunk_steps);
    float t_cur = it * dt + t0;
    float t_end = t_cur + dt;
    chunk.times.push_back(t_end);

    if (total_slots > 0 && sample_accum_d != nullptr) {
      const int nslots = static_cast<int>(total_slots);
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((nslots + 255) / 256));
      sample_accum_kernel<<<grid, block>>>(
          w_end_d, sample_index_d, sample_weights_d, sample_accum_d,
          static_cast<int>(recv_slots), static_cast<int>(line_slots),
          static_cast<int>(cap), local);
    }

    for (size_t sn = 0; sn < snapshots.size(); sn++) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      const int snap_it1 = snap.it1;
      const int snap_dit = snap.dit;
      if (it < snap_it1) continue;
      const int snap_it_mod = (it - snap_it1) % snap_dit;
      const int snap_it_num = (it - snap_it1) / snap_dit;
      const int snap_steps = (nt_total - snap_it1) / snap_dit;
      if (snap_it_num <= snap_steps && snap_it_mod == 0) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.times.push_back(t_end);
        if (!lb.active || lb.lni <= 0 || lb.lnk <= 0) continue;
        SnapGpu& sg = snap_gpu[sn];
        if (sg.buf == nullptr || sg.ncomp <= 0 || sg.max_frames <= 0) {
          continue;
        }
        if (sg.frames_used >= sg.max_frames) {
          throw std::runtime_error("snapshot GPU frame capacity exceeded");
        }
        const int frame_elems = static_cast<int>(sg.frame_elems);
        dim3 block(256);
        dim3 grid(static_cast<unsigned>((frame_elems + 255) / 256));
        snapshot_frame_kernel<<<grid, block>>>(
            w_end_d, dev.md_lambda, dev.md_mu, sg.buf,
            sg.frames_used, frame_elems, lb.lni, lb.lnk,
            lb.i1, lb.k1, lb.di, lb.dk,
            static_cast<size_t>(siz_iz), siz_icmp,
            is_acoustic ? 1 : 0, snap.out_vel, snap.out_stress,
            snap.out_strain, sg.ncomp);
        sg.frames_used++;
      }
    }
    chunk_len++;
    step_cursor = it + 1;
  }

  const SimulationChunk& finish_chunk() {
    auto clear_snapshot = [](SnapshotChunk& sc) {
      sc.times.clear();
      sc.Vx.clear();
      sc.Vz.clear();
      sc.Txx.clear();
      sc.Tzz.clear();
      sc.Txz.clear();
      sc.Tii.clear();
      sc.Exx.clear();
      sc.Ezz.clear();
      sc.Exz.clear();
    };
    auto copy_local_snapshots = [&]() {
      for (size_t sn = 0; sn < snapshots.size(); sn++) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.index = static_cast<int>(sn);
        sc.ni = local_snap_blocks[sn].lni;
        sc.nk = local_snap_blocks[sn].lnk;
        chunk.snapshots[sn] = sc;
        chunk.snapshots[sn].index = static_cast<int>(sn);
        chunk.snapshots[sn].ni = sc.ni;
        chunk.snapshots[sn].nk = sc.nk;
      }
    };
    if (!chunk_open) {
      chunk.start_step = step_cursor;
      chunk.nsteps = 0;
      chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());
      chunk.times.clear();
      chunk.receivers.clear();
      for (size_t l = 0; l < lines.size(); l++) {
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].clear();
      }
      for (size_t sn = 0; sn < snapshots.size(); sn++) {
        clear_snapshot(local_snap_chunks[sn]);
        clear_snapshot(chunk.snapshots[sn]);
      }
      copy_local_snapshots();
      return chunk;
    }
    const int n = chunk_len;
    const size_t cap = static_cast<size_t>(chunk_steps);
    chunk.start_step = chunk_start;
    chunk.nsteps = n;
    chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());

    if (n > 0 && total_slots > 0 && sample_accum_d != nullptr) {
      const size_t total_elems = total_slots * cap;
      CUDACHECK(cudaMemcpy(sample_accum_host.data(), sample_accum_d,
                           total_elems * sizeof(float),
                           cudaMemcpyDeviceToHost));
      chunk.receivers.resize(recv_slots * static_cast<size_t>(n));
      for (size_t slot = 0; slot < recv_slots; slot++) {
        std::memcpy(chunk.receivers.data() + slot * static_cast<size_t>(n),
                    sample_accum_host.data() + slot * cap,
                    static_cast<size_t>(n) * sizeof(float));
      }
      for (size_t l = 0; l < lines.size(); l++) {
        const size_t lstart = recv_slots + line_slot_offsets[l];
        const size_t lslots = local_line_samples[l].size() *
                              static_cast<size_t>(ncmp);
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].resize(lslots * static_cast<size_t>(n));
        for (size_t slot = 0; slot < lslots; slot++) {
          std::memcpy(chunk.lines[l].data() + slot * static_cast<size_t>(n),
                      sample_accum_host.data() + (lstart + slot) * cap,
                      static_cast<size_t>(n) * sizeof(float));
        }
      }
    } else {
      chunk.receivers.clear();
      for (size_t l = 0; l < lines.size(); l++) {
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].clear();
      }
    }

    for (size_t sn = 0; sn < snapshots.size(); sn++) {
      SnapshotChunk& sc = local_snap_chunks[sn];
      SnapGpu& sg = snap_gpu[sn];
      if (sg.frames_used > 0 && sg.buf != nullptr) {
        const SnapshotInfo& snap = snapshots[sn];
        const size_t fe = sg.frame_elems;
        const size_t frames = static_cast<size_t>(sg.frames_used);
        const size_t used = frames * static_cast<size_t>(sg.ncomp) * fe;
        std::vector<float> host_buf(used);
        CUDACHECK(cudaMemcpy(host_buf.data(), sg.buf,
                             used * sizeof(float),
                             cudaMemcpyDeviceToHost));
        sc.Vx.clear(); sc.Vz.clear();
        sc.Txx.clear(); sc.Tzz.clear(); sc.Txz.clear(); sc.Tii.clear();
        sc.Exx.clear(); sc.Ezz.clear(); sc.Exz.clear();
        const size_t frame_total = frames * fe;
        const bool ac = is_acoustic;
        if (snap.out_vel == 1) {
          sc.Vx.resize(frame_total);
          sc.Vz.resize(frame_total);
        }
        if (snap.out_stress == 1) {
          if (ac) {
            sc.Tii.resize(frame_total);
          } else {
            sc.Txx.resize(frame_total);
            sc.Tzz.resize(frame_total);
            sc.Txz.resize(frame_total);
          }
        }
        if (snap.out_strain == 1 && !ac) {
          sc.Exx.resize(frame_total);
          sc.Ezz.resize(frame_total);
          sc.Exz.resize(frame_total);
        }
        for (size_t f = 0; f < frames; f++) {
          const float* frame = host_buf.data() +
              f * static_cast<size_t>(sg.ncomp) * fe;
          int c = 0;
          if (snap.out_vel == 1) {
            std::memcpy(sc.Vx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Vz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
          if (snap.out_stress == 1) {
            if (ac) {
              std::memcpy(sc.Tii.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
            } else {
              std::memcpy(sc.Txx.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
              std::memcpy(sc.Tzz.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
              std::memcpy(sc.Txz.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
            }
          }
          if (snap.out_strain == 1 && !ac) {
            std::memcpy(sc.Exx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Ezz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Exz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
        }
      }
      sg.frames_used = 0;
    }
    copy_local_snapshots();
    chunk_open = false;
    chunk_len = 0;
    return chunk;
  }

  void onestage(int it, int istage, float coef_a, float coef_b,
                int stage_kind) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("onestage step index out of range");
    }
    if (istage < 0 || istage >= fd.num_rk_stages) {
      throw std::runtime_error("onestage RK stage index out of range");
    }
    float* w_cur_d = (istage == 0) ? w_pre_d : w_tmp_d;
    if (bdry_d.is_enable_pml == 1) {
      for (int idim = 0; idim < CONST_NDIM; idim++) {
        for (int iside = 0; iside < 2; iside++) {
          if (bdry_d.is_sides_pml[idim][iside] == 1) {
            bdrypml_auxvar_t& av = bdry_d.auxvar[idim][iside];
            av.cur = w_cur_d + av.layer_offset;
            av.rhs = w_rhs_d + av.layer_offset;
          }
        }
      }
    }

    src_d.it = it;
    src_d.istage = istage;

    const int ipair = it % fd.num_of_pairs;
    const int stage_idx = ipair * fd.num_rk_stages + istage;
    const int fdx_off = stage_idx * kMaxStencil;
    const int fdz_off = stage_idx * fd.num_of_fdz_op * kMaxStencil;
    const int fdz_interior_off =
        fdz_off + (fd.num_of_fdz_op - 1) * kMaxStencil;
    fd_stage_ops_t fd_ops{};
    const FdOp& fdx_op = fd.pair_fdx_op[ipair][istage][0];
    const FdOp& fdz_op =
        fd.pair_fdz_op[ipair][istage][fd.num_of_fdz_op - 1];
    fd_ops.fdx_len = fdx_op.total_len;
    fd_ops.fdz_len = fdz_op.total_len;
    fd_ops.num_of_fdz_op = fd.num_of_fdz_op;
    fd_ops.fdz_max_len = fd.fdz_max_len;
    fd_ops.fdx_coef_off = fdx_op.dir * kMaxStencil;
    fd_ops.fdz_coef_off = (3 + fdz_op.dir) * kMaxStencil;
    fd_ops.fdz_coef_low_off = (1 + fdz_op.dir) * kMaxStencil;
    fd_ops.fdx_dir = fdx_op.dir;
    fd_ops.fdz_dir = fdz_op.dir;
    fd_ops.fdx_indx = dev.fd_fdx_indx + fdx_off;
    fd_ops.fdx_shift =
        reinterpret_cast<size_t*>(dev.fd_fdx_shift + fdx_off);
    fd_ops.fdz_indx = dev.fd_fdz_indx + fdz_interior_off;
    fd_ops.fdz_shift =
        reinterpret_cast<size_t*>(dev.fd_fdz_shift + fdz_interior_off);
    fd_ops.fdz_len_all =
        dev.fd_fdz_len + stage_idx * fd.num_of_fdz_op;
    fd_ops.fdz_shift_all =
        reinterpret_cast<size_t*>(dev.fd_fdz_shift + fdz_off);
    fd_ops.comb.pre = w_pre_d;
    fd_ops.comb.tmp = w_tmp_d;
    fd_ops.comb.end = w_end_d;
    fd_ops.comb.source_mask = dev.source_mask;
    fd_ops.comb.coef_a = coef_a;
    fd_ops.comb.coef_b = coef_b;
    fd_ops.comb.stage_kind = stage_kind;
    fd_ops.comb.source_combine_index = dev.source_combine_index;
    fd_ops.comb.source_combine_count = source_combine_count;
    fd_ops.comb.cart_x_xi = dev.metric_cart_x_xi;
    fd_ops.comb.cart_x_zt = dev.metric_cart_x_zt;
    fd_ops.comb.cart_z_xi = dev.metric_cart_z_xi;
    fd_ops.comb.cart_z_zt = dev.metric_cart_z_zt;
    fd_ops.metric_cart = metric_cart;
    const int top_free = (bdry_d.is_sides_free[CONST_NDIM - 1][1] == 1) ? 1 : 0;
    fd_ops.comb.top_free = top_free;
    fd_ops.comb.vel_fs_min =
        (top_free && !is_acoustic)
            ? gd_d.nk2 - fdz_op.last_indx
            : gd_d.nk2 + 1;
    fd_ops.comb.stress_fs_min =
        top_free ? gd_d.nk2 - (fd_ops.num_of_fdz_op - 2) : gd_d.nk2 + 1;

    switch (md_d.medium_type) {
      case CONST_MEDIUM_ELASTIC_ISO: {
        sv_curv_col_el_iso_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d, bdry_d,
            src_d);
        break;
      }
      case CONST_MEDIUM_ELASTIC_VTI: {
        sv_curv_col_el_vti_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d, bdry_d,
            src_d);
        break;
      }
      case CONST_MEDIUM_ELASTIC_ANISO: {
        sv_curv_col_el_aniso_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d, bdry_d,
            src_d);
        break;
      }
      case CONST_MEDIUM_ACOUSTIC_ISO: {
        sv_curv_col_ac_iso_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_ops, gd_d, metric_d, md_d, bdry_d,
            src_d);
        break;
      }
      default:
        throw std::runtime_error("Unsupported medium type in CUDA driver");
    }
  }

};

Simulation::Simulation(Grid gd, int medium_kind, Source src,
                       const SimulationParams& params,
                       const DeviceBuffers& devices)
    : impl_(new Impl(gd, medium_kind, src, params, devices)) {}

Simulation::~Simulation() = default;

void Simulation::onestage(int it, int istage, float coef_a, float coef_b,
                          int stage_kind) {
  impl_->onestage(it, istage, coef_a, coef_b, stage_kind);
}

void Simulation::set_levels(float* pre, float* tmp, float* rhs, float* end) {
  impl_->w_pre_d = pre;
  impl_->w_tmp_d = tmp;
  impl_->w_rhs_d = rhs;
  impl_->w_end_d = end;
}

void Simulation::sample_step(int it) {
  impl_->sample_step(it);
}

const SimulationChunk& Simulation::finish_chunk() {
  return impl_->finish_chunk();
}

int Simulation::steps() const { return impl_->nt_total; }
int Simulation::ncmp() const { return impl_->ncmp; }
int Simulation::medium_type() const { return impl_->md_d.medium_type; }
int Simulation::visco_type() const { return 0; }
bool Simulation::is_acoustic() const { return impl_->is_acoustic; }
const std::vector<std::string>& Simulation::cmp_names() const {
  return impl_->cmp_names;
}
const std::vector<ReceiverInfo>& Simulation::receivers() const {
  return impl_->receivers;
}
const std::vector<LineInfo>& Simulation::lines() const {
  return impl_->lines;
}
const std::vector<SnapshotInfo>& Simulation::snapshots() const {
  return impl_->snapshots;
}
const Grid& Simulation::grid() const {
  return impl_->gd_copy;
}
bool Simulation::halo_active() const {
  return impl_->gd_copy.mpi_size > 1;
}
void Simulation::halo_begin() {
  impl_->halo_begin();
}
void Simulation::halo_send(int stage_kind) {
  impl_->halo_send(stage_kind);
}
void Simulation::halo_finish(int stage_kind) {
  impl_->halo_finish(stage_kind);
}
const std::vector<int>& Simulation::owned_receiver_indices() const {
  return impl_->owned_receiver_indices;
}
const std::vector<std::vector<LocalLineSample>>&
Simulation::local_line_samples() const {
  return impl_->local_line_samples;
}
const std::vector<LocalSnapBlock>& Simulation::local_snap_blocks() const {
  return impl_->local_snap_blocks;
}

} // namespace cgfd2d
