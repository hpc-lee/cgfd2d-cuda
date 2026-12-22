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
#include "alloc.h"
#include "cuda_common.h"

#include "sv_curv_col_el_iso_gpu.h"
#include "sv_curv_col_el_vti_gpu.h"
#include "sv_curv_col_el_aniso_gpu.h"
#include "sv_curv_col_ac_iso_gpu.h"

extern int bdry_ablexp_apply_device(bdry_t bdry, gd_t *gd, float *w_end,
                                    int ncmp);
extern void zero_edge_apply_device(float* w, int ncmp, int nx, int nz,
                                   int ni1, int ni2, int nk1, int nk2);
extern void halo_pack_x_apply_device(const float* w, int ncmp, int nz,
                                     size_t siz_iz, size_t siz_icmp, int ni1,
                                     int ni2, float* left, float* right,
                                     int has_left, int has_right);
extern void halo_unpack_x_apply_device(float* w, int ncmp, int nx, int nz,
                                       size_t siz_iz, size_t siz_icmp,
                                       const float* left, const float* right,
                                       int has_left, int has_right);
extern void halo_pack_z_apply_device(const float* w, int ncmp, int nx,
                                     size_t siz_iz, size_t siz_icmp, int nk1,
                                     int nk2, float* low, float* high,
                                     int has_low, int has_high);
extern void halo_unpack_z_apply_device(float* w, int ncmp, int nx, int nz,
                                       size_t siz_iz, size_t siz_icmp,
                                       const float* low, const float* high,
                                       int has_low, int has_high);
extern void gather_sample_apply_device(const float* w, const int* idx,
                                       float* out, size_t total);

namespace cgfd2d {

namespace {

// Backing storage for one fd_op_t; the kernel entry points take pointers to
// fd_op_t arrays and copy the index/coefficient arrays to device each stage.
struct FdOpStore {
  int indx[5];
  float coef[5];
};

void fill_fd_op(const FdOp& src, FdOpStore& store, fd_op_t& op) {
  op.total_len = src.total_len;
  op.half_len = src.half_len;
  op.left_len = src.left_len;
  op.right_len = src.right_len;
  op.indx = store.indx;
  op.coef = store.coef;
  op.shift = nullptr;
  for (int i = 0; i < 5; i++) {
    store.indx[i] = src.indx[i];
    store.coef[i] = src.coef[i];
  }
}

template <typename T>
T* vec_data_or_null(std::vector<T>& v) {
  return v.empty() ? nullptr : v.data();
}

template <typename T>
const T* vec_data_or_null(const std::vector<T>& v) {
  return v.empty() ? nullptr : v.data();
}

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

} // namespace

struct Simulation::Impl {
  int ncmp = NCMP;
  int nt_total = 0;
  float dt = 0.0f;
  float t0 = 0.0f;
  int siz_iz = 0;
  size_t siz_icmp = 0;
  size_t siz_ilevel = 0;
  int max_nt = 0;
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

  const Medium* md_host = nullptr;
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

  gd_t gd_d{};
  gdcurv_metric_t metric_d{};
  md_t md_d{};
  fd_wav_t fd_wav_d{};
  src_t src_d{};
  bdry_t bdry_d{};
  wav_t wav_d{};

  FdOpStore fdx_store[NUM_RK_PAIRS][NUM_RK_STAGES][1];
  FdOpStore fdz_store[NUM_RK_PAIRS][NUM_RK_STAGES][4];
  fd_op_t fdx_ops[NUM_RK_PAIRS][NUM_RK_STAGES][1];
  fd_op_t fdz_ops[NUM_RK_PAIRS][NUM_RK_STAGES][4];

  float* w_pre_d = nullptr;
  float* w_tmp_d = nullptr;
  float* w_rhs_d = nullptr;
  float* w_end_d = nullptr;
  std::vector<float> w_end_host;
  std::vector<int> sample_raw_index;
  std::vector<float> sample_raw_host;
  int* sample_index_d = nullptr;
  float* sample_raw_d = nullptr;

  bool halo_active_mpi = false;
  size_t halo_xcount = 0;
  size_t halo_zcount = 0;
  float* halo_send_x[2] = {nullptr, nullptr};
  float* halo_recv_x[2] = {nullptr, nullptr};
  float* halo_send_z[2] = {nullptr, nullptr};
  float* halo_recv_z[2] = {nullptr, nullptr};
  std::vector<MPI_Request> halo_x_reqs;
  std::vector<MPI_Request> halo_z_reqs;

  Impl(Grid& gd, Medium& md, Source& src, const SimulationParams& params) {
    gd_copy = gd;
    md_host = &md;
    fd = params.fd;
    halo_active_mpi = gd.mpi_size > 1;
    if (halo_active_mpi) {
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
    const bool acoustic = (md.kind == MediumKind::AcousticIso);
    is_acoustic = acoustic;
    if (md.kind == MediumKind::ViscoelasticIso ||
        md.visco_kind != ViscoKind::None) {
      throw std::runtime_error(
          "GPU solver does not support viscoelastic media: no viscoelastic "
          "kernels are implemented");
    }
    if (md.kind != MediumKind::AcousticIso &&
        md.kind != MediumKind::ElasticIso &&
        md.kind != MediumKind::ElasticVti &&
        md.kind != MediumKind::ElasticAniso) {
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
    max_nt = nt_total;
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
      one.global_index = static_cast<int>(gi_st);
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
        if (md.kind == MediumKind::ElasticIso) {
          one.lam0 = md.lambda[one.indx1d[0]];
          one.mu0 = md.mu[one.indx1d[0]];
        } else {
          one.lam0 = 0.0f;
          one.mu0 = 0.0f;
        }
        owned_receiver_indices.push_back(one.global_index);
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
      line.recv_iptr.assign(nr, 0);
      line.recv_x.assign(nr, 0.0f);
      line.recv_z.assign(nr, 0.0f);
      std::vector<LocalLineSample> local;
      for (int s = 0; s < nr; s++) {
        int gi = gi_list[s];
        int gk = gk_list[s];
        if (gi >= gd.gi0 && gi < gd.gi0 + gd.ni &&
            gk >= gd.gk0 && gk < gd.gk0 + gd.nk) {
          int i = gi - gd.gi0 + gd.fdx_nghosts;
          int k = gk - gd.gk0 + gd.fdz_nghosts;
          int iptr = i + k * static_cast<int>(gd.siz_iz);
          line.recv_iptr[s] = iptr;
          line.recv_x[s] = gd.coord_get_x(i, k);
          line.recv_z[s] = gd.coord_get_z(i, k);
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
    sample_raw_host.resize(sample_raw_index.size(), 0.0f);
    if (!sample_raw_index.empty()) {
      CUDACHECK(cudaMalloc(&sample_index_d,
                           sample_raw_index.size() * sizeof(int)));
      CUDACHECK(cudaMemcpy(sample_index_d, sample_raw_index.data(),
                           sample_raw_index.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
      CUDACHECK(cudaMalloc(&sample_raw_d,
                           sample_raw_host.size() * sizeof(float)));
    }

    //----------------------------------------------------------------------
    // Snapshot setup
    //----------------------------------------------------------------------
    for (size_t n = 0; n < params.snapshots.size(); n++) {
      const SnapshotInput& si = params.snapshots[n];
      if (si.save_strain == 1 &&
          (md.kind == MediumKind::ElasticVti ||
           md.kind == MediumKind::ElasticAniso)) {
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

    //----------------------------------------------------------------------
    // Boundary setup on host
    //----------------------------------------------------------------------
    Boundary bdry_holder;
    bdry_holder.load(gd, params.boundary, params.boundary_data, ncmp);

    md.rho_to_slow();

    //----------------------------------------------------------------------
    // Convert host structs to GPU device structs
    //----------------------------------------------------------------------
    gd_t gd_host;
    std::memset(&gd_host, 0, sizeof(gd_host));
    gd_host.type = GD_TYPE_CURV;
    gd_host.ni = gd.ni;
    gd_host.nk = gd.nk;
    gd_host.nx = gd.nx;
    gd_host.nz = gd.nz;
    gd_host.ni1 = gd.ni1;
    gd_host.ni2 = gd.ni2;
    gd_host.nk1 = gd.nk1;
    gd_host.nk2 = gd.nk2;
    gd_host.npoint_ghosts = gd.npoint_ghosts;
    gd_host.fdx_nghosts = gd.fdx_nghosts;
    gd_host.fdz_nghosts = gd.fdz_nghosts;
    gd_host.ncmp = 2;
    gd_host.siz_iz = gd.siz_iz;
    gd_host.siz_icmp = gd.siz_icmp;
    gd_host.x2d = const_cast<float*>(gd.x2d.data());
    gd_host.z2d = const_cast<float*>(gd.z2d.data());
    gd_host.xmin = gd.xmin;
    gd_host.xmax = gd.xmax;
    gd_host.zmin = gd.zmin;
    gd_host.zmax = gd.zmax;
    init_gd_device(&gd_host, &gd_d);

    gdcurv_metric_t metric_host;
    std::memset(&metric_host, 0, sizeof(metric_host));
    metric_host.nx = gd.nx;
    metric_host.nz = gd.nz;
    metric_host.ncmp = 5;
    metric_host.siz_iz = gd.siz_iz;
    metric_host.siz_icmp = gd.siz_icmp;
    metric_host.jac = const_cast<float*>(gd.jac.data());
    metric_host.xi_x = const_cast<float*>(gd.xi_x.data());
    metric_host.xi_z = const_cast<float*>(gd.xi_z.data());
    metric_host.zeta_x = const_cast<float*>(gd.zeta_x.data());
    metric_host.zeta_z = const_cast<float*>(gd.zeta_z.data());
    init_metric_device(&metric_host, &metric_d);

    md_t md_host_struct;
    std::memset(&md_host_struct, 0, sizeof(md_host_struct));
    md_host_struct.nx = md.nx;
    md_host_struct.nz = md.nz;
    md_host_struct.ncmp =
        acoustic ? 2
                 : (md.kind == MediumKind::ElasticVti
                        ? 5
                        : (md.kind == MediumKind::ElasticAniso ? 7 : 3));
    md_host_struct.siz_iz = md.siz_iz;
    md_host_struct.siz_icmp = md.siz_icmp;
    md_host_struct.medium_type = static_cast<int>(md.kind);
    md_host_struct.visco_type = static_cast<int>(md.visco_kind);
    md_host_struct.rho = md.rho.data();
    if (md.kind == MediumKind::AcousticIso) {
      md_host_struct.kappa = vec_data_or_null(md.kappa);
    } else if (md.kind == MediumKind::ElasticIso) {
      md_host_struct.lambda = vec_data_or_null(md.lambda);
      md_host_struct.mu = vec_data_or_null(md.mu);
    } else if (md.kind == MediumKind::ElasticVti) {
      md_host_struct.c11 = vec_data_or_null(md.c11);
      md_host_struct.c13 = vec_data_or_null(md.c13);
      md_host_struct.c33 = vec_data_or_null(md.c33);
      md_host_struct.c55 = vec_data_or_null(md.c55);
    } else if (md.kind == MediumKind::ElasticAniso) {
      md_host_struct.c11 = vec_data_or_null(md.c11);
      md_host_struct.c13 = vec_data_or_null(md.c13);
      md_host_struct.c15 = vec_data_or_null(md.c15);
      md_host_struct.c33 = vec_data_or_null(md.c33);
      md_host_struct.c35 = vec_data_or_null(md.c35);
      md_host_struct.c55 = vec_data_or_null(md.c55);
    }
    md_host_struct.Qs = vec_data_or_null(md.Qs);
    init_md_device(&md_host_struct, &md_d);

    // FD operator stores for every [pair][stage][layer].
    for (int ip = 0; ip < fd.num_of_pairs; ip++) {
      for (int ist = 0; ist < fd.num_rk_stages; ist++) {
        fill_fd_op(fd.pair_fdx_op[ip][ist][0], fdx_store[ip][ist][0],
                   fdx_ops[ip][ist][0]);
        for (int ilay = 0; ilay < fd.num_of_fdz_op; ilay++) {
          fill_fd_op(fd.pair_fdz_op[ip][ist][ilay], fdz_store[ip][ist][ilay],
                     fdz_ops[ip][ist][ilay]);
        }
      }
    }

    fd_t fd_host;
    std::memset(&fd_host, 0, sizeof(fd_host));
    fd_host.num_rk_stages = fd.num_rk_stages;
    fd_host.num_of_pairs = fd.num_of_pairs;
    fd_host.num_of_fdx_op = fd.num_of_fdx_op;
    fd_host.num_of_fdz_op = fd.num_of_fdz_op;
    fd_host.fdx_max_len = fd.fdx_max_len;
    fd_host.fdz_max_len = fd.fdz_max_len;
    fd_host.fdx_max_half_len = fd.fdx_max_half_len;
    fd_host.fdz_max_half_len = fd.fdz_max_half_len;
    fd_host.fdx_nghosts = fd.fdx_nghosts;
    fd_host.fdz_nghosts = fd.fdz_nghosts;
    float rk_a[4] = {fd.rk_a[0], fd.rk_a[1], fd.rk_a[2], 0.0f};
    float rk_b[4] = {fd.rk_b[0], fd.rk_b[1], fd.rk_b[2], fd.rk_b[3]};
    float rk_rhs_time[4] = {fd.rk_rhs_time[0], fd.rk_rhs_time[1],
                            fd.rk_rhs_time[2], fd.rk_rhs_time[3]};
    fd_host.rk_a = rk_a;
    fd_host.rk_b = rk_b;
    fd_host.rk_rhs_time = rk_rhs_time;
    init_fd_device(&fd_host, &fd_wav_d);

    src_t src_host;
    std::memset(&src_host, 0, sizeof(src_host));
    src_host.total_number = src.total_number;
    src_host.max_nt = src.max_nt;
    src_host.max_stage = src.max_stage;
    src_host.max_ext = src.max_ext;
    src_host.it = 0;
    src_host.istage = 0;
    std::snprintf(src_host.evtnm, CONST_MAX_STRLEN, "%s", src.evtnm.c_str());
    src_host.si = vec_data_or_null(src.si);
    src_host.sk = vec_data_or_null(src.sk);
    src_host.it_begin = vec_data_or_null(src.it_begin);
    src_host.it_end = vec_data_or_null(src.it_end);
    src_host.ext_num = vec_data_or_null(src.ext_num);
    src_host.ext_indx = vec_data_or_null(src.ext_indx);
    src_host.ext_coef = vec_data_or_null(src.ext_coef);
    src_host.force_actived = src.force_actived;
    src_host.moment_actived = src.moment_actived;
    src_host.Fx = vec_data_or_null(src.Fx);
    src_host.Fz = vec_data_or_null(src.Fz);
    src_host.Mxx = vec_data_or_null(src.Mxx);
    src_host.Mzz = vec_data_or_null(src.Mzz);
    src_host.Mxz = vec_data_or_null(src.Mxz);
    init_src_device(&src_host, &src_d);

    bdry_t bdry_host;
    std::memset(&bdry_host, 0, sizeof(bdry_host));
    bdry_host.nx = gd.nx;
    bdry_host.nz = gd.nz;
    bdry_host.is_enable_pml = bdry_holder.is_enable_pml;
    bdry_host.is_enable_free = bdry_holder.is_enable_free;
    bdry_host.is_enable_ablexp = bdry_holder.is_enable_ablexp;
    for (int idim = 0; idim < 2; idim++) {
      for (int iside = 0; iside < 2; iside++) {
        bdry_host.is_sides_pml[idim][iside] =
            bdry_holder.is_sides_pml[idim][iside];
        bdry_host.is_sides_free[idim][iside] =
            bdry_holder.is_sides_free[idim][iside];
        bdry_host.is_sides_ablexp[idim][iside] =
            bdry_holder.is_sides_ablexp[idim][iside];
        const PmlSide& ps = bdry_holder.pml[idim][iside];
        bdry_host.num_of_layers[idim][iside] = ps.num_layers;
        bdry_host.ni1[idim][iside] = ps.ni1;
        bdry_host.ni2[idim][iside] = ps.ni2;
        bdry_host.nk1[idim][iside] = ps.nk1;
        bdry_host.nk2[idim][iside] = ps.nk2;
        if (ps.is_pml == 1) {
          bdry_host.A[idim][iside] = const_cast<float*>(ps.A.data());
          bdry_host.B[idim][iside] = const_cast<float*>(ps.B.data());
          bdry_host.D[idim][iside] = const_cast<float*>(ps.D.data());
        }
        bdrypml_auxvar_t& av = bdry_host.auxvar[idim][iside];
        av.nx = ps.aux_nx;
        av.nz = ps.aux_nz;
        av.ncmp = ps.aux_ncmp;
        av.nlevel = 4;
        av.siz_iz = ps.aux_siz_iz;
        av.siz_icmp = ps.aux_siz_icmp;
        av.siz_ilevel = ps.aux_siz_ilevel;
        av.Vx_pos = ps.aux_pos[0];
        av.Vz_pos = ps.aux_pos[1];
        av.Txx_pos = ps.aux_pos[2];
        av.Tzz_pos = ps.aux_pos[3];
        av.Txz_pos = ps.aux_pos[4];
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
    bdry_host.ablexp_Ex = const_cast<float*>(bdry_holder.ablexp_Ex.data());
    bdry_host.ablexp_Ez = const_cast<float*>(bdry_holder.ablexp_Ez.data());
    bdry_host.vecVx2Vz2 = const_cast<float*>(bdry_holder.vecVx2Vz.data());
    init_bdry_device(&gd_host, &bdry_host, &bdry_d);

    // Wavefield device buffer: 4 levels (pre, tmp, rhs, end)
    wav_t wav_host;
    std::memset(&wav_host, 0, sizeof(wav_host));
    wav_host.ncmp = ncmp;
    wav_host.nx = gd.nx;
    wav_host.nz = gd.nz;
    wav_host.nlevel = 4;
    wav_host.siz_iz = gd.siz_iz;
    wav_host.siz_icmp = gd.siz_icmp;
    wav_host.siz_ilevel = siz_icmp * ncmp;
    wav_host.Vx_pos = 0;
    wav_host.Vz_pos = siz_icmp;
    wav_host.Txx_pos = 2 * siz_icmp;
    wav_host.Tzz_pos = 3 * siz_icmp;
    wav_host.Txz_pos = 4 * siz_icmp;
    wav_host.Vx_seq = 0;
    wav_host.Vz_seq = 1;
    wav_host.Txx_seq = 2;
    wav_host.Tzz_seq = 3;
    wav_host.Txz_seq = 4;
    init_wave_device(&wav_host, &wav_d);

    w_pre_d = wav_d.v4d + wav_d.siz_ilevel * 0;
    w_tmp_d = wav_d.v4d + wav_d.siz_ilevel * 1;
    w_rhs_d = wav_d.v4d + wav_d.siz_ilevel * 2;
    w_end_d = wav_d.v4d + wav_d.siz_ilevel * 3;

    // Set PML auxiliary level pointers after initialization.
    if (bdry_d.is_enable_pml == 1) {
      for (int idim = 0; idim < CONST_NDIM; idim++) {
        for (int iside = 0; iside < 2; iside++) {
          if (bdry_d.is_sides_pml[idim][iside] == 1) {
            bdrypml_auxvar_t* auxvar_d = &(bdry_d.auxvar[idim][iside]);
            auxvar_d->pre = auxvar_d->var + auxvar_d->siz_ilevel * 0;
            auxvar_d->tmp = auxvar_d->var + auxvar_d->siz_ilevel * 1;
            auxvar_d->rhs = auxvar_d->var + auxvar_d->siz_ilevel * 2;
            auxvar_d->end = auxvar_d->var + auxvar_d->siz_ilevel * 3;
          }
        }
      }
    }

    if (halo_active_mpi) {
      halo_xcount = static_cast<size_t>(ncmp) *
                    static_cast<size_t>(gd.nz) * 3;
      halo_zcount = static_cast<size_t>(ncmp) * 3 *
                    static_cast<size_t>(gd.nx);
      for (int i = 0; i < 2; i++) {
        CUDACHECK(cudaMalloc(&halo_send_x[i], halo_xcount * sizeof(float)));
        CUDACHECK(cudaMalloc(&halo_recv_x[i], halo_xcount * sizeof(float)));
        CUDACHECK(cudaMalloc(&halo_send_z[i], halo_zcount * sizeof(float)));
        CUDACHECK(cudaMalloc(&halo_recv_z[i], halo_zcount * sizeof(float)));
      }
    }

    w_end_host.assign(siz_ilevel, 0.0f);
    init_chunk_storage();
  }

  ~Impl() {
    if (sample_index_d) cudaFree(sample_index_d);
    if (sample_raw_d) cudaFree(sample_raw_d);
    if (halo_active_mpi) {
      for (int i = 0; i < 2; i++) {
        if (halo_send_x[i]) cudaFree(halo_send_x[i]);
        if (halo_recv_x[i]) cudaFree(halo_recv_x[i]);
        if (halo_send_z[i]) cudaFree(halo_send_z[i]);
        if (halo_recv_z[i]) cudaFree(halo_recv_z[i]);
      }
    }
    dealloc_md_device(md_d);
    dealloc_fd_device(fd_wav_d);
    dealloc_metric_device(metric_d);
    dealloc_src_device(src_d);
    dealloc_bdry_device(bdry_d);
    dealloc_wave_device(wav_d);
  }

  float* halo_level_d(int stage_kind) {
    if (stage_kind < 0 || stage_kind > 2) {
      throw std::runtime_error("halo invalid stage_kind");
    }
    return (stage_kind == 2) ? w_end_d : w_tmp_d;
  }

  void halo_begin() {
    if (!halo_active_mpi) return;
    halo_x_reqs.clear();
    const Grid& g = gd_copy;
    if (g.neigh_x_low >= 0) {
      MPI_Request req;
      MPI_Irecv(halo_recv_x[0], static_cast<int>(halo_xcount), MPI_FLOAT,
                g.neigh_x_low, 101, MPI_COMM_WORLD, &req);
      halo_x_reqs.push_back(req);
    }
    if (g.neigh_x_high >= 0) {
      MPI_Request req;
      MPI_Irecv(halo_recv_x[1], static_cast<int>(halo_xcount), MPI_FLOAT,
                g.neigh_x_high, 102, MPI_COMM_WORLD, &req);
      halo_x_reqs.push_back(req);
    }
  }

  void halo_send(int stage_kind) {
    if (!halo_active_mpi) return;
    const Grid& g = gd_copy;
    float* w = halo_level_d(stage_kind);
    halo_pack_x_apply_device(
        w, ncmp, g.nz, g.siz_iz, g.siz_icmp, g.ni1, g.ni2, halo_send_x[0],
        halo_send_x[1], g.neigh_x_low >= 0, g.neigh_x_high >= 0);
    CUDACHECK(cudaStreamSynchronize(0));
    if (g.neigh_x_low >= 0) {
      MPI_Request req;
      MPI_Isend(halo_send_x[0], static_cast<int>(halo_xcount), MPI_FLOAT,
                g.neigh_x_low, 102, MPI_COMM_WORLD, &req);
      halo_x_reqs.push_back(req);
    }
    if (g.neigh_x_high >= 0) {
      MPI_Request req;
      MPI_Isend(halo_send_x[1], static_cast<int>(halo_xcount), MPI_FLOAT,
                g.neigh_x_high, 101, MPI_COMM_WORLD, &req);
      halo_x_reqs.push_back(req);
    }
  }

  void halo_finish(int stage_kind) {
    if (!halo_active_mpi) return;
    const Grid& g = gd_copy;
    if (!halo_x_reqs.empty()) {
      MPI_Waitall(static_cast<int>(halo_x_reqs.size()), halo_x_reqs.data(),
                  MPI_STATUSES_IGNORE);
      halo_x_reqs.clear();
    }
    float* w = halo_level_d(stage_kind);
    halo_unpack_x_apply_device(
        w, ncmp, g.nx, g.nz, g.siz_iz, g.siz_icmp, halo_recv_x[0],
        halo_recv_x[1], g.neigh_x_low >= 0, g.neigh_x_high >= 0);

    halo_z_reqs.clear();
    if (g.neigh_z_low >= 0) {
      MPI_Request req;
      MPI_Irecv(halo_recv_z[0], static_cast<int>(halo_zcount), MPI_FLOAT,
                g.neigh_z_low, 104, MPI_COMM_WORLD, &req);
      halo_z_reqs.push_back(req);
    }
    if (g.neigh_z_high >= 0) {
      MPI_Request req;
      MPI_Irecv(halo_recv_z[1], static_cast<int>(halo_zcount), MPI_FLOAT,
                g.neigh_z_high, 103, MPI_COMM_WORLD, &req);
      halo_z_reqs.push_back(req);
    }
    halo_pack_z_apply_device(
        w, ncmp, g.nx, g.siz_iz, g.siz_icmp, g.nk1, g.nk2, halo_send_z[0],
        halo_send_z[1], g.neigh_z_low >= 0, g.neigh_z_high >= 0);
    CUDACHECK(cudaStreamSynchronize(0));
    if (g.neigh_z_low >= 0) {
      MPI_Request req;
      MPI_Isend(halo_send_z[0], static_cast<int>(halo_zcount), MPI_FLOAT,
                g.neigh_z_low, 103, MPI_COMM_WORLD, &req);
      halo_z_reqs.push_back(req);
    }
    if (g.neigh_z_high >= 0) {
      MPI_Request req;
      MPI_Isend(halo_send_z[1], static_cast<int>(halo_zcount), MPI_FLOAT,
                g.neigh_z_high, 104, MPI_COMM_WORLD, &req);
      halo_z_reqs.push_back(req);
    }
    if (!halo_z_reqs.empty()) {
      MPI_Waitall(static_cast<int>(halo_z_reqs.size()), halo_z_reqs.data(),
                  MPI_STATUSES_IGNORE);
      halo_z_reqs.clear();
    }
    halo_unpack_z_apply_device(
        w, ncmp, g.nx, g.nz, g.siz_iz, g.siz_icmp, halo_recv_z[0],
        halo_recv_z[1], g.neigh_z_low >= 0, g.neigh_z_high >= 0);
    CUDACHECK(cudaStreamSynchronize(0));
  }

  void apply_ablexp() {
    if (bdry_d.is_enable_ablexp == 1) {
      bdry_ablexp_apply_device(bdry_d, &gd_d, w_end_d, wav_d.ncmp);
    }
  }

  void rk_combine(float coef_a, float coef_b, int stage_kind) {
    auto launch_update = [&](size_t size, float coef, float* out,
                             float* in1, float* in2) {
      dim3 block(256);
      dim3 grid;
      grid.x = (size + block.x - 1) / block.x;
      wav_update<<<grid, block>>>(size, coef, out, in1, in2);
    };
    auto launch_update_end = [&](size_t size, float coef, float* out,
                                 float* in2) {
      dim3 block(256);
      dim3 grid;
      grid.x = (size + block.x - 1) / block.x;
      wav_update_end<<<grid, block>>>(size, coef, out, in2);
    };
    if (stage_kind == 0) {
      launch_update(wav_d.siz_ilevel, coef_a, w_tmp_d, w_pre_d, w_rhs_d);
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            if (bdry_d.is_sides_pml[idim][iside] == 1) {
              bdrypml_auxvar_t* auxvar_d = &bdry_d.auxvar[idim][iside];
              launch_update(auxvar_d->siz_ilevel, coef_a, auxvar_d->tmp,
                            auxvar_d->pre, auxvar_d->rhs);
            }
          }
        }
      }
      launch_update(wav_d.siz_ilevel, coef_b, w_end_d, w_pre_d, w_rhs_d);
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            if (bdry_d.is_sides_pml[idim][iside] == 1) {
              bdrypml_auxvar_t* auxvar_d = &bdry_d.auxvar[idim][iside];
              launch_update(auxvar_d->siz_ilevel, coef_b, auxvar_d->end,
                            auxvar_d->pre, auxvar_d->rhs);
            }
          }
        }
      }
    } else if (stage_kind == 1) {
      launch_update(wav_d.siz_ilevel, coef_a, w_tmp_d, w_pre_d, w_rhs_d);
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            if (bdry_d.is_sides_pml[idim][iside] == 1) {
              bdrypml_auxvar_t* auxvar_d = &bdry_d.auxvar[idim][iside];
              launch_update(auxvar_d->siz_ilevel, coef_a, auxvar_d->tmp,
                            auxvar_d->pre, auxvar_d->rhs);
            }
          }
        }
      }
      launch_update_end(wav_d.siz_ilevel, coef_b, w_end_d, w_rhs_d);
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            if (bdry_d.is_sides_pml[idim][iside] == 1) {
              bdrypml_auxvar_t* auxvar_d = &bdry_d.auxvar[idim][iside];
              launch_update_end(auxvar_d->siz_ilevel, coef_b, auxvar_d->end,
                                auxvar_d->rhs);
            }
          }
        }
      }
    } else if (stage_kind == 2) {
      launch_update_end(wav_d.siz_ilevel, coef_b, w_end_d, w_rhs_d);
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            if (bdry_d.is_sides_pml[idim][iside] == 1) {
              bdrypml_auxvar_t* auxvar_d = &bdry_d.auxvar[idim][iside];
              launch_update_end(auxvar_d->siz_ilevel, coef_b, auxvar_d->end,
                                auxvar_d->rhs);
            }
          }
        }
      }
    } else {
      throw std::runtime_error("rk_combine invalid stage_kind");
    }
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
    bool need_snapshot = false;
    for (const auto& snap : snapshots) {
      if (it >= snap.it1) {
        int snap_it_mod = (it - snap.it1) % snap.dit;
        int snap_it_num = (it - snap.it1) / snap.dit;
        int snap_steps = (nt_total - snap.it1) / snap.dit;
        if (snap_it_num <= snap_steps && snap_it_mod == 0) {
          need_snapshot = true;
          break;
        }
      }
    }
    if (need_snapshot) {
      cudaError_t copy_err = cudaMemcpy(w_end_host.data(), w_end_d,
                                        siz_ilevel * sizeof(float),
                                        cudaMemcpyDeviceToHost);
      CUDACHECK(copy_err);
      for (size_t k = 0; k < sample_raw_index.size(); k++) {
        sample_raw_host[k] =
            w_end_host[static_cast<size_t>(sample_raw_index[k])];
      }
    } else if (!sample_raw_index.empty()) {
      gather_sample_apply_device(w_end_d, sample_index_d, sample_raw_d,
                                 sample_raw_index.size());
      CUDACHECK(cudaStreamSynchronize(0));
      cudaError_t copy_err =
          cudaMemcpy(sample_raw_host.data(), sample_raw_d,
                     sample_raw_host.size() * sizeof(float),
                     cudaMemcpyDeviceToHost);
      CUDACHECK(copy_err);
    }

    // Receiver sampling (locally owned stations only).
    size_t raw = 0;
    for (size_t ir = 0; ir < owned_receiver_indices.size(); ir++) {
      const ReceiverInfo& r =
          receivers[static_cast<size_t>(owned_receiver_indices[ir])];
      float Lx2 = r.di;
      float Lx1 = 1.0f - Lx2;
      float Lz2 = r.dk;
      float Lz1 = 1.0f - Lz2;
      for (int icmp = 0; icmp < ncmp; icmp++) {
        size_t out_idx = (ir * ncmp + icmp) * cap + local;
        float s0 = sample_raw_host[raw++];
        float s1 = sample_raw_host[raw++];
        float s2 = sample_raw_host[raw++];
        float s3 = sample_raw_host[raw++];
        chunk.receivers[out_idx] =
            s0 * Lx1 * Lz1 +
            s1 * Lx2 * Lz1 +
            s2 * Lx1 * Lz2 +
            s3 * Lx2 * Lz2;
      }
    }

    // Line sampling (locally owned line points only).
    for (size_t ln = 0; ln < lines.size(); ln++) {
      const auto& samples = local_line_samples[ln];
      std::vector<float>& dst = chunk.lines[ln];
      for (size_t ir = 0; ir < samples.size(); ir++) {
        for (int icmp = 0; icmp < ncmp; icmp++) {
          size_t out_idx = (ir * ncmp + icmp) * cap + local;
          dst[out_idx] = sample_raw_host[raw++];
        }
      }
    }
    const float* w_end = w_end_host.data();

    // Snapshots (local intersection block only).
    for (size_t sn = 0; sn < snapshots.size(); sn++) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      int snap_it1 = snap.it1;
      int snap_dit = snap.dit;
      int snap_it_mod = (it - snap_it1) % snap_dit;
      int snap_it_num = (it - snap_it1) / snap_dit;
      int snap_steps = (nt_total - snap_it1) / snap_dit;
      if (it >= snap_it1 && snap_it_num <= snap_steps &&
          snap_it_mod == 0) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.times.push_back(t_end);
        if (!lb.active || lb.lni <= 0 || lb.lnk <= 0) continue;
        size_t frame_elems =
            static_cast<size_t>(lb.lni) * static_cast<size_t>(lb.lnk);
        auto pack_frame = [&](const float* comp, std::vector<float>& out) {
          size_t old = out.size();
          out.resize(old + frame_elems);
          float* dst = out.data() + old;
          size_t idx = 0;
          for (int n3 = 0; n3 < lb.lnk; n3++) {
            int k = lb.k1 + n3 * lb.dk;
            for (int n1 = 0; n1 < lb.lni; n1++) {
              int i = lb.i1 + n1 * lb.di;
              size_t iptr = static_cast<size_t>(i) +
                            static_cast<size_t>(k) *
                                static_cast<size_t>(siz_iz);
              dst[idx++] = comp[iptr];
            }
          }
        };
        const float* Vx_p = w_end + 0 * siz_icmp;
        const float* Vz_p = w_end + 1 * siz_icmp;
        const float* Txx_p = w_end + 2 * siz_icmp;
        const float* Tzz_p = (is_acoustic ? w_end + 2 * siz_icmp
                                          : w_end + 3 * siz_icmp);
        const float* Txz_p = (is_acoustic ? w_end + 2 * siz_icmp
                                          : w_end + 4 * siz_icmp);
        if (snap.out_vel == 1) {
          pack_frame(Vx_p, sc.Vx);
          pack_frame(Vz_p, sc.Vz);
        }
        if (snap.out_stress == 1) {
          if (is_acoustic) {
            pack_frame(Txx_p, sc.Tii);
          } else {
            pack_frame(Txx_p, sc.Txx);
            pack_frame(Tzz_p, sc.Tzz);
            pack_frame(Txz_p, sc.Txz);
          }
        }
        if (snap.out_strain == 1 && !is_acoustic) {
          size_t old = sc.Exx.size();
          sc.Exx.resize(old + frame_elems);
          sc.Ezz.resize(old + frame_elems);
          sc.Exz.resize(old + frame_elems);
          float* dst_exx = sc.Exx.data() + old;
          float* dst_ezz = sc.Ezz.data() + old;
          float* dst_exz = sc.Exz.data() + old;
          size_t idx = 0;
          for (int n3 = 0; n3 < lb.lnk; n3++) {
            int k = lb.k1 + n3 * lb.dk;
            for (int n1 = 0; n1 < lb.lni; n1++) {
              int i = lb.i1 + n1 * lb.di;
              size_t iptr = static_cast<size_t>(i) +
                            static_cast<size_t>(k) *
                                static_cast<size_t>(siz_iz);
              float lam_l = md_host->lambda[iptr];
              float mu_l = md_host->mu[iptr];
              float E1 = (lam_l + mu_l) /
                         (mu_l * (3.0f * lam_l + 2.0f * mu_l));
              float E2 = -lam_l /
                         (2.0f * mu_l * (3.0f * lam_l + 2.0f * mu_l));
              float E3 = 1.0f / mu_l;
              float E0 = E2 * (Txx_p[iptr] + Tzz_p[iptr]);
              dst_exx[idx] = E0 - (E2 - E1) * Txx_p[iptr];
              dst_ezz[idx] = E0 - (E2 - E1) * Tzz_p[iptr];
              dst_exz[idx] = 0.5f * E3 * Txz_p[iptr];
              idx++;
            }
          }
        }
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
    if (n != chunk_steps) {
      const size_t recv_slots =
          owned_receiver_indices.size() * static_cast<size_t>(ncmp);
      std::vector<float> recv_compact(recv_slots * static_cast<size_t>(n));
      for (size_t slot = 0; slot < recv_slots; slot++) {
        if (n > 0) {
          std::memcpy(recv_compact.data() + slot * static_cast<size_t>(n),
                      chunk.receivers.data() + slot * cap,
                      static_cast<size_t>(n) * sizeof(float));
        }
      }
      chunk.receivers.swap(recv_compact);
      for (size_t l = 0; l < lines.size(); l++) {
        const size_t ln_slots =
            local_line_samples[l].size() * static_cast<size_t>(ncmp);
        std::vector<float> line_compact(ln_slots * static_cast<size_t>(n));
        for (size_t slot = 0; slot < ln_slots; slot++) {
          if (n > 0) {
            std::memcpy(line_compact.data() + slot * static_cast<size_t>(n),
                        chunk.lines[l].data() + slot * cap,
                        static_cast<size_t>(n) * sizeof(float));
          }
        }
        chunk.lines[l].swap(line_compact);
      }
    }
    copy_local_snapshots();
    chunk_open = false;
    chunk_len = 0;
    return chunk;
  }

  void zero_edge() {
    zero_edge_apply_device(w_rhs_d, ncmp, gd_d.nx, gd_d.nz, gd_d.ni1,
                           gd_d.ni2, gd_d.nk1, gd_d.nk2);
  }

  void rotate_levels() {
    float* w_cur_d = w_pre_d;
    w_pre_d = w_end_d;
    w_end_d = w_cur_d;
    if (bdry_d.is_enable_pml == 1) {
      for (int idim = 0; idim < CONST_NDIM; idim++) {
        for (int iside = 0; iside < 2; iside++) {
          bdrypml_auxvar_t* auxvar_d = &bdry_d.auxvar[idim][iside];
          auxvar_d->cur = auxvar_d->pre;
          auxvar_d->pre = auxvar_d->end;
          auxvar_d->end = auxvar_d->cur;
        }
      }
    }
  }

  void onestage(int it, int istage) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("onestage step index out of range");
    }
    if (istage < 0 || istage >= fd.num_rk_stages) {
      throw std::runtime_error("onestage RK stage index out of range");
    }
    float* w_cur_d;
    if (istage == 0) {
      w_cur_d = w_pre_d;
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            bdry_d.auxvar[idim][iside].cur =
                bdry_d.auxvar[idim][iside].pre;
          }
        }
      }
    } else {
      w_cur_d = w_tmp_d;
      if (bdry_d.is_enable_pml == 1) {
        for (int idim = 0; idim < CONST_NDIM; idim++) {
          for (int iside = 0; iside < 2; iside++) {
            bdry_d.auxvar[idim][iside].cur =
                bdry_d.auxvar[idim][iside].tmp;
          }
        }
      }
    }

    src_d.it = it;
    src_d.istage = istage;

    int ipair = it % fd.num_of_pairs;
    fd_op_t* fdx_op = &fdx_ops[ipair][istage][0];
    fd_op_t* fdz_op = &fdz_ops[ipair][istage][0];
    switch (md_d.medium_type) {
      case CONST_MEDIUM_ELASTIC_ISO: {
        sv_curv_col_el_iso_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_wav_d, gd_d, metric_d, md_d, bdry_d,
            src_d, fd.num_of_fdx_op, fdx_op, fd.num_of_fdz_op, fdz_op,
            fd.fdz_max_len);
        break;
      }
      case CONST_MEDIUM_ELASTIC_VTI: {
        sv_curv_col_el_vti_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_wav_d, gd_d, metric_d, md_d, bdry_d,
            src_d, fd.num_of_fdx_op, fdx_op, fd.num_of_fdz_op, fdz_op,
            fd.fdz_max_len);
        break;
      }
      case CONST_MEDIUM_ELASTIC_ANISO: {
        sv_curv_col_el_aniso_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_wav_d, gd_d, metric_d, md_d, bdry_d,
            src_d, fd.num_of_fdx_op, fdx_op, fd.num_of_fdz_op, fdz_op,
            fd.fdz_max_len);
        break;
      }
      case CONST_MEDIUM_ACOUSTIC_ISO: {
        sv_curv_col_ac_iso_onestage(
            w_cur_d, w_rhs_d, wav_d, fd_wav_d, gd_d, metric_d, md_d, bdry_d,
            src_d, fd.num_of_fdx_op, fdx_op, fd.num_of_fdz_op, fdz_op,
            fd.fdz_max_len);
        break;
      }
      default:
        throw std::runtime_error("Unsupported medium type in CUDA driver");
    }
    CUDACHECK(cudaDeviceSynchronize());
  }
};

Simulation::Simulation(Grid gd, Medium& md, Source src,
                       const SimulationParams& params)
    : impl_(new Impl(gd, md, src, params)) {}

Simulation::~Simulation() = default;

void Simulation::onestage(int it, int istage) {
  impl_->onestage(it, istage);
}

void Simulation::rk_combine(float coef_a, float coef_b, int stage_kind) {
  impl_->rk_combine(coef_a, coef_b, stage_kind);
}

void Simulation::apply_ablexp() {
  impl_->apply_ablexp();
}

void Simulation::zero_edge() {
  impl_->zero_edge();
}

void Simulation::rotate_levels() {
  impl_->rotate_levels();
}

void Simulation::sample_step(int it) {
  impl_->sample_step(it);
}

const SimulationChunk& Simulation::finish_chunk() {
  return impl_->finish_chunk();
}
std::vector<float> Simulation::debug_wavefield(int level) const {
  float* p = nullptr;
  switch (level) {
    case 0: p = impl_->w_pre_d; break;
    case 1: p = impl_->w_tmp_d; break;
    case 2: p = impl_->w_rhs_d; break;
    case 3: p = impl_->w_end_d; break;
    default: throw std::runtime_error("debug_wavefield invalid level");
  }
  std::vector<float> host(impl_->siz_ilevel);
  if (!host.empty()) {
    CUDACHECK(cudaMemcpy(host.data(), p, host.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
  }
  return host;
}

int Simulation::steps() const { return impl_->nt_total; }
int Simulation::ncmp() const { return impl_->ncmp; }
int Simulation::medium_type() const { return impl_->md_d.medium_type; }
int Simulation::visco_type() const { return impl_->md_d.visco_type; }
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
void Simulation::halo_pack_x(int stage_kind, float* left, float* right) const {
  if (!halo_active()) return;
  const Impl* im = impl_.get();
  const Grid& g = im->gd_copy;
  const float* wd = (stage_kind == 2) ? im->w_end_d : im->w_tmp_d;
  std::vector<float> host(im->siz_ilevel);
  CUDACHECK(cudaMemcpy(host.data(), wd, host.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  const int ncmp = im->ncmp;
  const size_t siz_iz = g.siz_iz;
  const size_t siz_icmp = g.siz_icmp;
  if (g.neigh_x_low >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      const float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int k = 0; k < g.nz; k++) {
        const float* p = base + static_cast<size_t>(k) * siz_iz + g.ni1;
        left[pos++] = p[0];
        left[pos++] = p[1];
        left[pos++] = p[2];
      }
    }
  }
  if (g.neigh_x_high >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      const float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int k = 0; k < g.nz; k++) {
        const float* p = base + static_cast<size_t>(k) * siz_iz +
                         (g.ni2 - 2);
        right[pos++] = p[0];
        right[pos++] = p[1];
        right[pos++] = p[2];
      }
    }
  }
}
void Simulation::halo_unpack_x(int stage_kind, const float* left,
                               const float* right) {
  if (!halo_active()) return;
  Impl* im = impl_.get();
  const Grid& g = im->gd_copy;
  float* wd = (stage_kind == 2) ? im->w_end_d : im->w_tmp_d;
  std::vector<float> host(im->siz_ilevel);
  CUDACHECK(cudaMemcpy(host.data(), wd, host.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  const int ncmp = im->ncmp;
  const size_t siz_iz = g.siz_iz;
  const size_t siz_icmp = g.siz_icmp;
  if (g.neigh_x_low >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int k = 0; k < g.nz; k++) {
        float* p = base + static_cast<size_t>(k) * siz_iz;
        p[0] = left[pos++];
        p[1] = left[pos++];
        p[2] = left[pos++];
      }
    }
  }
  if (g.neigh_x_high >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int k = 0; k < g.nz; k++) {
        float* p = base + static_cast<size_t>(k) * siz_iz +
                   (g.nx - 3);
        p[0] = right[pos++];
        p[1] = right[pos++];
        p[2] = right[pos++];
      }
    }
  }
  CUDACHECK(cudaMemcpy(wd, host.data(), host.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
}
void Simulation::halo_pack_z(int stage_kind, float* low, float* high) const {
  if (!halo_active()) return;
  const Impl* im = impl_.get();
  const Grid& g = im->gd_copy;
  const float* wd = (stage_kind == 2) ? im->w_end_d : im->w_tmp_d;
  std::vector<float> host(im->siz_ilevel);
  CUDACHECK(cudaMemcpy(host.data(), wd, host.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  const int ncmp = im->ncmp;
  const size_t siz_iz = g.siz_iz;
  const size_t siz_icmp = g.siz_icmp;
  if (g.neigh_z_low >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      const float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int r = 0; r < 3; r++) {
        const float* row =
            base + static_cast<size_t>(g.nk1 + r) * siz_iz;
        for (int i = 0; i < g.nx; i++) low[pos++] = row[i];
      }
    }
  }
  if (g.neigh_z_high >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      const float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int r = 0; r < 3; r++) {
        const float* row =
            base + static_cast<size_t>(g.nk2 - 2 + r) * siz_iz;
        for (int i = 0; i < g.nx; i++) high[pos++] = row[i];
      }
    }
  }
}
void Simulation::halo_unpack_z(int stage_kind, const float* low,
                               const float* high) {
  if (!halo_active()) return;
  Impl* im = impl_.get();
  const Grid& g = im->gd_copy;
  float* wd = (stage_kind == 2) ? im->w_end_d : im->w_tmp_d;
  std::vector<float> host(im->siz_ilevel);
  CUDACHECK(cudaMemcpy(host.data(), wd, host.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  const int ncmp = im->ncmp;
  const size_t siz_iz = g.siz_iz;
  const size_t siz_icmp = g.siz_icmp;
  if (g.neigh_z_low >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int r = 0; r < 3; r++) {
        float* row = base + static_cast<size_t>(r) * siz_iz;
        for (int i = 0; i < g.nx; i++) row[i] = low[pos++];
      }
    }
  }
  if (g.neigh_z_high >= 0) {
    size_t pos = 0;
    for (int ic = 0; ic < ncmp; ic++) {
      float* base = host.data() + static_cast<size_t>(ic) * siz_icmp;
      for (int r = 0; r < 3; r++) {
        float* row = base + static_cast<size_t>(g.nz - 3 + r) * siz_iz;
        for (int i = 0; i < g.nx; i++) row[i] = high[pos++];
      }
    }
  }
  CUDACHECK(cudaMemcpy(wd, host.data(), host.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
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
