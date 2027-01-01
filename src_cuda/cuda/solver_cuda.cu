/*
 * CUDA simulation object for cgfd2d: persistent device state plus
 * time-stepping operators and output sampling.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include "simulation.hpp"

#include "constants.h"
#include "fd_t.h"
#include "cuda_common.h"
#include <cuda_fp16.h>
#include "lowmem.cuh"
#include "inner_drp.cuh"

#include "sv_curv_col_el_iso_gpu.h"
#include "sv_curv_col_el_vti_gpu.h"
#include "sv_curv_col_el_aniso_gpu.h"
#include "sv_curv_col_ac_iso_gpu.h"
#include "sv_curv_col_vis_iso_gpu.h"
#include "sv_curv_col_boundary_gpu.cuh"
#include "halo_exchange.cuh"

namespace cgfd2d {

namespace {


int local_rank_from_env() {
  const char* keys[] = {
      "OMPI_COMM_WORLD_LOCAL_RANK",
      "PMI_LOCAL_RANK",
      "SLURM_LOCALID",
  };
  for (const char* key : keys) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || *raw == '\0') continue;
    char* end = nullptr;
    long value = std::strtol(raw, &end, 10);
    if (end == raw) continue;
    if (value >= 0) return static_cast<int>(value);
  }
  return -1;
}

int mpi_local_rank_cpp(int mpi_rank, int mpi_size) {
  const int env_rank = local_rank_from_env();
  if (env_rank >= 0) return env_rank;
  if (mpi_size <= 1) return mpi_rank >= 0 ? mpi_rank : 0;
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    int provided = 0;
    MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
  }
  char local_name[MPI_MAX_PROCESSOR_NAME];
  std::memset(local_name, 0, sizeof(local_name));
  int name_len = 0;
  MPI_Get_processor_name(local_name, &name_len);
  int world_size = 0;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  if (world_size <= 1) return 0;
  std::vector<char> mine(MPI_MAX_PROCESSOR_NAME, '\0');
  std::strncpy(mine.data(), local_name, MPI_MAX_PROCESSOR_NAME - 1);
  std::vector<char> all(
      static_cast<size_t>(world_size) * MPI_MAX_PROCESSOR_NAME, '\0');
  MPI_Allgather(
      mine.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
      all.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, MPI_COMM_WORLD);
  int local_rank = 0;
  for (int r = 0; r < world_rank; ++r) {
    const char* other = all.data()
        + static_cast<size_t>(r) * MPI_MAX_PROCESSOR_NAME;
    if (std::strncmp(other, local_name, MPI_MAX_PROCESSOR_NAME) == 0) {
      ++local_rank;
    }
  }
  return local_rank;
}

enum BufferIndex : int {
  kBufWave = 0,
  kBufMetricJac, kBufMetricXiX, kBufMetricXiZ,
  kBufMetricZetaX, kBufMetricZetaZ,
  kBufMdRho, kBufMdKappa, kBufMdLambda, kBufMdMu,
  kBufMdC11, kBufMdC13, kBufMdC15,
  kBufMdC33, kBufMdC35, kBufMdC55,
  kBufSourceMask, kBufSourceCombine,
  kBufSrcItBegin, kBufSrcItEnd, kBufSrcExtNum, kBufSrcExtIndx,
  kBufSrcExtCoef, kBufSrcFx, kBufSrcFz,
  kBufSrcMxx, kBufSrcMzz, kBufSrcMxz,
  kBufBoundaryVec, kBufBoundaryEx, kBufBoundaryEz,
  kBufPmlA = 31,
  kBufFdFdxIndx = 43,
  kBufFdFdxShift = 44,
  kBufFdFdzIndx = 45,
  kBufFdFdzShift = 46,
  kBufFdFdzLen = 47,
  kBufHaloSendX = 48,
  kBufHaloRecvX = 49,
  kBufHaloSendZ = 50,
  kBufHaloRecvZ = 51,
  kBufSampleIndex = 52,
  kBufSampleWeights = 53,
  kBufSampleAccum = 54,
  kBufPmlAux = 55,
  kBufScales = 56,
  kBufSnapshotBase = 57,
};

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

template <bool UseFP16>
__device__ __forceinline__ float sample_load_index(
    const float* w_end, size_t idx, size_t siz_icmp,
    const float* scales) {
  if constexpr (UseFP16) {
    const int comp = static_cast<int>(idx / siz_icmp);
    const __half* wh = reinterpret_cast<const __half*>(w_end);
    return __half2float(wh[idx]) * scales[comp];
  } else {
    (void)siz_icmp;
    (void)scales;
    return w_end[idx];
  }
}

template <bool UseFP16>
__device__ __forceinline__ void sample_accum_body(
    const float* __restrict__ w_end,
    const int* __restrict__ raw_idx,
    const float* __restrict__ recv_w,
    float* __restrict__ accum,
    int recv_slots, int line_slots, int stride, int local,
    size_t siz_icmp, const float* scales) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= recv_slots + line_slots) return;
  float val;
  if (slot < recv_slots) {
    const int ib = slot * 4;
    const int* p = raw_idx + ib;
    const float* w = recv_w + ib;
    const float s0 = sample_load_index<UseFP16>(w_end, p[0], siz_icmp, scales);
    const float s1 = sample_load_index<UseFP16>(w_end, p[1], siz_icmp, scales);
    const float s2 = sample_load_index<UseFP16>(w_end, p[2], siz_icmp, scales);
    const float s3 = sample_load_index<UseFP16>(w_end, p[3], siz_icmp, scales);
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
    val = sample_load_index<UseFP16>(
        w_end, static_cast<size_t>(idx), siz_icmp, scales);
  }
  accum[static_cast<size_t>(local) * static_cast<size_t>(stride) +
        static_cast<size_t>(slot)] = val;
}

__global__ void __launch_bounds__(256) sample_accum_kernel(
    const float* __restrict__ w_end,
    const int* __restrict__ raw_idx,
    const float* __restrict__ recv_w,
    float* __restrict__ accum,
    int recv_slots, int line_slots, int stride, int local,
    int quantized, const float* scales, size_t siz_icmp) {
  if (quantized) {
    sample_accum_body<true>(
        w_end, raw_idx, recv_w, accum, recv_slots, line_slots,
        stride, local, siz_icmp, scales);
  } else {
    sample_accum_body<false>(
        w_end, raw_idx, recv_w, accum, recv_slots, line_slots,
        stride, local, siz_icmp, scales);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void snapshot_frame_body(
    const float* __restrict__ w_end,
    const float* __restrict__ lam3d_raw,
    const float* __restrict__ mu3d_raw,
    float* __restrict__ out_buf,
    int frame_idx, int frame_elems, int lni, int lnk,
    int i1, int k1, int di, int dk,
    size_t siz_iz, size_t siz_icmp,
    int is_acoustic, int out_vel, int out_stress, int out_strain,
    int ncomp, const float* scales) {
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
  auto Vx = wave_cview<UseFP16>(w_end, 0, siz_icmp, scales);
  auto Vz = wave_cview<UseFP16>(w_end, 1, siz_icmp, scales);
  auto Txx = wave_cview<UseFP16>(w_end, 2, siz_icmp, scales);
  auto Tzz = wave_cview<UseFP16>(w_end, 3, siz_icmp, scales);
  auto Txz = wave_cview<UseFP16>(w_end, 4, siz_icmp, scales);
  auto lam3d = make_cview<UseFP16>(lam3d_raw, scales_medium(scales, 2));
  auto mu3d = make_cview<UseFP16>(mu3d_raw, scales_medium(scales, 3));
  int c = 0;
  if (out_vel) {
    out_buf[base + static_cast<size_t>(c++) * fe] = Vx[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Vz[iptr];
  }
  if (out_stress) {
    if (is_acoustic) {
      out_buf[base + static_cast<size_t>(c++) * fe] = Txx[iptr];
    } else {
      out_buf[base + static_cast<size_t>(c++) * fe] = Txx[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Tzz[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Txz[iptr];
    }
  }
  if (out_strain && !is_acoustic) {
    const float Txxv = Txx[iptr];
    const float Tzzv = Tzz[iptr];
    const float Txzv = Txz[iptr];
    const float lam_l = lam3d[iptr];
    const float mu_l = mu3d[iptr];
    const float term = __fadd_rn(__fmul_rn(3.0f, lam_l),
                                 __fmul_rn(2.0f, mu_l));
    const float denom = __fmul_rn(mu_l, term);
    const float E1 = __fdiv_rn(__fadd_rn(lam_l, mu_l), denom);
    const float E2 = __fdiv_rn(-lam_l,
                               __fmul_rn(__fmul_rn(2.0f, mu_l), term));
    const float E3 = __fdiv_rn(1.0f, mu_l);
    const float E0 = __fmul_rn(E2, __fadd_rn(Txxv, Tzzv));
    const float E2mE1 = __fsub_rn(E2, E1);
    out_buf[base + static_cast<size_t>(c++) * fe] =
        __fsub_rn(E0, __fmul_rn(E2mE1, Txxv));
    out_buf[base + static_cast<size_t>(c++) * fe] =
        __fsub_rn(E0, __fmul_rn(E2mE1, Tzzv));
    out_buf[base + static_cast<size_t>(c++) * fe] =
        __fmul_rn(__fmul_rn(0.5f, E3), Txzv);
  }
}

__global__ void __launch_bounds__(256) snapshot_frame_kernel(
    const float* __restrict__ w_end,
    const float* __restrict__ lam3d,
    const float* __restrict__ mu3d,
    float* __restrict__ out_buf,
    int frame_idx, int frame_elems, int lni, int lnk,
    int i1, int k1, int di, int dk,
    size_t siz_iz, size_t siz_icmp,
    int is_acoustic, int out_vel, int out_stress, int out_strain,
    int ncomp, int quantized, const float* scales) {
  if (quantized) {
    snapshot_frame_body<true>(
        w_end, lam3d, mu3d, out_buf, frame_idx, frame_elems,
        lni, lnk, i1, k1, di, dk, siz_iz, siz_icmp,
        is_acoustic, out_vel, out_stress, out_strain, ncomp, scales);
  } else {
    snapshot_frame_body<false>(
        w_end, lam3d, mu3d, out_buf, frame_idx, frame_elems,
        lni, lnk, i1, k1, di, dk, siz_iz, siz_icmp,
        is_acoustic, out_vel, out_stress, out_strain, ncomp, scales);
  }
}

__global__ void __launch_bounds__(256) rk_tmp_half_kernel(
    const __half* __restrict__ pre, const __half* __restrict__ rhs,
    __half* __restrict__ tmp, size_t n, size_t siz_icmp,
    const float* __restrict__ scales, float coef_a) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const int comp = static_cast<int>(idx / siz_icmp);
  const float scale = scales[comp];
  const float inv_scale = 1.0f / scale;
  const float pv = __half2float(pre[idx]) * scale;
  const float rv = __half2float(rhs[idx]) * scale;
  tmp[idx] = __float2half_rn((pv + coef_a * rv) * inv_scale);
}

__global__ void __launch_bounds__(256) rk_tmp_aux_kernel(
    const float* __restrict__ pre, const float* __restrict__ rhs,
    float* __restrict__ tmp, size_t n, float coef_a) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  tmp[idx] = pre[idx] + coef_a * rhs[idx];
}

__global__ void __launch_bounds__(256) all_finite_kernel(
    const void* data, int64_t n, int is_half, int* flag) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const __half* hp = static_cast<const __half*>(data);
  const float* fp = static_cast<const float*>(data);
  for (; idx < n; idx += stride) {
    const float v = is_half ? __half2float(hp[idx]) : fp[idx];
    if (!(v <= 3.402823e38f && v >= -3.402823e38f)) {
      atomicExch(flag, 1);
      return;
    }
  }
}

template <bool UseFP16>
__device__ __forceinline__ void rk_combine_all_wave_body(
    const rk_combine_t& c, size_t siz_icmp, size_t n,
    const float* scales) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (idx >= n) return;
  const int comp = static_cast<int>(idx / siz_icmp);
  const size_t iptr = idx - static_cast<size_t>(comp) * siz_icmp;
  auto rhs = wave_view<UseFP16>(c.rhs, comp, siz_icmp, scales);
  const float rv = static_cast<float>(rhs[iptr]);
  rk_combine_elem_wave<UseFP16>(
      c, scales, comp, siz_icmp, iptr, rv);
}

__global__ void __launch_bounds__(256) rk_combine_all_wave_kernel(
    rk_combine_t c, size_t siz_icmp, size_t n,
    int quantized, const float* scales) {
  if (quantized) {
    rk_combine_all_wave_body<true>(c, siz_icmp, n, scales);
  } else {
    rk_combine_all_wave_body<false>(c, siz_icmp, n, scales);
  }
}

__global__ void __launch_bounds__(256) rk_combine_all_aux_kernel(
    rk_combine_t c, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (idx >= n) return;
  const float rv = c.rhs[idx];
  if (c.stage_kind == 0) {
    const float pv = c.pre[idx];
    c.tmp[idx] = pv + c.coef_a * rv;
    c.end[idx] = pv + c.coef_b * rv;
  } else if (c.stage_kind == 1 || c.stage_kind == 2) {
    c.end[idx] = c.end[idx] + c.coef_b * rv;
    if (c.write_next) {
      c.rhs[idx] = c.pre[idx] + c.coef_a * rv;
    }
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
  bool lowmem_ = false;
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

  std::vector<uintptr_t> ptrs_;
  int medium_kind_ = 0;
  int visco_kind_ = 0;
  int nmaxwell_ = 0;
  float qs_freq_ = 0.0f;
  int nbase_ = NCMP;
  const float* Qp_d_ = nullptr;
  const float* Qs_d_ = nullptr;
  const float* wl_d_ = nullptr;
  const float* Ylam_d_[kMaxMaxwell] = {};
  const float* Ymu_d_[kMaxMaxwell] = {};
  int top_free_ = 0;
  float* vecVx2Vz_d = nullptr;
  PmlLaunchDesc pml_base{};
  int src_total_number = 0;
  int src_max_nt = 0;
  int src_max_stage = 0;
  int src_max_ext = 0;
  int src_force_actived = 0;
  int src_moment_actived = 0;

  float* w_pre_d = nullptr;
  float* w_tmp_d = nullptr;
  float* w_rhs_d = nullptr;
  float* w_end_d = nullptr;
  float* w_pre_aux_d = nullptr;
  float* w_tmp_aux_d = nullptr;
  float* w_rhs_aux_d = nullptr;
  float* w_end_aux_d = nullptr;
  size_t core_layer_len_ = 0;
  size_t aux_base_len_ = 0;
  size_t aux_layer_len_ = 0;
  int source_combine_count = 0;
  int sample_accum_stride = 0;
  size_t sample_capacity = 0;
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
  bool halo_unpack_pending = false;

  template <typename T>
  T* ptr(int index) const {
    if (index < 0 || static_cast<size_t>(index) >= ptrs_.size()) {
      throw std::runtime_error("invalid device buffer index");
    }
    return reinterpret_cast<T*>(ptrs_[static_cast<size_t>(index)]);
  }

  Impl(std::vector<int64_t> vi, std::vector<double> vf,
       std::vector<uint64_t> ptrs, std::vector<std::string> names) {
    ptrs_.reserve(ptrs.size());
    for (uint64_t p : ptrs) ptrs_.push_back(static_cast<uintptr_t>(p));
    size_t ip = 0, fp = 0, np = 0;
    auto next_raw = [&]() -> int64_t {
      if (ip >= vi.size()) {
        throw std::runtime_error("truncated solver setup integers");
      }
      return vi[ip++];
    };
    auto next_i = [&]() -> int { return static_cast<int>(next_raw()); };
    auto next_f = [&]() -> float {
      if (fp >= vf.size()) {
        throw std::runtime_error("truncated solver setup floats");
      }
      return static_cast<float>(vf[fp++]);
    };
    auto next_name = [&]() -> std::string {
      if (np >= names.size()) {
        throw std::runtime_error("truncated solver setup names");
      }
      return names[np++];
    };

    Grid& gd = gd_copy;
    gd.ni = next_i();
    gd.nk = next_i();
    gd.nx = next_i();
    gd.nz = next_i();
    gd.ni1 = next_i();
    gd.ni2 = next_i();
    gd.nk1 = next_i();
    gd.nk2 = next_i();
    gd.fdx_nghosts = next_i();
    gd.fdz_nghosts = next_i();
    gd.global_ni = next_i();
    gd.global_nk = next_i();
    gd.gi0 = next_i();
    gd.gk0 = next_i();
    gd.mpi_rank = next_i();
    gd.mpi_size = next_i();
    gd.mpi_launched = next_i() != 0;
    gd.neigh_x_low = next_i();
    gd.neigh_x_high = next_i();
    gd.neigh_z_low = next_i();
    gd.neigh_z_high = next_i();
    gd.siz_iz = static_cast<size_t>(gd.nx);
    gd.siz_icmp = static_cast<size_t>(gd.nx) * static_cast<size_t>(gd.nz);
    const int medium_kind_in = next_i();
    const int visco_kind_in = next_i();
    const int nmaxwell_in = next_i();
    nt_total = next_i();
    chunk_steps = next_i();
    src_total_number = next_i();
    src_max_nt = next_i();
    src_max_stage = next_i();
    src_max_ext = next_i();
    src_force_actived = next_i();
    src_moment_actived = next_i();
    source_combine_count = next_i();
    top_free_ = next_i();
    sample_capacity = static_cast<size_t>(next_i());
    sample_accum_stride = next_i();
    lowmem_ = next_i() != 0;
    dt = next_f();
    t0 = next_f();
    qs_freq_ = next_f();

    halo_active_mpi = gd.mpi_size > 1;
    if (gd.mpi_launched || gd.mpi_size > 1) {
      int mpi_initialized = 0;
      MPI_Initialized(&mpi_initialized);
      if (!mpi_initialized) {
        int provided = 0;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
      }
    }
    const int env_local_rank = local_rank_from_env();
    if (gd.mpi_launched || gd.mpi_size > 1 || env_local_rank >= 0) {
      int dev_count = 0;
      CUDACHECK(cudaGetDeviceCount(&dev_count));
      const int local_rank = (env_local_rank >= 0)
          ? env_local_rank
          : mpi_local_rank_cpp(gd.mpi_rank, gd.mpi_size);
      if (local_rank < 0 || local_rank >= dev_count) {
        throw std::runtime_error(
            "MPI local rank " + std::to_string(local_rank) +
            " has no visible CUDA device (visible=" +
            std::to_string(dev_count) + ")");
      }
      CUDACHECK(cudaSetDevice(local_rank));
    }
    const MediumKind kind = static_cast<MediumKind>(medium_kind_in);
    const bool acoustic = (kind == MediumKind::AcousticIso);
    is_acoustic = acoustic;
    if (kind != MediumKind::AcousticIso &&
        kind != MediumKind::ElasticIso &&
        kind != MediumKind::ElasticVti &&
        kind != MediumKind::ElasticAniso &&
        kind != MediumKind::ViscoelasticIso) {
      throw std::runtime_error("Unsupported medium kind for CUDA solver");
    }
    visco_kind_ = 0;
    nmaxwell_ = 0;
    if (kind == MediumKind::ViscoelasticIso) {
      if (visco_kind_in == 1) {
        if (nmaxwell_in != 0) {
          throw std::runtime_error(
              "Graves viscoelastic medium must use nmaxwell = 0");
        }
      } else if (visco_kind_in == 2) {
        if (nmaxwell_in < kMinMaxwell || nmaxwell_in > kMaxMaxwell) {
          throw std::runtime_error(
              "GMB number_of_maxwell must be in [2, 10]");
        }
      } else {
        throw std::runtime_error(
            "CGD2D CUDA solver: unsupported viscoelastic kind " +
            std::to_string(visco_kind_in));
      }
      visco_kind_ = visco_kind_in;
      nmaxwell_ = (visco_kind_ == 2) ? nmaxwell_in : 0;
    } else if (visco_kind_in != 0) {
      throw std::runtime_error(
          "viscoelastic configuration supplied for non-viscoelastic medium");
    }
    ncmp = solver_ncmp_for(medium_kind_in, nmaxwell_);
    nbase_ = acoustic ? 3 : 5;
    cmp_names.clear();
    cmp_names.push_back("Vx");
    cmp_names.push_back("Vz");
    if (acoustic) {
      cmp_names.push_back("P");
    } else {
      cmp_names.push_back("Txx");
      cmp_names.push_back("Tzz");
      cmp_names.push_back("Txz");
      if (visco_kind_ == 2) {
        for (int m = 0; m < nmaxwell_; ++m) {
          const std::string suf = std::to_string(m + 1);
          cmp_names.push_back("Jxx" + suf);
          cmp_names.push_back("Jzz" + suf);
          cmp_names.push_back("Jxz" + suf);
        }
      }
    }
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

    // Finite-difference operator metadata.
    fd.num_of_pairs = next_i();
    fd.num_of_fdz_op = next_i();
    fd.fdz_max_len = kMaxStencil;
    if (fd.num_of_pairs != NUM_RK_PAIRS || fd.num_of_fdz_op != 4) {
      throw std::runtime_error("unexpected finite-difference operator shape");
    }
    for (int ipair = 0; ipair < NUM_RK_PAIRS; ipair++) {
      for (int istage = 0; istage < NUM_RK_STAGES; istage++) {
        int len = next_i();
        if (len < 0 || len > kMaxStencil) {
          throw std::runtime_error(
              "invalid finite-difference stencil length");
        }
        fd.pair_fdx_op[ipair][istage][0].total_len = len;
      }
    }
    for (int is = 0; is < NUM_RK_PAIRS * NUM_RK_STAGES; is++) {
      const int ipair = is / NUM_RK_STAGES;
      const int istage = is % NUM_RK_STAGES;
      fd.pair_fdx_op[ipair][istage][0].dir = next_i();
    }
    for (int ipair = 0; ipair < NUM_RK_PAIRS; ipair++) {
      for (int istage = 0; istage < NUM_RK_STAGES; istage++) {
        for (int ilay = 0; ilay < fd.num_of_fdz_op; ilay++) {
          int len = next_i();
          if (len < 0 || len > kMaxStencil) {
            throw std::runtime_error(
                "invalid finite-difference stencil length");
          }
          fd.pair_fdz_op[ipair][istage][ilay].total_len = len;
        }
      }
    }
    for (int is = 0; is < NUM_RK_PAIRS * NUM_RK_STAGES; is++) {
      const int ipair = is / NUM_RK_STAGES;
      const int istage = is % NUM_RK_STAGES;
      const int kdir = next_i();
      for (int ilay = 0; ilay < fd.num_of_fdz_op; ilay++) {
        fd.pair_fdz_op[ipair][istage][ilay].dir = kdir;
      }
    }
    for (int ipair = 0; ipair < NUM_RK_PAIRS; ipair++) {
      for (int istage = 0; istage < NUM_RK_STAGES; istage++) {
        for (int ilay = 0; ilay < fd.num_of_fdz_op; ilay++) {
          fd.pair_fdz_op[ipair][istage][ilay].last_indx = next_i();
        }
      }
    }

    // PML face descriptors and unified-layer auxiliary offsets.
    pml_base = PmlLaunchDesc{};
    aux_base_len_ = static_cast<size_t>(nbase_) * siz_icmp;
    size_t aux_layer_off = aux_base_len_;
    for (int idim = 0; idim < 2; idim++) {
      for (int iside = 0; iside < 2; iside++) {
        const int is_pml = next_i();
        (void)next_i();  // num_layers
        const int pni1 = next_i();
        const int pni2 = next_i();
        const int pnk1 = next_i();
        const int pnk2 = next_i();
        size_t pos[5];
        for (int c = 0; c < 5; c++) {
          pos[c] = static_cast<size_t>(next_raw());
        }
        const int layer_offset = next_i();
        if (is_pml != 1) continue;
        PmlFaceDesc& f = pml_base.faces[pml_base.nfaces++];
        f.idim = idim;
        f.iside = iside;
        f.abs_ni1 = pni1;
        f.abs_ni2 = pni2;
        f.abs_nk1 = pnk1;
        f.abs_nk2 = pnk2;
        f.abs_ni = f.abs_ni2 - f.abs_ni1 + 1;
        f.abs_nk = f.abs_nk2 - f.abs_nk1 + 1;
        f.grid_x = (f.abs_ni + 15) / 16;
        f.grid_y = (f.abs_nk + 15) / 16;
        f.block_start = pml_base.total_blocks;
        pml_base.total_blocks += f.grid_x * f.grid_y;
        const int face_idx = idim * 2 + iside;
        f.A = ptr<float>(kBufPmlA + face_idx * 3 + 0);
        f.B = ptr<float>(kBufPmlA + face_idx * 3 + 1);
        f.D = ptr<float>(kBufPmlA + face_idx * 3 + 2);
        f.aux_cur = nullptr;
        f.aux_rhs = nullptr;
        f.Vx_pos = pos[0];
        f.Vz_pos = pos[1];
        f.Txx_pos = pos[2];
        f.Tzz_pos = pos[3];
        f.Txz_pos = pos[4];
        f.layer_offset = static_cast<size_t>(layer_offset);
        const size_t aux_siz =
            static_cast<size_t>(f.abs_ni) * static_cast<size_t>(f.abs_nk);
        aux_layer_off += static_cast<size_t>(nbase_) * aux_siz;
      }
    }

    //----------------------------------------------------------------------
    // Receiver setup (coordinates resolved in Python)
    //----------------------------------------------------------------------
    const float* qscales = lowmem_ ? ptr<float>(kBufScales) : nullptr;
    float qscale_lambda = 1.0f;
    float qscale_mu = 1.0f;
    if (lowmem_) {
      CUDACHECK(cudaMemcpy(&qscale_lambda,
                           qscales + cgfd2d::kMediumScaleBase + 2,
                           sizeof(float), cudaMemcpyDeviceToHost));
      CUDACHECK(cudaMemcpy(&qscale_mu,
                           qscales + cgfd2d::kMediumScaleBase + 3,
                           sizeof(float), cudaMemcpyDeviceToHost));
    }
    const size_t nsta = static_cast<size_t>(next_i());
    for (size_t gi_st = 0; gi_st < nsta; gi_st++) {
      ReceiverInfo one;
      one.name = next_name();
      one.i = next_i();
      one.k = next_i();
      one.x = next_f();
      one.z = next_f();
      one.di = next_f();
      one.dk = next_f();
      one.owned = false;
      int gphy_i = one.i - gd.fdx_nghosts;
      int gphy_k = one.k - gd.fdz_nghosts;
      bool owned = (gphy_i >= gd.gi0 &&
                    gphy_i < gd.gi0 + gd.ni &&
                    gphy_k >= gd.gk0 &&
                    gphy_k < gd.gk0 + gd.nk);
      if (owned) {
        int li = one.i - gd.gi0;
        int lk = one.k - gd.gk0;
        one.owned = true;
        one.indx1d[0] = li + lk * static_cast<int>(gd.siz_iz);
        one.indx1d[1] = li + 1 + lk * static_cast<int>(gd.siz_iz);
        one.indx1d[2] = li + (lk + 1) * static_cast<int>(gd.siz_iz);
        one.indx1d[3] = li + 1 + (lk + 1) * static_cast<int>(gd.siz_iz);
        if (kind == MediumKind::ElasticIso ||
            kind == MediumKind::ViscoelasticIso) {
          float* md_lambda = ptr<float>(kBufMdLambda);
          float* md_mu = ptr<float>(kBufMdMu);
          if (md_lambda == nullptr || md_mu == nullptr) {
            throw std::runtime_error(
                "missing device elastic medium component for receiver setup");
          }
          if (lowmem_) {
            __half hl = __float2half(0.0f);
            __half hm = __float2half(0.0f);
            const __half* hp_lam = reinterpret_cast<const __half*>(md_lambda);
            const __half* hp_mu = reinterpret_cast<const __half*>(md_mu);
            CUDACHECK(cudaMemcpy(&hl, hp_lam + one.indx1d[0],
                                 sizeof(__half), cudaMemcpyDeviceToHost));
            CUDACHECK(cudaMemcpy(&hm, hp_mu + one.indx1d[0],
                                 sizeof(__half), cudaMemcpyDeviceToHost));
            one.lam0 = __half2float(hl) * qscale_lambda;
            one.mu0 = __half2float(hm) * qscale_mu;
          } else {
            CUDACHECK(cudaMemcpy(&one.lam0,
                                 md_lambda + one.indx1d[0],
                                 sizeof(float), cudaMemcpyDeviceToHost));
            CUDACHECK(cudaMemcpy(&one.mu0,
                                 md_mu + one.indx1d[0],
                                 sizeof(float), cudaMemcpyDeviceToHost));
          }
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
    const size_t nlines = static_cast<size_t>(next_i());
    for (size_t n = 0; n < nlines; n++) {
      const std::string line_name = next_name();
      const int start_i = next_i();
      const int start_k = next_i();
      const int inc_i = next_i();
      const int inc_k = next_i();
      const int count = next_i();
      const int ncoords = next_i();
      std::vector<int> coord_slots(static_cast<size_t>(ncoords));
      std::vector<float> coord_x(static_cast<size_t>(ncoords));
      std::vector<float> coord_z(static_cast<size_t>(ncoords));
      for (int ic = 0; ic < ncoords; ic++) {
        coord_slots[static_cast<size_t>(ic)] = next_i();
        coord_x[static_cast<size_t>(ic)] = next_f();
        coord_z[static_cast<size_t>(ic)] = next_f();
      }
      std::vector<int> seqs, gi_list, gk_list;
      for (int ipt = 0; ipt < count; ipt++) {
        int gi = start_i + ipt * inc_i;
        int gk = start_k + ipt * inc_k;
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
      line.name = line_name;
      line.seq = static_cast<int>(n);
      line.nr = nr;
      line.recv_seq = seqs;
      line.recv_x.assign(nr, 0.0f);
      line.recv_z.assign(nr, 0.0f);
      std::vector<char> has_coord(static_cast<size_t>(count), 0);
      std::vector<float> cx(static_cast<size_t>(count), 0.0f);
      std::vector<float> cz(static_cast<size_t>(count), 0.0f);
      for (int ic = 0; ic < ncoords; ic++) {
        int slot = coord_slots[static_cast<size_t>(ic)];
        if (slot >= 0 && slot < count) {
          has_coord[static_cast<size_t>(slot)] = 1;
          cx[static_cast<size_t>(slot)] = coord_x[static_cast<size_t>(ic)];
          cz[static_cast<size_t>(slot)] = coord_z[static_cast<size_t>(ic)];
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
          if (slot >= 0 && slot < count &&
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
    if (sample_raw_index.size() > sample_capacity) {
      throw std::runtime_error(
          "device sample buffer capacity is smaller than the sample count");
    }
    sample_index_d = ptr<int>(kBufSampleIndex);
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
      sample_weights_d = ptr<float>(kBufSampleWeights);
      if (sample_weights_d == nullptr) {
        throw std::runtime_error("missing sample weights buffer");
      }
      CUDACHECK(cudaMemcpy(sample_weights_d, weights.data(),
                           weights.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
    }
    if (total_slots > 0) {
      sample_accum_d = ptr<float>(kBufSampleAccum);
      if (sample_accum_d == nullptr ||
          sample_accum_stride < static_cast<int>(total_slots)) {
        throw std::runtime_error(
            "sample accumulation buffer is missing or too small");
      }
    }

    //----------------------------------------------------------------------
    // Snapshot setup
    //----------------------------------------------------------------------
    const size_t nsnap = static_cast<size_t>(next_i());
    std::vector<size_t> snap_numels;
    std::vector<int> snap_original_index;
    for (size_t n = 0; n < nsnap; n++) {
      const std::string snap_name = next_name();
      const int start_i = next_i();
      const int start_k = next_i();
      const int count_i = next_i();
      const int count_k = next_i();
      const int inc_i = next_i();
      const int inc_k = next_i();
      const int time_start = next_i();
      const int time_incre = next_i();
      const int save_velocity = next_i();
      const int save_stress = next_i();
      const int save_strain = next_i();
      const int64_t numel = next_raw();
      snap_numels.push_back(static_cast<size_t>(numel));
      if (save_strain == 1 &&
          (kind == MediumKind::ElasticVti ||
           kind == MediumKind::ElasticAniso)) {
        throw std::runtime_error(
            "snapshot save_strain is not supported for VTI/anisotropic media");
      }
      int gk1 = -1, ngk = 0, k_in_nc = 0;
      for (int n3 = 0; n3 < count_k; n3++) {
        int gk = start_k + n3 * inc_k;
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
      for (int n1 = 0; n1 < count_i; n1++) {
        int gi = start_i + n1 * inc_i;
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
        snap.name = snap_name;
        snap.i1 = gi1 + gd.fdx_nghosts;
        snap.k1 = gk1 + gd.fdz_nghosts;
        snap.ni = ngi;
        snap.nk = ngk;
        snap.di = inc_i;
        snap.dk = inc_k;
        snap.it1 = time_start;
        snap.dit = time_incre;
        snap.out_vel = save_velocity;
        snap.out_stress = save_stress;
        snap.out_strain = save_strain;
        snap.is_acoustic = acoustic ? 1 : 0;
        snap.i1_to_glob = i_in_nc;
        snap.k1_to_glob = k_in_nc;
        LocalSnapBlock lb =
            compute_local_snap_block(snap, gi0, gk0, local_ni, local_nk);
        snapshots.push_back(std::move(snap));
        local_snap_blocks.push_back(lb);
        snap_original_index.push_back(static_cast<int>(n));
      }
    }
    if (ip != vi.size() || fp != vf.size() || np != names.size()) {
      throw std::runtime_error("solver setup metadata size mismatch");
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
      sg.frame_elems = 0;
      sg.buf = nullptr;
      if (lb.active && lb.lni > 0 && lb.lnk > 0 && ncomp > 0 &&
          sg.max_frames > 0) {
        sg.frame_elems = static_cast<size_t>(lb.lni) *
                         static_cast<size_t>(lb.lnk);
        const size_t elems = sg.frame_elems *
                             static_cast<size_t>(sg.ncomp) *
                             static_cast<size_t>(sg.max_frames);
        const int orig = snap_original_index[sn];
        float* frame_buf = ptr<float>(kBufSnapshotBase + orig);
        if (orig < static_cast<int>(snap_numels.size()) &&
            frame_buf != nullptr && snap_numels[orig] >= elems) {
          sg.buf = frame_buf;
        } else {
          throw std::runtime_error(
              "snapshot staging buffer is missing or too small");
        }
      }
    }

    //----------------------------------------------------------------------
    // Raw parameter views into the PyTorch-owned tensors.
    //----------------------------------------------------------------------
    medium_kind_ = medium_kind_in;
    vecVx2Vz_d = ptr<float>(kBufBoundaryVec);
    size_t extra_count = 0;
    if (kind == MediumKind::ViscoelasticIso && visco_kind_ == 2) {
      extra_count = 3 + 2 * static_cast<size_t>(nmaxwell_);
    } else if (kind == MediumKind::ViscoelasticIso && visco_kind_ == 1) {
      extra_count = 1;
    }
    const size_t expected_ptrs = static_cast<size_t>(kBufSnapshotBase) +
                                 nsnap + extra_count;
    if (ptrs_.size() != expected_ptrs) {
      throw std::runtime_error(
          "device buffer address table size mismatch: got " +
          std::to_string(ptrs_.size()) + ", expected " +
          std::to_string(expected_ptrs));
    }
    size_t ep = static_cast<size_t>(kBufSnapshotBase) + nsnap;
    auto next_extra = [&]() -> const float* {
      if (ep >= ptrs_.size()) {
        throw std::runtime_error("truncated extra medium pointer table");
      }
      return reinterpret_cast<const float*>(ptrs_[ep++]);
    };
    if (kind == MediumKind::ViscoelasticIso && visco_kind_ == 2) {
      Qp_d_ = next_extra();
      Qs_d_ = next_extra();
      wl_d_ = next_extra();
      for (int m = 0; m < nmaxwell_; ++m) {
        Ylam_d_[m] = next_extra();
        Ymu_d_[m] = next_extra();
      }
    } else if (kind == MediumKind::ViscoelasticIso && visco_kind_ == 1) {
      Qs_d_ = next_extra();
    }
    if (ep != ptrs_.size()) {
      throw std::runtime_error("extra medium pointer table size mismatch");
    }
    float* wave = ptr<float>(kBufWave);
    if (wave == nullptr) {
      throw std::runtime_error("missing wavefield device buffer");
    }
    core_layer_len_ = static_cast<size_t>(ncmp) * siz_icmp;
    aux_layer_len_ = aux_layer_off - aux_base_len_;
    if (core_layer_len_ == 0) {
      throw std::runtime_error("missing wavefield layer length");
    }
    if (lowmem_) {
      char* base = reinterpret_cast<char*>(wave);
      const size_t row_bytes = core_layer_len_ * sizeof(__half);
      w_pre_d = reinterpret_cast<float*>(base + 0 * row_bytes);
      w_tmp_d = reinterpret_cast<float*>(base + 1 * row_bytes);
      w_rhs_d = reinterpret_cast<float*>(base + 2 * row_bytes);
      w_end_d = reinterpret_cast<float*>(base + 3 * row_bytes);
    } else {
      w_pre_d = wave + core_layer_len_ * 0;
      w_tmp_d = wave + core_layer_len_ * 1;
      w_rhs_d = wave + core_layer_len_ * 2;
      w_end_d = wave + core_layer_len_ * 3;
    }
    if (aux_layer_len_ > 0) {
      float* aux = ptr<float>(kBufPmlAux);
      if (aux == nullptr) {
        throw std::runtime_error("missing PML auxiliary buffer");
      }
      const size_t arow = aux_layer_len_;
      w_pre_aux_d = aux + 0 * arow;
      w_tmp_aux_d = aux + 1 * arow;
      w_rhs_aux_d = aux + 2 * arow;
      w_end_aux_d = aux + 3 * arow;
    }

    if (halo_active_mpi) {
      halo_xcount = static_cast<size_t>(ncmp) *
                    static_cast<size_t>(gd.nz) * 3;
      halo_zcount = static_cast<size_t>(ncmp) * 3 *
                    static_cast<size_t>(gd.nx);
      float* hsx = ptr<float>(kBufHaloSendX);
      float* hrx = ptr<float>(kBufHaloRecvX);
      float* hsz = ptr<float>(kBufHaloSendZ);
      float* hrz = ptr<float>(kBufHaloRecvZ);
      if (hsx == nullptr || hrx == nullptr ||
          hsz == nullptr || hrz == nullptr) {
        throw std::runtime_error("missing MPI halo device buffers");
      }
      for (int i = 0; i < 2; i++) {
        halo_send_x[i] = hsx + i * halo_xcount;
        halo_recv_x[i] = hrx + i * halo_xcount;
        halo_send_z[i] = hsz + i * halo_zcount;
        halo_recv_z[i] = hrz + i * halo_zcount;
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
  }

  float* halo_level_d(int stage_kind) {
    if (stage_kind < 0 || stage_kind > 2) {
      throw std::runtime_error("halo invalid stage_kind");
    }
    return (stage_kind == 2) ? w_end_d : w_tmp_d;
  }

  void halo_begin() {
    if (!halo_active_mpi) return;
    if (halo_unpack_pending) {
      CUDACHECK(cudaEventSynchronize(halo_unpack_done));
      halo_unpack_pending = false;
    }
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
        halo_stream, lowmem_ ? 1 : 0,
        lowmem_ ? ptr<float>(kBufScales) : nullptr);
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
        halo_stream, lowmem_ ? 1 : 0,
        lowmem_ ? ptr<float>(kBufScales) : nullptr);
    halo_pack_z_apply_device(
        w, ncmp, g.nx, g.siz_iz, g.siz_icmp, g.nk1, g.nk2, halo_send_z[0],
        halo_send_z[1], g.neigh_z_low >= 0, g.neigh_z_high >= 0,
        halo_stream, lowmem_ ? 1 : 0,
        lowmem_ ? ptr<float>(kBufScales) : nullptr);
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
        halo_stream, lowmem_ ? 1 : 0,
        lowmem_ ? ptr<float>(kBufScales) : nullptr);
    CUDACHECK(cudaEventRecord(halo_unpack_done, halo_stream));
    CUDACHECK(cudaStreamWaitEvent(0, halo_unpack_done, 0));
    halo_unpack_pending = true;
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
          sample_accum_stride, local, lowmem_ ? 1 : 0,
          lowmem_ ? ptr<float>(kBufScales) : nullptr,
          static_cast<size_t>(siz_icmp));
      CUDACHECK(cudaGetLastError());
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
            w_end_d, ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu), sg.buf,
            sg.frames_used, frame_elems, lb.lni, lb.lnk,
            lb.i1, lb.k1, lb.di, lb.dk,
            static_cast<size_t>(siz_iz), siz_icmp,
            is_acoustic ? 1 : 0, snap.out_vel, snap.out_stress,
            snap.out_strain, sg.ncomp, lowmem_ ? 1 : 0,
            lowmem_ ? ptr<float>(kBufScales) : nullptr);
        CUDACHECK(cudaGetLastError());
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
      const size_t stride = static_cast<size_t>(sample_accum_stride);
      const size_t copy_elems = static_cast<size_t>(n) * stride;
      sample_accum_host.resize(copy_elems);
      CUDACHECK(cudaMemcpy(sample_accum_host.data(), sample_accum_d,
                           copy_elems * sizeof(float),
                           cudaMemcpyDeviceToHost));
      chunk.receivers.resize(recv_slots * static_cast<size_t>(n));
      for (size_t slot = 0; slot < recv_slots; slot++) {
        for (int t = 0; t < n; t++) {
          chunk.receivers[slot * static_cast<size_t>(n) + t] =
              sample_accum_host[static_cast<size_t>(t) * stride + slot];
        }
      }
      for (size_t l = 0; l < lines.size(); l++) {
        const size_t lstart = recv_slots + line_slot_offsets[l];
        const size_t lslots = local_line_samples[l].size() *
                              static_cast<size_t>(ncmp);
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].resize(lslots * static_cast<size_t>(n));
        for (size_t slot = 0; slot < lslots; slot++) {
          for (int t = 0; t < n; t++) {
            chunk.lines[l][slot * static_cast<size_t>(n) + t] =
                sample_accum_host[static_cast<size_t>(t) * stride +
                                  lstart + slot];
          }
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

  void lowmem_combine_tmp(float coef_a) {
    if (!lowmem_) {
      throw std::runtime_error("lowmem_combine_tmp requires LOWMEM=fp16");
    }
    if (core_layer_len_ > 0) {
      size_t n = core_layer_len_;
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((n + block.x - 1) / block.x));
      rk_tmp_half_kernel<<<grid, block>>>(
          reinterpret_cast<const __half*>(w_pre_d),
          reinterpret_cast<const __half*>(w_rhs_d),
          reinterpret_cast<__half*>(w_tmp_d), n,
          siz_icmp, ptr<float>(kBufScales), coef_a);
      CUDACHECK(cudaGetLastError());
    }
    if (aux_layer_len_ > 0 && w_pre_aux_d != nullptr) {
      size_t n = aux_layer_len_;
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((n + block.x - 1) / block.x));
      rk_tmp_aux_kernel<<<grid, block>>>(
          w_pre_aux_d, w_rhs_aux_d, w_tmp_aux_d, n, coef_a);
      CUDACHECK(cudaGetLastError());
    }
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
    float* w_aux_cur_d = (istage == 0) ? w_pre_aux_d : w_tmp_aux_d;
    PmlLaunchDesc pml = pml_base;
    for (int fi = 0; fi < pml.nfaces; fi++) {
      PmlFaceDesc& f = pml.faces[fi];
      const size_t rel = f.layer_offset - aux_base_len_;
      f.aux_cur = w_aux_cur_d + rel;
      f.aux_rhs = w_rhs_aux_d + rel;
    }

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
    fd_ops.fdx_indx = ptr<int>(kBufFdFdxIndx) + fdx_off;
    fd_ops.fdx_shift =
        reinterpret_cast<size_t*>(ptr<int64_t>(kBufFdFdxShift) + fdx_off);
    fd_ops.fdz_indx = ptr<int>(kBufFdFdzIndx) + fdz_interior_off;
    fd_ops.fdz_shift =
        reinterpret_cast<size_t*>(ptr<int64_t>(kBufFdFdzShift) + fdz_interior_off);
    fd_ops.fdz_len_all =
        ptr<int>(kBufFdFdzLen) + stage_idx * fd.num_of_fdz_op;
    fd_ops.fdz_shift_all =
        reinterpret_cast<size_t*>(ptr<int64_t>(kBufFdFdzShift) + fdz_off);
    rk_combine_t comb{};
    comb.pre = w_pre_d;
    comb.tmp = w_tmp_d;
    comb.end = w_end_d;
    comb.rhs = w_rhs_d;
    comb.source_mask = ptr<unsigned char>(kBufSourceMask);
    comb.coef_a = coef_a;
    comb.coef_b = coef_b;
    comb.stage_kind = stage_kind;
    comb.write_next = (stage_kind == 1) ? 1 : 0;
    comb.source_combine_index = ptr<int>(kBufSourceCombine);
    comb.source_combine_count = source_combine_count;
    const int quantized = lowmem_ ? 1 : 0;
    const float* qscales = lowmem_ ? ptr<float>(kBufScales) : nullptr;
    comb.scales = qscales;
    comb.aux_pre = w_pre_aux_d;
    comb.aux_tmp = w_tmp_aux_d;
    comb.aux_rhs = w_rhs_aux_d;
    comb.aux_end = w_end_aux_d;
    comb.aux_base_offset = core_layer_len_;

    const int top_free = top_free_;
    const int vel_fs_min =
        (top_free && !is_acoustic) ? gd_copy.nk2 - fdz_op.last_indx
                                   : gd_copy.nk2 + 1;
    const int stress_fs_min =
        top_free ? gd_copy.nk2 - (fd_ops.num_of_fdz_op - 2)
                 : gd_copy.nk2 + 1;
    const size_t siz_icmp = gd_copy.siz_icmp;
    const size_t siz_iz = gd_copy.siz_iz;
    const bool visco_gmb =
        (medium_kind_ == CONST_MEDIUM_VISCOELASTIC_ISO && visco_kind_ == 2);
    const bool visco_graves =
        (medium_kind_ == CONST_MEDIUM_VISCOELASTIC_ISO && visco_kind_ == 1);
    rk_combine_t comb_exec = comb;
    if (visco_gmb) {
      comb_exec.stage_kind = -1;
      comb_exec.write_next = 0;
      comb_exec.source_combine_count = 0;
      comb_exec.source_combine_index = nullptr;
    }

    if (medium_kind_ == CONST_MEDIUM_ACOUSTIC_ISO) {
      sv_curv_col_boundary_pre_inner(
          CONST_MEDIUM_ACOUSTIC_ISO, w_cur_d, siz_icmp,
          gd_copy.ni1, gd_copy.ni, gd_copy.nk2, gd_copy.nz, siz_iz,
          top_free, quantized, qscales);
    }

    switch (medium_kind_) {
      case CONST_MEDIUM_ELASTIC_ISO:
      case CONST_MEDIUM_VISCOELASTIC_ISO:
        sv_curv_col_el_iso_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iz,
            gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk,
            ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
            ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
            ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu), ptr<float>(kBufMdRho),
            fd_ops, comb_exec, top_free, vel_fs_min, stress_fs_min, quantized, qscales);
        break;
      case CONST_MEDIUM_ELASTIC_VTI:
        sv_curv_col_el_vti_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iz,
            gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk,
            ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
            ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
            ptr<float>(kBufMdC11), ptr<float>(kBufMdC13), ptr<float>(kBufMdC33), ptr<float>(kBufMdC55), ptr<float>(kBufMdRho),
            fd_ops, comb_exec, top_free, vel_fs_min, stress_fs_min, quantized, qscales);
        break;
      case CONST_MEDIUM_ELASTIC_ANISO:
        sv_curv_col_el_aniso_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iz,
            gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk,
            ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
            ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
            ptr<float>(kBufMdC11), ptr<float>(kBufMdC13), ptr<float>(kBufMdC15),
            ptr<float>(kBufMdC33), ptr<float>(kBufMdC35), ptr<float>(kBufMdC55), ptr<float>(kBufMdRho),
            fd_ops, comb_exec, top_free, vel_fs_min, stress_fs_min, quantized, qscales);
        break;
      case CONST_MEDIUM_ACOUSTIC_ISO:
        sv_curv_col_ac_iso_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iz,
            gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk,
            ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
            ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
            ptr<float>(kBufMdKappa), ptr<float>(kBufMdRho),
            fd_ops, comb_exec, top_free, vel_fs_min, stress_fs_min, quantized, qscales);
        break;
      default:
        throw std::runtime_error("Unsupported medium type in CUDA driver");
    }

    const float* md_a = nullptr;
    const float* md_b = nullptr;
    const float* md_c = nullptr;
    const float* md_d = nullptr;
    const float* md_e = nullptr;
    const float* md_f = nullptr;
    if (medium_kind_ == CONST_MEDIUM_ACOUSTIC_ISO) {
      md_a = ptr<float>(kBufMdKappa);
    } else if (medium_kind_ == CONST_MEDIUM_ELASTIC_ISO ||
               medium_kind_ == CONST_MEDIUM_VISCOELASTIC_ISO) {
      md_a = ptr<float>(kBufMdLambda);
      md_b = ptr<float>(kBufMdMu);
    } else if (medium_kind_ == CONST_MEDIUM_ELASTIC_VTI) {
      md_a = ptr<float>(kBufMdC11);
      md_b = ptr<float>(kBufMdC13);
      md_c = ptr<float>(kBufMdC33);
      md_d = ptr<float>(kBufMdC55);
    } else if (medium_kind_ == CONST_MEDIUM_ELASTIC_ANISO) {
      md_a = ptr<float>(kBufMdC11);
      md_b = ptr<float>(kBufMdC13);
      md_c = ptr<float>(kBufMdC15);
      md_d = ptr<float>(kBufMdC33);
      md_e = ptr<float>(kBufMdC35);
      md_f = ptr<float>(kBufMdC55);
    }
    if (visco_gmb) {
      // Free surface and PML RHS (without source and without RK combine).
      sv_curv_col_boundary_post_inner(
          medium_kind_, w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk2,
          gd_copy.nx, gd_copy.nz,
          ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
          ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
          ptr<float>(kBufMetricJac),
          ptr<float>(kBufMdRho), md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb_exec, top_free, vecVx2Vz_d, pml,
          0, src_max_nt, src_max_stage,
          src_max_ext, it, istage,
          src_force_actived, src_moment_actived,
          ptr<int>(kBufSrcItBegin), ptr<int>(kBufSrcItEnd),
          ptr<int>(kBufSrcExtNum), ptr<int>(kBufSrcExtIndx),
          ptr<float>(kBufSrcExtCoef),
          ptr<float>(kBufSrcFx), ptr<float>(kBufSrcFz),
          ptr<float>(kBufSrcMxx), ptr<float>(kBufSrcMzz),
          ptr<float>(kBufSrcMxz), quantized, qscales);

      ViscoMediumView vmv;
      vmv.nmaxwell = nmaxwell_;
      vmv.wl = wl_d_;
      vmv.Qs = Qs_d_;
      for (int m = 0; m < nmaxwell_; ++m) {
        vmv.Ylam[m] = Ylam_d_[m];
        vmv.Ymu[m] = Ymu_d_[m];
      }
      sv_curv_col_vis_iso_atten(
          w_cur_d, w_rhs_d, siz_icmp, siz_iz,
          gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk,
          ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu),
          vmv, quantized, qscales);

      // Source injection after viscoelastic attenuation.
      PmlLaunchDesc pml_empty{};
      sv_curv_col_boundary_post_inner(
          medium_kind_, w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk2,
          gd_copy.nx, gd_copy.nz,
          ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
          ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
          ptr<float>(kBufMetricJac),
          ptr<float>(kBufMdRho), md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb_exec, 0, vecVx2Vz_d, pml_empty,
          src_total_number, src_max_nt, src_max_stage,
          src_max_ext, it, istage,
          src_force_actived, src_moment_actived,
          ptr<int>(kBufSrcItBegin), ptr<int>(kBufSrcItEnd),
          ptr<int>(kBufSrcExtNum), ptr<int>(kBufSrcExtIndx),
          ptr<float>(kBufSrcExtCoef),
          ptr<float>(kBufSrcFx), ptr<float>(kBufSrcFz),
          ptr<float>(kBufSrcMxx), ptr<float>(kBufSrcMzz),
          ptr<float>(kBufSrcMxz), quantized, qscales);

      if (comb.stage_kind >= 0) {
        if (core_layer_len_ > 0) {
          size_t n = core_layer_len_;
          dim3 block(256);
          dim3 grid(static_cast<unsigned>((n + block.x - 1) / block.x));
          rk_combine_all_wave_kernel<<<grid, block>>>(
              comb, siz_icmp, n, quantized, qscales);
          CUDACHECK(cudaGetLastError());
        }
        if (aux_layer_len_ > 0 && w_pre_aux_d != nullptr) {
          rk_combine_t comb_aux = comb;
          comb_aux.pre = w_pre_aux_d;
          comb_aux.tmp = w_tmp_aux_d;
          comb_aux.rhs = w_rhs_aux_d;
          comb_aux.end = w_end_aux_d;
          size_t n = aux_layer_len_;
          dim3 block(256);
          dim3 grid(static_cast<unsigned>((n + block.x - 1) / block.x));
          rk_combine_all_aux_kernel<<<grid, block>>>(comb_aux, n);
          CUDACHECK(cudaGetLastError());
        }
      }

      if (stage_kind == 2 && top_free) {
        sv_curv_col_vis_iso_free_rotate(
            w_end_d, siz_icmp, siz_iz,
            gd_copy.ni1, gd_copy.ni, gd_copy.nk2,
            ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
            quantized, qscales);
      }
    } else {
      sv_curv_col_boundary_post_inner(
          medium_kind_, w_cur_d, w_rhs_d, siz_icmp, siz_iz, ncmp,
          gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk2,
          gd_copy.nx, gd_copy.nz,
          ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiZ),
          ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaZ),
          ptr<float>(kBufMetricJac),
          ptr<float>(kBufMdRho), md_a, md_b, md_c, md_d, md_e, md_f,
          fd_ops, comb_exec, top_free, vecVx2Vz_d, pml,
          src_total_number, src_max_nt, src_max_stage,
          src_max_ext, it, istage,
          src_force_actived, src_moment_actived,
          ptr<int>(kBufSrcItBegin), ptr<int>(kBufSrcItEnd),
          ptr<int>(kBufSrcExtNum), ptr<int>(kBufSrcExtIndx),
          ptr<float>(kBufSrcExtCoef),
          ptr<float>(kBufSrcFx), ptr<float>(kBufSrcFz),
          ptr<float>(kBufSrcMxx), ptr<float>(kBufSrcMzz),
          ptr<float>(kBufSrcMxz), quantized, qscales);
      if (visco_graves && stage_kind == 2) {
        constexpr float kPi = 3.14159265358979323846f;
        const float coef = -(kPi * qs_freq_ * dt);
        sv_curv_col_vis_iso_graves_atten(
            w_end_d, siz_icmp, siz_iz,
            gd_copy.ni1, gd_copy.ni, gd_copy.nk1, gd_copy.nk,
            ncmp, Qs_d_, coef, quantized, qscales);
      }
    }

    if (stage_kind == 1) {
      float* tmp = w_tmp_d;
      w_tmp_d = w_rhs_d;
      w_rhs_d = tmp;
      float* tmp_aux = w_tmp_aux_d;
      w_tmp_aux_d = w_rhs_aux_d;
      w_rhs_aux_d = tmp_aux;
    }
  }

};

Simulation::Simulation(std::vector<int64_t> vi, std::vector<double> vf,
                       std::vector<uint64_t> ptrs,
                       std::vector<std::string> names)
    : impl_(new Impl(std::move(vi), std::move(vf), std::move(ptrs),
                     std::move(names))) {}

Simulation::~Simulation() = default;

void Simulation::onestage(int it, int istage, float coef_a, float coef_b,
                          int stage_kind) {
  impl_->onestage(it, istage, coef_a, coef_b, stage_kind);
}

void Simulation::set_levels(float* pre, float* tmp, float* rhs, float* end,
                            float* aux_pre, float* aux_tmp,
                            float* aux_rhs, float* aux_end) {
  impl_->w_pre_d = pre;
  impl_->w_tmp_d = tmp;
  impl_->w_rhs_d = rhs;
  impl_->w_end_d = end;
  if (aux_pre != nullptr || aux_tmp != nullptr ||
      aux_rhs != nullptr || aux_end != nullptr) {
    impl_->w_pre_aux_d = aux_pre;
    impl_->w_tmp_aux_d = aux_tmp;
    impl_->w_rhs_aux_d = aux_rhs;
    impl_->w_end_aux_d = aux_end;
  }
}

void Simulation::lowmem_rk_combine_tmp(float coef_a) {
  impl_->lowmem_combine_tmp(coef_a);
}

bool Simulation::lowmem() const {
  return impl_->lowmem_;
}

void Simulation::sample_step(int it) {
  impl_->sample_step(it);
}

const SimulationChunk& Simulation::finish_chunk() {
  return impl_->finish_chunk();
}

int Simulation::steps() const { return impl_->nt_total; }
int Simulation::ncmp() const { return impl_->ncmp; }
int Simulation::medium_type() const { return impl_->medium_kind_; }
int Simulation::visco_type() const { return impl_->visco_kind_; }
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

bool device_all_finite(const void* data, int64_t numel, bool is_half) {
  if (numel <= 0) return true;
  static int* dflag = nullptr;
  if (dflag == nullptr) {
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&dflag),
                                       sizeof(int));
    if (err != cudaSuccess) {
      throw std::runtime_error(
          std::string("cudaMalloc failed in all_finite: ") +
          cudaGetErrorString(err));
    }
  }
  cudaMemsetAsync(dflag, 0, sizeof(int), 0);
  const int threads = 256;
  const int64_t need_blocks = (numel + threads - 1) / threads;
  const int blocks = static_cast<int>(std::min<int64_t>(need_blocks, 65535));
  all_finite_kernel<<<blocks, threads>>>(data, numel, is_half ? 1 : 0, dflag);
  int hflag = 0;
  cudaMemcpyAsync(&hflag, dflag, sizeof(int), cudaMemcpyDeviceToHost, 0);
  const cudaError_t err = cudaStreamSynchronize(0);
  if (err != cudaSuccess) {
    throw std::runtime_error(
        std::string("all_finite kernel failed: ") + cudaGetErrorString(err));
  }
  return hflag == 0;
}

} // namespace cgfd2d
