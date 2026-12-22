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

  const Medium* md_host = nullptr;
  FdScheme fd;
  SimResult res;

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

  Impl(Grid& gd, Medium& md, Source& src, const SimulationParams& params,
       const FdScheme& fd_in) {
    md_host = &md;
    fd = fd_in;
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
    res.ncmp = ncmp;
    res.medium_type = static_cast<int>(md.kind);
    res.visco_type = static_cast<int>(md.visco_kind);
    res.nt_total = params.nt_total;
    res.cmp_names.clear();
    res.cmp_names.push_back("Vx");
    res.cmp_names.push_back("Vz");
    if (acoustic) {
      res.cmp_names.push_back("P");
    } else {
      res.cmp_names.push_back("Txx");
      res.cmp_names.push_back("Tzz");
      res.cmp_names.push_back("Txz");
    }

    dt = params.dt;
    nt_total = params.nt_total;
    t0 = params.t0;
    max_nt = nt_total;
    siz_iz = static_cast<int>(gd.siz_iz);
    siz_icmp = gd.siz_icmp;
    siz_ilevel = static_cast<size_t>(ncmp) * siz_icmp;

    //----------------------------------------------------------------------
    // Receiver setup (GPU 1-based grid-index convention)
    //----------------------------------------------------------------------
    for (size_t ir = 0; ir < params.stations.size(); ir++) {
      const StationInput& st = params.stations[ir];
      float rx = st.x;
      float rz = st.z;
      int is_coord = st.is_coord;
      int is_depth = st.is_depth;
      int ix = 0, iz = 0;
      float rx_inc = 0.0f, rz_inc = 0.0f;

      if (is_coord == 0) {
        // Receiver grid indices are 1-based; subtract 1 and apply the ghost
        // offset.
        rx = rx - 1.0f + static_cast<float>(gd.fdx_nghosts);
        if (is_depth == 1) {
          rz = static_cast<float>(gd.nk2) - rz +
               static_cast<float>(gd.fdz_nghosts);
        } else {
          rz = rz - 1.0f + static_cast<float>(gd.fdz_nghosts);
        }
        ix = static_cast<int>(rx + 0.0f);
        iz = static_cast<int>(rz + 0.0f);
        rx_inc = rx - ix;
        rz_inc = rz - iz;
      } else {
        if (is_depth == 1) gd.depth_to_axis(rx, rz);
        gd.coord_to_local_indx(rx, rz, ix, iz, rx_inc, rz_inc);
        if (rx_inc < 0.0f) {
          rx_inc = 1.0f + rx_inc;
          ix -= 1;
        }
        if (rz_inc < 0.0f) {
          rz_inc = 1.0f + rz_inc;
          iz -= 1;
        }
      }

      if (gd.lindx_is_inner(ix, iz) == 1) {
        if (is_coord == 0) {
          rx = gd.coord_get_x(ix, iz);
          rz = gd.coord_get_z(ix, iz);
        }
        ReceiverResult one;
        one.name = st.name;
        one.x = rx;
        one.z = rz;
        one.i = ix;
        one.k = iz;
        one.di = rx_inc;
        one.dk = rz_inc;
        one.indx1d[0] = ix + iz * static_cast<int>(gd.siz_iz);
        one.indx1d[1] = ix + 1 + iz * static_cast<int>(gd.siz_iz);
        one.indx1d[2] = ix + (iz + 1) * static_cast<int>(gd.siz_iz);
        one.indx1d[3] = ix + 1 + (iz + 1) * static_cast<int>(gd.siz_iz);
        one.seismo.assign(static_cast<size_t>(ncmp) * max_nt, 0.0f);
        if (md.kind == MediumKind::ElasticIso) {
          one.lam0 = md.lambda[one.indx1d[0]];
          one.mu0 = md.mu[one.indx1d[0]];
        } else {
          one.lam0 = 0.0f;
          one.mu0 = 0.0f;
        }
        res.receivers.push_back(std::move(one));
      } else {
        std::printf("#########         ########\n");
        std::printf("######### Warning ########\n");
        std::printf("#########         ########\n");
        std::printf(
            "recv number %d physical coordinates are outside calculation area "
            "!\n",
            static_cast<int>(ir));
      }
    }

    //----------------------------------------------------------------------
    // Receiver lines setup
    //----------------------------------------------------------------------
    for (size_t n = 0; n < params.lines.size(); n++) {
      const LineInput& li = params.lines[n];
      int nr = 0;
      for (int ipt = 0; ipt < li.count; ipt++) {
        int gi = li.start_i + ipt * li.inc_i;
        int gk = li.start_k + ipt * li.inc_k;
        if (gd.pindx_is_inner(gi, gk)) nr++;
      }
      if (nr > 0) {
        LineResult line;
        line.name = li.name;
        line.seq = static_cast<int>(n);
        line.nr = nr;
        line.recv_seq.assign(nr, 0);
        line.recv_iptr.assign(nr, 0);
        line.recv_x.assign(nr, 0.0f);
        line.recv_z.assign(nr, 0.0f);
        line.seismo.assign(static_cast<size_t>(nr) * ncmp * max_nt, 0.0f);
        int ir_line = 0;
        for (int ipt = 0; ipt < li.count; ipt++) {
          int gi = li.start_i + ipt * li.inc_i;
          int gk = li.start_k + ipt * li.inc_k;
          if (gd.pindx_is_inner(gi, gk)) {
            int i = gi + gd.fdx_nghosts;
            int k = gk + gd.fdz_nghosts;
            int iptr = i + k * static_cast<int>(gd.siz_iz);
            line.recv_seq[ir_line] = ipt;
            line.recv_iptr[ir_line] = iptr;
            line.recv_x[ir_line] = gd.coord_get_x(i, k);
            line.recv_z[ir_line] = gd.coord_get_z(i, k);
            ir_line++;
          }
        }
        res.lines.push_back(std::move(line));
      }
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
        if (gd.pindx_is_inner_k(gk) == 1) {
          if (gk1 == -1) {
            gk1 = gk;
            k_in_nc = n3;
          }
          ngk++;
        }
        if (gk > gd.nk - 1) break;
      }
      int gi1 = -1, ngi = 0, i_in_nc = 0;
      for (int n1 = 0; n1 < si.count_i; n1++) {
        int gi = si.start_i + n1 * si.inc_i;
        if (gd.pindx_is_inner_i(gi) == 1) {
          if (gi1 == -1) {
            gi1 = gi;
            i_in_nc = n1;
          }
          ngi++;
        }
        if (gi > gd.ni - 1) break;
      }
      if (ngi > 0 && ngk > 0) {
        SnapshotResult snap;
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
        res.snapshots.push_back(std::move(snap));
      }
    }

    res.active_snapshots = static_cast<int>(res.snapshots.size());

    //----------------------------------------------------------------------
    // Boundary setup on host
    //----------------------------------------------------------------------
    Boundary bdry_holder;
    bdry_holder.init(gd, params.boundary, dt, ncmp);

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

    // Free-surface conversion matrix on device
    if (bdry_d.is_sides_free[CONST_NDIM - 1][1] == 1) {
      dim3 block(128);
      dim3 grid;
      grid.x = (gd.ni + block.x - 1) / block.x;
      if (md_d.medium_type == CONST_MEDIUM_ELASTIC_ISO) {
        sv_curv_col_el_iso_dvh2dvz_gpu<<<grid, block>>>(gd_d, metric_d, md_d,
                                                        bdry_d);
      } else if (md_d.medium_type == CONST_MEDIUM_ELASTIC_ANISO) {
        sv_curv_col_el_aniso_dvh2dvz_gpu<<<grid, block>>>(gd_d, metric_d,
                                                          md_d, bdry_d);
      } else if (md_d.medium_type == CONST_MEDIUM_ELASTIC_VTI) {
        sv_curv_col_el_vti_dvh2dvz_gpu<<<grid, block>>>(gd_d, metric_d, md_d,
                                                        bdry_d);
      }
      CUDACHECK(cudaDeviceSynchronize());
    }

    w_end_host.assign(siz_ilevel, 0.0f);
  }

  ~Impl() {
    dealloc_md_device(md_d);
    dealloc_fd_device(fd_wav_d);
    dealloc_metric_device(metric_d);
    dealloc_src_device(src_d);
    dealloc_bdry_device(bdry_d);
    dealloc_wave_device(wav_d);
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

  void sample_step(int it) {
    float t_cur = it * dt + t0;
    float t_end = t_cur + dt;
    cudaError_t copy_err = cudaMemcpy(w_end_host.data(), w_end_d,
                                      siz_ilevel * sizeof(float),
                                      cudaMemcpyDeviceToHost);
    CUDACHECK(copy_err);

    // Receivers
    for (size_t ir = 0; ir < res.receivers.size(); ir++) {
      ReceiverResult& r = res.receivers[ir];
      float Lx2 = r.di;
      float Lx1 = 1.0 - Lx2;
      float Lz2 = r.dk;
      float Lz1 = 1.0 - Lz2;
      for (int icmp = 0; icmp < ncmp; icmp++) {
        int iptr_sta = icmp * max_nt + it;
        size_t iptr_cmp = static_cast<size_t>(icmp) * siz_icmp;
        r.seismo[iptr_sta] =
            w_end_host[iptr_cmp + r.indx1d[0]] * Lx1 * Lz1 +
            w_end_host[iptr_cmp + r.indx1d[1]] * Lx2 * Lz1 +
            w_end_host[iptr_cmp + r.indx1d[2]] * Lx1 * Lz2 +
            w_end_host[iptr_cmp + r.indx1d[3]] * Lx2 * Lz2;
      }
    }

    // Lines
    for (size_t n = 0; n < res.lines.size(); n++) {
      LineResult& line = res.lines[n];
      for (int ir = 0; ir < line.nr; ir++) {
        int iptr = line.recv_iptr[ir];
        float* this_seismo =
            line.seismo.data() + static_cast<size_t>(ir) * ncmp * max_nt;
        for (int icmp = 0; icmp < ncmp; icmp++) {
          int iptr_seismo = icmp * max_nt + it;
          this_seismo[iptr_seismo] =
              w_end_host[static_cast<size_t>(icmp) * siz_icmp + iptr];
        }
      }
    }

    // Snapshots: sampling condition and packing.
    for (size_t n = 0; n < res.snapshots.size(); n++) {
      SnapshotResult& snap = res.snapshots[n];
      int snap_it1 = snap.it1;
      int snap_dit = snap.dit;
      int snap_it_mod = (it - snap_it1) % snap_dit;
      int snap_it_num = (it - snap_it1) / snap_dit;
      int snap_nt_total = (nt_total - snap_it1) / snap_dit;
      if (it >= snap_it1 && snap_it_num <= snap_nt_total &&
          snap_it_mod == 0) {
        snap.times.push_back(t_end);
        size_t frame_elems =
            static_cast<size_t>(snap.ni) * static_cast<size_t>(snap.nk);
        auto pack_frame = [&](const float* comp, std::vector<float>& out) {
          size_t old = out.size();
          out.resize(old + frame_elems);
          float* dst = out.data() + old;
          size_t idx = 0;
          for (int n3 = 0; n3 < snap.nk; n3++) {
            int k = snap.k1 + n3 * snap.dk;
            for (int n1 = 0; n1 < snap.ni; n1++) {
              int i = snap.i1 + n1 * snap.di;
              size_t iptr = static_cast<size_t>(i) +
                            static_cast<size_t>(k) * static_cast<size_t>(siz_iz);
              dst[idx++] = comp[iptr];
            }
          }
        };
        const float* Vx_p = w_end_host.data() + 0 * siz_icmp;
        const float* Vz_p = w_end_host.data() + 1 * siz_icmp;
        const float* Txx_p = w_end_host.data() + 2 * siz_icmp;
        const float* Tzz_p = (is_acoustic ? w_end_host.data() + 2 * siz_icmp
                                          : w_end_host.data() + 3 * siz_icmp);
        const float* Txz_p = (is_acoustic ? w_end_host.data() + 2 * siz_icmp
                                          : w_end_host.data() + 4 * siz_icmp);
        if (snap.out_vel == 1) {
          pack_frame(Vx_p, snap.Vx);
          pack_frame(Vz_p, snap.Vz);
        }
        if (snap.out_stress == 1) {
          if (is_acoustic) {
            pack_frame(Txx_p, snap.Tii);
          } else {
            pack_frame(Txx_p, snap.Txx);
            pack_frame(Tzz_p, snap.Tzz);
            pack_frame(Txz_p, snap.Txz);
          }
        }
        if (snap.out_strain == 1) {
          // Snapshot strain conversion for elastic isotropic media.
          if (md_d.medium_type == CONST_MEDIUM_ELASTIC_ISO) {
            size_t old = snap.Exx.size();
            snap.Exx.resize(old + frame_elems);
            snap.Ezz.resize(old + frame_elems);
            snap.Exz.resize(old + frame_elems);
            float* dst_exx = snap.Exx.data() + old;
            float* dst_ezz = snap.Ezz.data() + old;
            float* dst_exz = snap.Exz.data() + old;
            size_t idx = 0;
            for (int n3 = 0; n3 < snap.nk; n3++) {
              int k = snap.k1 + n3 * snap.dk;
              for (int n1 = 0; n1 < snap.ni; n1++) {
                int i = snap.i1 + n1 * snap.di;
                size_t iptr = static_cast<size_t>(i) +
                              static_cast<size_t>(k) *
                                  static_cast<size_t>(siz_iz);
                float lam = md_host->lambda[iptr];
                float mu = md_host->mu[iptr];
                float E1 = -lam / (2.0 * mu * (2.0 * lam + 2.0 * mu));
                float E2 = 0.5 / mu;
                float E0 = E1 * (Txx_p[iptr] + Tzz_p[iptr]);
                dst_exx[idx] = E0 - E2 * Txx_p[iptr];
                dst_ezz[idx] = E0 - E2 * Tzz_p[iptr];
                dst_exz[idx] = E2 * Txz_p[iptr];
                idx++;
              }
            }
          }
        }
      }
    }
  }

  void finish_step(int it) {
    apply_ablexp();
    sample_step(it);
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

  const SimResult& run() {
    for (int it = 0; it < nt_total; it++) {
      for (int istage = 0; istage < fd.num_rk_stages; istage++) {
        onestage(it, istage);
        if (istage == 0) {
          rk_combine(fd.rk_a[istage] * dt, fd.rk_b[istage] * dt, 0);
        } else if (istage < fd.num_rk_stages - 1) {
          rk_combine(fd.rk_a[istage] * dt, fd.rk_b[istage] * dt, 1);
        } else {
          rk_combine(0.0f, fd.rk_b[istage] * dt, 2);
        }
      }
      finish_step(it);
    }
    return res;
  }
};

Simulation::Simulation(Grid& gd, Medium& md, Source& src,
                       const SimulationParams& params, const FdScheme& fd)
    : impl_(new Impl(gd, md, src, params, fd)) {}

Simulation::~Simulation() = default;

void Simulation::onestage(int it, int istage) {
  impl_->onestage(it, istage);
}

void Simulation::rk_combine(float coef_a, float coef_b, int stage_kind) {
  impl_->rk_combine(coef_a, coef_b, stage_kind);
}

void Simulation::finish_step(int it) {
  impl_->finish_step(it);
}

const SimResult& Simulation::result() const {
  return impl_->res;
}

const SimResult& Simulation::run() {
  return impl_->run();
}

SimResult run_simulation(Grid& gd, Medium& md, Source& src,
                         const SimulationParams& params,
                         const FdScheme& fd) {
  Simulation sim(gd, md, src, params, fd);
  return sim.run();
}

} // namespace cgfd2d
