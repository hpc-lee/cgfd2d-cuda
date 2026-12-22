#include "converters.hpp"

#include "../host/media_internal.hpp"

namespace cgfd2d {
namespace bindings {

namespace {
template <typename LineSamples>
py::list local_line_slots(const LineSamples& samples, size_t index) {
  py::list slots;
  if (index < samples.size()) {
    for (const auto& sample : samples[index]) {
      slots.append(sample.slot);
    }
  }
  return slots;
}
} // namespace

GridModel grid_model_from_py(const py::dict& d) {
  GridModel gm;
  gm.media_type_code = d["media_type_code"].cast<int>();
  gm.NL = d["NL"].cast<int>();
  gm.NGz = d["NGz"].cast<std::vector<int>>();
  gm.NI = d["NI"].cast<int>();
  gm.NX = d["NX"].cast<int>();
  gm.COL0 = d.contains("COL0") ? d["COL0"].cast<int>() : 0;
  gm.MINX = d["MINX"].cast<float>();
  gm.DX = d["DX"].cast<float>();
  gm.CONTEXT_IX0 = d.contains("CONTEXT_IX0") ? d["CONTEXT_IX0"].cast<int>() : gm.COL0;
  gm.CONTEXT_MINX = d.contains("CONTEXT_MINX") ? d["CONTEXT_MINX"].cast<float>() : gm.MINX;
  py::dict fields = d["fields"].cast<py::dict>();
  for (auto item : fields) {
    std::string name = py::str(item.first);
    TensorView view(item.second, name.c_str());
    check_2d_tensor(view, gm.NI, gm.NX, name.c_str());
    gm.fields[name] = std::vector<float>(
        view.data(), view.data() + view.size());
  }
  return gm;
}

Medium build_medium_py(const Grid& gd, const py::dict& d) {
  const MediumKind kind =
      static_cast<MediumKind>(d["kind"].cast<int>());
  const ViscoKind visco_kind =
      static_cast<ViscoKind>(d["visco_kind"].cast<int>());
  const int nmaxwell = d["nmaxwell"].cast<int>();
  if (kind == MediumKind::ViscoelasticIso ||
      visco_kind != ViscoKind::None) {
    throw std::runtime_error(
        "viscoelastic media are not supported by the CUDA solver: "
        "no viscoelastic kernels are implemented");
  }
  Medium md(gd, kind, visco_kind, nmaxwell);
  const std::string input = d["input"].cast<std::string>();
  if (input == "code") {
    md.set_code();
  } else if (input == "import") {
    if (!d.contains("components")) {
      throw std::runtime_error(
          "medium.input 'import' requires Python-read components");
    }
    py::dict components = d["components"].cast<py::dict>();
    for (const std::string& name : md.component_names()) {
      py::str key(name);
      if (!components.contains(key)) {
        throw std::runtime_error(
            "missing imported medium component: " + name);
      }
      TensorView view(components[key], name.c_str());
      check_2d_tensor(view, gd.nz, gd.nx, name.c_str());
      md.set_component_full_grid(name, view.data());
    }
  } else if (input == "grid") {
    std::string method = d.contains("equivalent_method")
                             ? d["equivalent_method"].cast<std::string>()
                             : "loc";
    if (method == "tti") {
      throw std::runtime_error(
          "medium.equivalent_method 'tti' is not supported");
    }
    if (!d.contains("grid_model")) {
      throw std::runtime_error(
          "medium.input 'grid' requires Python-read grid_model");
    }
    GridModel gm = grid_model_from_py(d["grid_model"].cast<py::dict>());
    if ((method == "har" || method == "ari") && gm.NL < 2) {
      std::string msg =
          "medium.equivalent_method '" + method +
          "': grid media file has " + std::to_string(gm.NL) +
          " layer(s) and no interface between layers; no averaging will be "
          "applied";
      if (PyErr_WarnEx(PyExc_RuntimeWarning, msg.c_str(), 1) != 0) {
        throw py::error_already_set();
      }
    }
    md.set_grid(gd, gm, method);
  } else if (input == "layer") {
    throw std::runtime_error(
        "layer medium input is no longer supported; convert the .md2lay "
        "file with cgfd2d-prepare-medium layer");
  } else {
    throw std::runtime_error("Unsupported medium input: " + input);
  }
  return md;
}

Grid read_grid(const py::handle& inputs) {
  Grid g(py::getattr(inputs, "ni").cast<int>(),
         py::getattr(inputs, "nk").cast<int>());
  g.ni = py::getattr(inputs, "ni").cast<int>();
  g.nk = py::getattr(inputs, "nk").cast<int>();
  g.nx = py::getattr(inputs, "nx").cast<int>();
  g.nz = py::getattr(inputs, "nz").cast<int>();
  g.ni1 = py::getattr(inputs, "ni1").cast<int>();
  g.ni2 = py::getattr(inputs, "ni2").cast<int>();
  g.nk1 = py::getattr(inputs, "nk1").cast<int>();
  g.nk2 = py::getattr(inputs, "nk2").cast<int>();
  g.fdx_nghosts = py::getattr(inputs, "fdx_nghosts").cast<int>();
  g.fdz_nghosts = py::getattr(inputs, "fdz_nghosts").cast<int>();
  g.npoint_ghosts = g.fdx_nghosts;
  g.siz_iz = static_cast<size_t>(g.nx);
  g.siz_icmp = static_cast<size_t>(g.nx) * static_cast<size_t>(g.nz);
  g.xmin = py::getattr(inputs, "xmin").cast<float>();
  g.xmax = py::getattr(inputs, "xmax").cast<float>();
  g.zmin = py::getattr(inputs, "zmin").cast<float>();
  g.zmax = py::getattr(inputs, "zmax").cast<float>();
  auto get_opt = [&](const char* name, auto fallback) {
    return py::hasattr(inputs, name)
               ? py::getattr(inputs, name).cast<decltype(fallback)>()
               : fallback;
  };
  g.global_ni = get_opt("global_ni", g.ni);
  g.global_nk = get_opt("global_nk", g.nk);
  g.gi0 = get_opt("gi0", 0);
  g.gk0 = get_opt("gk0", 0);
  g.physical_left = get_opt("physical_left", true);
  g.physical_right = get_opt("physical_right", true);
  g.physical_bottom = get_opt("physical_bottom", true);
  g.physical_top = get_opt("physical_top", true);
  g.mpi_rank = get_opt("mpi_rank", 0);
  g.mpi_size = get_opt("mpi_size", 1);
  g.npx = get_opt("npx", 1);
  g.npz = get_opt("npz", 1);
  g.neigh_x_low = get_opt("neigh_x_low", -1);
  g.neigh_x_high = get_opt("neigh_x_high", -1);
  g.neigh_z_low = get_opt("neigh_z_low", -1);
  g.neigh_z_high = get_opt("neigh_z_high", -1);
  auto get_ivec_opt = [&](const char* name, std::vector<int>& dst) {
    if (!py::hasattr(inputs, name)) return;
    py::object obj = py::getattr(inputs, name);
    if (obj.is_none()) return;
    dst = obj.cast<std::vector<int>>();
  };
  get_ivec_opt("x_part_starts", g.x_part_starts);
  get_ivec_opt("x_part_sizes", g.x_part_sizes);
  get_ivec_opt("z_part_starts", g.z_part_starts);
  get_ivec_opt("z_part_sizes", g.z_part_sizes);
  auto copy_tensor = [&](const char* name, std::vector<float>& dst) {
    TensorView tv(py::getattr(inputs, name), name);
    check_2d_tensor(tv, g.nz, g.nx, name);
    dst.assign(tv.data(), tv.data() + tv.size());
  };
  copy_tensor("x", g.x2d);
  copy_tensor("z", g.z2d);
  copy_tensor("jac", g.jac);
  copy_tensor("xi_x", g.xi_x);
  copy_tensor("xi_z", g.xi_z);
  copy_tensor("zeta_x", g.zeta_x);
  copy_tensor("zeta_z", g.zeta_z);
  return g;
}

Source parse_source_data(const py::dict& data) {
  Source s;
  auto get = [&](const char* key) -> py::object {
    return data[py::str(key)];
  };
  auto get_int = [&](const char* key) -> int {
    return get(key).cast<int>();
  };
  s.total_number = get_int("total_number");
  s.max_nt = get_int("max_nt");
  s.max_stage = get_int("max_stage");
  s.max_ext = get_int("max_ext");
  s.force_actived = get_int("force_actived");
  s.moment_actived = get_int("moment_actived");
  IntTensorView it_begin(get("it_begin"), "source.it_begin");
  IntTensorView it_end(get("it_end"), "source.it_end");
  IntTensorView ext_num(get("ext_num"), "source.ext_num");
  IntTensorView ext_indx(get("ext_indx"), "source.ext_indx");
  TensorView ext_coef(get("ext_coef"), "source.ext_coef");
  TensorView Fx(get("Fx"), "source.Fx");
  TensorView Fz(get("Fz"), "source.Fz");
  TensorView Mxx(get("Mxx"), "source.Mxx");
  TensorView Mzz(get("Mzz"), "source.Mzz");
  TensorView Mxz(get("Mxz"), "source.Mxz");
  if (it_begin.size() != s.total_number || it_end.size() != s.total_number ||
      ext_num.size() != s.total_number) {
    throw std::runtime_error("source array length mismatch");
  }
  s.it_begin.assign(it_begin.data(), it_begin.data() + it_begin.size());
  s.it_end.assign(it_end.data(), it_end.data() + it_end.size());
  s.ext_num.assign(ext_num.data(), ext_num.data() + ext_num.size());
  s.ext_indx.assign(ext_indx.data(), ext_indx.data() + ext_indx.size());
  s.ext_coef.assign(ext_coef.data(), ext_coef.data() + ext_coef.size());
  s.Fx.assign(Fx.data(), Fx.data() + Fx.size());
  s.Fz.assign(Fz.data(), Fz.data() + Fz.size());
  s.Mxx.assign(Mxx.data(), Mxx.data() + Mxx.size());
  s.Mzz.assign(Mzz.data(), Mzz.data() + Mzz.size());
  s.Mxz.assign(Mxz.data(), Mxz.data() + Mxz.size());
  return s;
}

namespace {
void load_fd_ops(FdOp* ops, const IntTensorView& indx,
                 const TensorView& coef, const IntTensorView& len) {
  const int* ip = indx.data();
  const float* cp = coef.data();
  const int* lp = len.data();
  for (int i = 0; i < len.size(); i++) {
    ops[i].total_len = lp[i];
    if (lp[i] < 0 || lp[i] > kMaxStencil) {
      throw std::runtime_error("invalid finite-difference stencil length");
    }
    for (int k = 0; k < lp[i]; k++) {
      ops[i].indx[k] = ip[i * kMaxStencil + k];
      ops[i].coef[k] = cp[i * kMaxStencil + k];
    }
  }
}
} // namespace

FdScheme parse_fd_scheme(const py::handle& obj) {
  FdScheme fd;
  auto get = [&](const char* name) -> py::object {
    return py::getattr(obj, name);
  };
  auto get_int = [&](const char* name) -> int {
    return py::getattr(obj, name).cast<int>();
  };
  TensorView rk_a(get("rk_a"), "fd.rk_a");
  TensorView rk_b(get("rk_b"), "fd.rk_b");
  TensorView rk_time(get("rk_rhs_time"), "fd.rk_rhs_time");
  if (rk_a.size() != 3 || rk_b.size() != 4 || rk_time.size() != 4) {
    throw std::runtime_error("fd RK coefficient size mismatch");
  }
  for (int i = 0; i < 3; i++) fd.rk_a[i] = rk_a.data()[i];
  for (int i = 0; i < 4; i++) fd.rk_b[i] = rk_b.data()[i];
  for (int i = 0; i < 4; i++) fd.rk_rhs_time[i] = rk_time.data()[i];
  fd.num_of_pairs = get_int("num_of_pairs");
  fd.num_of_fdz_op = get_int("num_of_fdz_op");

  IntTensorView fdx_indx(get("pair_fdx_indx"), "fd.pair_fdx_indx");
  TensorView fdx_coef(get("pair_fdx_coef"), "fd.pair_fdx_coef");
  IntTensorView fdx_len(get("pair_fdx_len"), "fd.pair_fdx_len");
  IntTensorView fdz_indx(get("pair_fdz_indx"), "fd.pair_fdz_indx");
  TensorView fdz_coef(get("pair_fdz_coef"), "fd.pair_fdz_coef");
  IntTensorView fdz_len(get("pair_fdz_len"), "fd.pair_fdz_len");
  if (fdx_indx.size() != NUM_RK_PAIRS * NUM_RK_STAGES * kMaxStencil ||
      fdx_coef.size() != NUM_RK_PAIRS * NUM_RK_STAGES * kMaxStencil ||
      fdx_len.size() != NUM_RK_PAIRS * NUM_RK_STAGES ||
      fdz_indx.size() != NUM_RK_PAIRS * NUM_RK_STAGES * 4 * kMaxStencil ||
      fdz_coef.size() != NUM_RK_PAIRS * NUM_RK_STAGES * 4 * kMaxStencil ||
      fdz_len.size() != NUM_RK_PAIRS * NUM_RK_STAGES * 4) {
    throw std::runtime_error("fd table shape mismatch");
  }
  load_fd_ops(&fd.pair_fdx_op[0][0][0], fdx_indx, fdx_coef, fdx_len);
  load_fd_ops(&fd.pair_fdz_op[0][0][0], fdz_indx, fdz_coef, fdz_len);

  IntTensorView fdc_indx(get("fdc_indx"), "fd.fdc_indx");
  TensorView fdc_coef(get("fdc_coef"), "fd.fdc_coef");
  fd.fdc_len = get_int("fdc_len");
  if (fd.fdc_len != 7 || fdc_indx.size() != 7 || fdc_coef.size() != 7) {
    throw std::runtime_error("fd centered operator shape mismatch");
  }
  for (int i = 0; i < 7; i++) {
    fd.fdc_indx[i] = fdc_indx.data()[i];
    fd.fdc_coef[i] = fdc_coef.data()[i];
  }
  return fd;
}

SimulationParams parse_params(const py::dict& d) {
  SimulationParams p;
  p.dt = d["dt"].cast<float>();
  p.steps = d["steps"].cast<int>();
  p.t0 = d["t0"].cast<float>();
  p.chunk_steps =
      d.contains("chunk_steps") ? d["chunk_steps"].cast<int>() : 10;

  py::dict bd = d["boundary"].cast<py::dict>();
  const char* side_names[4] = {"x_left", "x_right", "z_bottom", "z_top"};
  int side_idim[4] = {0, 0, 1, 1};
  int side_iside[4] = {0, 1, 0, 1};
  for (int s = 0; s < 4; s++) {
    py::dict sd = bd[side_names[s]].cast<py::dict>();
    SideBoundaryConfig& c = p.boundary.sides[side_idim[s]][side_iside[s]];
    c.pml = sd["pml"].cast<int>();
    c.ablexp = sd["ablexp"].cast<int>();
    c.free_surf = sd["free_surf"].cast<int>();
    c.num_layers = sd["num_layers"].cast<int>();
    c.alpha_max = sd["alpha_max"].cast<float>();
    c.beta_max = sd["beta_max"].cast<float>();
    c.ref_vel = sd["ref_vel"].cast<float>();
  }

  if (!d.contains("boundary_data")) {
    throw std::runtime_error(
        "Simulation requires boundary_data computed in Python");
  }
  py::dict bdata = d["boundary_data"].cast<py::dict>();
  py::list pml_rows = bdata["pml"].cast<py::list>();
  for (int idim = 0; idim < 2; idim++) {
    py::list row = pml_rows[idim].cast<py::list>();
    for (int iside = 0; iside < 2; iside++) {
      py::dict pd = row[iside].cast<py::dict>();
      PmlData& pml = p.boundary_data.pml[idim][iside];
      pml.is_pml = pd["is_pml"].cast<int>();
      pml.num_layers = pd["num_layers"].cast<int>();
      pml.ni1 = pd["ni1"].cast<int>();
      pml.ni2 = pd["ni2"].cast<int>();
      pml.nk1 = pd["nk1"].cast<int>();
      pml.nk2 = pd["nk2"].cast<int>();
      pml.A = tensor_to_vec(pd["A"], "boundary.pml.A");
      pml.B = tensor_to_vec(pd["B"], "boundary.pml.B");
      pml.D = tensor_to_vec(pd["D"], "boundary.pml.D");
    }
  }
  py::list blk_list = bdata["blk"].cast<py::list>();
  if (blk_list.size() != 4) {
    throw std::runtime_error("boundary_data.blk must have 4 entries");
  }
  for (int n = 0; n < 4; n++) {
    py::dict bd = blk_list[n].cast<py::dict>();
    AblexpBlock& blk = p.boundary_data.blk[n];
    blk.enable = bd["enable"].cast<int>();
    blk.ni = bd["ni"].cast<int>();
    blk.ni1 = bd["ni1"].cast<int>();
    blk.ni2 = bd["ni2"].cast<int>();
    blk.nk = bd["nk"].cast<int>();
    blk.nk1 = bd["nk1"].cast<int>();
    blk.nk2 = bd["nk2"].cast<int>();
  }
  p.boundary_data.ablexp_Ex =
      tensor_to_vec(bdata["ablexp_Ex"], "boundary.ablexp_Ex");
  p.boundary_data.ablexp_Ez =
      tensor_to_vec(bdata["ablexp_Ez"], "boundary.ablexp_Ez");
  p.boundary_data.vecVx2Vz =
      tensor_to_vec(bdata["vecVx2Vz"], "boundary.vecVx2Vz");

  py::list stations = d["stations"].cast<py::list>();
  p.stations.resize(stations.size());
  for (size_t i = 0; i < stations.size(); i++) {
    py::dict sd = stations[i].cast<py::dict>();
    StationLocation& st = p.stations[i];
    st.name = sd["name"].cast<std::string>();
    st.x = sd["x"].cast<float>();
    st.z = sd["z"].cast<float>();
    st.di = sd["di"].cast<float>();
    st.dk = sd["dk"].cast<float>();
    st.i = sd["i"].cast<int>();
    st.k = sd["k"].cast<int>();
  }

  py::list lines = d["lines"].cast<py::list>();
  p.lines.resize(lines.size());
  for (size_t i = 0; i < lines.size(); i++) {
    py::dict ld = lines[i].cast<py::dict>();
    LineInput& li = p.lines[i];
    li.name = ld["name"].cast<std::string>();
    li.start_i = ld["start_i"].cast<int>();
    li.start_k = ld["start_k"].cast<int>();
    li.inc_i = ld["inc_i"].cast<int>();
    li.inc_k = ld["inc_k"].cast<int>();
    li.count = ld["count"].cast<int>();
  }

  py::list snaps = d["snapshots"].cast<py::list>();
  p.snapshots.resize(snaps.size());
  for (size_t i = 0; i < snaps.size(); i++) {
    py::dict sd = snaps[i].cast<py::dict>();
    SnapshotInput& sn = p.snapshots[i];
    sn.name = sd["name"].cast<std::string>();
    sn.start_i = sd["start_i"].cast<int>();
    sn.start_k = sd["start_k"].cast<int>();
    sn.count_i = sd["count_i"].cast<int>();
    sn.count_k = sd["count_k"].cast<int>();
    sn.inc_i = sd["inc_i"].cast<int>();
    sn.inc_k = sd["inc_k"].cast<int>();
    sn.time_start = sd["time_start"].cast<int>();
    sn.time_incre = sd["time_incre"].cast<int>();
    sn.save_velocity = sd["save_velocity"].cast<int>();
    sn.save_stress = sd["save_stress"].cast<int>();
    sn.save_strain = sd["save_strain"].cast<int>();
  }
  return p;
}

py::dict simulation_metadata_to_dict(const Simulation& sim) {
  py::dict out;
  out["steps"] = sim.steps();
  out["ncmp"] = sim.ncmp();
  out["medium_type"] = sim.medium_type();
  out["visco_type"] = sim.visco_type();
  out["is_acoustic"] = sim.is_acoustic();
  out["cmp_names"] = sim.cmp_names();

  py::list recv_list;
  for (const auto& r : sim.receivers()) {
    py::dict d;
    d["name"] = r.name;
    d["x"] = r.x;
    d["z"] = r.z;
    d["di"] = r.di;
    d["dk"] = r.dk;
    d["i"] = r.i;
    d["k"] = r.k;
    d["owned"] = r.owned;
    d["lam0"] = r.lam0;
    d["mu0"] = r.mu0;
    recv_list.append(d);
  }
  out["receivers"] = recv_list;

  py::list line_list;
  const auto& local_line_samples = sim.local_line_samples();
  for (size_t i = 0; i < sim.lines().size(); i++) {
    const auto& l = sim.lines()[i];
    py::dict d;
    d["name"] = l.name;
    d["seq"] = l.seq;
    d["nr"] = l.nr;
    d["recv_seq"] = l.recv_seq;
    d["recv_x"] = l.recv_x;
    d["recv_z"] = l.recv_z;
    d["local_slots"] = local_line_slots(local_line_samples, i);
    line_list.append(d);
  }
  out["lines"] = line_list;

  py::list snap_list;
  for (const auto& s : sim.snapshots()) {
    py::dict d;
    d["name"] = s.name;
    d["i1"] = s.i1;
    d["k1"] = s.k1;
    d["ni"] = s.ni;
    d["nk"] = s.nk;
    d["di"] = s.di;
    d["dk"] = s.dk;
    d["it1"] = s.it1;
    d["dit"] = s.dit;
    d["i1_to_glob"] = s.i1_to_glob;
    d["k1_to_glob"] = s.k1_to_glob;
    d["out_vel"] = s.out_vel;
    d["out_stress"] = s.out_stress;
    d["out_strain"] = s.out_strain;
    d["is_acoustic"] = s.is_acoustic;
    snap_list.append(d);
  }
  out["snapshots"] = snap_list;
  return out;
}


py::dict simulation_chunk_to_dict(const Simulation& sim,
                                  const SimulationChunk& chunk) {
  py::dict out;
  const py::ssize_t nsteps = static_cast<py::ssize_t>(chunk.nsteps);
  const py::ssize_t ncmp = static_cast<py::ssize_t>(sim.ncmp());
  out["start_step"] = chunk.start_step;
  out["nsteps"] = chunk.nsteps;
  out["times"] = vec_to_tensor(chunk.times, {nsteps});
  out["receivers"] = vec_to_tensor(
      chunk.receivers,
      {static_cast<py::ssize_t>(chunk.receiver_count), ncmp, nsteps});
  out["receiver_slots"] = sim.owned_receiver_indices();

  py::list line_list;
  py::list line_slot_list;
  const auto& local_line_samples = sim.local_line_samples();
  for (size_t ln = 0; ln < chunk.lines.size(); ln++) {
    py::ssize_t lnr = static_cast<py::ssize_t>(chunk.line_nr[ln]);
    line_list.append(vec_to_tensor(
        chunk.lines[ln], {lnr, ncmp, nsteps}));
    line_slot_list.append(local_line_slots(local_line_samples, ln));
  }
  out["lines"] = line_list;
  out["line_slots"] = line_slot_list;

  py::list snap_list;
  for (const auto& sc : chunk.snapshots) {
    const SnapshotInfo& info = sim.snapshots()[sc.index];
    const LocalSnapBlock& lb = sim.local_snap_blocks()[sc.index];
    py::dict d;
    d["index"] = sc.index;
    d["name"] = info.name;
    d["local_active"] = lb.active;
    d["local_i0"] = lb.out_i0;
    d["local_k0"] = lb.out_k0;
    d["local_ni"] = lb.lni;
    d["local_nk"] = lb.lnk;
    const py::ssize_t nframes =
        static_cast<py::ssize_t>(sc.times.size());
    d["times"] = vec_to_tensor(sc.times, {nframes});
    std::vector<py::ssize_t> shape = {
        nframes, static_cast<py::ssize_t>(sc.nk),
        static_cast<py::ssize_t>(sc.ni)};
    auto put_tensor = [&](const char* key, const std::vector<float>& data) {
      d[py::str(key)] = vec_to_tensor(data, shape);
    };
    if (info.out_vel == 1) {
      put_tensor("Vx", sc.Vx);
      put_tensor("Vz", sc.Vz);
    }
    if (info.out_stress == 1) {
      if (info.is_acoustic) {
        put_tensor("Tii", sc.Tii);
      } else {
        put_tensor("Txx", sc.Txx);
        put_tensor("Tzz", sc.Tzz);
        put_tensor("Txz", sc.Txz);
      }
    }
    if (info.out_strain == 1 && !info.is_acoustic) {
      put_tensor("Exx", sc.Exx);
      put_tensor("Ezz", sc.Ezz);
      put_tensor("Exz", sc.Exz);
    }
    snap_list.append(d);
  }
  out["snapshots"] = snap_list;
  return out;
}

} // namespace bindings
} // namespace cgfd2d
