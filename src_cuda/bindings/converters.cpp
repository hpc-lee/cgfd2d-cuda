#include "converters.hpp"

#include <algorithm>
#include <cstdint>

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

namespace {
std::vector<std::string> medium_component_names(int kind) {
  std::vector<std::string> names;
  names.push_back("rho");
  if (kind == static_cast<int>(MediumKind::AcousticIso)) {
    names.push_back("kappa");
  } else if (kind == static_cast<int>(MediumKind::ElasticIso)) {
    names.push_back("lambda");
    names.push_back("mu");
  } else if (kind == static_cast<int>(MediumKind::ElasticVti)) {
    names.push_back("c11");
    names.push_back("c13");
    names.push_back("c33");
    names.push_back("c55");
  } else if (kind == static_cast<int>(MediumKind::ElasticAniso)) {
    names.push_back("c11");
    names.push_back("c13");
    names.push_back("c15");
    names.push_back("c33");
    names.push_back("c35");
    names.push_back("c55");
  }
  return names;
}
} // namespace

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
  g.siz_iz = static_cast<size_t>(g.nx);
  g.siz_icmp = static_cast<size_t>(g.nx) * static_cast<size_t>(g.nz);
  auto get_opt = [&](const char* name, auto fallback) {
    return py::hasattr(inputs, name)
               ? py::getattr(inputs, name).cast<decltype(fallback)>()
               : fallback;
  };
  g.global_ni = get_opt("global_ni", g.ni);
  g.global_nk = get_opt("global_nk", g.nk);
  g.gi0 = get_opt("gi0", 0);
  g.gk0 = get_opt("gk0", 0);
  g.mpi_rank = get_opt("mpi_rank", 0);
  g.mpi_size = get_opt("mpi_size", 1);
  g.mpi_launched = get_opt("mpi_launched", false);
  g.neigh_x_low = get_opt("neigh_x_low", -1);
  g.neigh_x_high = get_opt("neigh_x_high", -1);
  g.neigh_z_low = get_opt("neigh_z_low", -1);
  g.neigh_z_high = get_opt("neigh_z_high", -1);
  // Coordinates and metric tensors are only consumed on the device through
  // the buffers allocated by cgfd2d.solver.device; keep only metadata here.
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
  // Source arrays live on the device (allocated by the Python side).
  // Keep only the metadata in the host Source object.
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
  const int n = s.total_number;
  if (it_begin.size() != n || it_end.size() != n || ext_num.size() != n ||
      ext_indx.size() != n * s.max_ext ||
      ext_coef.size() != n * s.max_ext) {
    throw std::runtime_error("source array length mismatch");
  }
  const int nt = n * s.max_nt * s.max_stage;
  if (Fx.size() != nt || Fz.size() != nt || Mxx.size() != nt ||
      Mzz.size() != nt || Mxz.size() != nt) {
    throw std::runtime_error("source time array length mismatch");
  }
  return s;
}

namespace {
void load_fd_lengths(FdOp* ops, const IntTensorView& len) {
  const int* lp = len.data();
  for (int i = 0; i < len.size(); i++) {
    if (lp[i] < 0 || lp[i] > kMaxStencil) {
      throw std::runtime_error("invalid finite-difference stencil length");
    }
    ops[i].total_len = lp[i];
  }
}
} // namespace

FdScheme parse_fd_scheme(const py::handle& obj) {
  FdScheme fd;
  auto get_int = [&](const char* name) -> int {
    return py::getattr(obj, name).cast<int>();
  };
  fd.num_of_pairs = get_int("num_of_pairs");
  fd.num_of_fdz_op = get_int("num_of_fdz_op");

  IntTensorView fdx_len(
      py::getattr(obj, "pair_fdx_len"), "fd.pair_fdx_len");
  IntTensorView fdz_len(
      py::getattr(obj, "pair_fdz_len"), "fd.pair_fdz_len");
  IntTensorView fdx_indx(
      py::getattr(obj, "pair_fdx_indx"), "fd.pair_fdx_indx");
  IntTensorView fdz_indx(
      py::getattr(obj, "pair_fdz_indx"), "fd.pair_fdz_indx");
  if (fdx_len.size() != NUM_RK_PAIRS * NUM_RK_STAGES ||
      fdz_len.size() != NUM_RK_PAIRS * NUM_RK_STAGES * 4 ||
      fdx_indx.size() != NUM_RK_PAIRS * NUM_RK_STAGES * kMaxStencil ||
      fdz_indx.size() != NUM_RK_PAIRS * NUM_RK_STAGES * 4 * kMaxStencil) {
    throw std::runtime_error("fd table shape mismatch");
  }
  load_fd_lengths(&fd.pair_fdx_op[0][0][0], fdx_len);
  load_fd_lengths(&fd.pair_fdz_op[0][0][0], fdz_len);
  // DRP stencils point forward (first offset -1) or backward (first offset -3).
  auto stencil_dir = [](int first) -> int {
    if (first == -1) return 0;
    if (first == -3) return 1;
    throw std::runtime_error("unexpected DRP stencil orientation");
  };
  const int* fdx_ip = fdx_indx.data();
  const int* fdz_ip = fdz_indx.data();
  for (int ipair = 0; ipair < NUM_RK_PAIRS; ipair++) {
    for (int istage = 0; istage < NUM_RK_STAGES; istage++) {
      const int stage = ipair * NUM_RK_STAGES + istage;
      fd.pair_fdx_op[ipair][istage][0].dir =
          stencil_dir(fdx_ip[stage * kMaxStencil]);
      const int kdir =
          stencil_dir(fdz_ip[(stage * 4 + 3) * kMaxStencil]);
      for (int ilay = 0; ilay < 4; ilay++) {
        FdOp& op = fd.pair_fdz_op[ipair][istage][ilay];
        op.dir = kdir;
        op.last_indx = fdz_ip[(stage * 4 + ilay) * kMaxStencil +
                              op.total_len - 1];
      }
    }
  }
  return fd;
}

namespace {

struct DeviceTensorInfo {
  uintptr_t addr = 0;
  int64_t numel = 0;
};

std::string torch_dtype_name(const py::object& tensor) {
  return py::str(tensor.attr("dtype")).cast<std::string>();
}

DeviceTensorInfo device_tensor_info(const py::dict& d,
                                    const std::string& key,
                                    const std::string& expected_dtype) {
  py::str pkey(key);
  if (!d.contains(pkey)) {
    throw std::runtime_error("missing device buffer: " + key);
  }
  py::object t = d[pkey];
  if (!py::hasattr(t, "data_ptr") || !py::hasattr(t, "is_cuda")) {
    throw std::runtime_error("device buffer is not a torch tensor: " + key);
  }
  if (!t.attr("is_cuda").cast<bool>()) {
    throw std::runtime_error("device buffer is not on CUDA: " + key);
  }
  if (!t.attr("is_contiguous")().cast<bool>()) {
    throw std::runtime_error("device buffer is not contiguous: " + key);
  }
  const std::string actual = torch_dtype_name(t);
  if (actual.find(expected_dtype) == std::string::npos) {
    throw std::runtime_error(
        "device buffer " + key + " has dtype " + actual +
        ", expected " + expected_dtype);
  }
  DeviceTensorInfo info;
  info.numel = t.attr("numel")().cast<int64_t>();
  info.addr = t.attr("data_ptr")().cast<uintptr_t>();
  return info;
}

template <typename T>
T* device_ptr(const py::dict& d, const std::string& key,
              const std::string& dtype, int64_t expected_numel) {
  DeviceTensorInfo info = device_tensor_info(d, key, dtype);
  if (info.numel != expected_numel) {
    throw std::runtime_error(
        "device buffer " + key + " has " + std::to_string(info.numel) +
        " elements, expected " + std::to_string(expected_numel));
  }
  if (info.numel == 0) return nullptr;
  return reinterpret_cast<T*>(info.addr);
}

template <typename T>
T* optional_device_ptr(const py::dict& d, const std::string& key,
                       const std::string& dtype, int64_t expected_numel) {
  py::str pkey(key);
  if (!d.contains(pkey)) return nullptr;
  DeviceTensorInfo info = device_tensor_info(d, key, dtype);
  if (info.numel == 0) return nullptr;
  if (expected_numel >= 0 && info.numel != expected_numel) {
    throw std::runtime_error(
        "device buffer " + key + " has " + std::to_string(info.numel) +
        " elements, expected " + std::to_string(expected_numel));
  }
  return reinterpret_cast<T*>(info.addr);
}

} // namespace

DeviceBuffers parse_device_buffers(const py::dict& d, const Grid& g,
                                   int medium_kind, const Source& src,
                                   const SimulationParams& params) {
  DeviceBuffers b;
  const int64_t siz_icmp = static_cast<int64_t>(g.siz_icmp);
  const int ncmp =
      (medium_kind == static_cast<int>(MediumKind::AcousticIso)) ? 3 : 5;

  int64_t wave_layer_len = static_cast<int64_t>(ncmp) * siz_icmp;
  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      const PmlData& pd = params.boundary_data.pml[idim][iside];
      if (pd.is_pml != 1) continue;
      const int64_t ax = static_cast<int64_t>(pd.ni2) - pd.ni1 + 1;
      const int64_t az = static_cast<int64_t>(pd.nk2) - pd.nk1 + 1;
      wave_layer_len += static_cast<int64_t>(ncmp) * ax * az;
    }
  }
  b.wave_layer_len = static_cast<size_t>(wave_layer_len);
  b.wave = device_ptr<float>(d, "wave", "float32", 4 * wave_layer_len);

  auto metric = [&](const char* key, float** out) {
    *out = device_ptr<float>(d, std::string("metric_") + key,
                             "float32", siz_icmp);
  };
  metric("jac", &b.metric_jac);
  metric("xi_x", &b.metric_xi_x);
  metric("xi_z", &b.metric_xi_z);
  metric("zeta_x", &b.metric_zeta_x);
  metric("zeta_z", &b.metric_zeta_z);
  b.metric_cart = device_ptr<float>(d, "metric_cart", "float32", 3);
  b.metric_cart_x_xi = device_ptr<float>(
      d, "metric_cart_x_xi", "float32", g.ni);
  b.metric_cart_x_zt = device_ptr<float>(
      d, "metric_cart_x_zt", "float32", g.ni);
  b.metric_cart_z_xi = device_ptr<float>(
      d, "metric_cart_z_xi", "float32", g.nk);
  b.metric_cart_z_zt = device_ptr<float>(
      d, "metric_cart_z_zt", "float32", g.nk);

  for (const std::string& name : medium_component_names(medium_kind)) {
    float* p = device_ptr<float>(d, "medium_" + name, "float32", siz_icmp);
    if (name == "rho") b.md_rho = p;
    else if (name == "kappa") b.md_kappa = p;
    else if (name == "lambda") b.md_lambda = p;
    else if (name == "mu") b.md_mu = p;
    else if (name == "c11") b.md_c11 = p;
    else if (name == "c13") b.md_c13 = p;
    else if (name == "c15") b.md_c15 = p;
    else if (name == "c33") b.md_c33 = p;
    else if (name == "c35") b.md_c35 = p;
    else if (name == "c55") b.md_c55 = p;
  }

  b.source_mask = device_ptr<unsigned char>(
      d, "source_mask", "uint8", siz_icmp);
  const int64_t nsrc = src.total_number;
  const int64_t next = nsrc * src.max_ext;
  b.source_combine_index = device_ptr<int>(
      d, "source_combine_index", "int32", next);
  const int64_t ntime = nsrc * src.max_nt * src.max_stage;
  b.src_it_begin = device_ptr<int>(d, "source_it_begin", "int32", nsrc);
  b.src_it_end = device_ptr<int>(d, "source_it_end", "int32", nsrc);
  b.src_ext_num = device_ptr<int>(d, "source_ext_num", "int32", nsrc);
  b.src_ext_indx = device_ptr<int>(d, "source_ext_indx", "int32", next);
  b.src_ext_coef = device_ptr<float>(d, "source_ext_coef", "float32", next);
  b.src_Fx = device_ptr<float>(d, "source_Fx", "float32", ntime);
  b.src_Fz = device_ptr<float>(d, "source_Fz", "float32", ntime);
  b.src_Mxx = device_ptr<float>(d, "source_Mxx", "float32", ntime);
  b.src_Mzz = device_ptr<float>(d, "source_Mzz", "float32", ntime);
  b.src_Mxz = device_ptr<float>(d, "source_Mxz", "float32", ntime);

  b.boundary_ablexp_Ex = optional_device_ptr<float>(
      d, "boundary_ablexp_Ex", "float32", g.nx);
  b.boundary_ablexp_Ez = optional_device_ptr<float>(
      d, "boundary_ablexp_Ez", "float32", g.nz);
  const bool top_free = params.boundary.sides[1][1].free_surf == 1;
  if (top_free) {
    b.boundary_vecVx2Vz = device_ptr<float>(
        d, "boundary_vecVx2Vz", "float32", static_cast<int64_t>(g.nx) * 4);
  } else {
    b.boundary_vecVx2Vz = optional_device_ptr<float>(
        d, "boundary_vecVx2Vz", "float32", -1);
  }

  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      const PmlData& pd = params.boundary_data.pml[idim][iside];
      if (pd.is_pml != 1) continue;
      const std::string prefix = "boundary_pml_" +
                                 std::to_string(idim) + "_" +
                                 std::to_string(iside);
      const int64_t npoints = static_cast<int64_t>(pd.num_layers) + 1;
      b.pml_A[idim][iside] = device_ptr<float>(
          d, prefix + "_A", "float32", npoints);
      b.pml_B[idim][iside] = device_ptr<float>(
          d, prefix + "_B", "float32", npoints);
      b.pml_D[idim][iside] = device_ptr<float>(
          d, prefix + "_D", "float32", npoints);
    }
  }

  const int64_t fdx_n = static_cast<int64_t>(NUM_RK_PAIRS) *
                        NUM_RK_STAGES * kMaxStencil;
  const int64_t fdz_n = fdx_n * 4;
  const int64_t fdz_len_n = static_cast<int64_t>(NUM_RK_PAIRS) *
                            NUM_RK_STAGES * 4;
  b.fd_fdx_indx = device_ptr<int>(d, "fd_fdx_indx", "int32", fdx_n);
  b.fd_fdx_shift = device_ptr<int64_t>(d, "fd_fdx_shift", "int64", fdx_n);
  b.fd_fdz_indx = device_ptr<int>(d, "fd_fdz_indx", "int32", fdz_n);
  b.fd_fdz_shift = device_ptr<int64_t>(d, "fd_fdz_shift", "int64", fdz_n);
  b.fd_fdz_len = device_ptr<int>(d, "fd_fdz_len", "int32", fdz_len_n);

  if (g.mpi_size > 1) {
    const int64_t xcount = static_cast<int64_t>(ncmp) * g.nz * 3;
    const int64_t zcount = static_cast<int64_t>(ncmp) * 3 * g.nx;
    b.halo_send_x = device_ptr<float>(
        d, "halo_send_x", "float32", 2 * xcount);
    b.halo_recv_x = device_ptr<float>(
        d, "halo_recv_x", "float32", 2 * xcount);
    b.halo_send_z = device_ptr<float>(
        d, "halo_send_z", "float32", 2 * zcount);
    b.halo_recv_z = device_ptr<float>(
        d, "halo_recv_z", "float32", 2 * zcount);
  }

  {
    DeviceTensorInfo idx = device_tensor_info(d, "sample_index", "int32");
    DeviceTensorInfo raw = device_tensor_info(d, "sample_raw", "float32");
    const int64_t cap = std::min(idx.numel, raw.numel);
    b.sample_capacity = static_cast<size_t>(cap);
    b.sample_index = cap > 0 ? reinterpret_cast<int*>(idx.addr) : nullptr;
    b.sample_raw = cap > 0 ? reinterpret_cast<float*>(raw.addr) : nullptr;
  }
  return b;
}

float* parse_device_float_ptr(const py::object& tensor,
                              const std::string& name) {
  if (!py::hasattr(tensor, "data_ptr") || !py::hasattr(tensor, "is_cuda")) {
    throw std::runtime_error(name + " is not a torch tensor");
  }
  if (!tensor.attr("is_cuda").cast<bool>()) {
    throw std::runtime_error(name + " is not on CUDA");
  }
  if (!tensor.attr("is_contiguous")().cast<bool>()) {
    throw std::runtime_error(name + " is not contiguous");
  }
  const std::string actual = torch_dtype_name(tensor);
  if (actual.find("float32") == std::string::npos) {
    throw std::runtime_error(name + " has dtype " + actual +
                             ", expected torch.float32");
  }
  if (tensor.attr("numel")().cast<int64_t>() <= 0) {
    throw std::runtime_error(name + " is empty");
  }
  return reinterpret_cast<float*>(
      tensor.attr("data_ptr")().cast<uintptr_t>());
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
    if (ld.contains("coords")) {
      py::list coords = ld["coords"].cast<py::list>();
      for (const auto& item : coords) {
        py::list pt = item.cast<py::list>();
        li.coord_slots.push_back(pt[0].cast<int>());
        li.coord_x.push_back(pt[1].cast<float>());
        li.coord_z.push_back(pt[2].cast<float>());
      }
    }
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
