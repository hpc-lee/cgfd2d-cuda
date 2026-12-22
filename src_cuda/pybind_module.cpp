#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "boundary.hpp"
#include "fd_operators.hpp"
#include "grid.hpp"
#include "medium.hpp"
#include "simulation.hpp"
#include "solver.hpp"
#include "source.hpp"

namespace py = pybind11;
using namespace cgfd2d;

namespace {

template <typename T>
py::array_t<float> vec_to_array(const std::vector<float>& v,
                                const std::vector<py::ssize_t>& shape) {
  py::array_t<float> arr(shape);
  if (!v.empty()) {
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
  }
  return arr;
}

std::vector<float> array_to_vec(const py::handle& obj, const char* name) {
  py::array_t<float, py::array::c_style | py::array::forcecast> arr =
      py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(
          obj);
  if (!arr) {
    throw std::runtime_error(std::string("Failed to convert array: ") + name);
  }
  const float* ptr = arr.data();
  size_t n = static_cast<size_t>(arr.size());
  return std::vector<float>(ptr, ptr + n);
}

void check_2d_array(const py::array_t<float, py::array::c_style |
                                           py::array::forcecast>& arr,
                    int rows, int cols, const char* name) {
  if (arr.ndim() != 2 || arr.shape(0) != rows || arr.shape(1) != cols) {
    throw std::runtime_error(std::string("Expected array ") + name +
                             " with shape (" + std::to_string(rows) + ", " +
                             std::to_string(cols) + ")");
  }
}

LayerModel parse_layer_model(const py::dict& d) {
  LayerModel lm;
  lm.media_type_code = d.contains("media_type_code")
                           ? d["media_type_code"].cast<int>()
                           : -1;
  lm.NI = d["NI"].cast<int>();
  py::list ifaces = d["interfaces"].cast<py::list>();
  lm.interfaces.resize(lm.NI);
  for (int i = 0; i < lm.NI; i++) {
    py::dict itf = ifaces[i].cast<py::dict>();
    LayerInterface& li = lm.interfaces[i];
    li.npoint = itf["npoint"].cast<int>();
    li.xloc = array_to_vec(itf["xloc"], "layer.xloc");
    li.elevation = array_to_vec(itf["elevation"], "layer.elevation");
    for (auto item : itf) {
      std::string key = py::str(item.first);
      if (key == "npoint" || key == "xloc" || key == "elevation") continue;
      if (py::isinstance<py::array>(item.second)) {
        li.fields[key] = array_to_vec(item.second, key.c_str());
      }
    }
  }
  return lm;
}

GridModel parse_grid_model(const py::dict& d) {
  GridModel gm;
  gm.media_type_code = d.contains("media_type_code")
                           ? d["media_type_code"].cast<int>()
                           : -1;
  gm.NL = d["NL"].cast<int>();
  gm.NGz = d["NGz"].cast<std::vector<int>>();
  gm.NI = d["NI"].cast<int>();
  gm.NX = d["NX"].cast<int>();
  gm.MINX = d["MINX"].cast<float>();
  gm.DX = d["DX"].cast<float>();
  for (auto item : d) {
    std::string key = py::str(item.first);
    if (key == "media_type_code" || key == "media_type" || key == "NL" ||
        key == "NGz" || key == "NI" || key == "NX" || key == "MINX" ||
        key == "DX") {
      continue;
    }
    if (py::isinstance<py::array>(item.second)) {
      gm.fields[key] = array_to_vec(item.second, key.c_str());
    }
  }
  return gm;
}

ParsedSource parse_source(const py::dict& d) {
  ParsedSource ps;
  ps.evtnm = d["evtnm"].cast<std::string>();
  ps.in_num_source = d["in_num_source"].cast<int>();
  ps.stf_given = d["stf_given"].cast<int>();
  ps.stf_length = d["stf_length"].cast<float>();
  ps.stf_dt = d["stf_dt"].cast<float>();
  ps.stf_nt = d["stf_nt"].cast<int>();
  ps.cmp_type = d["cmp_type"].cast<int>();
  ps.mechanism_type = d["mechanism_type"].cast<int>();
  ps.is_coord = d["is_coord"].cast<int>();
  ps.is_depth = d["is_depth"].cast<int>();

  py::list src_list = d["sources"].cast<py::list>();
  ps.sources.resize(ps.in_num_source);
  for (int i = 0; i < ps.in_num_source; i++) {
    py::dict sd = src_list[i].cast<py::dict>();
    SourceRecord& rec = ps.sources[i];
    rec.x = sd["x"].cast<float>();
    rec.z = sd["z"].cast<float>();
    rec.tstart = sd["tstart"].cast<float>();
    if (ps.stf_given == 0) {
      rec.wavelet_name = sd["wavelet_name"].cast<std::string>();
      py::list coefs = sd["coefs"].cast<py::list>();
      for (int j = 0; j < 10 && j < static_cast<int>(coefs.size()); j++) {
        rec.coefs[j] = coefs[j].cast<float>();
      }
      rec.fx = sd["fx"].cast<float>();
      rec.fz = sd["fz"].cast<float>();
      rec.mxx = sd["mxx"].cast<float>();
      rec.mzz = sd["mzz"].cast<float>();
      rec.mxz = sd["mxz"].cast<float>();
    } else {
      rec.f1 = array_to_vec(sd["f1"], "src.f1");
      rec.f3 = array_to_vec(sd["f3"], "src.f3");
      rec.m11 = array_to_vec(sd["m11"], "src.m11");
      rec.m33 = array_to_vec(sd["m33"], "src.m33");
      rec.m13 = array_to_vec(sd["m13"], "src.m13");
    }
  }
  return ps;
}

Source build_source_py(Grid& gd, const py::dict& source_dict, float t0,
                       float dt, const std::array<float, 4>& rk_rhs_time) {
  ParsedSource ps = parse_source(source_dict);
  return build_source(gd, ps, t0, dt, rk_rhs_time, 3);
}

SimulationParams parse_params(const py::dict& d) {
  SimulationParams p;
  p.dt = d["dt"].cast<float>();
  p.nt_total = d["nt_total"].cast<int>();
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

  py::list stations = d["stations"].cast<py::list>();
  p.stations.resize(stations.size());
  for (size_t i = 0; i < stations.size(); i++) {
    py::dict sd = stations[i].cast<py::dict>();
    StationInput& st = p.stations[i];
    st.name = sd["name"].cast<std::string>();
    st.is_coord = sd["is_coord"].cast<int>();
    st.is_depth = sd["is_depth"].cast<int>();
    st.x = sd["x"].cast<float>();
    st.z = sd["z"].cast<float>();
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

py::list local_line_slots(
    const std::vector<std::vector<LocalLineSample>>& samples, size_t index) {
  py::list slots;
  if (index < samples.size()) {
    for (const auto& sample : samples[index]) {
      slots.append(sample.slot);
    }
  }
  return slots;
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
  out["times"] = vec_to_array<float>(chunk.times, {nsteps});
  out["receivers"] = vec_to_array<float>(
      chunk.receivers,
      {static_cast<py::ssize_t>(chunk.receiver_count), ncmp, nsteps});
  out["receiver_slots"] = sim.owned_receiver_indices();

  py::list line_list;
  py::list line_slot_list;
  const auto& local_line_samples = sim.local_line_samples();
  for (size_t ln = 0; ln < chunk.lines.size(); ln++) {
    py::ssize_t lnr = static_cast<py::ssize_t>(chunk.line_nr[ln]);
    line_list.append(vec_to_array<float>(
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
    d["times"] = vec_to_array<float>(sc.times, {nframes});
    std::vector<py::ssize_t> shape = {
        nframes, static_cast<py::ssize_t>(sc.nk),
        static_cast<py::ssize_t>(sc.ni)};
    auto put_tensor = [&](const char* key, const std::vector<float>& data) {
      d[py::str(key)] = vec_to_array<float>(data, shape);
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

py::dict result_to_dict(const SimResult& res) {
  py::dict out;
  out["ncmp"] = res.ncmp;
  out["nt_total"] = res.nt_total;
  out["active_snapshots"] = res.active_snapshots;
  out["medium_type"] = res.medium_type;
  out["visco_type"] = res.visco_type;
  out["cmp_names"] = res.cmp_names;

  py::list recv_list;
  for (const auto& r : res.receivers) {
    py::dict d;
    d["name"] = r.name;
    d["x"] = r.x;
    d["z"] = r.z;
    d["di"] = r.di;
    d["dk"] = r.dk;
    d["i"] = r.i;
    d["k"] = r.k;
    d["indx1d"] = r.indx1d;
    d["lam0"] = r.lam0;
    d["mu0"] = r.mu0;
    d["seismo"] = vec_to_array<float>(
        r.seismo, {static_cast<py::ssize_t>(res.ncmp),
                   static_cast<py::ssize_t>(res.nt_total)});
    recv_list.append(d);
  }
  out["receivers"] = recv_list;

  py::list line_list;
  for (const auto& l : res.lines) {
    py::dict d;
    d["name"] = l.name;
    d["seq"] = l.seq;
    d["nr"] = l.nr;
    d["recv_seq"] = l.recv_seq;
    d["recv_iptr"] = l.recv_iptr;
    d["recv_x"] = l.recv_x;
    d["recv_z"] = l.recv_z;
    d["seismo"] = vec_to_array<float>(
        l.seismo,
        {static_cast<py::ssize_t>(l.nr), static_cast<py::ssize_t>(res.ncmp),
         static_cast<py::ssize_t>(res.nt_total)});
    line_list.append(d);
  }
  out["lines"] = line_list;

  py::list snap_list;
  for (const auto& s : res.snapshots) {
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
    py::ssize_t nframes = static_cast<py::ssize_t>(s.times.size());
    d["times"] = vec_to_array<float>(s.times, {nframes});
    std::vector<py::ssize_t> shape = {nframes, static_cast<py::ssize_t>(s.nk),
                                      static_cast<py::ssize_t>(s.ni)};
    if (s.out_vel == 1) {
      d["Vx"] = vec_to_array<float>(s.Vx, shape);
      d["Vz"] = vec_to_array<float>(s.Vz, shape);
    }
    if (s.out_stress == 1) {
      if (s.is_acoustic) {
        d["Tii"] = vec_to_array<float>(s.Tii, shape);
      } else {
        d["Txx"] = vec_to_array<float>(s.Txx, shape);
        d["Tzz"] = vec_to_array<float>(s.Tzz, shape);
        d["Txz"] = vec_to_array<float>(s.Txz, shape);
      }
    }
    if (s.out_strain == 1 && !s.is_acoustic) {
      d["Exx"] = vec_to_array<float>(s.Exx, shape);
      d["Ezz"] = vec_to_array<float>(s.Ezz, shape);
      d["Exz"] = vec_to_array<float>(s.Exz, shape);
    }
    snap_list.append(d);
  }
  out["snapshots"] = snap_list;
  return out;
}

} // namespace

PYBIND11_MODULE(cgfd2d_cuda, m) {
  m.doc() = "CUDA kernels for cgfd2d curvilinear-grid elastic wave solver";

  py::class_<Grid>(m, "Grid")
      .def(py::init<int, int>(), py::arg("ni"), py::arg("nk"))
      .def("generate_cartesian", &Grid::generate_cartesian, py::arg("dx"),
           py::arg("dz"), py::arg("x0"), py::arg("z0"))
      .def("import_coords",
           [](Grid& g, py::array_t<float, py::array::c_style |
                                                  py::array::forcecast>
                          x,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  z) {
             check_2d_array(x, g.nk, g.ni, "x");
             check_2d_array(z, g.nk, g.ni, "z");
             g.import_coords(x.data(), z.data());
           })
      .def("set_minmax", &Grid::set_minmax)
      .def("calc_metric", [](Grid& g) {
        FdScheme fd;
        g.calc_metric(fd);
      })
      .def("import_metric",
           [](Grid& g,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  jac,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  xix,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  xiz,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  ztx,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  ztz) {
             check_2d_array(jac, g.nk, g.ni, "jac");
             check_2d_array(xix, g.nk, g.ni, "xi_x");
             check_2d_array(xiz, g.nk, g.ni, "xi_z");
             check_2d_array(ztx, g.nk, g.ni, "zeta_x");
             check_2d_array(ztz, g.nk, g.ni, "zeta_z");
             g.import_metric(jac.data(), xix.data(), xiz.data(),
                             ztx.data(), ztz.data());
           })
      .def("export_coord_x",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_coord_x(),
                                        {g.nk, g.ni});
           })
      .def("export_coord_z",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_coord_z(),
                                        {g.nk, g.ni});
           })
      .def("export_metric_jac",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_metric_jac(),
                                        {g.nk, g.ni});
           })
      .def("export_metric_xi_x",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_metric_xi_x(),
                                        {g.nk, g.ni});
           })
      .def("export_metric_xi_z",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_metric_xi_z(),
                                        {g.nk, g.ni});
           })
      .def("export_metric_zeta_x",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_metric_zeta_x(),
                                        {g.nk, g.ni});
           })
      .def("export_metric_zeta_z",
           [](const Grid& g) {
             return vec_to_array<float>(g.export_metric_zeta_z(),
                                        {g.nk, g.ni});
           })
      .def("locate_coord",
           [](const Grid& g, float sx, float sz, int is_depth) {
             if (is_depth == 1) g.depth_to_axis(sx, sz);
             int si = 0, sk = 0;
             float sxi = 0.0f, szk = 0.0f;
             int is_here = g.coord_to_local_indx(sx, sz, si, sk, sxi, szk);
             return py::make_tuple(is_here, si, sk, sxi, szk);
           },
           py::arg("sx"), py::arg("sz"), py::arg("is_depth") = 0)
      .def_readonly("ni", &Grid::ni)
      .def_readonly("nk", &Grid::nk)
      .def_readonly("nx", &Grid::nx)
      .def_readonly("nz", &Grid::nz)
      .def_readonly("xmin", &Grid::xmin)
      .def_readonly("xmax", &Grid::xmax)
      .def_readonly("zmin", &Grid::zmin)
      .def_readonly("zmax", &Grid::zmax);

  py::class_<Medium>(m, "Medium")
      .def(py::init([](const Grid& g, int kind, int visco_kind, int nmaxwell) {
             return Medium(g, static_cast<MediumKind>(kind),
                           static_cast<ViscoKind>(visco_kind), nmaxwell);
           }),
           py::arg("grid"), py::arg("kind") = 2, py::arg("visco_kind") = 0,
           py::arg("nmaxwell") = 0)
      .def("set_code", &Medium::set_code)
      .def("set_code_ac_iso", &Medium::set_code_ac_iso)
      .def("set_code_el_iso", &Medium::set_code_el_iso)
      .def("set_code_el_vti", &Medium::set_code_el_vti)
      .def("set_code_el_aniso", &Medium::set_code_el_aniso)
      .def("set_code_vis_iso", &Medium::set_code_vis_iso,
           py::arg("visco_Qs_freq") = 0.0f, py::arg("fr") = 0.0f,
           py::arg("fmin") = 0.0f, py::arg("fmax") = 0.0f)
      .def("set_visco_Qs_freq", &Medium::set_visco_Qs_freq)
      .def("cal_gmb_coeffs",
           [](Medium& md, float fr, float fmin, float fmax) {
             md.cal_gmb_coeffs(fr, fmin, fmax);
           })
      .def("component_names", &Medium::component_names)
      .def("has_component", &Medium::has_component)
      .def("export_component",
           [](const Medium& md, const std::string& name) {
             int ni = md.nx - 6, nk = md.nz - 6;
             return vec_to_array<float>(md.export_component(name), {nk, ni});
           })
      .def("set_component_physical",
           [](Medium& md, const Grid& g, const std::string& name,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  arr) {
             check_2d_array(arr, g.nk, g.ni, name.c_str());
             md.set_component_physical(g, name, arr.data());
           })
      .def("import_el_iso",
           [](Medium& md, const Grid& g,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  rho,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  lam,
              py::array_t<float, py::array::c_style | py::array::forcecast>
                  mu) {
             check_2d_array(rho, g.nk, g.ni, "rho");
             check_2d_array(lam, g.nk, g.ni, "lambda");
             check_2d_array(mu, g.nk, g.ni, "mu");
             md.import_el_iso(g, rho.data(), lam.data(), mu.data());
           })
      .def("set_layer",
           [](Medium& md, const Grid& g, const py::dict& d,
              const std::string& method) {
             LayerModel lm = parse_layer_model(d);
             md.set_layer(g, lm, method);
           },
           py::arg("grid"), py::arg("layer"), py::arg("method") = "loc")
      .def("set_grid",
           [](Medium& md, const Grid& g, const py::dict& d,
              const std::string& method) {
             GridModel gm = parse_grid_model(d);
             md.set_grid(g, gm, method);
           },
           py::arg("grid"), py::arg("grid_model"), py::arg("method") = "loc")
      .def("set_layer_el_iso",
           [](Medium& md, const Grid& g, const py::dict& d) {
             LayerModel lm = parse_layer_model(d);
             md.set_layer_el_iso(g, lm);
           })
      .def("set_grid_el_iso",
           [](Medium& md, const Grid& g, const py::dict& d) {
             GridModel gm = parse_grid_model(d);
             md.set_grid_el_iso(g, gm);
           })
      .def("export_rho",
           [](const Medium& md) {
             int ni = md.nx - 6, nk = md.nz - 6;
             return vec_to_array<float>(md.export_rho(), {nk, ni});
           })
      .def("export_lambda",
           [](const Medium& md) {
             int ni = md.nx - 6, nk = md.nz - 6;
             return vec_to_array<float>(md.export_lambda(), {nk, ni});
           })
      .def("export_mu",
           [](const Medium& md) {
             int ni = md.nx - 6, nk = md.nz - 6;
             return vec_to_array<float>(md.export_mu(), {nk, ni});
           })
      .def("rho_to_slow", &Medium::rho_to_slow)
      .def_readonly("kind", &Medium::kind)
      .def_readonly("visco_kind", &Medium::visco_kind)
      .def_readonly("nmaxwell", &Medium::nmaxwell)
      .def("estimate_dtmax",
           [](const Medium& md, const Grid& g, float cfl) {
             DtEstimate est = md.estimate_dtmax(g, cfl);
             py::dict d;
             d["dtmax"] = est.dtmax;
             d["Vp"] = est.Vp;
             d["L"] = est.L;
             d["i"] = est.i;
             d["k"] = est.k;
             return d;
           },
           py::arg("grid"), py::arg("cfl") = 1.3f);

  py::class_<Source>(m, "Source")
      .def_readonly("total_number", &Source::total_number)
      .def_readonly("max_nt", &Source::max_nt)
      .def_readonly("force_actived", &Source::force_actived)
      .def_readonly("moment_actived", &Source::moment_actived)
      .def_readonly("evtnm", &Source::evtnm)
      .def_readonly("it_begin", &Source::it_begin)
      .def_readonly("it_end", &Source::it_end)
      .def_readonly("si", &Source::si)
      .def_readonly("sk", &Source::sk)
      .def_readonly("ext_num", &Source::ext_num);

  m.def("build_source", &build_source_py, py::arg("grid"),
        py::arg("source_dict"), py::arg("t0"), py::arg("dt"),
        py::arg("rk_rhs_time") = std::array<float, 4>{0.0f, 0.5f, 0.5f, 1.0f});

  py::class_<Simulation>(m, "Simulation")
      .def(py::init([](Grid& g, Medium& m_, Source& s,
                       const py::dict& params) {
             SimulationParams p = parse_params(params);
             FdScheme fd;
             return std::make_unique<Simulation>(g, m_, s, p, fd);
           }),
           py::arg("grid"), py::arg("medium"), py::arg("source"),
           py::arg("params"), py::keep_alive<1, 2>(),
           py::keep_alive<1, 3>(), py::keep_alive<1, 4>())
      .def("metadata",
           [](const Simulation& s) {
             return simulation_metadata_to_dict(s);
           })
      .def("onestage", &Simulation::onestage, py::arg("it"),
           py::arg("istage"))
      .def("rk_combine", &Simulation::rk_combine, py::arg("coef_a"),
           py::arg("coef_b"), py::arg("stage_kind"))
      .def("apply_ablexp", &Simulation::apply_ablexp)
      .def("zero_edge", &Simulation::zero_edge)
      .def("rotate_levels", &Simulation::rotate_levels)
      .def("sample_step", &Simulation::sample_step, py::arg("it"))
      .def("finish_chunk",
           [](Simulation& s) {
             const SimulationChunk& chunk = s.finish_chunk();
             return simulation_chunk_to_dict(s, chunk);
           });
}
