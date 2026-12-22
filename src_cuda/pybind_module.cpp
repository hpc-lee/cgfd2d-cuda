#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "converters.hpp"

using namespace cgfd2d;
using namespace cgfd2d::bindings;

namespace {

template <typename View>
void check_halo_buffer_sizes(const View& first, const View& second,
                             int64_t need, const char* message) {
  if (first.size() < need || second.size() < need) {
    throw std::runtime_error(message);
  }
}

} // namespace

PYBIND11_MODULE(_cuda, m) {
  m.doc() = "CUDA kernels for the cgfd2d curvilinear-grid elastic wave solver";

  py::class_<Medium>(m, "Medium")
      .def("export",
           [](const Medium& md) {
             py::dict out;
             for (const std::string& name : md.component_names()) {
               out[py::str(name)] = vec_to_tensor(
                   md.export_component(name), {md.nk, md.ni});
             }
             return out;
           })
      .def("estimate_dtmax",
           [](const Medium& md, const py::object& inputs, float cfl) {
             Grid g = read_grid(inputs);
             DtEstimate est = md.estimate_dtmax(g, cfl);
             py::dict d;
             d["dtmax"] = est.dtmax;
             d["Vp"] = est.Vp;
             d["L"] = est.L;
             d["i"] = est.i;
             d["k"] = est.k;
             return d;
           },
           py::arg("inputs"), py::arg("cfl") = 1.3f)
      .def_property_readonly(
          "nmaxwell", [](const Medium& md) { return md.nmaxwell; })
      .def("raw_component",
           [](const Medium& md, const std::string& name) {
             std::vector<float> v = md.raw_component(name);
             return vec_to_tensor(v, {md.nz, md.nx});
           },
           py::arg("name"))
      .def("set_gmb_coeffs",
           [](Medium& md, const py::dict& data) {
             std::vector<float> lam =
                 tensor_to_vec(data["lambda"], "gmb.lambda");
             std::vector<float> mu =
                 tensor_to_vec(data["mu"], "gmb.mu");
             const size_t ncell =
                 static_cast<size_t>(md.nz) * static_cast<size_t>(md.nx);
             if (lam.size() != ncell || mu.size() != ncell) {
               throw std::runtime_error("gmb lambda/mu size mismatch");
             }
             py::list ylam = data["Ylam"].cast<py::list>();
             py::list ymu = data["Ymu"].cast<py::list>();
             if (static_cast<int>(ylam.size()) != md.nmaxwell ||
                 static_cast<int>(ymu.size()) != md.nmaxwell) {
               throw std::runtime_error("gmb Ylam/Ymu count mismatch");
             }
             std::vector<std::vector<float>> new_ylam(
                 static_cast<size_t>(md.nmaxwell));
             std::vector<std::vector<float>> new_ymu(
                 static_cast<size_t>(md.nmaxwell));
             for (int n = 0; n < md.nmaxwell; n++) {
               new_ylam[static_cast<size_t>(n)] = tensor_to_vec(
                   ylam[static_cast<size_t>(n)], "gmb.Ylam");
               new_ymu[static_cast<size_t>(n)] = tensor_to_vec(
                   ymu[static_cast<size_t>(n)], "gmb.Ymu");
               if (new_ylam[static_cast<size_t>(n)].size() != ncell ||
                   new_ymu[static_cast<size_t>(n)].size() != ncell) {
                 throw std::runtime_error("gmb Ylam/Ymu size mismatch");
               }
             }
             std::vector<float> wl =
                 tensor_to_vec(data["wl"], "gmb.wl");
             if (static_cast<int>(wl.size()) != md.nmaxwell) {
               throw std::runtime_error("gmb wl size mismatch");
             }
             md.lambda.swap(lam);
             md.mu.swap(mu);
             md.Ylam.swap(new_ylam);
             md.Ymu.swap(new_ymu);
             md.wl.swap(wl);
           },
           py::arg("data"));

  m.def("build_medium",
        [](const py::object& inputs, const py::dict& params) {
          Grid g = read_grid(inputs);
          return build_medium_py(g, params);
        },
        py::arg("inputs"), py::arg("params"));

  py::class_<Simulation>(m, "Simulation")
      .def(py::init([](const py::object& inputs, Medium& md,
                       const py::dict& params) {
             Grid g = read_grid(inputs);
             Source src = parse_source_data(
                 py::getattr(inputs, "source").cast<py::dict>());
             SimulationParams p = parse_params(params);
             p.fd = parse_fd_scheme(py::getattr(inputs, "fd"));
             return std::make_unique<Simulation>(g, md, src, p);
           }),
           py::arg("inputs"), py::arg("medium"), py::arg("params"),
           py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
      .def("metadata",
           [](const Simulation& s) {
             return simulation_metadata_to_dict(s);
           })
      .def("halo_plan",
           [](const Simulation& s) {
             const Grid& g = s.grid();
             py::dict d;
             d["active"] = s.halo_active();
             d["ncmp"] = s.ncmp();
             d["neighbors"] = py::make_tuple(
                 g.neigh_x_low, g.neigh_x_high,
                 g.neigh_z_low, g.neigh_z_high);
             d["nx"] = g.nx;
             d["nz"] = g.nz;
             d["xcount"] = s.ncmp() * g.nz * 3;
             d["zcount"] = s.ncmp() * 3 * g.nx;
             return d;
           })
      .def("halo_pack_x",
           [](const Simulation& s, int stage_kind, const py::object& left,
              const py::object& right) {
             const Grid& g = s.grid();
             const int64_t need = static_cast<int64_t>(s.ncmp()) *
                                  static_cast<int64_t>(g.nz) * 3;
             FloatTensorViewMut lbuf(left, "halo.left");
             FloatTensorViewMut rbuf(right, "halo.right");
             check_halo_buffer_sizes(
                 lbuf, rbuf, need,
                 "halo x send buffer is smaller than required");
             s.halo_pack_x(stage_kind, lbuf.data(), rbuf.data());
           },
           py::arg("stage_kind"), py::arg("left"), py::arg("right"))
      .def("halo_unpack_x",
           [](Simulation& s, int stage_kind, const py::object& left,
              const py::object& right) {
             const Grid& g = s.grid();
             const int64_t need = static_cast<int64_t>(s.ncmp()) *
                                  static_cast<int64_t>(g.nz) * 3;
             TensorView lbuf(left, "halo.left");
             TensorView rbuf(right, "halo.right");
             check_halo_buffer_sizes(
                 lbuf, rbuf, need,
                 "halo x receive buffer is smaller than required");
             s.halo_unpack_x(stage_kind, lbuf.data(), rbuf.data());
           },
           py::arg("stage_kind"), py::arg("left"), py::arg("right"))
      .def("halo_pack_z",
           [](const Simulation& s, int stage_kind, const py::object& low,
              const py::object& high) {
             const Grid& g = s.grid();
             const int64_t need = static_cast<int64_t>(s.ncmp()) * 3 *
                                  static_cast<int64_t>(g.nx);
             FloatTensorViewMut lbuf(low, "halo.low");
             FloatTensorViewMut hbuf(high, "halo.high");
             check_halo_buffer_sizes(
                 lbuf, hbuf, need,
                 "halo z send buffer is smaller than required");
             s.halo_pack_z(stage_kind, lbuf.data(), hbuf.data());
           },
           py::arg("stage_kind"), py::arg("low"), py::arg("high"))
      .def("halo_unpack_z",
           [](Simulation& s, int stage_kind, const py::object& low,
              const py::object& high) {
             const Grid& g = s.grid();
             const int64_t need = static_cast<int64_t>(s.ncmp()) * 3 *
                                  static_cast<int64_t>(g.nx);
             TensorView lbuf(low, "halo.low");
             TensorView hbuf(high, "halo.high");
             check_halo_buffer_sizes(
                 lbuf, hbuf, need,
                 "halo z receive buffer is smaller than required");
             s.halo_unpack_z(stage_kind, lbuf.data(), hbuf.data());
           },
           py::arg("stage_kind"), py::arg("low"), py::arg("high"))
      .def("halo_begin", &Simulation::halo_begin)
      .def("halo_send", &Simulation::halo_send, py::arg("stage_kind"))
      .def("halo_finish", &Simulation::halo_finish, py::arg("stage_kind"))
      .def("onestage", &Simulation::onestage,
           py::arg("it"), py::arg("istage"))
      .def("rk_combine", &Simulation::rk_combine,
           py::arg("coef_a"), py::arg("coef_b"), py::arg("stage_kind"))
      .def("apply_ablexp", &Simulation::apply_ablexp)
      .def("zero_edge", &Simulation::zero_edge)
      .def("rotate_levels", &Simulation::rotate_levels)
      .def("sample_step", &Simulation::sample_step, py::arg("it"))
      .def("finish_chunk",
           [](Simulation& s) {
             const SimulationChunk& chunk = s.finish_chunk();
             return simulation_chunk_to_dict(s, chunk);
           })
      .def("_debug_wavefield",
           [](const Simulation& s, int level) {
             std::vector<float> v = s.debug_wavefield(level);
             return vec_to_tensor(
                 v, {static_cast<py::ssize_t>(v.size())});
           },
           py::arg("level") = 0);
}
