#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "converters.hpp"

using namespace cgfd2d;
using namespace cgfd2d::bindings;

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
      .def("raw_component",
           [](const Medium& md, const std::string& name) {
             std::vector<float> v = md.raw_component(name);
             return vec_to_tensor(v, {md.nz, md.nx});
           },
           py::arg("name"));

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
