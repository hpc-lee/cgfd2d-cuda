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
std::unordered_map<const Simulation*, py::object>& debug_wave_views() {
  static auto* views = new std::unordered_map<const Simulation*, py::object>();
  return *views;
}
}

PYBIND11_MODULE(_cuda, m) {
  m.doc() = "CUDA kernels for the cgfd2d curvilinear-grid elastic wave solver";

  m.def("build_medium",
        [](const py::object& inputs, const py::dict& params) {
          py::object mod = py::module_::import("cgfd2d.medium");
          return mod.attr("build_medium")(inputs, params);
        },
        py::arg("inputs"), py::arg("params"));

  py::class_<Simulation>(m, "Simulation")
      .def(py::init([](const py::object& inputs, const py::object& medium,
                       const py::dict& params, const py::object& buffers_in) {
             Grid g = read_grid(inputs);
             Source src = parse_source_data(
                 py::getattr(inputs, "source").cast<py::dict>());
             SimulationParams p = parse_params(params);
             p.fd = parse_fd_scheme(py::getattr(inputs, "fd"));
             const int medium_kind = py::getattr(medium, "kind").cast<int>();
             if (buffers_in.is_none()) {
               throw std::runtime_error(
                   "device_buffers is required; allocate them in Python");
             }
             py::dict buffers = buffers_in.cast<py::dict>();
             DeviceBuffers dev =
                 parse_device_buffers(buffers, g, medium_kind, src, p);
             auto sim = std::make_unique<Simulation>(
                 g, medium_kind, src, p, dev);
             debug_wave_views()[sim.get()] = buffers["wave"];
             return sim;
           }),
           py::arg("inputs"), py::arg("medium"), py::arg("params"),
           py::arg("device_buffers"),
           py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
           py::keep_alive<1, 5>())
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
           py::arg("it"), py::arg("istage"),
           py::arg("coef_a") = 0.0f, py::arg("coef_b") = 0.0f,
           py::arg("stage_kind") = -1)
      .def("set_levels",
           [](Simulation& s, const py::object& pre, const py::object& tmp,
              const py::object& rhs, const py::object& end) {
             s.set_levels(
                 parse_device_float_ptr(pre, "level.pre"),
                 parse_device_float_ptr(tmp, "level.tmp"),
                 parse_device_float_ptr(rhs, "level.rhs"),
                 parse_device_float_ptr(end, "level.end"));
           },
           py::arg("pre"), py::arg("tmp"), py::arg("rhs"), py::arg("end"))
      .def("sample_step", &Simulation::sample_step, py::arg("it"))
      .def("finish_chunk",
           [](Simulation& s) {
             const SimulationChunk& chunk = s.finish_chunk();
             return simulation_chunk_to_dict(s, chunk);
           })
      .def("_debug_wavefield",
           [](const Simulation& s, int level) -> py::object {
             auto it = debug_wave_views().find(&s);
             if (it == debug_wave_views().end()) {
               throw std::runtime_error("missing debug wave view");
             }
             if (level < 0 || level >= 4) {
               throw std::runtime_error("debug_wavefield invalid level");
             }
             const int64_t comp_elems = static_cast<int64_t>(
                 s.grid().siz_icmp) * s.ncmp();
             py::object row = it->second[py::int_(level)];
             return row.attr("narrow")(
                 py::int_(0), py::int_(0), py::int_(comp_elems));
           },
           py::arg("level") = 0);
}
