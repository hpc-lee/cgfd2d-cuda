#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "simulation.hpp"
#include "torch_tensor.hpp"

using namespace cgfd2d;
using namespace cgfd2d::bindings;

namespace {

py::list local_line_slots(const std::vector<std::vector<LocalLineSample>>&
                              samples,
                          size_t index) {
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

float* device_float_ptr(const py::object& tensor, const std::string& name) {
  if (!py::hasattr(tensor, "data_ptr") || !py::hasattr(tensor, "is_cuda")) {
    throw std::runtime_error(name + " is not a torch tensor");
  }
  if (!tensor.attr("is_cuda").cast<bool>()) {
    throw std::runtime_error(name + " is not on CUDA");
  }
  if (!tensor.attr("is_contiguous")().cast<bool>()) {
    throw std::runtime_error(name + " is not contiguous");
  }
  const std::string dtype =
      py::str(tensor.attr("dtype")).cast<std::string>();
  if (dtype.find("float32") == std::string::npos &&
      dtype.find("float16") == std::string::npos) {
    throw std::runtime_error(name + " has dtype " + dtype +
                             ", expected torch.float32 or torch.float16");
  }
  if (tensor.attr("numel")().cast<int64_t>() <= 0) {
    throw std::runtime_error(name + " is empty");
  }
  return reinterpret_cast<float*>(
      tensor.attr("data_ptr")().cast<uintptr_t>());
}

float* optional_device_float_ptr(const py::object& tensor,
                                 const std::string& name) {
  if (tensor.is_none()) return nullptr;
  if (!py::hasattr(tensor, "data_ptr") || !py::hasattr(tensor, "is_cuda")) {
    throw std::runtime_error(name + " is not a torch tensor");
  }
  if (tensor.attr("numel")().cast<int64_t>() <= 0) return nullptr;
  return device_float_ptr(tensor, name);
}

} // namespace

PYBIND11_MODULE(_cuda, m) {
  m.doc() = "CUDA kernels for the cgfd2d curvilinear-grid elastic wave solver";
  m.attr("ABI_VERSION") = kSimulationAbiVersion;

  m.def("all_finite",
        [](const py::object& tensor) {
          if (!py::hasattr(tensor, "data_ptr") ||
              !py::hasattr(tensor, "is_cuda")) {
            throw std::runtime_error("all_finite expects a torch tensor");
          }
          if (!tensor.attr("is_cuda").cast<bool>()) {
            throw std::runtime_error("all_finite expects a CUDA tensor");
          }
          if (!tensor.attr("is_contiguous")().cast<bool>()) {
            throw std::runtime_error("all_finite expects a contiguous tensor");
          }
          const std::string dtype =
              py::str(tensor.attr("dtype")).cast<std::string>();
          bool is_half = false;
          if (dtype.find("float16") != std::string::npos) {
            is_half = true;
          } else if (dtype.find("float32") == std::string::npos) {
            throw std::runtime_error(
                "all_finite expects float32 or float16, got " + dtype);
          }
          const int64_t numel = tensor.attr("numel")().cast<int64_t>();
          const void* ptr = reinterpret_cast<const void*>(
              tensor.attr("data_ptr")().cast<uintptr_t>());
          return cgfd2d::device_all_finite(ptr, numel, is_half);
        },
        py::arg("tensor"));

  m.def("build_medium",
        [](const py::object& inputs, const py::dict& params) {
          py::object mod = py::module_::import("cgfd2d.medium");
          return mod.attr("build_medium")(inputs, params);
        },
        py::arg("inputs"), py::arg("params"));

  py::class_<Simulation>(m, "Simulation")
      .def(py::init([](const py::object& inputs, const py::object& medium,
                       const py::dict& params, const py::object& buffers_in,
                       int abi_version) {
             if (abi_version != kSimulationAbiVersion) {
               throw std::runtime_error(
                   "Simulation ABI version mismatch: Python abi_version=" +
                   std::to_string(abi_version) + ", extension expects " +
                   std::to_string(kSimulationAbiVersion) +
                   "; rebuild the extension with "
                   "`python3 setup.py build_ext --inplace`");
             }
             if (buffers_in.is_none()) {
               throw std::runtime_error(
                   "device_buffers is required; allocate them in Python");
             }
             py::object setup_fn = py::module_::import(
                 "cgfd2d.solver.device").attr("simulation_setup");
             py::tuple setup =
                 setup_fn(inputs, medium, params, buffers_in).cast<py::tuple>();
             auto vi = setup[0].cast<std::vector<int64_t>>();
             auto vf = setup[1].cast<std::vector<double>>();
             auto ptrs = setup[2].cast<std::vector<uint64_t>>();
             auto names = setup[3].cast<std::vector<std::string>>();
             return std::make_unique<Simulation>(
                 std::move(vi), std::move(vf), std::move(ptrs),
                 std::move(names));
           }),
           py::arg("inputs"), py::arg("medium"), py::arg("params"),
           py::arg("device_buffers"),
           py::arg("abi_version") = kSimulationAbiVersion,
           py::keep_alive<1, 2>(), py::keep_alive<1, 3>(),
           py::keep_alive<1, 5>())
      .def("metadata",
           [](const Simulation& s) {
             return simulation_metadata_to_dict(s);
           })
      .def("fused_rk", &Simulation::fused_rk)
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
              const py::object& rhs, const py::object& end,
              const py::object& aux_pre, const py::object& aux_tmp,
              const py::object& aux_rhs, const py::object& aux_end) {
             s.set_levels(
                 device_float_ptr(pre, "level.pre"),
                 device_float_ptr(tmp, "level.tmp"),
                 device_float_ptr(rhs, "level.rhs"),
                 device_float_ptr(end, "level.end"),
                 optional_device_float_ptr(aux_pre, "level.aux_pre"),
                 optional_device_float_ptr(aux_tmp, "level.aux_tmp"),
                 optional_device_float_ptr(aux_rhs, "level.aux_rhs"),
                 optional_device_float_ptr(aux_end, "level.aux_end"));
           },
           py::arg("pre"), py::arg("tmp"), py::arg("rhs"), py::arg("end"),
           py::arg("aux_pre") = py::none(),
           py::arg("aux_tmp") = py::none(),
           py::arg("aux_rhs") = py::none(),
           py::arg("aux_end") = py::none())
      .def("lowmem", &Simulation::lowmem)
      .def("lowmem_rk_combine_tmp", &Simulation::lowmem_rk_combine_tmp,
           py::arg("coef_a"))
      .def("sample_step", &Simulation::sample_step, py::arg("it"))
      .def("finish_chunk",
           [](Simulation& s) {
             const SimulationChunk& chunk = s.finish_chunk();
             return simulation_chunk_to_dict(s, chunk);
           });
}
