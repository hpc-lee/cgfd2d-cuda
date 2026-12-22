#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "boundary.hpp"
#include "fd_operators.hpp"
#include "grid.hpp"
#include "medium.hpp"
#include "source.hpp"
#include "solver.hpp"
#include "simulation.hpp"
#include "torch_tensor.hpp"

namespace py = pybind11;

namespace cgfd2d {
namespace bindings {

Grid read_grid(const py::handle& inputs);
Source parse_source_data(const py::dict& data);
Medium build_medium_py(const Grid& gd, const py::dict& params);
FdScheme parse_fd_scheme(const py::handle& obj);
SimulationParams parse_params(const py::dict& d);
py::dict simulation_metadata_to_dict(const Simulation& sim);
py::dict simulation_chunk_to_dict(const Simulation& sim,
                                  const SimulationChunk& chunk);

} // namespace bindings
} // namespace cgfd2d
