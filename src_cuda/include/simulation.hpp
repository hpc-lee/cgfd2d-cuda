#pragma once

#include <memory>

#include "solver.hpp"

namespace cgfd2d {

class Simulation {
 public:
  Simulation(Grid& gd, Medium& md, Source& src,
             const SimulationParams& params, const FdScheme& fd);
  ~Simulation();

  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;

  void onestage(int it, int istage);
  void rk_combine(float coef_a, float coef_b, int stage_kind);
  void finish_step(int it);
  const SimResult& result() const;
  const SimResult& run();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace cgfd2d
