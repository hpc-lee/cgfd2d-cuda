#pragma once

namespace cgfd2d {

struct Source {
  int total_number = 0;
  int max_nt = 0;
  int max_stage = 4;
  int max_ext = 0;

  int force_actived = 0;
  int moment_actived = 0;
};

} // namespace cgfd2d
