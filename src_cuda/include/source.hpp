#pragma once

#include <string>
#include <vector>

#include "constants.hpp"

namespace cgfd2d {

struct Source {
  int total_number = 0;
  int max_nt = 0;
  int max_stage = 4;
  int max_ext = 0;

  int it = 0;
  int istage = 0;

  std::string evtnm;

  std::vector<int> si, sk;
  std::vector<int> it_begin, it_end;
  std::vector<int> ext_num;
  std::vector<int> ext_indx;
  std::vector<float> ext_coef;

  int force_actived = 0;
  int moment_actived = 0;

  std::vector<float> Fx, Fz;
  std::vector<float> Mxx, Mzz, Mxz;

  void set_time(int it_, int istage_) {
    it = it_;
    istage = istage_;
  }
};

} // namespace cgfd2d
