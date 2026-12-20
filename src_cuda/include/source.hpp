#pragma once

#include <array>
#include <string>
#include <vector>

#include "constants.hpp"
#include "grid.hpp"

namespace cgfd2d {

struct SourceRecord {
  float x = 0.0f;
  float z = 0.0f;
  float tstart = 0.0f;

  // Analytic wavelet (stf_given == 0)
  std::string wavelet_name;
  std::array<float, 10> coefs{};

  // Force/moment weights for analytic wavelets
  float fx = 0.0f, fz = 0.0f;
  float mxx = 0.0f, mzz = 0.0f, mxz = 0.0f;

  // Discrete STF samples (stf_given == 1), length = stf_nt
  std::vector<float> f1, f3, m11, m33, m13;
};

struct ParsedSource {
  std::string evtnm;
  int in_num_source = 0;
  int stf_given = 0;
  float stf_length = 0.0f;
  float stf_dt = 0.0f;
  int stf_nt = 1;
  int cmp_type = 0;
  int mechanism_type = 0;
  int is_coord = 1;
  int is_depth = 0;
  std::vector<SourceRecord> sources;
};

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

Source build_source(const Grid& gd, const ParsedSource& ps, float t0, float dt,
                    const std::array<float, 4>& rk_stage_time,
                    int npoint_half_ext = 3);

float fun_ricker(float t, float fc, float t0);
float fun_ricker_deriv(float t, float fc, float t0);
float fun_gauss(float t, float a, float t0);
float fun_gauss_deriv(float t, float a, float t0);
float src_cal_wavelet(float t, const std::string& wavelet_name,
                      const float* wavelet_coefs);
float LagInterp_Piecewise_1d(const float* t, const float* z, int ni, int order,
                             float t_start, float dt, float ti);

} // namespace cgfd2d
