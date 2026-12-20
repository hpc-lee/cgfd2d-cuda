#include "source.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace cgfd2d {

float fun_ricker(float t, float fc, float t0) {
  float u = (t - t0) * 2.0 * PI_D * fc;
  float v = (1 - u * u / 2.0) * exp(-u * u / 4.0);
  return v;
}

float fun_ricker_deriv(float t, float fc, float t0) {
  float u = (t - t0) * 2.0 * PI_D * fc;
  float v = u * (-3 + 0.5 * u * u) * exp(-0.25 * u * u) * PI_D * fc;
  return v;
}

float fun_gauss(float t, float a, float t0) {
  float f;
  f = exp(-(t - t0) * (t - t0) / (a * a)) / (sqrtf(static_cast<float>(PI_D)) * a);
  return f;
}

float fun_gauss_deriv(float t, float a, float t0) {
  float f;
  f = exp(-(t - t0) * (t - t0) / (a * a)) /
      (sqrtf(static_cast<float>(PI_D)) * a) * (-2 * (t - t0) / (a * a));
  return f;
}

float src_cal_wavelet(float t, const std::string& wavelet_name,
                      const float* wavelet_coefs) {
  float stf_val;
  if (wavelet_name == "ricker") {
    stf_val = fun_ricker(t, wavelet_coefs[0], wavelet_coefs[1]);
  } else if (wavelet_name == "gaussian") {
    stf_val = fun_gauss(t, wavelet_coefs[0], wavelet_coefs[1]);
  } else if (wavelet_name == "ricker_deriv") {
    stf_val = fun_ricker_deriv(t, wavelet_coefs[0], wavelet_coefs[1]);
  } else if (wavelet_name == "gaussian_deriv") {
    stf_val = fun_gauss_deriv(t, wavelet_coefs[0], wavelet_coefs[1]);
  } else {
    throw std::runtime_error("wavelet_name=" + wavelet_name +
                             " not implemented yet");
  }
  return stf_val;
}

float LagInterp_Piecewise_1d(const float* t, const float* z, int ni, int order,
                             float t_start, float dt, float ti) {
  std::vector<float> Lx(order + 1);
  float Li = 0.0f;
  int indx, inc;
  int lower, upper;
  if (order % 2 == 0) {
    lower = order / 2;
    upper = order / 2;
  } else {
    lower = static_cast<int>(std::floor(order / 2.0));
    upper = static_cast<int>(std::floor(order / 2.0)) + 1;
  }

  indx = static_cast<int>((ti - t_start) / dt + 0.5);
  if (indx > ni - 1) indx = ni - 1;

  if ((indx - lower >= 0) && (indx + upper <= ni - 1)) {
    for (int i = indx - lower; i <= indx + upper; i++) {
      Lx[i - indx + lower] = 1.0f;
      for (int j = indx - lower; j <= indx + upper; j++) {
        if (i == j) continue;
        Lx[i - indx + lower] =
            Lx[i - indx + lower] * (ti - t[j]) / (t[i] - t[j]);
      }
    }
    for (int i = indx - lower; i <= indx + upper; i++) {
      Li = Li + Lx[i - indx + lower] * z[i];
    }
  }

  if (indx - lower < 0) {
    inc = lower - indx;
    for (int i = 0; i <= indx + upper + inc; i++) {
      Lx[i] = 1.0f;
      for (int j = 0; j <= indx + upper + inc; j++) {
        if (i == j) continue;
        Lx[i] = Lx[i] * (ti - t[j]) / (t[i] - t[j]);
      }
    }
    for (int i = 0; i <= indx + upper + inc; i++) {
      Li = Li + Lx[i] * z[i];
    }
  }

  if (indx + upper > ni - 1) {
    inc = indx + upper - (ni - 1);
    for (int i = indx - lower - inc; i <= ni - 1; i++) {
      Lx[i - indx + lower + inc] = 1.0f;
      for (int j = indx - lower - inc; j <= ni - 1; j++) {
        if (i == j) continue;
        Lx[i - indx + lower + inc] =
            Lx[i - indx + lower + inc] * (ti - t[j]) / (t[i] - t[j]);
      }
    }
    for (int i = indx - lower - inc; i <= ni - 1; i++) {
      Li = Li + Lx[i - indx + lower + inc] * z[i];
    }
  }

  return Li;
}

Source build_source(const Grid& gd, const ParsedSource& ps, float t0, float dt,
                    const std::array<float, 4>& rk_stage_time,
                    int npoint_half_ext) {
  const int ni1 = gd.ni1;
  const int ni2 = gd.ni2;
  const int nk1 = gd.nk1;
  const int nk2 = gd.nk2;
  const int nx = gd.nx;
  const int nz = gd.nz;
  const size_t siz_iz = gd.siz_iz;

  const int len_ext = 2 * npoint_half_ext + 1;
  const int max_ext = len_ext * len_ext;

  const int in_num_source = ps.in_num_source;
  if (in_num_source <= 0) {
    throw std::runtime_error("ERROR: in_num_source <= 0");
  }

  std::vector<int> si_all(in_num_source), sk_all(in_num_source);
  std::vector<float> sx_inc_all(in_num_source), sz_inc_all(in_num_source);
  std::vector<int> all_in_thread(in_num_source, 0);

  for (int is = 0; is < in_num_source; is++) {
    float sx = ps.sources[is].x;
    float sz = ps.sources[is].z;
    int si = 0, sk = 0;
    float sx_inc = 0.0f, sz_inc = 0.0f;

    if (ps.is_coord == 1) {
      if (ps.is_depth == 1) {
        gd.depth_to_axis(sx, sz);
      }
      gd.coord_to_local_indx(sx, sz, si, sk, sx_inc, sz_inc);
      if (is % 1000 == 0) {
        std::printf("-- loc %d-th src index, finish %2.0f%%\n", is,
                    static_cast<float>(is + 1) / in_num_source * 100.0f);
        std::fflush(stdout);
      }
    } else {
      sx = sx + static_cast<float>(gd.fdx_nghosts);
      sz = sz + static_cast<float>(gd.fdz_nghosts);
      if (ps.is_depth == 1) {
        sz = static_cast<float>(nk2) - sz + static_cast<float>(gd.fdz_nghosts);
      }
      si = static_cast<int>(sx + 0.5f);
      sk = static_cast<int>(sz + 0.5f);
      sx_inc = sx - si;
      sz_inc = sz - sk;
    }

    si_all[is] = si;
    sk_all[is] = sk;
    sx_inc_all[is] = sx_inc;
    sz_inc_all[is] = sz_inc;

    if (gd.lindx_is_inner(si, sk)) {
      all_in_thread[is] = 1;
    }
  }

  std::printf("src located results:\n");
  for (int is = 0; is < in_num_source; is++) {
    std::printf("-- %d: indx=(%d,%d), inc=(%f,%f)\n", is, si_all[is],
                sk_all[is], sx_inc_all[is], sz_inc_all[is]);
  }
  std::fflush(stdout);
  for (int is = 0; is < in_num_source; is++) {
    if (all_in_thread[is] == 0) {
      std::printf("#########         ########\n");
      std::printf("######### Warning ########\n");
      std::printf("#########         ########\n");
      std::printf(
          "source number %d physical coordinates are outside calculation "
          "area !\n",
          is);
    }
  }
  std::fflush(stdout);

  int num_of_src_here = 0;
  for (int is = 0; is < in_num_source; is++) {
    if (all_in_thread[is] == 1) num_of_src_here++;
  }

  int force_actived = 0;
  int moment_actived = 0;
  if (num_of_src_here > 0) {
    if (ps.cmp_type == 1 || ps.cmp_type == 3) force_actived = 1;
    if (ps.cmp_type == 2 || ps.cmp_type == 3) moment_actived = 1;
  }

  int max_nt = 0;
  if (ps.stf_given == 0) {
    float q = ps.stf_length / dt;
    max_nt = static_cast<int>(static_cast<double>(q) + 0.5);
  } else {
    float q = (static_cast<float>(ps.stf_nt - 1) * ps.stf_dt) / dt;
    max_nt = static_cast<int>(static_cast<double>(q) + 0.5) + 1;
  }

  Source src;
  src.evtnm = ps.evtnm;
  src.total_number = num_of_src_here;
  src.max_nt = max_nt;
  src.max_stage = 4;
  src.max_ext = max_ext;
  src.force_actived = force_actived;
  src.moment_actived = moment_actived;

  std::printf("number of source is %d\n", num_of_src_here);
  if (num_of_src_here < 1) {
    std::printf("number of source at least 1\n");
    std::fflush(stdout);
    throw std::runtime_error("number of source at least 1");
  }

  src.si.resize(num_of_src_here);
  src.sk.resize(num_of_src_here);
  src.it_begin.resize(num_of_src_here);
  src.it_end.resize(num_of_src_here);
  src.ext_num.resize(num_of_src_here);
  src.ext_indx.assign(static_cast<size_t>(num_of_src_here) * max_ext, 0);
  src.ext_coef.assign(static_cast<size_t>(num_of_src_here) * max_ext, 0.0f);

  const size_t arr_size = static_cast<size_t>(max_nt) * 4 *
                          static_cast<size_t>(num_of_src_here);
  if (force_actived == 1) {
    src.Fx.assign(arr_size, 0.0f);
    src.Fz.assign(arr_size, 0.0f);
  }
  if (moment_actived == 1) {
    src.Mxx.assign(arr_size, 0.0f);
    src.Mzz.assign(arr_size, 0.0f);
    src.Mxz.assign(arr_size, 0.0f);
  }

  float wid_gauss = npoint_half_ext / 2.0;

  int is_local = 0;
  for (int is = 0; is < in_num_source; is++) {
    if (all_in_thread[is] != 1) continue;
    const SourceRecord& rec = ps.sources[is];

    int si = si_all[is];
    int sk = sk_all[is];
    src.si[is_local] = si;
    src.sk[is_local] = sk;

    float sx_inc = sx_inc_all[is];
    float sz_inc = sz_inc_all[is];

    float delt[49];
    float SUM = 0.0f;
    int iptr_d = 0;
    for (int k = -npoint_half_ext; k <= npoint_half_ext; k++) {
      for (int i = -npoint_half_ext; i <= npoint_half_ext; i++) {
        float D1 = fun_gauss(static_cast<float>(i) - sx_inc, wid_gauss, 0.0f);
        float D3 = fun_gauss(static_cast<float>(k) - sz_inc, wid_gauss, 0.0f);
        delt[iptr_d] = D1 * D3;
        SUM += delt[iptr_d];
        iptr_d++;
      }
    }
    if (SUM < 1e-20f) {
      throw std::runtime_error("cal_norm_delt is zero");
    }
    int siz_1d = 2 * npoint_half_ext + 1;
    for (int iptr = 0; iptr < siz_1d * siz_1d; iptr++) {
      delt[iptr] /= SUM;
    }

    int iptr_ext = 0;
    for (int k = sk - npoint_half_ext; k <= sk + npoint_half_ext; k++) {
      for (int i = si - npoint_half_ext; i <= si + npoint_half_ext; i++) {
        if (gd.lindx_is_inner(i, k) == 1) {
          int iptr_grid = i + k * static_cast<int>(siz_iz);
          int iptr_coef = (i - (si - npoint_half_ext)) +
                          len_ext * (k - (sk - npoint_half_ext));
          src.ext_indx[is_local * max_ext + iptr_ext] = iptr_grid;
          src.ext_coef[is_local * max_ext + iptr_ext] = delt[iptr_coef];
          iptr_ext++;
        }
      }
    }
    src.ext_num[is_local] = iptr_ext;

    float wavelet_tstart = rec.tstart;
    int it_begin = static_cast<int>((wavelet_tstart - t0) / dt);
    int it_end = it_begin + max_nt - 1;
    src.it_begin[is_local] = it_begin;
    src.it_end[is_local] = it_end;

    std::vector<float> t_in(ps.stf_nt);
    for (int it = 0; it < ps.stf_nt; it++) {
      t_in[it] = wavelet_tstart + static_cast<float>(it) * ps.stf_dt;
    }

    for (int it = it_begin; it <= it_end; it++) {
      int it_to_it1 = it - it_begin;
      size_t iptr_it = static_cast<size_t>(is_local) * max_nt * 4 +
                       static_cast<size_t>(it_to_it1) * 4;
      float t_shift =
          wavelet_tstart - (static_cast<float>(it_begin) * dt + t0);
      for (int istage = 0; istage < 4; istage++) {
        size_t iptr = iptr_it + static_cast<size_t>(istage);
        if (ps.stf_given == 0) {
          float t = static_cast<float>(it_to_it1) * dt +
                    rk_stage_time[istage] * dt - t_shift;
          float stf_val =
              src_cal_wavelet(t, rec.wavelet_name, rec.coefs.data());
          if (force_actived == 1) {
            src.Fx[iptr] = stf_val * rec.fx;
            src.Fz[iptr] = stf_val * rec.fz;
          }
          if (moment_actived == 1) {
            src.Mxx[iptr] = stf_val * rec.mxx;
            src.Mzz[iptr] = stf_val * rec.mzz;
            src.Mxz[iptr] = stf_val * rec.mxz;
          }
        } else {
          float t = static_cast<float>(it) * dt +
                    rk_stage_time[istage] * dt - t_shift;
          int order = 3;
          if (force_actived == 1) {
            float fx = LagInterp_Piecewise_1d(
                t_in.data(), rec.f1.data(), ps.stf_nt, order, wavelet_tstart,
                ps.stf_dt, t);
            float fz = LagInterp_Piecewise_1d(
                t_in.data(), rec.f3.data(), ps.stf_nt, order, wavelet_tstart,
                ps.stf_dt, t);
            src.Fx[iptr] = fx;
            src.Fz[iptr] = fz;
          }
          if (moment_actived == 1) {
            float mxx = LagInterp_Piecewise_1d(
                t_in.data(), rec.m11.data(), ps.stf_nt, order, wavelet_tstart,
                ps.stf_dt, t);
            float mzz = LagInterp_Piecewise_1d(
                t_in.data(), rec.m33.data(), ps.stf_nt, order, wavelet_tstart,
                ps.stf_dt, t);
            float mxz = LagInterp_Piecewise_1d(
                t_in.data(), rec.m13.data(), ps.stf_nt, order, wavelet_tstart,
                ps.stf_dt, t);
            src.Mxx[iptr] = mxx;
            src.Mzz[iptr] = mzz;
            src.Mxz[iptr] = mxz;
          }
        }
      }
    }
    is_local += 1;
  }

  // Silence unused-variable warnings for library constants.
  (void)nx;
  (void)nz;
  (void)ni1;
  (void)ni2;
  (void)nk1;
  (void)nk2;

  return src;
}

} // namespace cgfd2d
