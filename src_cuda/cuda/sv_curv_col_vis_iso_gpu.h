#ifndef SV_CURV_COL_VIS_ISO_GPU_H
#define SV_CURV_COL_VIS_ISO_GPU_H

#include <stddef.h>

#include "constants.hpp"
#include "fd_t.h"

struct ViscoMediumView {
  int nmaxwell = 0;
  const float* Ylam[cgfd2d::kMaxMaxwell] = {};
  const float* Ymu[cgfd2d::kMaxMaxwell] = {};
  const float* wl = nullptr;
  const float* Qs = nullptr;
};

void sv_curv_col_vis_iso_atten(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    const float* lam_raw, const float* mu_raw,
    ViscoMediumView vmv,
    int quantized, const float* scales);

void sv_curv_col_vis_iso_graves_atten(
    float* w_end,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk1, int nk,
    int ncmp, const float* Qs_raw, float coef,
    int quantized, const float* scales);

void sv_curv_col_vis_iso_free_rotate(
    float* w_end,
    size_t siz_icmp, size_t siz_iz,
    int ni1, int ni, int nk2,
    const float* zt_x_raw, const float* zt_z_raw,
    int quantized, const float* scales);

#endif
