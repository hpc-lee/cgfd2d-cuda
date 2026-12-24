#pragma once

#include "bdry_t.h"
#include "fd_t.h"
#include "gd_t.h"
#include "md_t.h"
#include "src_t.h"
#include "wav_t.h"

void sv_curv_col_boundary_pre_inner(int medium_type, float* w_cur_d,
                                    wav_t wav_d, gd_t gd_d, bdry_t bdry_d);

void sv_curv_col_boundary_post_inner(
    int medium_type, float* w_cur_d, float* w_rhs_d, wav_t wav_d,
    fd_stage_ops_t fd_ops, gd_t gd_d, gdcurv_metric_t metric_d,
    md_t md_d, bdry_t bdry_d, src_t src_d);
