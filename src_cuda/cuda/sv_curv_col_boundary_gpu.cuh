#pragma once

#include <stddef.h>

#include "fd_t.h"

struct PmlFaceDesc {
  int idim, iside;
  int abs_ni1, abs_ni2, abs_nk1, abs_nk2;
  int abs_ni, abs_nk;
  int grid_x, grid_y;
  int block_start;
  float* A;
  float* B;
  float* D;
  float* aux_cur;
  float* aux_rhs;
  size_t Vx_pos;
  size_t Vz_pos;
  size_t Txx_pos;
  size_t Tzz_pos;
  size_t Txz_pos;
  size_t layer_offset;
};

struct PmlLaunchDesc {
  PmlFaceDesc faces[4];
  int nfaces;
  int total_blocks;
};

void sv_curv_col_boundary_pre_inner(
    int medium_type, float* w_cur_d, size_t siz_icmp,
    int ni1, int ni, int nk2, int nz, size_t siz_iz, int top_free,
    int quantized, const float* scales);

void sv_curv_col_boundary_post_inner(
    int medium_type, float* w_cur_d, float* w_rhs_d,
    size_t siz_icmp, size_t siz_iz, int ncmp,
    int ni1, int ni, int nk1, int nk2, int nx, int nz,
    const float* xi_x, const float* xi_z,
    const float* zeta_x, const float* zeta_z,
    const float* jac3d,
    const float* md_rho, const float* md_a, const float* md_b,
    const float* md_c, const float* md_d, const float* md_e,
    const float* md_f,
    fd_stage_ops_t fd_ops, rk_combine_t comb,
    int top_free,
    float* vecVx2Vz, PmlLaunchDesc pml,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fz, const float* src_Mxx,
    const float* src_Mzz, const float* src_Mxz,
    int quantized, const float* scales);
