#ifndef BDRY_H
#define BDRY_H

#include "constants.h"

/*************************************************
 * structure
 *************************************************/

typedef struct {
  float *var;
  size_t siz_ilevel;

  size_t Vx_pos;
  size_t Vz_pos;
  size_t Txx_pos;
  size_t Tzz_pos;
  size_t Txz_pos;

  // for rk scheme
  float *cur;
  float *pre;
  float *rhs;
  float *end;
  float *tmp;
  size_t layer_offset;
} bdrypml_auxvar_t;

typedef struct {
  int enable;
  int ni1, ni2, nk1, nk2, ni, nk;
} bdry_block_t;

typedef struct {
  int is_sides_pml[CONST_NDIM][2];
  int is_sides_free[CONST_NDIM][2];

  int is_enable_pml;
  int is_enable_ablexp;

  int ni1[CONST_NDIM][2];
  int ni2[CONST_NDIM][2];
  int nk1[CONST_NDIM][2];
  int nk2[CONST_NDIM][2];

  // for ADE CFS-PML
  float *A[CONST_NDIM][2];
  float *B[CONST_NDIM][2];
  float *D[CONST_NDIM][2];

  bdrypml_auxvar_t auxvar[CONST_NDIM][2];

  // for ABLEXP
  bdry_block_t bdry_blk[CONST_NDIM_2];

  float *ablexp_Ex;
  float *ablexp_Ez;

  // top free-surface conversion matrix [j,i,dzVi,dxVi]
  float *vecVx2Vz2;
} bdry_t;

#endif
