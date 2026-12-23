#ifndef SV_CURV_COL_EL_ANISO_H
#define SV_CURV_COL_EL_ANISO_H

#include "fd_t.h"
#include "gd_t.h"
#include "md_t.h"
#include "wav_t.h"
#include "src_t.h"
#include "bdry_t.h"

/*************************************************
 * function prototype
 *************************************************/

int
sv_curv_col_el_aniso_onestage(
               float * w_cur_d,
               float * w_rhs_d, 
               wav_t  wav_d,
               fd_stage_ops_t fd_ops,
                  gd_t   gd_d,
               gdcurv_metric_t  metric_d,
               md_t md_d,
               bdry_t bdry_d,
               src_t src_d);

template <int XDIR, int ZDIR, int PTS>
__global__ void
sv_curv_col_el_aniso_rhs_inner_kernel(
                const float * __restrict__ Vx,
                const float * __restrict__ Vz,
                const float * __restrict__ Txx,
                const float * __restrict__ Tzz,
                const float * __restrict__ Txz,
                float * __restrict__ hVx,
                float * __restrict__ hVz,
                float * __restrict__ hTxx,
                float * __restrict__ hTzz,
                float * __restrict__ hTxz,
                const float * __restrict__ xi_x,
                const float * __restrict__ xi_z,
                const float * __restrict__ zt_x,
                const float * __restrict__ zt_z,
                const float * __restrict__ c11d,
                const float * __restrict__ c13d,
                const float * __restrict__ c15d,
                const float * __restrict__ c33d,
                const float * __restrict__ c35d,
                const float * __restrict__ c55d,
                const float * __restrict__ slw3d,
                int ni1, int ni, int nk1, int nk, size_t siz_iz);

__global__ void
sv_curv_col_el_aniso_rhs_vlow_z2_gpu(
                float *  Vx , float *  Vz ,
                float * hTxx, float * hTzz,
                float * hTxz, 
                float * xi_x, float * xi_z,
                float * zt_x, float * zt_z,
                float * c11d, float * c13d,
                float * c15d, float * c33d,
                float * c35d, float * c55d,
                float * slw3d,
                float * vecVx2Vz,
                int ni1, int ni, int nk1, int nk,
                size_t siz_iz, 
                int fdx_len, size_t * lfdx_shift, int lfdx_coef_off,
                int num_of_fdz_op, int fdz_max_len, int * fdz_len,
                int lfdz_coef_low_off, size_t *lfdz_shift_all);

int
sv_curv_col_el_aniso_rhs_cfspml(
               float *  Vx , float *  Vz ,
               float *  Txx, float *  Tzz,
               float *  Txz, 
               float * hVx , float * hVz ,
               float * hTxx, float * hTzz,
               float * hTxz, 
               float * xi_x, float * xi_z,
               float * zt_x, float * zt_z,
               float * c11d, float * c13d,
               float * c15d, float * c33d,
               float * c35d, float * c55d,
               float * slw3d,
               int nk2, size_t siz_iz,
               int fdx_len, size_t * lfdx_shift, int lfdx_coef_off,
               int fdz_len, size_t * lfdz_shift, int lfdz_coef_off,
               bdry_t bdry_d);

__global__ void
sv_curv_col_el_iso_rhs_cfspml_gpu(int idim, int iside,
                                  float * Vx,    float * Vz,
                                  float * Txx,   float * Tzz, 
                                  float * Txz, 
                                  float * hVx,   float * hVz,
                                  float * hTxx,  float * hTzz, 
                                  float * hTxz, 
                                  float * xi_x,  float * xi_z,
                                  float * zt_x,  float * zt_z,
                                  float * c11d, float * c13d, 
                                  float * c15d, float * c33d, 
                                  float * c35d, float * c55d, 
                                  float * slw3d,
                                  int nk2, size_t siz_iz,
                                  int fdx_len, size_t * lfdx_shift, int lfdx_coef_off,
                                  int fdz_len, size_t * lfdz_shift, int lfdz_coef_off,
                                  bdry_t bdry_d);


#endif
