#ifndef GD_CURV_H
#define GD_CURV_H

/*************************************************
 * structure
 *************************************************/

typedef struct {
  int ni, nk;
  int nx, nz;
  int ni1, ni2;
  int nk1, nk2;
  size_t siz_iz;
  size_t siz_icmp;
} gd_t;

//  for metric
typedef struct {
  int nx, nz, ncmp;

  float *jac; // pointer to var
  float *xi_x;
  float *xi_z;
  float *zeta_x;
  float *zeta_z;

  size_t siz_iz;
  size_t siz_icmp;
} gdcurv_metric_t;

#endif
