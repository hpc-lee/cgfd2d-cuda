#ifndef MD_EL_ISO_H
#define MD_EL_ISO_H

/*************************************************
 * structure
 *************************************************/

typedef struct {
  // flag to determine medium type
  int medium_type;

  // rho for all media
  float *rho;

  // for acoustic
  float *kappa;

  // for isotropic media
  float *lambda;
  float *mu;

  // for anisotropic media
  float *c11;
  float *c13;
  float *c15;
  float *c33;
  float *c35;
  float *c55;
} md_t;

#endif
