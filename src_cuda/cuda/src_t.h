#ifndef SRC_FUNCS_H
#define SRC_FUNCS_H

/*************************************************
 * structure
 *************************************************/

typedef struct {
  int total_number;
  int max_nt; // max nt of stf and mrf per src
  int max_stage; // max number of rk stages
  int max_ext; // max extened points

  // for getting value in calculation
  int it;
  int istage;

  // time independent
  int *it_begin; // start t index
  int *it_end;   // end   t index
  int *ext_num;  // valid extend points for this src
  int *ext_indx; // max_ext * total_number
  float *ext_coef;

  // force and/or moment
  int force_actived;
  int moment_actived;

  // time dependent
  float *Fx;
  float *Fz;
  float *Mxx;
  float *Mzz;
  float *Mxz;
} src_t;

#endif
