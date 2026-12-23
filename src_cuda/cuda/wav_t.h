#ifndef WF_EL_1ST_H
#define WF_EL_1ST_H

#include <stddef.h>

/*************************************************
 * structure
 *************************************************/

typedef struct {
  float *v4d; // allocated var

  int ncmp;

  size_t siz_ilevel;

  size_t Vx_pos;
  size_t Vz_pos;
  size_t Txx_pos;
  size_t Tzz_pos;
  size_t Txz_pos;
} wav_t;

#endif
