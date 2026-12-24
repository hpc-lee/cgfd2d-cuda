#ifndef FD_T_H
#define FD_T_H

#include <stddef.h>

/*******************************************************************************
 * macros for finite-difference stencil evaluation
 *******************************************************************************/

#define M_FD_SHIFT(deriv, var, iptr, fd_length, fd_shift, fd_coef, n) \
   deriv = fd_coef[0] * var[iptr + fd_shift[0]]; \
   for (n=1; n<fd_length; n++) { \
       deriv += fd_coef[n] * var[iptr + fd_shift[n]]; \
   }

#define M_FD_SHIFT_PTR_MACDRP(deriv, var_ptr, fd_length, fd_shift, fd_coef) \
  deriv =  fd_coef[0] * *(var_ptr + fd_shift[0])                    \
          +fd_coef[1] * *(var_ptr + fd_shift[1])                    \
          +fd_coef[2] * *(var_ptr + fd_shift[2])                    \
          +fd_coef[3] * *(var_ptr + fd_shift[3])                    \
          +fd_coef[4] * *(var_ptr + fd_shift[4]);

#define M_FD_NOINDX(deriv, var, fd_length, fd_coef, n) \
   deriv = fd_coef[0] * var[0]; \
   for (n=1; n<fd_length; n++) { \
       deriv += fd_coef[n] * var[n]; \
   }

typedef struct
{
  const float *pre;
  float *tmp;
  float *end;
  const unsigned char *source_mask;
  float coef_a;
  float coef_b;
  int stage_kind;
  const int *source_combine_index;
  int source_combine_count;
  const float *scales;
  const float *aux_pre;
  float *aux_tmp;
  float *aux_end;
  size_t aux_base_offset;
} rk_combine_t;

typedef struct
{
  int fdx_len;
  int fdz_len;
  int num_of_fdz_op;
  int fdz_max_len;

  int fdx_coef_off;
  int fdz_coef_off;
  int fdz_coef_low_off;
  int fdx_dir;
  int fdz_dir;

  int *fdx_indx;
  size_t *fdx_shift;

  int *fdz_indx;
  size_t *fdz_shift;

  int *fdz_len_all;
  size_t *fdz_shift_all;
} fd_stage_ops_t;

#endif
