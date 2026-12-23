#pragma once

#include <stddef.h>

__global__ void
wav_update(size_t size, float coef, float *w_update, float *w_input1,
           float *w_input2);

__global__ void
wav_update_end(size_t size, float coef, float *w_update, float *w_input2);
