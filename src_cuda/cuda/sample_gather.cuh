#pragma once

#include <stddef.h>

void gather_sample_apply_device(const float* w, const int* idx, float* out,
                                size_t total);
