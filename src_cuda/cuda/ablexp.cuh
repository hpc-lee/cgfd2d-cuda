#pragma once

#include <stddef.h>

#include "bdry_t.h"
#include "gd_t.h"

int bdry_ablexp_apply_device(bdry_t bdry, gd_t *gd, float *w_end, int ncmp);
