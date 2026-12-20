"""cgfd2d: Python package for the CUDA 2D curvilinear-grid FD simulator."""

import os

# The solver is a single-core CPU program and does not use BLAS threads;
# prevent numerical libraries from spawning idle worker threads.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")

__version__ = "0.1.0"
