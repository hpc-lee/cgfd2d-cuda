# cgfd2d-cuda

Refactored CUDA 2D curvilinear-grid finite-difference elastic wave simulator,
with a Python orchestration/IO package (`cgfd2d`) and a pybind11 CUDA C++
extension (`cgfd2d_cuda`). The design follows the CPU refactor repository
`cgfd2d-cpu` and targets numerical alignment with the original CUDA solver
outputs (`gpu-CGFD2D-elastic/benchmark/gpu_baseline/b01..b09`).

## Features

- Python package `cgfd2d`:
  - JSON config parsing/validation (GPU 1-based receiver/snapshot indices);
  - NetCDF3 coordinate/metric/media/snapshot I/O;
  - `.md2lay` / `.md2grd` media parsers and source/station parsers;
  - SAC writer/reader (632-byte header layout) and post-processing/plotting;
  - CLI: `python3 -m cgfd2d config.json`.
- CUDA C++ extension `cgfd2d_cuda`:
  - host grid/metric/media discretization/source/boundary setup matching the
    original CUDA solver conventions;
  - CUDA kernels for `elastic_iso`, `acoustic_iso`, `elastic_vti` and
    `elastic_aniso` (TTI) media, CFSPML, ABLEXP and free-surface boundaries;
  - device RK driver preserving the original GPU driver's pre-RK sampling,
    pointer swap, PML auxiliary level swaps, snapshot time `t_cur` and
    ABLEXP damping order.

`elastic_viscoelastic_iso` is not supported: the original CUDA solver only
contains stubs for viscoelastic configuration/medium fields and has no
implemented viscoelastic kernels. Binary media input (`binfile`) is also not
included in this phase.

## Build

Requirements: Python 3 with `numpy`, `netCDF4`, `pybind11`; CUDA toolkit
(11.8 used here) with an SM 8.6 target (A40). Build:

```bash
python3 setup.py build_ext --inplace
```

Environment variables `CUDAHOME` (default `/usr/local/cuda-11.8`) and
`SMCODE` (default `sm_86`) can be overridden.

## Run

```bash
python3 -m cgfd2d benchmark/cases/b01_cart_cfspml_analytic_code/config.json --quiet
```

See `benchmark/README.md` for running all nine cases and generating the
accuracy report.

## Validation

- Unit tests (serial): `MPLBACKEND=Agg python3 -m unittest discover -s tests -p 'test_*.py' -v` — 36 tests pass.
- Benchmark b01-b09 against task-2 GPU baseline: all 9 PASS under the unified
  FP32 criteria (target `<= 5e-5`, upper limit `<= 1e-4`); worst
  `max_abs/max|ref|` = `3.588474e-05`, worst `rel_L2` = `1.767434e-05`.
  Details in `benchmark/COMPARISON.md`.
- See `REFACTOR_PLAN.md` for the architecture, preserved GPU driver quirks,
  scope and implementation log.
