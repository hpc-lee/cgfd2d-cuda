# cgfd2d-cuda

Refactored CUDA 2D curvilinear-grid finite-difference elastic wave simulator,
with a Python orchestration/IO package (`cgfd2d`) and a pybind11 CUDA C++
extension (`cgfd2d_cuda`). The design follows the CPU refactor repository
`cgfd2d-cpu` and targets numerical alignment with the original CUDA solver
outputs (`gpu-CGFD2D-elastic/benchmark/gpu_baseline`).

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

Supported media inputs: code, NetCDF import, layer (`.md2lay`) and grid
(`.md2grd`) files covering all media types/formats accepted by the original
CUDA media code, with `loc`/`har`/`ari` (and TTI where supported) equivalent
methods. See `benchmark/README.md` for the exact 93-case coverage matrix.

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
python3 benchmark/run_phase2_cases.py   # all 93 phase-2 cases, serial
```

See `benchmark/README.md` for running comparisons and generating the report.

## Validation

- Unit tests (serial): `MPLBACKEND=Agg python3 -m unittest discover -s tests -p 'test_*.py' -v` — 36 tests pass.
- Benchmark accuracy against the task-2 GPU baseline (unmodified original
  CUDA solver outputs), unified FP32 criteria `max_abs/max|ref|` and
  `rel_L2` with target `<= 5e-5`, upper limit `<= 1e-4`:
  - Phase 1 b01-b09 (elastic_iso): 9/9 PASS; worst
    `max_abs/max|ref| = 3.588474e-05`, worst `rel_L2 = 1.767434e-05`.
  - Phase 2 p2_* (93 cases): 93/93 PASS; per-medium worst errors:
    - `acoustic_iso` (22 cases): `max_abs/max|ref| = 4.124528e-06`,
      `rel_L2 = 1.650663e-06`
    - `elastic_vti` (28 cases): `max_abs/max|ref| = 6.740574e-06`,
      `rel_L2 = 3.859172e-06`
    - `elastic_aniso` (43 cases): `max_abs/max|ref| = 6.277926e-06`,
      `rel_L2 = 3.596506e-06`
  - Total 102/102 PASS, 0 failed components; coordinate, metric, media and
    snapshot time variables are bitwise identical (`0.0` error); no
    thresholds were relaxed. Full per-component tables are in
    `benchmark/COMPARISON.md`.

## Unsupported features (not added)

- `elastic_viscoelastic_iso` (Graves Qs / GMB): original CUDA solver has no
  implemented viscoelastic kernels; per user instruction not done. The
  refactored extension rejects viscoelastic configs.
- Snapshot `save_strain` for non-elastic-isotropic media: original CUDA only
  computes strain for `elastic_iso`; acoustic `Eii` is an unimplemented stub
  in original CUDA and VTI/aniso snapshot strain is not implemented.
- Direct anisotropic layer/grid inputs with `equivalent_medium_method="tti"`:
  original CUDA code is a no-op TODO.
- `elastic_vti` media type with `equivalent_medium_method="tti"`: rejected by
  original CUDA layer/grid dispatchers.
- `elastic_aniso` with VTI grid input and `equivalent_medium_method="tti"`:
  original CUDA mis-dispatches to `parametrization_grid_el_iso_tti` and
  segfaults in the unmodified binary; excluded and recorded.
- Binary media input `medium.input_way="binfile"`: supported by original
  CUDA media reader but not part of the benchmark scope and not implemented
  in `cgfd2d-cuda`.

See `REFACTOR_PLAN.md` for architecture, preserved GPU driver quirks and
implementation log.
