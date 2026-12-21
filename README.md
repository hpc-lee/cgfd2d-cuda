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
  - device RK driver preserving the original GPU driver's pointer swap,
    PML auxiliary level swaps and ABLEXP damping order, with the output
    sampling convention changed to match the CPU solver: outputs are sampled
    after the RK stages and ABLEXP damping of each time step, no `t=0` state
    is saved, snapshot time is `t_end = (it + 1)*dt + t0`, and SAC traces
    contain states `S1..S_nt_total`.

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

- Unit tests (serial): `MPLBACKEND=Agg python3 -m unittest discover -s tests -p 'test_*.py' -v` — 37 tests pass, including checks that no `t=0`
  snapshot is written, snapshot times start at `dt`, and SAC files have
  `nt_total` samples with the CPU header convention and post-step first
  sample.
- Benchmark accuracy against the task-2 GPU baseline (unmodified original
  CUDA solver outputs), unified FP32 criteria `max_abs/max|ref|` and
  `rel_L2` with target `<= 5e-5`, upper limit `<= 1e-4`. Comparisons use
  index alignment documented in `benchmark/COMPARISON.md`: SAC new sample
  `k` vs baseline sample `k+2` over the common `N-2` overlap; snapshot
  `time` compared after shifting baseline time by `+dt`; snapshot field
  variables are structurally checked and marked N/A because the old
  baseline saved pre-RK states that cannot be mapped by a constant frame
  offset (see below):
  - Phase 1 b01-b09 (elastic_iso): 9/9 PASS; worst
    `max_abs/max|ref| = 3.588474e-05`, worst `rel_L2 = 1.767434e-05`.
  - Phase 2 p2_* (93 cases): 93/93 PASS; per-medium worst errors:
    - `acoustic_iso` (22 cases): `max_abs/max|ref| = 4.124528e-06`,
      `rel_L2 = 1.650663e-06`
    - `elastic_vti` (28 cases): `max_abs/max|ref| = 6.740574e-06`,
      `rel_L2 = 3.859172e-06`
    - `elastic_aniso` (43 cases): `max_abs/max|ref| = 6.277926e-06`,
      `rel_L2 = 3.596506e-06`
  - Total 102/102 PASS for all aligned/comparable components, 0 failed
    components; coordinate, metric, media and aligned snapshot time
    variables are bitwise identical (`0.0` error); no thresholds were
    relaxed. Full per-component tables and N/A notes are in
    `benchmark/COMPARISON.md`.

## Output convention and difference from original CUDA

`cgfd2d-cuda` follows the CPU solver (`CGFD2D-elastic` / `cgfd2d-cpu`)
output convention:

- The time loop computes one RK step, applies ABLEXP damping, then samples
  the new state `S_{it+1}` at `t = t_end = (it+1)*dt + t0`. No `t=0` state
  is saved.
- Snapshot files contain no `time=0` frame; their `time` variable contains
  the actual saved times, starting at `dt`. For example, b01 has frames at
  `[0.002, 0.402, 0.802, 1.202, 1.602]` s instead of the old
  `[0, 0.4, 0.8, 1.2, 1.6]` s.
- Each station/line SAC trace has `nt_total = number_of_time_steps + 1`
  samples corresponding to `S1..S_nt_total`. Sample 0 is the state after
  the first time step. Header fields follow the CPU/`sacLib` convention:
  `delta=dt`, `b=0`, `e=delta*(npts-1)`.

The original CUDA solver and the saved GPU baseline outputs were not
modified. The original driver sampled before the RK update, so a baseline
SAC trace of length `N` holds `[S0, S0, S1, ..., S_{N-2}]` (two leading
`t=0`/zero samples, missing the final two states), and baseline snapshot
frames hold pre-RK states at times `it*dt`. The comparison script aligns
`new[k]` with `baseline[k+2]` for SAC traces, shifts baseline snapshot time
by `+dt`, and checks snapshot field structure while marking their numeric
values N/A because snapshot stride > 2 prevents a constant frame-index
offset. Thresholds are unchanged for all compared components.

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
