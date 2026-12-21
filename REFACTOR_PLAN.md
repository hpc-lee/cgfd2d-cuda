# cgfd2d-cuda Refactoring Plan

## 1. Goal

Refactor the original CUDA-enabled 2D curvilinear-grid finite-difference
elastic wave simulator (task-2 repository `gpu-CGFD2D-elastic`) into a clean
Python + CUDA C++ package in this repository (`cgfd2d-cuda`), following the
same architecture as the CPU refactor in `cgfd2d-cpu`.

Acceptance target (task 3):

- Reproduce the GPU baselines established in task 2
  (`/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b01..b09`,
  produced by the original CUDA solver) under the unified FP32 error
  criteria:
  - per component `max_abs / max|ref|` and relative L2 `||err||2 / ||ref||2`;
  - target `<= 5e-5`, upper limit `<= 1e-4`;
  - values above `1e-4` fail and must be recorded truthfully (case,
    component, error, cause); thresholds are never relaxed.
- Comparison with the CPU baseline is optional and is not the acceptance
  criterion for task 3.
- All runs (benchmark, tests, timing, diagnostics) are serial; no parallel
  execution.
- Commit and push to `hpc-lee/cgfd2d-cuda` (`main`) after completion.

## 2. Scope

### Supported by the original CUDA solver

The original GPU solver (`gpu-CGFD2D-elastic/src`) implements:

- Media types:
  - `elastic_iso` (main benchmark target, b01-b09);
  - `acoustic_iso`;
  - `elastic_vti`;
  - `elastic_aniso` (including TTI-style inputs through the media
    discretization layer).
- Medium input modes: `code`, `import` (NetCDF discrete model), layer file
  (`.md2lay`), grid file (`.md2grd`), and binary input (`binfile`).
- Grid: Cartesian in code or imported coordinates; metric calculated or
  imported.
- Boundaries: CFSPML (ADE CFS-PML), ABLEXP sponge layer, free surface at
  top (`timg`).
- Sources: analytic wavelets (`ricker`, `ricker_deriv`, `gaussian`,
  `gaussian_deriv`) and discrete source-time functions, force and moment
  terms.
- Outputs: receiver stations (SAC), receiver lines (SAC), snapshots
  (NetCDF, velocity/stress/strain).

The original GPU code contains stubs for viscoelastic media
(`visco_config` parsing, `Qs` medium field allocation and `md_gen_test_Qs`)
but its CUDA kernels do not apply GMB memory variables or Graves Qs
attenuation (the corresponding calls are commented out in
`drv_rk_curv_col.cu`). This refactor therefore supports the four medium
types actually implemented by the CUDA kernels; viscoelastic configuration
is rejected with a clear error instead of being silently ignored.

### Phase 1 milestone (acceptance)

- `elastic_iso` end-to-end for all nine GPU benchmark configurations
  b01-b09:
  - Cartesian grid (b01, b02, b05-b08) and imported topographic grid
    (b03, b04, b09);
  - CFSPML (b01, b03, b05-b08) and ABLEXP (b02, b04, b09);
  - analytic `ricker_deriv` source (b01-b04, b06-b08) and discrete source
    (b05, b09);
  - media from code, imported NetCDF, `.md2lay`, `.md2grd` (including the
    b06 workaround in the original config);
  - stations, two receiver lines, velocity snapshots.

### Subsequent milestone

- `acoustic_iso`, `elastic_vti`, `elastic_aniso` end-to-end using the
  original CUDA kernels ported in the same extension, with small-grid
  smoke/reference tests. (No original GPU baselines exist for these types;
  correctness is checked by smoke tests and comparison against the CPU
  refactor on shared small cases, without relaxing the FP32 criteria.)

## 3. Architecture

### Python layer (`cgfd2d/`)

Reuse the CPU refactor's Python-facing design:

- `cgfd2d/config.py`: JSON config loading/validation.
  GPU-specific configuration semantics are preserved for compatibility with
  the task-2 GPU configs:
  - `receiver_line.grid_index_start` and `snapshot.grid_index_start` are
    1-based in the GPU configs; the parser subtracts 1 to obtain the
    internal 0-based grid index, matching `par_t.cu` of the original CUDA
    solver.
  - `grid_generation_method`: Cartesian generation wins when both
    `cartesian` and `import` are present (the same final behavior as GPU
    `par_t.cu`; this keeps the task-2 b06 config working).
  - `medium.import` is honored as the media directory (fixing the original
    GPU driver's use of `grid_import_dir` for `md_import`, while the b06
    config still works because both point to the same directory).
- `cgfd2d/solver.py`: orchestration, grid/metric/media/source setup,
  time-step validation, output writing (NetCDF snapshots, SAC stations and
  lines including elastic-isotropic strain traces).
- `cgfd2d/io_netcdf.py`: NetCDF3 classic coordinate/metric/media/snapshot
  I/O matching the original C formats.
- `cgfd2d/media_io.py`, `source_io.py`, `configuration`: parsers for
  `.md2lay`, `.md2grd`, `.src`, station files.
- `cgfd2d/sac.py`: SAC writer/reader with the exact 632-byte header layout.
- `cgfd2d/post/`: plotting/post-processing helpers carried from the CPU
  refactor.
- `cgfd2d/__main__.py`: `python -m cgfd2d <config.json>` entry point.

### CUDA C++ extension (`cgfd2d_cuda`)

Built with pybind11 and CUDA (`nvcc`), exposing the same-style API as
`cgfd2d_cpu` (`Grid`, `Medium`, `Source`, `run_simulation`), so the Python
layer is nearly identical to the CPU package.

Host-side compute (`src_cuda/host/` + `src_cuda/pybind_module.cpp`):

- Ported from the CPU refactor's C++17 host classes (grid coordinate
  handling/ghost symmetry/metric calculation, medium discretization and
  interpolation for all supported layer/grid formats, source localization
  and time-function generation, boundary coefficient setup and
  FD/MacCormack operator definitions).
- GPU-specific host adjustments to match the original CUDA solver:
  - FD DRP operator coefficients are the higher-precision `c_1..c_5`
    constants used by the original CUDA `fd_t.cu` (not the rounded
    `-0.30874, ...` constants of the old CPU C tree);
  - metric ghost filling uses `mirror_symmetry` for calculated metrics,
    matching original CUDA `gd_t.cu` (`gd_curv_metric_cal`); imported
    coordinates/metrics keep geometric symmetry as in the original;
  - source `fun_ricker_deriv` uses the exact expression from CUDA
    `src_t.cu` (`u * (-3 + 0.5*u*u) * exp(-0.25*u*u) * PI * fc`).

CUDA kernels and device driver (`src_cuda/cuda/`):

- Port the original CUDA solver kernels with their arithmetic order and
  loop/macro structure preserved:
  - `sv_curv_col_el_iso_gpu.cu`, `sv_curv_col_el_gpu.cu`,
    `sv_curv_col_el_vti_gpu.cu`, `sv_curv_col_el_aniso_gpu.cu`,
    `sv_curv_col_ac_iso_gpu.cu`;
  - device allocation/copy helpers (`alloc.cu`, `cuda_common.cu`);
  - wavefield RK update kernels (`wav_update`, `wav_update_end`);
  - free-surface matrix device kernels (`*_dvh2dvz_gpu`);
  - ABLEXP damping apply kernel (`bdry_ablexp_apply_gpu`, generalized over
    `ncmp` while preserving per-component arithmetic);
  - device math helpers (`fdlib_math`, invert/matmul 2x2) compiled in the
    same translation units to avoid cross-TU device calls.
- Device driver (`solver_cuda.cu`) preserves the original CUDA RK/PML/
  ABLEXP update loop while following the CPU output convention:
  - outputs (receivers, lines, snapshots) are sampled after all RK stages
    and ABLEXP damping from `w_end_d`, before the pointer swap, matching
    `drv_rk_curv_col.cu`: no `t=0` state is saved;
  - pointer swap of `w_pre_d`/`w_end_d` and PML auxiliary `pre/end` levels
    at the end of each iteration;
  - no edge zeroing (the original CUDA driver does not call the CPU
    driver's `zero_edge`);
  - snapshot time value is `t_end = t_cur + dt = (it+1)*dt + t0`, so
    snapshots start at `dt` and the `time` variable records the actual
    saved times;
  - SAC traces have `nt_total = number_of_time_steps + 1` samples
    (states `S1..S_nt_total`); sample 0 is the state after time step 1;
  - RK update sequence `wav_update`/`wav_update_end` and PML auxiliary
    update order identical;
  - ABLEXP damping applied to `w_end_d` after all RK stages, before swap;
  - free-surface conversion matrix computed on device using the original
    `dvh2dvz_gpu` kernels;
  - receiver/line sampling uses the original host interpolation formula
    and float operation order; snapshots pack raw field values with the
    original stride/offset attributes;
  - station grid-index inputs (`is_coord == 0`) follow GPU 1-based
    convention (`-1` before adding ghosts), while station coordinates
    (`is_coord == 1`) use the same coordinate-to-grid lookup as the CPU
    refactor.
- Result data are returned to Python; NetCDF/SAC files are written in
  Python with layouts verified against the task-2 baseline.

### Preserved original CUDA quirks

- **Output convention change (current revision):** the original CUDA
  driver sampled pre-RK (`[S0, S0, S1, ..., S_{N-2}]` for SAC, snapshot
  times `it*dt`). The refactored driver now uses the CPU post-step
  convention (SAC states `S1..S_nt_total`, snapshot times
  `(it+1)*dt`, no `t=0` frame), matching `CGFD2D-elastic` and
  `cgfd2d-cpu`. The original CUDA solver and saved GPU baseline outputs
  were not modified.
- No `zero_edge` call in the GPU driver.
- Snapshot strain conversion for `elastic_iso` uses the original GPU
  `io_snap_stress_to_strain_eliso` formula (different algebra from the
  station strain formula) when `save_strain` is requested.
- ABLEXP kernel is generalized to loop over `ncmp` (the original unrolled
  exactly 5 components, which is identical for elastic media and avoids
  out-of-bounds writes for acoustic media).
- Grid VTI `tti` equivalent-medium dispatch follows the CPU refactor's
  corrected `parametrization_grid_el_vti_tti` call (the original GPU
  `media_grid2model.cpp` mis-dispatched to `parametrization_grid_el_iso_tti`).
  This affects only non-isotropic grid media and not b01-b09.
- Binary media input (`binfile`) from the original GPU tree is not part of
  the Phase-1 benchmark scope; code/import/layer/grid input modes are
  implemented.

## 4. Repository Layout

```
cgfd2d-cuda/
  cgfd2d/                 Python package (config, solver, I/O, SAC, post)
  src_cuda/
    include/              host C++ headers (grid, medium, source, boundary, ...)
    host/                 host C++ implementation
    cuda/                 CUDA kernel sources and GPU headers
    pybind_module.cpp     pybind11 bindings
  setup.py                build extension cgfd2d_cuda (g++ + nvcc)
  tests/                  unit tests + comparison scripts
  benchmark/
    cases/b01..b09/       GPU-compatible configs (same physical cases)
    assets/               source/station/media inputs
    README.md             benchmark instructions and results
    COMPARISON.md         script-generated accuracy report vs GPU baseline
    output/               generated run outputs (gitignored)
  example/grid_import/    imported topographic grid for b03/b04/b09
  README.md
  REFACTOR_PLAN.md
```

## 5. Build

- `setup.py` builds `cgfd2d_cuda` with pybind11; C++ sources compiled with
  `g++ -O3 -std=c++17 -fPIC`, `.cu` sources compiled with
  `nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler -fPIC` and linked against
  CUDA runtime (`cudart`) and host objects.
- Environment used: Python 3.11, pybind11, numpy, netCDF4; CUDA 11.8;
  NVIDIA A40 (SM 8.6).
- Build command:
  `python setup.py build_ext --inplace` (with CUDA include/lib paths
  discovered from `CUDAHOME`, default `/usr/local/cuda-11.8`).

## 6. Verification Plan

All runs are serial and one at a time.

1. Unit tests:
   - config parsing (including GPU 1-based receiver/snapshot conversion);
   - media/source/SAC/NetCDF I/O round trips;
   - small-grid solver smoke tests for the four media types;
   - import/coordinate/metric layout compatibility.
2. Benchmark b01-b09:
   - run each config into `benchmark/output/<case>` via
     `python -m cgfd2d benchmark/cases/<case>/config.json`;
   - compare against
     `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/<case>`
     using `tests/compare_baselines.py` with unified metrics and thresholds
     target `5e-5`, limit `1e-4`;
   - generate `benchmark/COMPARISON.md` from the script (not handwritten);
   - check structural compatibility (files/variables/attributes/SAC
     headers) and record per-component metrics.
3. If any component exceeds `1e-4`, record case/component/error/cause
   truthfully and do not relax thresholds.
4. Commit and push all work to `origin main` after verification.

## 7. Risks and Mitigations

- **Driver sampling order**: the output convention now samples post-RK /
  post-ABLEXP (CPU convention), so comparison against the old pre-RK GPU
  baseline uses index offset 2 for SAC traces and `+dt` time shift for
  snapshot times; snapshot fields are structurally checked but marked N/A
  because no constant frame offset aligns the saved states. Mitigation:
  keep the update loop and pointer/PML swaps unchanged; unit tests verify
  no `t=0` frame, snapshot time starting at `dt`, and SAC sample count /
  first-step convention; compare all cases with documented alignment.
- **FD coefficients and metric ghost filling**: GPU and CPU original trees
  differ (`c_1..c_5`, mirror symmetry, ricker_deriv expression). Mitigation:
  port the exact GPU host formulas listed above.
- **CUDA device arithmetic/FMA**: using the same nvcc architecture and
  kernel code order keeps arithmetic identical to the original baseline;
  differences if any are reported under the unified criteria.
- **Host/device synchronization**: sampling requires device values after
  each completed time step. Mitigation: blocking D2H copy of `w_end_d`
  after RK stages and ABLEXP damping, before the pointer swap.
- **Large baseline repository**: task-2 GPU baseline (229 MB) is referenced
  externally by the comparison script; task-3 repo stores configs/scripts
  and generated report, not a duplicate of the raw baseline.

## 8. Implementation Log

- 2026-12-21: Inspected original GPU solver (`gpu-CGFD2D-elastic`) and CPU
  refactor (`cgfd2d-cpu`); identified GPU-vs-CPU host differences (FD
  coefficients, metric symmetry, ricker_deriv expression, config 1-based
  indices, pre-RK sampling driver) and finalized this plan.
- 2026-12-21: Implemented `cgfd2d` Python package and `cgfd2d_cuda`
  pybind11/CUDA extension. Host classes were ported from `cgfd2d-cpu` with
  GPU-specific patches (DRP coefficients `c_1..c_5`, mirror symmetry for
  calculated metric ghosts, CUDA `fun_ricker_deriv` expression). Original
  CUDA kernels for elastic iso/VTI/aniso and acoustic iso, device math,
  allocation helpers, wavefield update kernels and ABLEXP damping kernel
  were ported into `src_cuda/cuda/`. A new device driver
  `src_cuda/solver_cuda.cu` reproduces the original driver loop.
- 2026-12-21: Ran b01-b09 serially with the refactored solver (about 2.7 s
  per 801x401 case on A40) and generated `benchmark/COMPARISON.md` with
  `tests/compare_baselines.py`. All 9 cases PASS structural checks and all
  components are within target `<= 5e-5`; worst values are
  `max_abs/max|ref| = 3.588474e-05` (b01/b07/b08 receiver-line Txz) and
  `rel_L2 = 1.767434e-05` (b06 receiver-line Txz). Coordinates, metric,
  media and snapshot time match the GPU baseline bitwise (0.0 error).
- 2026-12-21: Added GPU-specific smoke tests for acoustic iso, elastic VTI,
  elastic anisotropic, ABLEXP acoustic and the GPU pre-RK sampling/snapshot
  timing convention; all 36 unit tests pass serially.

## 9. Phase-2 Media Accuracy Verification (acoustic_iso, elastic_vti, elastic_aniso)

After the user confirmed task-3 alignment semantics (keep the original CUDA
pre-RK sampling order and snapshot time shift unchanged; FP32 target 5e-5,
upper limit 1e-4), the remaining media types were verified against reference
cases generated with the unmodified original CUDA solver in
`/data/lihl/code/gpu-CGFD2D-elastic`.

### Reference generation

- Generator: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/generate_phase2_cases.py`
  writes the same 93 physical configs into both repositories' `benchmark/cases/`.
- Reference runner (serial):
  `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/run_phase2_gpu_baselines.py`
  runs `./main` (original CUDA source unmodified) for each `p2_*` case into
  `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/<case>/`.
- Refactored runner (serial): `benchmark/run_phase2_cases.py` in this
  repository runs `python3 -m cgfd2d` for each `p2_*` case into
  `benchmark/output/<case>/`.
- Manifest with media/input-way/method/boundary/source metadata:
  `benchmark/cases_phase2_manifest.json`.
- Assets (media layer/grid files, imported NetCDF media, phase-2 sources and
  stations): `benchmark/assets/phase2/` copied into both repositories
  (discrete moment/force sources were added for the two-source coverage).

### Coverage (93 cases)

- `acoustic_iso` (22 cases):
  - `code` (4 boundary x analytic/discrete moment combos, plus 2 force-source
    cases), `import` (4 combos), layer `acoustic_isotropic` (`loc`/`har`/`ari`,
    both boundaries, analytic/discrete), grid `acoustic_isotropic`
    (`loc`/`har`/`ari`, both boundaries, analytic/discrete).
- `elastic_vti` (28 cases):
  - `code` (4 combos + 2 force-source), `import` (4 combos), layer and grid
    formats `elastic_vti_prem`/`elastic_vti_thomsen`/`elastic_vti_cij` x
    `loc`/`har`/`ari`; CFSPML and ABLEXP boundaries and analytic/discrete
    sources distributed across the matrix.
- `elastic_aniso` (43 cases):
  - `code` (4 combos + 2 force-source), `import` (4 combos);
  - layer/grid direct anisotropic formats `elastic_aniso_cij`,
    `elastic_tti_thomsen`, `elastic_tti_bond` x `loc`/`har`/`ari`;
  - layer/grid isotropic (`elastic_isotropic`) inputs with
    `loc`/`har`/`ari`/`tti`; layer VTI (`elastic_vti_thomsen`) inputs with
    `loc`/`har`/`ari`/`tti`; grid VTI inputs with `loc`/`har`/`ari`;
  - CFSPML and ABLEXP boundaries and analytic/discrete/force sources.

All cases use dt=0.002 s, 100 steps, 61x41 Cartesian grid, top free surface,
5 stations, two receiver lines and a velocity/stress snapshot.

### Results (from script-generated `benchmark/COMPARISON.md`)

All 93 phase-2 cases pass structural checks and all components are within the
target `<= 5e-5`; 0 failed components, no fix rounds needed:

| Medium | Cases | Worst max_abs/max|ref| | Worst rel_L2 | Passed/Failed |
|---|---|---|---|---|
| acoustic_iso | 22 | 4.124528e-06 | 1.650663e-06 | 22/0 |
| elastic_vti | 28 | 6.740574e-06 | 3.859172e-06 | 28/0 |
| elastic_aniso | 43 | 6.277926e-06 | 3.596506e-06 | 43/0 |

Together with phase-1 b01-b09 (9/9 PASS, worst `max_abs/max|ref| =
3.588474e-05`, worst `rel_L2 = 1.767434e-05`), 102/102 cases pass. Coordinate,
metric, media and snapshot `time` variables are bitwise identical (`0.0`) in
all cases; waveform/snapshot residuals arise from host/device float
arithmetic order and remain far below the 5e-5 target.

### Unsupported combinations recorded (not added)

- `elastic_viscoelastic_iso` (Graves Qs/GMB): original CUDA has no
  implemented attenuation kernels; per user instruction not done, rejected
  by the refactored extension.
- Snapshot `save_strain` for non-elastic-isotropic media: original CUDA only
  computes strain for `elastic_iso`; acoustic `Eii` output is an
  unimplemented stub and VTI/aniso snapshot strain is not implemented.
- Direct anisotropic layer/grid inputs with `equivalent_medium_method="tti"`:
  original CUDA code has a TODO no-op.
- `elastic_vti` with `equivalent_medium_method="tti"`: original CUDA
  dispatchers reject it.
- `elastic_aniso` with VTI grid input + `tti`: original CUDA dispatches to
  `parametrization_grid_el_iso_tti` (wrong input type) and the unmodified
  binary segfaults; excluded from baseline cases.
- Binary media input `medium.input_way="binfile"`: present in original CUDA
  media reader but not part of this benchmark scope and not implemented in
  the refactor.

- 2026-12-21 (phase-2 media verification): Generated 93 reference cases with
  the unmodified original CUDA solver (serial), ran the refactored solver on
  the same configs (serial), and regenerated `benchmark/COMPARISON.md`.
  All 102 cases (b01-b09 + 93 media cases) pass structural checks and the
  FP32 target `<= 5e-5`; per-medium worst max_abs/max|ref| values are
  acoustic 4.124528e-06, VTI 6.740574e-06, anisotropic 6.277926e-06. No
  component exceeded 1e-4 and thresholds were not relaxed.


## 10. Output Convention Update (no t=0 output; CPU-consistent save times)

- Requirement: `cgfd2d-cuda` outputs must not contain the `t=0` state.
  The original CUDA solver and saved GPU baselines in
  `/data/lihl/code/gpu-CGFD2D-elastic` were left unchanged.
- Verified CPU convention (`CGFD2D-elastic` C solver and `cgfd2d-cpu`):
  each iteration computes RK stages + ABLEXP and then samples state
  `S_{it+1}`; snapshot time is `t_end = (it+1)*dt + t0` (b01:
  `[0.002, 0.402, 0.802, 1.202, 1.602]` s, 5 frames); SAC files have
  `npts = nt_total = number_of_time_steps + 1` samples (`S1..S_nt_total`),
  `delta=dt`, `b=0`, `e=delta*(npts-1)`.
- Implementation: moved receiver/line/snapshot sampling in
  `src_cuda/solver_cuda.cu` after the RK stages and ABLEXP damping (before
  `w_pre_d`/`w_end_d` swap) and changed snapshot time to `t_end`; all
  kernels and numerical update order remain unchanged. Example b01 snapshot
  time is now `[0.002, 0.402, 0.802, 1.202, 1.602]` s with 5 frames and no
  `time=0` frame; SAC trace has 801 samples.
- Alignment against unchanged GPU baseline (documented in
  `benchmark/COMPARISON.md`):
  - SAC: new sample `k` ↔ baseline sample `k+2` (offset 2); compare the
    common `N-2` overlap (799/801 for phase 1, 99/101 for phase 2);
    baseline first 2 samples (leading `t=0`/zero) and new last 2 samples
    have no counterpart.
  - Snapshot `time`: new time = baseline time + `dt` (baseline shifted by
    `+dt` before comparison).
  - Snapshot field variables: baseline stores pre-RK states
    `[S0, S_{stride-1}, ...]`; new output stores post-step states
    `[S1, S_{stride+1}, ...]`. Since stride > 2, no constant frame offset
    aligns them; fields are structurally checked and marked N/A (not
    relaxed).
- Unit tests: updated `tests/test_post.py` (gather snapshot time
  `0.011`) and `tests/test_gpu_media_smoke.py`; added
  `test_no_t0_snapshot_and_snapshot_time` and
  `test_sac_sample_count_and_first_step_start`; all 37 tests pass serially.
- All 102 cases rerun serially with the updated build:
  - Phase 1 b01-b09: 9/9 PASS; worst
    `max_abs/max|ref| = 3.588474e-05`, worst `rel_L2 = 1.767434e-05`.
  - Phase 2 p2_*: 93/93 PASS; acoustic (22) worst
    `4.124528e-06` / `1.650663e-06`; VTI (28) worst
    `6.740574e-06` / `3.859172e-06`; anisotropic (43) worst
    `6.277926e-06` / `3.596506e-06`.
  - 102/102 cases PASS for all aligned/comparable components; 0 failed
    components; snapshot field variables listed as N/A as described above.
