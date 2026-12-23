# cgfd2d-cuda

`cgfd2d-cuda` is a GPU simulator for 2D elastic/acoustic wave propagation on
Cartesian or curvilinear finite-difference grids. Its overall structure
matches `cgfd2d-cpu`: a Python package (`cgfd2d`) handles the configuration,
CLI, I/O, all one-time preprocessing, the time-step loop, and
post-processing, while a pybind11 CUDA/C++17 extension (`cgfd2d._cuda`)
provides the per-step CUDA operators and the one-time pointwise medium
evaluation. Inter-process halo exchange uses CUDA-aware MPI in C++ with the
same partition rule and RK-stage exchange order as the CPU package. Serial
runs never initialize MPI.

## Features

- First-order velocity-stress formulation using a DRP/MacCormack 4-stage RK
  scheme on curvilinear grids, executed on CUDA devices.
- Cartesian and imported curvilinear grids; metric calculation or import.
- Boundaries: CFSPML, ABLEXP, and free surface (`free: "timg"` on the top
  boundary).
- Media types:
  - `acoustic_iso`
  - `elastic_iso`
  - `elastic_vti`
  - `elastic_aniso` (including TTI Bond rotation)
- Media input methods: `code`, `import` (NetCDF on the computation grid),
  and `grid` (`.md2grd` layered regular-grid table). Layered `.md2lay` files
  are converted to `.md2grd` offline with `cgfd2d.prepare_medium`.
- Grid-media equivalent methods: `loc`, `har`, and `ari`; the `tti`
  equivalent method is not present.
- Sources: analytic wavelets (Ricker, Ricker derivative, Gaussian, Gaussian
  derivative) and discrete source-time functions, with force and moment
  mechanisms. Source and station inputs use the JSON formats of
  `cgfd2d-cpu`.
- Outputs: NetCDF coordinates, metric, media, snapshots, station traces, and
  receiver-line traces, written incrementally during time stepping in the
  same format as `cgfd2d-cpu`.
- Optional 2D MPI execution over an x/z process grid, with halo slabs
  exchanged directly between GPUs by CUDA-aware MPI; output files match the
  serial format.
- Post-processing helpers in `cgfd2d.post` for gathering and plotting grids,
  media, metrics, snapshots, and seismograms.

Not supported by this GPU implementation:

- `elastic_viscoelastic_iso` (Graves Qs and GMB attenuation): no
  viscoelastic CUDA kernels are implemented. Such configurations fail early
  with an explicit error message.
- The `tti` equivalent-medium method; three benchmark cases that used it are
  skipped by the benchmark runner.
- Snapshot `save_strain` for VTI/anisotropic media and acoustic `Eii`
  snapshot strain.

## Requirements and installation

- Python >= 3.8 with `torch`, `netCDF4`, `pybind11`, and (for tests)
  `numpy`; `matplotlib` and `Pillow` for plotting.
- CUDA toolkit 11.8 and a supported GPU architecture (default `sm_86`).
- For MPI runs: a CUDA-aware OpenMPI installation (tested with
  `/data/apps/openmpi/4.1.5-cuda-aware`) and the Python package `mpi4py`
  for output gathering and preprocessing reductions. The C++ extension
  links `libmpi` and passes device pointers directly to MPI; serial
  configurations have `parallel.process_grid = [1, 1]` and never call
  `MPI_Init`.

Build the extension in place from the repository root:

```bash
python3 setup.py build_ext --inplace
```

Environment variables can override the defaults:

| Variable | Default | Meaning |
|---|---|---|
| `CUDAHOME` | `/usr/local/cuda-11.8` | CUDA toolkit root |
| `SMCODE` | `sm_86` | CUDA architecture passed to `nvcc` |
| `MPI_HOME` | `/data/apps/openmpi/4.1.5-cuda-aware` | MPI include/library root |

The host C++ code is compiled with `-std=c++17 -O3`; CUDA kernels are
compiled with `-O3`.

## Architecture: Python, CUDA, and C++ MPI

The division follows `cgfd2d-cpu`: control flow and all one-time setup live
in Python; only operations paid every RK stage/time step or at every grid
point are compiled. The split is:

| Component | Language | Location | Why |
|---|---|---|---|
| Configuration, CLI, progress, chunked NetCDF writers, post-processing | Python | `cgfd2d/config`, `__main__.py`, `solver/outputs.py`, `post/` | Control/I/O logic, low cost |
| Grid/metric generation and import, coordinate export | Python (torch FP32) | `grid.py` | One-time setup |
| Station/source localization, depth conversion, FD tables, source wavelets and injection coefficients | Python (torch FP32/NumPy-compatible scalar FP32) | `locate.py`, `fd.py`, `source.py` | One-time setup; keeps FP32 results identical to the reference |
| Source/station JSON, `.md2grd` text reading and validation | Python | `io/source.py`, `io/station.py`, `io/media.py` | One-time file parsing |
| Imported medium NetCDF reading (local slice + ghost symmetry) | Python (`netCDF4`, torch) | `io/netcdf.py` | One-time I/O |
| Boundary coefficients (CFSPML profiles, ABLEXP masks, free-surface conversion matrices) | Python (torch/scalar FP32; MPI geometry reductions) | `boundary.py` | One-time setup |
| GMB viscoelastic coefficient preparation | Python | `gmb.py` | Present for format compatibility; GPU solver rejects viscoelastic runs |
| Time-step/RK-stage/chunk orchestration | Python | `solver/runner.py` (`run_rk_stage`, `run_time_step`, `run_simulation`) | Keeps the control flow in Python, same structure as CPU |
| MPI halo transport (`MPI_Irecv`/`MPI_Isend` on device buffers) | C++ / CUDA-aware MPI | `src_cuda/solver_cuda.cu` | Device-to-device halo exchange without host staging; see below |
| Medium container and per-point evaluation (`loc`/`har`/`ari`, formula media, Thomsen/Bond stiffness conversion) | C++/CUDA | `src_cuda/host/medium.cpp`, `src_cuda/host/media_dispatch.cpp`, bindings | Evaluated at every grid point |
| Spatial stencils, free surface, CFSPML kernels, ABLEXP damping, source injection, RK updates, sampling | CUDA | `src_cuda/cuda/*.cu`, `src_cuda/solver_cuda.cu` | Called every RK stage/time step |
| Halo slab pack/unpack and sample gathering | CUDA | `src_cuda/cuda/kernels_extra.cu` | Small kernels that read/write the persistent device wavefield |

Prepared grid/metric/source inputs are assembled in Python
(`cgfd2d/solver/inputs.py`) and passed to the extension once. Python builds
boundary coefficient arrays in `boundary.py`; the extension stores them in
its persistent `Simulation`/`Boundary` state. The `Simulation` object owns
the GPU wavefields and exposes:

- `metadata()`, `halo_plan()`
- non-looping operators `.onestage(it, istage)`,
  `.rk_combine(coef_a, coef_b, stage_kind)`, `.apply_ablexp()`,
  `.zero_edge()`, `.rotate_levels()`, `.sample_step(it)`,
  `.finish_chunk()`
- halo helpers `.halo_begin()`, `.halo_send(stage_kind)`, and
  `.halo_finish(stage_kind)`
- `_debug_wavefield(...)` for tests

`build_medium(inputs, params)` performs the expensive pointwise medium
evaluation and stiffness conversion on the GPU. `Simulation(inputs, medium,
params)` sets up the GPU problem once; Python's `solver/runner.py` performs
every stage and time step by calling the operators above, exactly as it does
for `_core` in `cgfd2d-cpu`.

Sampling in `sample_step` gathers only station corners and receiver-line
points into a compact device buffer on ordinary steps, then copies that small
buffer to host. A full wavefield copy is made only on steps where a snapshot
frame is actually due.

### Why halo communication is in C++

The process partition (`parallel.py`), process grid, and RK-stage timing are
the same as in the CPU package. On the GPU, the wavefield lives persistently
in device memory, so the periodic halo exchange moves slabs between device
buffers:

- `solver/distributed.py:HaloExchange` is a thin Python wrapper that calls
  `sim.halo_begin`, `sim.halo_send`, and `sim.halo_finish`; the partition and
  claim rules, metadata reductions, and output gathering remain in Python.
- The C++/CUDA layer knows the local block layout and owns the wavefield
  pointers, so pack/unpack kernels and `MPI_Irecv`/`MPI_Isend` operate on
  device buffers directly. This avoids staging each halo slab through host
  memory and keeps CUDA-aware MPI transfers asynchronous; doing the same
  through Python would require exporting wavefield pointers and synchronizing
  intermediate buffers at every stage.
- The exchange order matches the CPU package: for each RK stage, receive
  requests are posted before the stage update, followed by the x-face
  exchange and then the z-face exchange. The z phase includes the updated x
  ghost columns, which populates the corner ghost cells needed by bilinear
  station interpolation. Requests are nonblocking: x-face receives are
  posted before the stage update so transfers can overlap local computation,
  and sends use `MPI_Isend` on the device halo buffers.
- Device selection follows the process rank for any run launched by `mpirun`
  (`cudaSetDevice(rank)` when the rank is a valid visible device index).
  `MPI_Init_thread` is called by the extension if MPI was not already
  initialized. A run without `mpirun` never initializes MPI or calls
  `cudaSetDevice`.

## Quick start

A complete runnable example is in `example/elastic_iso_cfspml_code_analytic/`:

```bash
python3 -m cgfd2d example/elastic_iso_cfspml_code_analytic/config.json
python3 example/elastic_iso_cfspml_code_analytic/plot.py
```

The example writes output to `example/elastic_iso_cfspml_code_analytic/output/`
and creates `figure.png`. See `example/README.md` and
[`docs/configuration.md`](docs/configuration.md) for the configuration schema,
media input methods, boundary options, and source/station formats.

CLI usage:

```bash
python3 -m cgfd2d <config.json> [--verbose LEVEL]
```

`--verbose LEVEL` controls progress output; the default is `1`. Errors return
a non-zero exit status with a message on stderr.

## Configuration and input/output

The JSON configuration schema, input formats, and output conventions are the
same as `cgfd2d-cpu`; see [`docs/configuration.md`](docs/configuration.md)
and [`docs/numerical_methods.md`](docs/numerical_methods.md).

- Mediums: `acoustic_iso`, `elastic_iso`, `elastic_vti`, `elastic_aniso`;
  input via `code`, `import`, or `grid`.
- Boundaries: `cfspml`, `ablexp`, and `free` on the top side.
- Sources and stations use JSON files; station traces and receiver-line
  traces are NetCDF files (`<event>.stations.nc`, `<event>.<line>.nc`); no
  SAC output is produced.
- Each run writes `coord_px0_pz0.nc`, `metric_px0_pz0.nc`, and
  `media_px0_pz0.nc` when the corresponding export flags are enabled, plus
  snapshot files `<snapshot.name>.nc`.
- Output timing follows the CPU package: the solver samples after each RK
  step and boundary damping, so no `t=0` frame is written and the first sample
  time is `t0 + dt` (snapshots) or `t0 + dt` (station/line traces).

## MPI parallel runs

Example command (OpenMPI 4.1.5 CUDA-aware):

```bash
mpirun -np 4 python3 -m cgfd2d config.json
```

The process split is configured in JSON with
`parallel.process_grid = [npx, npz]` (for example `[2, 2]` for four
processes); its product must equal the MPI process count. The partition
rule, local block sizing, 3-cell ghost layers, source/station ownership, and
x-then-z RK-stage exchange order match `cgfd2d-cpu`. Each process uses the
GPU whose index equals its rank. Multi-process timings have not been measured
on this machine with the CUDA-aware MPI path yet; the performance numbers
below are for a single GPU.

## Performance

The large benchmark case
`benchmark/cases_large/large_cart_5000x3000/config.json` uses a 5000 x 3000
Cartesian grid (origin `[0, -29990]`, spacing 10 m, `dt = 0.002 s`,
5001 steps, CFSPML sides with a free top surface, one source, five stations,
two receiver lines, and one velocity snapshot). It has no reference output
and is used only for single-GPU timing and GPU memory measurements.

Measured on the available A40 GPU (`CUDA_VISIBLE_DEVICES=3`, single process):

| Version | Wall time (s) | Solve time (s) | Peak GPU memory (MiB) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| This version (Python loop, `cgfd2d-cuda`) | 121.390 | 114.134 | 1934 | 2591.3 |
| Standalone C++ program (`gpu-CGFD2D-elastic`) | 119.355 | 116.000 | 1934 | 1855.0 |

The large-case output was also compared numerically against the standalone
C++ program's output with the same FP32 criteria as the 102-case benchmark:
overall PASS, worst `max_abs/max|ref| = 2.455974e-05`, worst `rel_L2 =
7.044458e-06` (station/line traces aligned by offset 2; snapshot field
variables are structurally checked and N/A because the reference saves
pre-step frames while this version saves post-step frames). The standalone
program cannot run the CPU JSON configuration directly, so the reference run
was produced with an equivalent input converted for that program and its
output was compared with `tests/compare_baselines.py`.

Whole-case serial wall times on the same A40 GPU:

| Case | Standalone C++ program (s) | This version (s) |
|---|---:|---:|
| `b01_cart_cfspml_analytic_code` | 2.58 | 3.50 |
| `p2_aniso_code_loc_cfspml_analytic` | 0.47 | 2.33 |

For `p2_aniso_code_loc_cfspml_analytic`, preprocessing takes 0.56 s in this
version and the solver time loop takes about 0.08 s. The slowdown on small
cases therefore comes mainly from Python startup (including the torch import)
and preprocessing rather than from the Python time loop.

For the small 61 x 41 acoustic step-1 timing case (101 steps), driving
`onestage` and `rk_combine` from Python added about 7-15 us per time step
(about 0.7-1.5 ms over the case, or 1-2 us per Python operator call) compared
with the C++ time loop. The steady-state repeat difference was 0.75 ms over
101 steps (7.4 us/step).

## Tests and validation

Run the unit tests serially:

```bash
MPLBACKEND=Agg python3 -m unittest discover -s tests -p 'test_*.py' -v
```

The suite has 91 tests (1 skipped: the MPI corner test is enabled only with
`CGFD2D_RUN_MPI_TESTS=1`) covering configuration, grid/metric localization,
CSR/stencil operators, the Python time loop, Python preprocessing, media
evaluation, output contracts, and post-processing.

The gated MPI corner regression test uses `parallel.process_grid = [3, 2]`
and starts `mpirun -np 6` internally, so it requires 6 MPI processes and is
intended for a six-rank run rather than a single-process launch.

### Comparison with reference outputs

The 102 benchmark configurations in `benchmark/cases/` include 99 supported
cases with saved reference outputs for the bitwise comparison. Three cases
use the unsupported `tti` equivalent-medium method and are skipped:

- `p2_aniso_grid_iso_tti_ablexp_analytic`
- `p2_aniso_layer_iso_tti_ablexp_analytic`
- `p2_aniso_layer_vti_tti_ablexp_analytic`

The 99 supported serial outputs are bitwise identical to the saved reference
outputs (all static files, snapshots, station traces, and receiver line
traces):

```text
baseline_cases=102 compared=99 bitwise_ok=99 failed=3
```

### Comparison with the GPU reference baseline

Run all supported cases serially and compare against the precomputed
`gpu-CGFD2D-elastic/benchmark/gpu_baseline` references:

```bash
python3 benchmark/run_all_cases.py
python3 tests/compare_baselines.py --all --allow-missing \
    --ref-root /data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline \
    --new-root benchmark/output --report benchmark/COMPARISON.md
```

All 99 supported cases pass with FP32 target `5e-5` and upper limit `1e-4`.
The worst compared errors are `max_abs/max|ref| = 3.588474e-05` and
`rel_L2 = 1.767434e-05` (elastic isotropic b01/b02/b07/b08); by medium:

| Medium | Cases | Worst max_abs/max|ref| | Worst rel_L2 | Failed |
|---|---:|---:|---:|---:|
| acoustic_iso | 22 | 4.124528e-06 | 1.650663e-06 | 0 |
| elastic_vti | 28 | 6.740574e-06 | 3.859172e-06 | 0 |
| elastic_aniso | 40 | 6.277926e-06 | 2.859005e-06 | 0 |

The comparison aligns candidate trace sample `k` with reference sample
`k + 2`, aligns snapshot `time` by `+dt`, and treats snapshot field
variables as structural/N/A (pre-step vs post-step sampling; stride makes
fields not index-alignable). Full per-case results are in
`benchmark/COMPARISON.md`.

### Comparison with the CPU package

Sixty-three of the 67 CPU benchmark configurations have compatible media and
were run with this GPU package; the remaining four
(`p2_visco_gmb_ablexp`, `p2_visco_gmb_code`, `p2_visco_gmb_import`,
`p2_visco_graves_code`) are viscoelastic and are rejected because no
viscoelastic kernels are implemented. Errors against the CPU package outputs
are recorded for information only (no pass threshold) in
`benchmark/CPU_COMPARISON.md`: across the 63 cases the worst per-variable
`max_abs/max|ref|` is `3.307090e-01` and worst `rel_L2` is `2.791500e-01`,
both on the nearly zero `Txz` component of the vertical receiver line in
`p2_vti_code` / `p2_aniso_code`; absolute errors remain small.

## Repository layout

```text
cgfd2d/                 Python package
  config/               configuration schema and validation
  grid.py, locate.py    grid/metric setup and coordinate localization
  source.py, boundary.py, gmb.py
  io/                   JSON, .md2grd, and NetCDF I/O
  solver/               preprocessing, Python time loop, distributed helpers, writers
  parallel.py           MPI process partition rules
  post/                 gather/plot helpers
  prepare_medium.py     standalone .md2lay/.bin -> .md2grd converter
  prepare_physical_coordinates.py
src_cuda/
  include/              extension/declaration headers
  host/                 C++ medium/grid/boundary helpers used by the extension
  bindings/             pybind11 tensor and parameter converters
  cuda/                 CUDA kernels and device headers
  solver_cuda.cu        persistent GPU Simulation object, operators, C++ MPI halo exchange
  pybind_module.cpp     `cgfd2d._cuda` pybind11 module
tests/                  unit tests and baseline comparison tool
benchmark/              cases, assets, comparison reports
docs/                   configuration and numerical method references
example/                single runnable example
```
