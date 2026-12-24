# cgfd2d-cuda

`cgfd2d-cuda` is a GPU simulator for 2D elastic/acoustic wave propagation on
Cartesian or curvilinear finite-difference grids. Its overall structure
matches `cgfd2d-cpu`.  The repository is organized in three stages:
`preprocess/` for preparation tools and simulation inputs, `cgfd2d/` for the
simulation runtime, and `post/` for post-processing and plotting.  A Python
package (`cgfd2d`) handles the configuration, CLI, I/O, all one-time
preprocessing, the time-step loop, and output writing, while a pybind11
CUDA/C++17 extension (`cgfd2d._cuda`) provides the per-step CUDA operators.
All grid, metric, boundary, and medium preparation (including grid and layer
`loc`/`har`/`ari` equivalent-media evaluation) runs in Python with CPU
PyTorch; persistent GPU buffers are owned by PyTorch CUDA tensors.  Inter-process
halo exchange uses CUDA-aware MPI in C++ with the same partition rule and
RK-stage exchange order as the CPU package. Serial runs never initialize MPI.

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
  `grid` (`.md2grd` layered regular-grid table), and `layer` (`.md2lay`
  layer/interface description evaluated directly).
- Grid- and layer-media equivalent methods: `loc`, `har`, and `ari`; the
  `tti` equivalent method is not present.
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
- Post-processing helpers in the top-level `post/` package for gathering and
  plotting grids, media, metrics, snapshots, and seismograms.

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

Environment variables can override the auto-detected toolchain paths:

| Variable | Detection order / default | Meaning |
|---|---|---|
| `CUDAHOME` | `CUDAHOME`, `/usr/local/cuda`, `/usr/local/cuda-12*`, `/usr/local/cuda-*`, then prefix derived from `which nvcc` | CUDA toolkit root (`bin/nvcc`) |
| `MPI_HOME` | `MPI_HOME`, `/opt/hpcx/ompi`, `/usr/lib/x86_64-linux-gnu/openmpi`, `/data/apps/openmpi/4.1.5-cuda-aware`, then prefix derived from `mpirun`/`mpicc` | MPI include/library root (`include/mpi.h`) |
| `SMCODE` | `sm_86` | CUDA architecture passed to `nvcc` |
| `CGFD2D_NVCC_EXTRA` | empty | Extra options appended to every `nvcc` command |
| `CGFD2D_LOWMEM` | off | Set to `fp16` to store wavefield, metric, and medium arrays in scaled FP16 (FP32 arithmetic and FP32 outputs) |
| `CGFD2D_FUSED_RK` | `1` | Set to `0` to select the PyTorch RK control path |

Set `CUDAHOME` and `MPI_HOME` explicitly when the toolchains are installed
in non-standard locations.  The host C++ code is compiled with
`-std=c++17 -O3`; CUDA kernels are compiled with `-O3` in parallel.

> Branch note: commit `63853ef` removed the legacy device descriptor
> structs and converter layer.  Any branch developed against the old
> structures must be rebased onto current `main` (or adopt the remote
> version) before merging.

## Architecture: Python, CUDA, and C++ MPI

The division follows `cgfd2d-cpu`: control flow and all one-time setup live
in Python; only operations paid every RK stage/time step or at every grid
point are compiled. The split is:

| Component | Language | Location | Why |
|---|---|---|---|
| Configuration, CLI, progress, chunked NetCDF writers | Python | `cgfd2d/config`, `__main__.py`, `solver/outputs.py` | Control/I/O logic, low cost |
| Preprocessing tools and simulation inputs | Python | `preprocess/` | Medium/coordinate preparation outside the simulation runtime |
| Post-processing and plotting | Python | `post/` | Reads saved NetCDF outputs |
| Grid/metric generation and import, coordinate export | Python (torch FP32) | `grid.py` | One-time setup |
| Station/source localization, depth conversion, FD tables, source wavelets and injection coefficients | Python (torch FP32/NumPy-compatible scalar FP32) | `locate.py`, `fd.py`, `source.py` | One-time setup; keeps FP32 results identical to the reference |
| Source/station JSON, `.md2grd`/`.md2lay` text reading and validation | Python | `io/source.py`, `io/station.py`, `io/media.py` | One-time file parsing |
| Imported medium NetCDF reading (local slice + ghost symmetry) | Python (`netCDF4`, torch) | `io/netcdf.py` | One-time I/O |
| Boundary coefficients (CFSPML profiles, ABLEXP masks, free-surface conversion matrices) | Python (torch/scalar FP32; MPI geometry reductions) | `boundary.py` | One-time setup |
| Time-step/RK-stage/chunk orchestration | Python | `solver/runner.py` (`run_rk_stage`, `run_time_step`, `run_simulation`) | Keeps the control flow in Python, same structure as CPU |
| MPI halo transport (`MPI_Irecv`/`MPI_Isend` on device buffers) | C++ / CUDA-aware MPI | `src_cuda/solver_cuda.cu` | Device-to-device halo exchange without host staging; see below |
| Grid-medium equivalent processing (`loc`/`har`/`ari`, Thomsen/Bond/CIJ stiffness conversion) | Python (CPU torch) | `cgfd2d/medium_grid.py` | One-time CPU setup, vectorized on CPU; final components uploaded once |
| Layer-medium equivalent processing (`loc`/`har`/`ari`, interface interpolation and gradients, 81-point submesh averaging) | Python (CPU torch) | `cgfd2d/medium_layer.py` | One-time CPU setup; direct `.md2lay` input; final components uploaded once |
| Medium container, `code`/`import` construction, export, `rho_to_slow`, dtmax estimate | Python (CPU torch) | `cgfd2d/medium.py` | CPU torch tensors; final components uploaded once to GPU |
| Inner stencil, free surface, CFSPML, source injection, fused RK combine, sampling/snapshot kernels | CUDA | `src_cuda/cuda/*.cu`, `src_cuda/solver_cuda.cu` | Called every RK stage/time step |
| RK combine/ABLEXP/level rotation | Python (PyTorch) | `solver/state.py` (`WaveLevels`) | Operations over unified `(4, layer_len)` state; fused RK path is the default and the torch path remains available as a control |
| Setup parameter packing | Python | `solver/device.py` (`simulation_setup`) | Converts grid/boundary/source/output metadata and tensor addresses into flat integer, double, address, and name vectors |
| MPI halo pack/unpack | CUDA | `src_cuda/cuda/halo_exchange.cu` | Read/write persistent device wavefield ghost slabs |
| Persistent GPU input buffer ownership | Python (PyTorch CUDA tensors) | `solver/device.py` | One torch allocation per array; the extension receives raw device pointers once |
| Sampling/snapshot chunk staging buffers | CUDA | `src_cuda/solver_cuda.cu` | Accumulate per chunk on device and copy back once per chunk |

Prepared grid/metric/source inputs are assembled in Python
(`cgfd2d/solver/inputs.py`) and passed to the extension once. Python builds
boundary coefficient arrays in `boundary.py`. All persistent GPU arrays,
including sampling accumulation/weight tensors of shape
`[chunk_steps, points, ncmp]` / `[points, ncmp, 4]`, halo buffers, and
snapshot staging tensors laid out by frame, are allocated as contiguous
`torch.Tensor` objects on the CUDA device in `cgfd2d/solver/device.py`.
`simulation_setup` flattens all metadata and device tensor addresses into
primitive integer, double, address, and name vectors; the extension receives
only those vectors, and every kernel is launched with raw tensor pointers and
scalar integers. Python keeps the tensors alive for the lifetime of the
`Simulation` object. Grid generation and metric calculation, medium
generation/import, and the grid and layer medium `loc`/`har`/`ari`/stiffness
conversion (`cgfd2d/medium_grid.py`, `cgfd2d/medium_layer.py`) all run on the
CPU; only the metric coefficients and final medium component arrays are
uploaded once as read-only inputs to the CUDA stencil kernels.
Finite-difference coefficients are fixed compile-time values stored in CUDA
`__constant__` memory (`src_cuda/cuda/fd_const.cuh`), selected by
per-`(pair, stage)` offsets in the stencil kernels; index, shift, and length
tables are uploaded once at setup, with no per-stage host-to-device copies.
The `Simulation` object exposes:

- `metadata()`, `halo_plan()`
- `.onestage(it, istage, coef_a, coef_b, stage_kind)` (the fused RK path
  updates `end` and, on stage 0, `tmp` inside the right-hand-side kernels),
  `.set_levels(pre, tmp, rhs, end)`, `.sample_step(it)`, `.finish_chunk()`
- halo helpers `.halo_begin()`, `.halo_send(stage_kind)`, and
  `.halo_finish(stage_kind)`
The fused RK combine path and the torch RK path are selected once when the
`Simulation` is created (`CGFD2D_FUSED_RK=0` selects the torch control);
whether the fused path is kept as the default is pending a user decision.

`build_medium(inputs, params)` evaluates the medium and converts stiffness
components in Python on CPU torch and returns a CPU-backed `Medium` object.
The normal Python entry point uploads those components and allocates the
persistent CUDA tensors with
`allocate_device_buffers(inputs, medium, params)` and calls
`Simulation(inputs, medium, params, device_buffers)`; the device buffer
dictionary is required and must be allocated and kept alive by Python. The
extension calls `simulation_setup` once to obtain flat primitive vectors and
raw addresses. Python's
`solver/runner.py` performs every stage and time step by calling the
operators above, exactly as it does for `_core` in `cgfd2d-cpu`.

Sampling and snapshots run on the device. `sample_step` launches a compact
accumulation kernel into a per-chunk device buffer; snapshot triggers launch a
frame kernel that extracts the local block and computes elastic strain on the
device. `finish_chunk` copies the sampling buffer and each active snapshot
staging buffer back once per chunk; there is no per-step host wavefield copy.

### Optional FP16 low-memory storage

`CGFD2D_LOWMEM=fp16` (default off) stores the four wavefield layers (all
active components), the five metric arrays, and the active medium components
as FP16 tensors with per-array power-of-two scales.  Kernels convert on load
with `__half2float(...) * scale`, keep all arithmetic in FP32, and write back
with `__float2half_rn(... * inv_scale)` where the exact power-of-two inverse
is equivalent to division by the scale.  PML auxiliary variables, source
coefficients, PML coefficients, sampling/snapshot staging, and all NetCDF
inputs/outputs remain FP32.  Sampling and snapshot kernels currently read the
FP16 active layer and convert to FP32, adding one FP16 rounding of about
4.9e-4 relative to sampled values (rather than sampling an FP32 layer before
half writeback).  Wave scales are determined statically at startup from the
global source waveform impulses (force sources drive velocity; moment-tensor
sources drive stress) and the medium characteristic impedance, with a wide
FP16 target window (stored peak about 2^8) and rank-0 broadcast in MPI runs.
There is no FP16 pre-scan or in-run rescaling; coefficient and metric scales
use one-time full-array maximum absolute values.  The default path is
bitwise unchanged.

### Why halo communication is in C++

The process partition (`parallel.py`), process grid, and RK-stage timing are
the same as in the CPU package. On the GPU, the wavefield lives persistently
in device memory, so the periodic halo exchange moves slabs between device
buffers:

- `solver/distributed.py:HaloExchange` is a thin Python wrapper that calls
  `sim.halo_begin`, `sim.halo_send`, and `sim.halo_finish`; the partition and
  claim rules, metadata reductions, and output gathering remain in Python.
- The C++/CUDA layer knows the local block layout and holds the wavefield
  pointers into the PyTorch-owned tensors, so pack/unpack kernels and
  CUDA-aware MPI operate on device buffers directly. A dedicated non-blocking
  CUDA stream and events order packing/unpacking with the compute stream, and
  persistent MPI requests are started each stage.
- The exchange order matches the CPU package: for each RK stage, x and z
  receive requests are started before the stage update; x packing/sending
  follows the stage compute event, then x unpacking feeds the z pack so the
  updated x ghost columns populate the corner ghost cells needed by bilinear
  station interpolation.
- Device selection follows the process rank for any run launched by `mpirun`:
  `solver/device.py` calls `torch.cuda.set_device(rank)` for the torch
  allocations, and the C++ constructor calls `cudaSetDevice(rank)` for the
  kernel launches and halo pointers. `MPI_Init_thread` is called by the
  extension if MPI was not already initialized (mpi4py normally initializes
  it first). A run without `mpirun` never initializes MPI or changes the
  CUDA device.

## Quick start

A complete runnable example is in `preprocess/config.json`:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_source/gen_source.py
python3 preprocess/prep_station/gen_station.py
python3 -m cgfd2d preprocess/config.json
python3 post/plot_example.py
```

The generators create the example medium/source/station inputs on demand.
The example writes output to `output/` at the repository root (the directory
is selected by `output.directory` in the JSON configuration); the
post-processing script writes `post/example_figure.png`. The layered medium
file `preprocess/prep_medium/basin_el_iso.md2lay` is generated by
`preprocess/prep_medium/gen_eliso_lay.py`; `prep_medium/` also provides all
C-supported media types in both `.md2lay` and `.md2grd` formats. The
curvilinear grid `preprocess/prep_grid/coord_px0_pz0.nc` is generated by
`preprocess/prep_grid/gen_grid.py` from an undulating top surface and bottom
boundary by interpolation. See `preprocess/README.md`
and [`docs/configuration.md`](docs/configuration.md) for the configuration
schema, media input methods, boundary options, and source/station formats.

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
  input via `code`, `import`, `grid`, or `layer`.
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

Per-step measurements and kernel profiles are recorded in
[`docs/performance.md`](docs/performance.md). Summary of single-GPU A40
measurements (`CUDA_VISIBLE_DEVICES=3`):

| Measurement | Current result |
|---|---|
| Large 5001-step solve | 90.067 s (18.01 ms/step, 6.00 ms/RK stage); peak host RSS 1458 MiB |
| `b01` (801 steps) solve | 0.724 s |
| `b02` (801 steps) solve | 0.662 s |
| Output agreement | all 96 runnable Cartesian benchmark cases bitwise identical to the reference; unit tests 101 passed, 1 MPI-corner skipped |

The large-case output was also compared numerically against the standalone
C++ program's output with the same FP32 criteria as the 102-case benchmark:
overall PASS, worst `max_abs/max|ref| = 2.455974e-05`, worst `rel_L2 =
7.044458e-06` (station/line traces aligned by offset 2; snapshot field
variables are structurally checked and N/A because the reference saves
pre-step frames while this version saves post-step frames).

Whole-case serial wall times on the same A40 GPU:

| Case | Standalone C++ program (s) | This version (s) |
|---|---:|---:|
| `b01_cart_cfspml_analytic_code` | 2.58 | 3.60 |
| `p2_aniso_code_loc_cfspml_analytic` | 0.47 | 2.49 |

For `p2_aniso_code_loc_cfspml_analytic`, preprocessing takes 0.60 s in this
version and the solver time loop takes about 0.05 s. The slowdown on small
cases therefore comes mainly from Python startup (including the torch import)
and preprocessing rather than from the Python time loop. On the large case,
all persistent GPU buffers are PyTorch tensors, finite-difference tables are
uploaded once at setup, and output sampling copies back once per chunk; the
large-case solve time and peak RSS are reported in
[`docs/performance.md`](docs/performance.md).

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

The suite has 103 tests (1 skipped: the MPI corner test is enabled only with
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
  source.py, boundary.py
  io/                   JSON, .md2grd/.md2lay, and NetCDF I/O
  solver/               setup, Python time loop, device buffer owner, distributed helpers, writers
  medium.py             CPU torch medium container, code/import media, export, dtmax
  medium_grid.py        CPU torch grid-medium loc/har/ari and stiffness conversion
  medium_layer.py       CPU torch layer-medium loc/har/ari
  parallel.py           MPI process partition rules
src_cuda/
  include/              extension/declaration headers
  host/                 C++ grid/boundary metadata and input conversion helpers
  bindings/             pybind11 tensor and parameter converters
  cuda/                 CUDA kernels and device headers
  solver_cuda.cu        persistent GPU Simulation object, operators, C++ MPI halo exchange
  pybind_module.cpp     `cgfd2d._cuda` pybind11 module
preprocess/             example inputs and preparation tools
  config.json, source.json, station.json  runnable example inputs
  prep_grid/            simple top/bottom interpolation grid generator
  prep_medium/          C-compatible .md2lay/.md2grd I/O and generators
  prep_source/          source JSON generator
  prep_station/         station JSON generator
  prepare_physical_coordinates.py
post/                   gather/plot helpers and example plotting script
tests/                  unit tests and baseline comparison tool
benchmark/              cases, assets, comparison reports
docs/                   configuration and numerical method references
```
