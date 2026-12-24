# cgfd2d-cuda

`cgfd2d-cuda` is a GPU simulator for 2D elastic and acoustic wave propagation
on Cartesian or curvilinear finite-difference grids.  It mirrors the overall
structure of `cgfd2d-cpu`:

- `preprocess/`: example inputs and preparation tools (grids, media,
  sources, stations);
- `cgfd2d/`: Python simulation runtime (configuration, CLI, preprocessing,
  time-step orchestration, output writing, MPI helpers);
- `post/`: post-processing and plotting helpers for NetCDF outputs;
- `src_cuda/`: pybind11 CUDA/C++17 extension (`cgfd2d._cuda`) implementing
  the GPU operators.

All one-time preprocessing (grid/metric generation or import, boundary and
medium preparation, source/station localization, finite-difference tables)
runs in Python with CPU PyTorch/NumPy.  Persistent GPU arrays are owned by
PyTorch CUDA tensors, and the extension receives device pointers once per
simulation.  Serial runs never initialize MPI; multi-GPU runs use
CUDA-aware MPI for device-to-device halo exchange.

## Features

- First-order velocity-stress formulation using a DRP/MacCormack 4-stage
  Runge-Kutta scheme on Cartesian or curvilinear grids.
- Cartesian grids (`grid.type: "cartesian"`) and imported curvilinear grids
  (`grid.type: "import"`), with metric calculation or import.  Cartesian
  grids use the same generic curvilinear solver path after coordinate and
  metric generation.
- Boundaries: CFSPML, ABLEXP, and a free top surface via the traction-image
  method.
- Media types:
  - `acoustic_iso`
  - `elastic_iso`
  - `elastic_vti`
  - `elastic_aniso` (including TTI Bond rotation)
- Media input methods: `code`, `import` (NetCDF on the computation grid),
  `grid` (`.md2grd` layered regular-grid table), and `layer` (`.md2lay`
  layer/interface description evaluated directly).
- Grid and layer equivalent-medium methods: `loc`, `har`, and `ari`.
- Sources: analytic wavelets (Ricker, Ricker derivative, Gaussian, Gaussian
  derivative) and discrete source-time functions, with two mechanisms:
  - `force`: force components `Fx`, `Fz`;
  - `moment`: moment-tensor components `Mxx`, `Mzz`, `Mxz`.
    Isotropic explosion sources are represented as a special case of a
    moment tensor (`Mxx = Mzz`, `Mxz = 0`).
- Outputs: NetCDF coordinates, metric, media, snapshots, station traces, and
  receiver-line traces, written incrementally per output chunk in the same
  formats as `cgfd2d-cpu`.
- Optional 2D MPI execution over an x/z process grid, with halo slabs
  exchanged directly between GPUs by CUDA-aware MPI; output files match the
  serial format.
- Optional FP16 low-memory storage (`CGFD2D_LOWMEM=fp16`) using static
  source/medium-derived scales; see below.
- Post-processing helpers in `post/` for reading and plotting grids, media,
  metrics, snapshots, and seismograms.

Not supported:

- `elastic_viscoelastic_iso` (Graves Qs and GMB attenuation): no
  viscoelastic CUDA kernels are implemented; such configurations fail early
  with an explicit error.
- The `tti` equivalent-medium method; configurations using it are rejected
  with an explicit error.
- Snapshot `save_strain` for VTI/anisotropic media and acoustic `Eii`
  snapshot strain.

## Requirements and installation

- Python >= 3.8 with `torch`, `netCDF4`, `numpy`, and `pybind11`;
  `matplotlib` and `Pillow` for `post/` plotting.
- CUDA toolkit (tested with CUDA 11.8) and a supported GPU architecture;
  default `SMCODE=sm_86`.
- For MPI runs: a CUDA-aware OpenMPI installation (tested with
  `/data/apps/openmpi/4.1.5-cuda-aware`) and Python `mpi4py`.  The C++
  extension links `libmpi` and passes device pointers directly to MPI.
  Serial configurations use `parallel.process_grid = [1, 1]` and never call
  `MPI_Init`.

Build the extension in place from the repository root:

```bash
python3 setup.py build_ext --inplace
```

The host C++ code is compiled with `-std=c++17 -O3`; CUDA kernels are
compiled with `-O3` in parallel.  The package dependencies are also listed
in `pyproject.toml` (`numpy`, `netCDF4`, `torch`, `mpi4py`).

Environment variables:

| Variable | Default / detection | Meaning |
|---|---|---|
| `CUDAHOME` | `CUDAHOME`, `/usr/local/cuda`, `/usr/local/cuda-12*`, `/usr/local/cuda-*`, then prefix derived from `which nvcc` | CUDA toolkit root (`bin/nvcc`) |
| `MPI_HOME` | `MPI_HOME`, `/opt/hpcx/ompi`, `/usr/lib/x86_64-linux-gnu/openmpi`, `/data/apps/openmpi/4.1.5-cuda-aware`, then prefix derived from `mpirun`/`mpicc` | MPI include/library root (`include/mpi.h`) |
| `SMCODE` | `sm_86` | CUDA architecture passed to `nvcc` |
| `CGFD2D_NVCC_EXTRA` | empty | Extra options appended to every `nvcc` command |
| `CGFD2D_LOWMEM` | off | Set to `fp16` to store wavefield, metric, and active medium arrays in scaled FP16 (FP32 arithmetic and FP32 outputs) |
| `CGFD2D_FUSED_RK` | `1` | Set to `0` to use the Python/PyTorch RK combine path instead of the fused CUDA RK path |

## Architecture

The division follows `cgfd2d-cpu`: control flow and one-time setup live in
Python; operations paid every RK stage, time step, or grid point are compiled
for CUDA.

| Component | Language | Location | Role |
|---|---|---|---|
| Configuration, CLI, progress, chunked NetCDF output | Python | `cgfd2d/config`, `__main__.py`, `solver/outputs.py` | Control, validation, and I/O |
| Preprocessing tools and example inputs | Python | `preprocess/` | Grid/media/source/station preparation outside the runtime |
| Post-processing and plotting | Python | `post/` | Reads saved NetCDF outputs |
| Grid and metric generation/import | Python (CPU torch) | `cgfd2d/grid.py`, `solver/setup.py` | One-time setup and coordinate/metric export |
| Boundary coefficients (CFSPML, ABLEXP masks, free-surface matrix) | Python (CPU torch; MPI geometry reductions) | `cgfd2d/boundary.py` | One-time setup |
| Medium containers and grid/layer equivalent processing | Python (CPU torch) | `cgfd2d/medium.py`, `medium_grid.py`, `medium_layer.py` | `code`/`import`/`grid`/`layer` preparation, export, `rho_to_slow`, dt estimate |
| Source/station localization, FD tables, source wavelets | Python (CPU torch/scalars) | `locate.py`, `source.py`, `fd.py`, `io/` | JSON/`.md2grd`/`.md2lay` parsing and setup |
| Time-step / RK-stage / chunk orchestration | Python | `cgfd2d/solver/runner.py` | Calls operators per stage and step, manages output chunks |
| CUDA operators: inner stencil, boundaries/PML, source injection, fused RK combine, sampling/snapshots | CUDA/C++ | `src_cuda/cuda/*.cu`, `src_cuda/solver_cuda.cu` | Per-stage and per-step hot path |
| PyTorch-side RK combine/ABLEXP/level rotation (control path) | Python (PyTorch) | `cgfd2d/solver/state.py` (`WaveLevels`) | Used when `CGFD2D_FUSED_RK=0`; also holds level views |
| Buffer allocation and interface setup | Python (PyTorch CUDA tensors) | `cgfd2d/solver/allocation.py`, `solver/interface.py`, `solver/device.py` | Allocates persistent buffers and packs flat `vi`/`vf`/pointer vectors; `device.py` re-exports the compatibility facade |
| MPI halo pack/unpack | CUDA | `src_cuda/cuda/halo_exchange.cu` | Packs/unpacks ghost slabs between persistent buffers and CUDA-aware MPI buffers |
| MPI halo transport and simulation driver | C++/CUDA-aware MPI | `src_cuda/solver_cuda.cu` | Non-blocking halos, RK dispatch, sampling and chunk assembly |

All persistent GPU arrays are allocated as contiguous `torch.Tensor` objects
in `cgfd2d/solver/allocation.py`, kept alive by Python for the lifetime of
the `Simulation` object.  `solver/interface.py:simulation_setup()` flattens
grid/boundary/source/output metadata and device tensor addresses into flat
integer, double, address, and name vectors; the C++ extension receives only
those vectors and launches kernels with raw tensor pointers.  The extension
and Python exchange an ABI version (`ABI_VERSION = 2`) checked at
construction time.

The `Simulation` extension object exposes:

- `metadata()`, `halo_plan()`;
- `onestage(it, istage, coef_a, coef_b, stage_kind)` (the fused path updates
  RK state inside the RHS kernels);
- `set_levels(pre, tmp, rhs, end, aux_pre=None, aux_tmp=None,
  aux_rhs=None, aux_end=None)`;
- `sample_step(it)`, `finish_chunk()`;
- halo helpers `halo_begin()`, `halo_send(stage_kind)`,
  `halo_finish(stage_kind)`;
- `lowmem()`, `lowmem_rk_combine_tmp(coef_a)`, and module-level
  `all_finite(tensor)` for low-memory finite checks.

Sampling and snapshots run on the device.  `sample_step` accumulates samples
into a per-chunk staging buffer; snapshot triggers extract frames and compute
elastic strain in CUDA.  `finish_chunk` copies the chunk buffers back once
per output chunk, with no per-step host wavefield copy.

### Optional FP16 low-memory storage

`CGFD2D_LOWMEM=fp16` (default off) stores:

- the four wavefield state layers (all active components) as scaled FP16;
- the five metric arrays (`xi_x`, `xi_z`, `zeta_x`, `zeta_z`, `jac`) as
  scaled FP16;
- the active medium components as scaled FP16.

PML auxiliary state (`pml_aux`), source arrays/coefficients, PML/boundary
coefficients, sampling and snapshot staging buffers, and all NetCDF
inputs/outputs remain FP32.  Every kernel loads FP16 values with
`__half2float(value) * scale` and writes back with
`__float2half_rn(value * inv_scale)`, using power-of-two scales whose
reciprocal is exact; all arithmetic is performed in FP32.

Scale selection is static at startup:

- Metric and medium scales use one-time full-array maximum absolute values
  (`scale_from_max`, mapping each array's maximum into `(2^13, 2^14]`).
- Wavefield velocity and stress scales are estimated on rank 0 from the
  global source configuration:
  - force sources (`Fx`, `Fz`) estimate velocity amplitude using the source
    waveform impulse, reference slowness, and mean cell Jacobian;
  - moment-tensor sources (`Mxx`, `Mzz`, `Mxz`, including isotropic
    explosion sources) estimate stress amplitude using the source waveform
    impulse and mean cell Jacobian;
  - velocity and stress estimates are coupled through the medium
    characteristic impedance `Z_ref` (`sigma ~ Z_ref * v`);
  - multi-source runs take the per-source maximum rather than summing
    coherent amplitudes; the final scale uses `scale_from_estimate` with a
    target stored peak of about `2^8`, leaving a wide FP16 overflow and
    underflow margin.
- `scales[20]` stores FP32 scale factors in fixed slots:
  - `scales[0..4]`: wave components (`Vx`, `Vz`, and stress/pressure
    components; unused slots stay `1.0`);
  - `scales[5..9]`: metric arrays;
  - `scales[10..19]`: medium components (`rho`, `kappa`, `lambda`, `mu`,
    `c11`, `c13`, `c15`, `c33`, `c35`, `c55`; unused slots stay `1.0`).
- In MPI runs rank 0 computes the global source estimate and broadcasts the
  final scales to all ranks; other ranks do not scan source data.

There is no FP16 pre-scan and no in-run dynamic rescaling.  The formal run
uses fixed scales and checks the active wavefield layer and PML auxiliary
layer for `NaN`/`Inf` every 1000 steps (and at the final step) using the CUDA
`all_finite` kernel; a non-finite value stops the run with an error.  Halo
pack/unpack transfers physical FP32 values through FP32 MPI buffers, while
persistent wavefield storage remains FP16; packing/unpacking performs the
same scale conversion.  Sampling and snapshot kernels currently read the
FP16 active layer and convert to FP32, adding one FP16 rounding (about
4.9e-4 relative) compared with sampling before half writeback.

The default FP32 path is unchanged and remains bitwise identical to the
original implementation.  See [`docs/performance.md`](docs/performance.md)
for memory, timing, and validation measurements.

### MPI halo communication

The process partition, process grid, local block sizing, 3-cell ghost layers,
source/station ownership, and x-then-z RK-stage exchange order match
`cgfd2d-cpu`.  The GPU implementation moves halo slabs directly between
device buffers:

- `solver/distributed.py:HaloExchange` is a thin Python wrapper around
  `sim.halo_begin`, `sim.halo_send`, and `sim.halo_finish`; partitioning,
  metadata reductions, and output gathering remain in Python.
- The C++/CUDA layer holds pointers into the PyTorch-owned device tensors and
  uses CUDA-aware MPI with a dedicated non-blocking CUDA stream and events.
- For each RK stage, x and z receives are posted before the stage update;
  x packing/sending follows the stage compute event, then x unpacking feeds
  z packing so updated x ghost columns populate the corner ghosts needed for
  bilinear station interpolation.
- Device selection follows the process rank: `solver/device.py` calls
  `torch.cuda.set_device(rank)` for torch allocations and the C++ constructor
  calls `cudaSetDevice(rank)`.  `MPI_Init_thread` is called by the extension
  if not already initialized; serial runs without `mpirun` never initialize
  MPI.

## Quick start

From the repository root:

```bash
python3 setup.py build_ext --inplace

python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_source/gen_source.py
python3 preprocess/prep_station/gen_station.py
python3 -m cgfd2d preprocess/config.json
python3 post/plot_example.py
```

The generators create the example inputs used by `preprocess/config.json`
(`preprocess/prep_medium/basin_el_iso.md2lay`, `preprocess/source.json`,
`preprocess/station.json`).  The simulation writes its output to the
directory selected by `output.directory` (`output/` in the example); the
post-processing script writes `post/example_figure.png` from the final
snapshot.  `preprocess/prep_medium/` also provides generators for all
supported media types in `.md2lay`/`.md2grd` formats; see
`preprocess/README.md`.

CLI usage:

```bash
python3 -m cgfd2d <config.json> [--verbose LEVEL]
python3 -m cgfd2d <config.json> -v 101
```

`--verbose`/`-v` controls progress output: default `1`, detailed logs
`> 100`, diagnostics `> 1000`.  Errors print to stderr and return a non-zero
exit status.

## Configuration and input/output

The JSON schema, input formats, and output conventions follow
`cgfd2d-cpu`; see [`docs/configuration.md`](docs/configuration.md) and
[`docs/numerical_methods.md`](docs/numerical_methods.md) for full details.

- Media: `acoustic_iso`, `elastic_iso`, `elastic_vti`, `elastic_aniso`;
  input via `code`, `import`, `grid`, or `layer`.
- Boundaries: `cfspml`, `ablexp`, and `free` on the top side.
- Sources and stations use JSON files; station traces and receiver-line
  traces are NetCDF (`<event>.stations.nc`, `<event>.<line>.nc`); no SAC
  output is produced.
- When enabled, each run exports `coord_px0_pz0.nc`, `metric_px0_pz0.nc`, and
  `media_px0_pz0.nc`, plus snapshot files `<snapshot.name>.nc`.
- `output.chunk_steps` controls how many time steps are buffered before
  writing each NetCDF chunk (default `10`).
- Sampling timing follows `cgfd2d-cpu`: sampling occurs after each RK step
  and boundary damping; the first sample time is `t0 + dt`.

## MPI parallel runs

```bash
mpirun -np 4 python3 -m cgfd2d config.json
```

Configure the process split in JSON with `parallel.process_grid = [npx, npz]`;
its product must equal the MPI process count.  Each process uses GPU index
equal to its rank.  The partition rules, local block sizing, 3-cell ghost
layers, source/station ownership, and x-then-z RK-stage exchange order match
`cgfd2d-cpu`.  Serial versus two-rank x/z-split low-memory runs have been
verified to produce bitwise-identical outputs; multi-process timing has not
been benchmarked.

## Performance and validation

Single-GPU measurements, detailed memory accounting, FP16 low-memory
validation results, and the optimization decision log are recorded in
[`docs/performance.md`](docs/performance.md) and
[`docs/optimization_decisions.md`](docs/optimization_decisions.md).

Summary:

- The default FP32 path remains bitwise identical to the original
  implementation.
- With static FP16 scales, validation on six 2000-step cases (force and
  moment sources; elastic isotropic, VTI, anisotropic, acoustic; 5000 x 3000
  grid) kept all FP16 stored wavefield maxima around 8-83 (FP16 normal range
  is `6.1e-5` to `6.6e4`), with strong-trace velocity relative L2 error at
  most about 0.6% and strong-trace stress/strain error at most about 2.6%.
- For 5000 x 3000 with velocity snapshot staging, the formal FP16 allocation
  peak is 950.6 MiB versus 1759.0 MiB for FP32 (46.0% reduction); for the
  201-step case it is 836.2 MiB versus 1644.6 MiB (49.2% reduction).  There
  is no separate FP16 pre-scan peak.

## Repository layout

```text
cgfd2d/                    Python package
  __main__.py              CLI entry point
  config/                  configuration schema, parser, validation
  grid.py, locate.py       grid/metric setup and coordinate localization
  boundary.py              CFSPML/ABLEXP/free-surface coefficients
  source.py, fd.py         source wavelets/localization and FD tables
  medium.py                CPU torch medium container and code/import media
  medium_grid.py           grid-medium loc/har/ari and stiffness conversion
  medium_layer.py          layer-medium loc/har/ari
  io/                      JSON, .md2grd/.md2lay, NetCDF I/O
  solver/                  allocation, interface/ABI, state levels, distributed
                           helpers, time loop, outputs, static scale helpers
  parallel.py, numeric.py  MPI partition helpers and scalar FP32 helpers
src_cuda/
  include/                 C++ headers (Simulation interface, grid, medium, FD)
  bindings/                pybind11 tensor/parameter converters
  cuda/                    CUDA kernels and device headers
  solver_cuda.cu           persistent GPU Simulation, operators, halo transport
  pybind_module.cpp        cgfd2d._cuda pybind11 module
preprocess/                example inputs and preparation tools
  config.json              runnable example configuration
  prep_grid/               Cartesian/import grid preparation and generators
  prep_medium/             .md2lay/.md2grd I/O and media generators
  prep_source/             source JSON generator
  prep_station/            station JSON generator
  prepare_physical_coordinates.py
post/                      gather/plot helpers and example plotting script
docs/                      configuration, numerical_methods, performance,
                           optimization_decisions documentation
setup.py, pyproject.toml   build configuration
```
