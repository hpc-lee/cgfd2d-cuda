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

In a standard installation no environment variables need to be set: the
build script auto-detects CUDA and MPI.  Only `CGFD2D_LOWMEM=fp16` is a normal
runtime option; the remaining variables are optional build or diagnostic
controls.

Environment variables:

| Variable | Default / detection | Meaning |
|---|---|---|
| `CUDAHOME` | `CUDAHOME`, `/usr/local/cuda`, `/usr/local/cuda-12*`, `/usr/local/cuda-*`, then prefix derived from `which nvcc` | CUDA toolkit root (`bin/nvcc`) |
| `MPI_HOME` | `MPI_HOME`, `/opt/hpcx/ompi`, `/usr/lib/x86_64-linux-gnu/openmpi`, `/data/apps/openmpi/4.1.5-cuda-aware`, then prefix derived from `mpirun`/`mpicc` | MPI include/library root (`include/mpi.h`) |
| `SMCODE` | `sm_86` | CUDA architecture passed to `nvcc` |
| `CGFD2D_NVCC_EXTRA` | empty | Extra options appended to every `nvcc` command |
| `CGFD2D_LOWMEM` | off | Set to `fp16` to store wavefield, metric, and active medium arrays in scaled FP16 (FP32 arithmetic and FP32 outputs) |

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
| CUDA operators: inner stencil, boundaries/PML, source injection, fused RK combine, sampling/snapshots | CUDA/C++ | `src_cuda/cuda/*.cu` | Per-stage and per-step hot path |
| PyTorch-side level views and middle-stage/ABLEXP support | Python (PyTorch) | `cgfd2d/solver/state.py` (`WaveLevels`) | Holds level views; non-low-memory middle-stage combine and ABLEXP damping |
| Buffer allocation and interface setup | Python (PyTorch CUDA tensors) | `cgfd2d/solver/allocation.py`, `solver/interface.py`, `solver/device.py` | Allocates persistent buffers and packs flat `vi`/`vf`/pointer vectors; `device.py` re-exports the compatibility facade |
| MPI halo pack/unpack | CUDA | `src_cuda/cuda/halo_exchange.cu` | Packs/unpacks ghost slabs between persistent buffers and CUDA-aware MPI buffers |
| MPI halo transport and simulation driver | C++/CUDA-aware MPI | `src_cuda/cuda/solver_cuda.cu` | Non-blocking halos, RK dispatch, sampling and chunk assembly |

All persistent GPU arrays are allocated as contiguous `torch.Tensor` objects
in `cgfd2d/solver/allocation.py`, kept alive by Python for the lifetime of
the `Simulation` object.  `solver/interface.py:simulation_setup()` flattens
grid/boundary/source/output metadata and device tensor addresses into flat
integer, double, address, and name vectors; the C++ extension receives only
those vectors and launches kernels with raw tensor pointers.  The extension
and Python exchange an ABI version (`ABI_VERSION = 3`) checked at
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
original implementation.  FP16 mode is storage-only: relative precision is
the same as FP16's normal range (about 0.05%), and memory footprint is
reduced while arithmetic stays FP32.

### Why FP16 is storage-only and why no Tensor Cores are used

The finite-difference time loop is **memory-bandwidth bound**, not
compute-bound: each DRP/MacCormack stencil point performs a small number of
arithmetic operations while reading many neighboring grid values and writing
derivatives/state.  Arithmetic intensity is low, so performance is dominated
by global-memory traffic, cache behavior, and launch overhead rather than
FP16/FP32 arithmetic throughput.

Consequently this implementation optimizes **storage and memory traffic**,
not arithmetic:

- FP16 is used only as a storage format; values are converted to FP32 on
  load, all stencil/RK/PML/source arithmetic executes in FP32 CUDA cores,
  and results are converted back to FP16 on store;
- the FP16 path cuts wavefield/coefficient bytes moved and persistent memory
  footprint (and uses a compact `pml_aux` layout) without changing the
  numerical formulation;
- the fused CUDA RK path removes separate intermediate combine passes and
  reduces kernel launches/traffic;
- no Tensor Core/GEMM/matrix-multiply kernels are used: finite-difference
  stencils are sparse neighbor operations and do not map to dense matrix
  multiplication.  The solver therefore runs on ordinary CUDA FP32 compute
  units; FP16 is not used as a compute or Tensor Core operand type.

As a result, the FP16 mode is an opt-in memory optimization with the default
FP32 path preserved bitwise.  Accuracy, memory, and timing notes are also
summarized in the user manual
[`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf).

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

## Usage workflow

A printable PDF version of this manual is available at
[`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf);
its LaTeX sources and build script are in `docs/user_manual/`.

All commands below are run from the repository root.

### 1. Build the CUDA extension

```bash
python3 setup.py build_ext --inplace
```

This produces `cgfd2d/_cuda*.so`.  Set `CUDAHOME`/`MPI_HOME` first if
`nvcc`/`mpi.h` are installed in non-standard locations.

### 2. Prepare the grid

**Cartesian grid** — specify `grid.shape`, `grid.origin`, and `grid.spacing`
in the configuration JSON; metric coefficients are computed automatically:

```json
"grid": {
  "shape": [61, 41],
  "type": "cartesian",
  "origin": [0.0, -400.0],
  "spacing": [10.0, 10.0]
},
"metric": {"type": "calculate"}
```

Cartesian grids are converted to coordinates/metrics and solved through the
same generic curvilinear grid path as imported grids.

**Curvilinear grid** — generate or import `coord_px0_pz0.nc` with variables
`x(nk, ni)` and `z(nk, ni)`.  The bundled lightweight example generator is:

```bash
python3 preprocess/prep_grid/gen_grid.py --output-dir preprocess/prep_grid
```

For production curvilinear grids, the companion repository
[`hpc-lee/2d_grid_generate_python`](https://github.com/hpc-lee/2d_grid_generate_python)
is recommended: it provides parabolic, hyperbolic, and elliptic grid
generation, grid-quality tools, and outputs a compatible
`coord_px0_pz0.nc` file that can be imported directly by `cgfd2d-cuda`.

Then configure:

```json
"grid": {
  "shape": [801, 401],
  "type": "import",
  "directory": "preprocess/prep_grid"
},
"metric": {"type": "calculate"}
```

`metric.type` may instead be `"import"` with a directory containing
`metric_px0_pz0.nc` (`jac`, `xi_x`, `xi_z`, `zeta_x`, `zeta_z`).  With
`output.export_grid: true` and `output.export_metric: true`, the run writes
the resulting coordinate and metric files for inspection or reuse.
`preprocess/prepare_physical_coordinates.py` is a standalone helper for
checking/converting physical-point files (stations/sources) against a grid.

### 3. Prepare the medium

Choose `medium.type` (`acoustic_iso`, `elastic_iso`, `elastic_vti`,
`elastic_aniso`) and `medium.input`:

- `"code"`: built-in synthetic medium, no external file:
  ```json
  "medium": {"type": "elastic_iso", "input": "code"}
  ```
- `"import"`: NetCDF medium on the computation grid, `directory` containing
  `media_px0_pz0.nc`.
- `"layer"`: C-compatible `.md2lay` layer/interface file, e.g.:
  ```json
  "medium": {
    "type": "elastic_iso",
    "input": "layer",
    "layer_file": "preprocess/prep_medium/basin_el_iso.md2lay",
    "equivalent_method": "loc"
  }
  ```
- `"grid"`: `.md2grd` layered regular-grid table, with `grid_file` and
  optional `equivalent_method`.

`equivalent_method` supports `loc`, `har`, and `ari`.  Sample media files
are generated by the scripts in `preprocess/prep_medium/`:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py    # basin_el_iso.md2lay
python3 preprocess/prep_medium/gen_eliso_grid.py   # topolay_el_iso.md2grd
```

Similar `gen_*_lay.py` / `gen_*_grid.py` scripts exist for acoustic, VTI,
anisotropic, and TTI-Bond models; see `preprocess/README.md` for the full
list.  See [`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf) for the complete configuration and input-format reference.

### 4. Prepare the source

Generate an example source JSON:

```bash
python3 preprocess/prep_source/gen_source.py --output preprocess/source.json
```

Set `"source": {"file": "preprocess/source.json"}` in the configuration.
A source file selects `mechanism: "force"`, `"moment"` (or `"both"`),
analytic or discrete wavelets, coordinates in `"physical"` or `"index"`
mode, and one or more source records.  Force sources use `Fx/Fz`; moment
sources use `Mxx/Mzz/Mxz`, with isotropic explosion sources represented as
`Mxx = Mzz`, `Mxz = 0`.  The complete source JSON schema is described in
[`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf).

### 5. Prepare stations and receiver lines

Generate a station JSON:

```bash
python3 preprocess/prep_station/gen_station.py --output preprocess/station.json
```

Set `"stations": {"file": "preprocess/station.json"}`.  Station entries have
names and coordinates (`{"name": ..., "x": ..., "z": ...}`); receiver lines
are configured directly in the JSON under `receiver_lines` (start,
increment, count).  Outputs are written as `<event>.stations.nc`,
`<event>.<line-name>.nc`, and any configured snapshot NetCDF files.

### 6. Configure and run

The example `preprocess/config.json` combines a 61x41 Cartesian grid,
CFSPML sides with a free top surface, a layered elastic medium, an analytic
moment source, stations, receiver lines, and one snapshot.  Run:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_source/gen_source.py
python3 preprocess/prep_station/gen_station.py
python3 -m cgfd2d preprocess/config.json
```

Outputs go to `output.directory` (for example `output/`); the
`output.export_grid`, `output.export_metric`, and `output.export_medium`
switches control static-file export.  See
[`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf) for all
configuration keys and output file layouts.

### 7. MPI runs

For multi-rank runs, set `parallel.process_grid = [npx, npz]` (product equals
the MPI process count), then launch with CUDA-aware MPI:

```bash
CUDA_VISIBLE_DEVICES=0,1 mpirun -np 2 python3 -m cgfd2d config.json
```

Each rank uses the GPU whose visible index matches its rank.  One may also
enable FP16 low-memory storage per rank:

```bash
CGFD2D_LOWMEM=fp16 mpirun -np 2 python3 -m cgfd2d config.json
```

The halo exchange, source/station ownership, output gathering, and FP16
scale broadcast are described in the MPI and FP16 sections below.

### 8. Post-processing and plotting

The `post/` package gathers distributed NetCDF outputs and provides plotting
functions.  The example script plots the last `Vx` snapshot:

```bash
python3 post/plot_example.py   # writes post/example_figure.png
```

Direct Python API examples:

```python
from post.draw_snap import draw_snap
from post.draw_seismo_recv import draw_seismo_recv
from post.draw_seismo_line import draw_seismo_line
from post.draw_grid_coord import draw_grid_coord
from post.draw_media import draw_media
from post.draw_metric import draw_metric

draw_snap("preprocess/config.json", "output", id=1, varnm="Vx",
          savegif=0, save_dir="output")
draw_seismo_recv("preprocess/config.json", "output", varnm="Vx",
                 out_dir="output")
draw_seismo_line("preprocess/config.json", "output", varnm="Vz",
                 lineid=1, out_dir="output")
```

The plotting helpers cover grid coordinates, metric fields, media
properties, snapshots (including optional GIF output), station seismograms,
and receiver-line seismograms.  All functions read the exported NetCDF files
and work identically for serial and MPI-gathered outputs.

## Configuration and input/output

The JSON schema, input formats, output conventions, and numerical methods
follow `cgfd2d-cpu`; see
[`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf) for
full details.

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

## Performance notes

- The default FP32 path is kept bitwise unchanged.
- FP16 low-memory mode stores wavefields/metrics/media in FP16 with static
  scales while all arithmetic stays in FP32; for 5000 x 3000 the formal
  allocation peak drops from 1759.0 MiB to 950.6 MiB (46.0% reduction), and
  the 201-step case drops from 1644.6 MiB to 836.2 MiB (49.2% reduction).
- On a 5000 x 3000 2000-step case, FP16 low-memory solve time is 20.64 s
  versus 35.67 s for FP32 (about 1.73x faster); preprocessing is comparable
  because there is no pre-scan.
- The finite-difference kernel is memory-bandwidth bound, so optimization
  targets storage/memory traffic rather than arithmetic; FP16 is not used
  as a compute format and no Tensor Cores are used.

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
  cuda/                    CUDA kernels, device headers, and solver_cuda.cu
                           (persistent GPU Simulation, operators, halo transport)
  pybind_module.cpp        cgfd2d._cuda pybind11 module
preprocess/                example inputs and preparation tools
  config.json              runnable example configuration
  prep_grid/               Cartesian/import grid preparation and generators
  prep_medium/             .md2lay/.md2grd I/O and media generators
  prep_source/             source JSON generator
  prep_station/            station JSON generator
  prepare_physical_coordinates.py
post/                      gather/plot helpers and example plotting script
docs/user_manual/          LaTeX/PDF user manual, configuration and numerical
                           reference, and build script
setup.py, pyproject.toml   build configuration
```
