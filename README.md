# cgfd2d-cuda

`cgfd2d-cuda` is a GPU solver for 2D elastic and acoustic wave propagation on
Cartesian or curvilinear finite-difference grids.  It follows the same
three-stage organization as `cgfd2d-cpu`:

- `preprocess/`: example inputs and preparation tools (grids, media, sources,
  stations);
- `cgfd2d/`: Python runtime package (configuration, CLI, preprocessing,
  time-step orchestration, MPI helpers, NetCDF output);
- `post/`: post-processing and plotting helpers for NetCDF outputs;
- `src_cuda/`: pybind11 CUDA/C++17 extension (`cgfd2d._cuda`) implementing
  the GPU operators.

The full user manual (configuration reference, file formats, numerical
methods, MPI and FP16 details) is available as
[`docs/user_manual/manual_CGFD2D.pdf`](docs/user_manual/manual_CGFD2D.pdf);
its LaTeX sources and build script are in `docs/user_manual/`.

## Features

- First-order velocity-stress formulation with a 4-stage DRP/MacCormack
  Runge-Kutta scheme on Cartesian or curvilinear grids.
- Cartesian grids (`grid.type: "cartesian"`) and imported curvilinear grids
  (`grid.type: "import"`), with metric calculation or import.
- Boundaries: CFSPML, ABLEXP, and a free top surface.
- Media types: `acoustic_iso`, `elastic_iso`, `elastic_vti`, `elastic_aniso`
  (including TTI Bond rotation).
- Media input: `code`, `import` (NetCDF), `grid` (`.md2grd`), and `layer`
  (`.md2lay`), with equivalent-medium methods `loc`, `har`, and `ari`.
- Sources: analytic wavelets (Ricker, Ricker derivative, Gaussian, Gaussian
  derivative) and discrete source-time functions; mechanisms `force`,
  `moment`, or `both`.  Isotropic explosions are moment tensors with
  `Mxx = Mzz`, `Mxz = 0`.
- Outputs: NetCDF coordinates, metric, media, snapshots, station traces, and
  receiver-line traces.
- Optional 2D MPI execution with CUDA-aware halo exchange.
- Optional FP16 low-memory storage (`CGFD2D_LOWMEM=fp16`); arithmetic remains
  FP32.

Not supported: `viscoelastic_iso` (Graves/GMB attenuation), the `tti`
equivalent-medium method, and snapshot `save_strain` for VTI/anisotropic
media (these fail with explicit errors); acoustic `Eii` snapshot strain is
not populated.

## Requirements and build

- Python >= 3.8 with `torch`, `netCDF4`, `numpy`, and `pybind11` (build);
  `matplotlib` and `Pillow` for `post/`; `mpi4py` for MPI runs.
- CUDA toolkit and a supported GPU architecture (default `SMCODE=sm_86`).
- For MPI runs: a CUDA-aware OpenMPI installation.
- For curvilinear grid generation, the companion repository
  [`hpc-lee/2d_grid_generate_python`](https://github.com/hpc-lee/2d_grid_generate_python)
  is recommended.

Build the extension from the repository root:

```bash
python3 setup.py build_ext --inplace
```

Normally no environment variables are needed; the build auto-detects CUDA
and MPI.  Optional variables: `CUDAHOME`, `MPI_HOME`, `SMCODE`,
`CGFD2D_NVCC_EXTRA` (build), and `CGFD2D_LOWMEM=fp16` (runtime).

## Quick start

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_source/gen_source.py
python3 preprocess/prep_station/gen_station.py
python3 -m cgfd2d preprocess/config.json
python3 post/plot_example.py
```

The example `preprocess/config.json` is a 61 x 41 Cartesian elastic-isotropic
model with CFSPML sides, a free top surface, a layered medium, an analytic
moment source, stations, receiver lines, and one snapshot.  Outputs are
written to `output.directory` (`output/` in the example).

## Preparing inputs

### Grid

For a Cartesian grid, set `grid.shape`, `grid.origin`, and `grid.spacing` in
the configuration JSON with `"metric": {"type": "calculate"}`:

```json
"grid": {
  "shape": [61, 41],
  "type": "cartesian",
  "origin": [0.0, -400.0],
  "spacing": [10.0, 10.0]
},
"metric": {"type": "calculate"}
```

For an imported curvilinear grid, `grid.directory` must contain
`coord_px0_pz0.nc` with variables `x` and `z` of shape `(nk, ni)`:

```bash
python3 preprocess/prep_grid/gen_grid.py --output-dir preprocess/prep_grid
```

```json
"grid": {
  "shape": [801, 401],
  "type": "import",
  "directory": "preprocess/prep_grid"
},
"metric": {"type": "calculate"}
```

`metric.type` may instead be `"import"` with a directory containing
`metric_px0_pz0.nc` (`jac`, `xi_x`, `xi_z`, `zeta_x`, `zeta_z`).
Production curvilinear grids can be generated with
[`2d_grid_generate_python`](https://github.com/hpc-lee/2d_grid_generate_python),
which produces the same `coord_px0_pz0.nc` format.

### Medium

Choose `medium.type` (`acoustic_iso`, `elastic_iso`, `elastic_vti`,
`elastic_aniso`) and `medium.input`:

- `code`: built-in synthetic medium, no file;
- `import`: NetCDF `media_px0_pz0.nc` in `medium.directory`;
- `layer`: C-compatible `.md2lay` file (`medium.layer_file`);
- `grid`: C-compatible `.md2grd` file (`medium.grid_file`);

`grid` and `layer` accept optional `equivalent_method`: `loc` (default),
`har`, or `ari`.  Example:

```json
"medium": {
  "type": "elastic_iso",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_iso.md2lay",
  "equivalent_method": "loc"
}
```

Example generators:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py    # basin_el_iso.md2lay
python3 preprocess/prep_medium/gen_eliso_grid.py   # topolay_el_iso.md2grd
```

Generators for acoustic, VTI, anisotropic, and TTI-Bond models are listed in
`preprocess/README.md`.

### Source, stations, and receiver lines

Generate example JSON files:

```bash
python3 preprocess/prep_source/gen_source.py --output preprocess/source.json
python3 preprocess/prep_station/gen_station.py --output preprocess/station.json
```

Set `"source": {"file": "preprocess/source.json"}` and
`"stations": {"file": "preprocess/station.json"}` in the configuration.
Source JSON supports `coordinate_type` (`physical` or `index`), `mechanism`
(`force`, `moment`, `both`), `stf` (`analytic` with `length` or `discrete`
with `dt`/`nt`), and a list of source records with `x`, `z`, `tstart`,
`wavelet` (analytic), or `samples` (discrete).  Force weights are
`"force": {"x": ..., "z": ...}`; moment weights are
`"moment": {"xx": ..., "zz": ..., "xz": ...}`.  Station records use
`"name"`, `"x"`, `"z"`.  Receiver lines are configured directly in the
simulation JSON under `receiver_lines` (`name`, `start`, `increment`,
`count`, with 0-based physical grid indices).  See the user manual for the
complete schema and wavelet coefficient conventions.

### Converting depth points and checking points against the grid

`preprocess/prepare_physical_coordinates.py` converts depth below the grid
top surface to absolute physical `z` and checks that station/source points
lie inside the computation grid.  It reads a text file with one point per
line:

```text
x z flag
```

where `flag=1` means `z` is depth below the top surface and `flag=0` means
`z` is already an absolute physical coordinate.  The script converts depth
points using the same FP32 surface-row interpolation as the solver, reports
any points outside the grid, writes converted depth points as
`point_index x z` to `--converted-out`, and writes a complete log including
out-of-grid diagnostics to `--log-out`.  `--grid` accepts either a full
simulation configuration JSON or a grid-only JSON; the point-file argument
may be omitted or `-` to read stdin:

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid preprocess/config.json points.txt \
  --converted-out converted_points.dat \
  --log-out prepare_physical_coordinates.log
```

## Running simulations

```bash
python3 -m cgfd2d preprocess/config.json
python3 -m cgfd2d config.json --verbose 101
```

`output.chunk_steps` (default 10) controls how many time steps are buffered
per NetCDF write.  Sampling occurs after each completed RK step and boundary
damping; output times start at `t0 + dt` (no `t=0` frame).

### MPI runs

Set `parallel.process_grid = [npx, npz]` in the JSON configuration (the
product must equal the MPI process count), then launch with CUDA-aware MPI:

```bash
CUDA_VISIBLE_DEVICES=0,1 mpirun -np 2 python3 -m cgfd2d config.json
```

Each rank uses the GPU whose visible index equals its rank.  The
partitioning, 3-cell ghost layers, source/station ownership, and x-then-z
halo exchange match `cgfd2d-cpu`; output layout is the same as serial runs.

### FP16 low-memory storage

Enable with:

```bash
CGFD2D_LOWMEM=fp16 python3 -m cgfd2d config.json
CGFD2D_LOWMEM=fp16 mpirun -np 2 python3 -m cgfd2d config.json
```

In this mode the four wavefield state layers, five metric arrays, and active
medium components are stored as scaled FP16; PML auxiliary state, source and
boundary coefficients, sampling/snapshot staging, and NetCDF I/O remain FP32.
All arithmetic is FP32: values are loaded with `__half2float(v) * scale` and
stored with `__float2half_rn(v * inv_scale)` using power-of-two scales.

Scales are static and computed at startup: metric/medium scales use
full-array maxima; wavefield velocity/stress scales are estimated on rank 0
from the global source impulse and medium characteristic impedance
(`sigma ~ Z_ref * v`), using the per-source maximum for multiple sources and
a target stored peak of about `2^8` (`scale_from_estimate`).  MPI rank 0
broadcasts the scales.  There is no pre-scan and no in-run dynamic
rescaling; the active wavefield and PML auxiliary layers are checked for
`NaN`/`Inf` approximately every 1000 steps and at the final step.

The finite-difference time loop is memory-bandwidth bound, so only storage
and memory traffic are optimized: FP16 is a storage format, not a compute
format, and no Tensor Core/GEMM kernels are used.  The default FP32 path is
unchanged.  On a 5000 x 3000 2000-step case, FP16 low-memory solve time is
20.64 s versus 35.67 s for FP32, with formal allocation peak reduced from
1759.0 MiB to 950.6 MiB (46.0%); preprocessing time is comparable because
no pre-scan is needed.  Validation on six 2000-step cases kept FP16 stored
wavefield maxima well within the normal FP16 range, with strong-trace
velocity relative L2 error about 0.6% or less and strong-trace stress/strain
error about 2.6% or less.  See the user manual for details.

## Post-processing

`post/plot_example.py` plots the final `Vx` snapshot and writes
`post/example_figure.png`:

```bash
python3 post/plot_example.py
```

The `post/` package also provides helpers for grid coordinates, metric
fields, media properties, snapshots (including GIF output), station
seismograms, and receiver-line seismograms (`draw_grid_coord`, `draw_media`,
`draw_metric`, `draw_snap`, `draw_seismo_recv`, `draw_seismo_line`; NetCDF
readers in `post/netcdf_io.py`).  See Chapter 7 of the user manual for API
examples and output conventions.

## Repository layout

```text
cgfd2d/                    Python runtime package
src_cuda/                  CUDA/C++17 pybind11 extension
preprocess/                example inputs and preparation tools
post/                      post-processing and plotting helpers
docs/user_manual/          LaTeX source, figures, build script, PDF manual
setup.py, pyproject.toml   build configuration
```
