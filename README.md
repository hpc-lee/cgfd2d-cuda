# cgfd2d-cuda

`cgfd2d-cuda` is a GPU simulator for 2D elastic/acoustic wave propagation on
Cartesian or curvilinear finite-difference grids. It combines a Python
package (`cgfd2d`) for configuration, I/O, orchestration, and post-processing
with a pybind11 CUDA/C++17 extension (`cgfd2d_cuda`) for host setup and GPU
time stepping.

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
- Media input methods: code-generated, NetCDF import, layer files
  (`.md2lay`), and grid files (`.md2grd`).
- Equivalent-medium methods for layer/grid media: `loc`, `har`, `ari`, and
  `tti` where supported.
- Sources: analytic wavelets (Ricker, Ricker derivative, Gaussian, Gaussian
  derivative) and discrete source time functions, with force and moment
  mechanisms.
- Outputs: NetCDF coordinates/metric/media/snapshots and SAC seismograms for
  stations and receiver lines.
- Post-processing helpers in `cgfd2d.post` for gathering and plotting
  grids, media, metrics, snapshots, and seismograms.

## Requirements and installation

- Python >= 3.8 with `numpy`, `netCDF4`, `pybind11`
- CUDA toolkit (11.8 tested) with a supported GPU architecture (default
  `sm_86`)
- `matplotlib`, `Pillow`, `scipy` for post-processing/plotting

Build the extension in place from the repository root:

```bash
python3 setup.py build_ext --inplace
```

Environment variables `CUDAHOME` (default `/usr/local/cuda-11.8`) and
`SMCODE` (default `sm_86`) can be overridden; the host code is compiled with
`-std=c++17 -O3`.

## Quick start

Run a benchmark configuration:

```bash
python3 -m cgfd2d benchmark/cases/b01_cart_cfspml_analytic_code/config.json --quiet
```

Run all 93 media cases serially:

```bash
python3 benchmark/run_phase2_cases.py
```

Outputs are written to the directory specified by `output_dir` in the JSON
configuration (for benchmark cases, `benchmark/output/<case>/`).

Post-processing example:

```python
from cgfd2d.post import draw_media, draw_snap
draw_media("benchmark/output/b01_cart_cfspml_analytic_code",
           varnm="Vs", flag_print=1, output_path="Vs.png")
draw_snap("benchmark/cases/b01_cart_cfspml_analytic_code/config.json",
          "benchmark/output/b01_cart_cfspml_analytic_code",
          varnm="Vx", ns=1, ne=5, savegif=1, save_dir=".")
```

## Configuration reference

The solver reads a JSON configuration. Keys beginning with `#` are ignored as
comments at any nesting level. Main sections:

| Key | Meaning |
|---|---|
| `number_of_total_grid_points_x/z` | Physical grid dimensions `ni`, `nk` (required). |
| `size_of_time_step` | Time step `dt` in seconds; negative values trigger stability-based estimation when `check_stability=1`. |
| `number_of_time_steps` | Number of time steps; total sampled states are `number_of_time_steps + 1`. |
| `time_window_length` | Time window used to derive `number_of_time_steps` or `dt`. |
| `time_start` | Initial time `t0` (default 0). |
| `check_stability` | 1 to estimate maximum stable `dt` and validate the chosen step. |
| `boundary_x_left`, `boundary_x_right`, `boundary_z_bottom`, `boundary_z_top` | Boundary blocks: `cfspml` (`number_of_layers`, `alpha_max`, `beta_max`, `ref_vel`), `ablexp` (`number_of_layers`, `ref_vel`), or `free` (top only). |
| `grid_generation_method` | `{"cartesian": {"origin": [x, z], "inteval": [dx, dz]}}` or `{"import": "dir"}` containing `coord_px0_pz0.nc`. |
| `metric_calculation_method` | `{"calculate": 1}` or `{"import": "dir"}`. |
| `is_export_grid`, `grid_export_dir` | Export coordinate/metric files when enabled. |
| `is_export_metric` | Export metric file when enabled. |
| `medium` | `type` (`acoustic_iso`, `elastic_iso`, `elastic_vti`, `elastic_aniso`), `input_way` (`code`, `import`, `infile_layer`, `infile_grid`), `import`, `infile_layer`, `infile_grid`, and `equivalent_medium_method` (`loc`, `har`, `ari`, `tti`). |
| `is_export_media`, `media_export_dir` | Export discrete media components when enabled. |
| `in_source_file` | Path to source file (`.src`). |
| `in_station_file` | Path to station list (optional). |
| `output_dir` | Output directory for snapshots and SAC files. |
| `receiver_line` | List of line definitions with `name`, `grid_index_start: [i, k]` (1-based), `grid_index_incre: [di, dk]`, `grid_index_count`. |
| `snapshot` | List of snapshot definitions with `name`, `grid_index_start` (1-based), `grid_index_count`, `grid_index_incre`, `time_index_start`, `time_index_incre`, `save_velocity`, `save_stress`, `save_strain`. |

For GPU compatibility, `receiver_line` and `snapshot` `grid_index_start`
values are interpreted as 1-based and converted internally to 0-based grid
indices.

## Input and output formats

### Inputs

- **Source `.src`**: event name, number of sources, source-time-function
  mode (`0` analytic or `1` discrete), component/mechanism type, coordinate/
  depth flags, source positions, wavelet/coeffs or discrete samples, and
  force/moment values.
- **Station list**: number of stations followed by
  `name is_coord is_depth x z` entries.
- **Layer media `.md2lay`**: media type name, number of interfaces `NI`, and
  per-interface point data `x elevation prop prop_grad prop_pow ...`.
- **Grid media `.md2grd`**: media type name, number of layers `NL`, layer
  vertical counts `NGz`, `NX MINX DX`, and per-surface grid rows with
  `elevation` followed by media fields.
- **NetCDF import**: `coord_px0_pz0.nc` (`x`, `z`),
  `metric_px0_pz0.nc` (`jac`, `xi_x`, `xi_z`, `zeta_x`, `zeta_z`), and
  `media_px0_pz0.nc` (component variables for the selected media type).
- **Grid import**: coordinates for curvilinear grids are supplied as
  `coord_px0_pz0.nc` (dimensions `(k, i)` with attribute
  `count_of_physical_points = [ni, nk]`); an example is under
  `example/grid_import/`.

### Outputs

Each run writes to `output_dir`:

- `coord_px0_pz0.nc` and `metric_px0_pz0.nc` when export flags are enabled.
- `media_px0_pz0.nc` when media export is enabled.
- `<snapshot.name>.nc` with dimensions `(time, k, i)`, variable `time`
  (actual saved times in seconds), and requested velocity/stress/snapshot
  strain variables.
- Station SAC files `<evt>.<station>.<component>.sac` and receiver-line SAC
  files `<evt>.<line>.no<record>.<component>.sac` (components include `Vx`,
  `Vz`, stress components or `P`; `Exx/Ezz/Exz` are written for elastic
  isotropic station traces).

Output time convention: the solver samples after each RK step and boundary
damping. No `t=0` state is written. Snapshot times start at `dt` (saved time
`t_end = (it + 1)*dt + t0`), and SAC traces contain `nt_total =
number_of_time_steps + 1` samples corresponding to states after time steps
`1..nt_total`; sample index 0 is the state after the first time step. SAC
headers follow `delta = dt`, `b = 0`, `e = delta*(npts - 1)`.

## Tests and validation

Run unit tests serially:

```bash
MPLBACKEND=Agg python3 -m unittest discover -s tests -p 'test_*.py' -v
```

The suite contains 37 unit, smoke, and post-processing tests, including
checks that no `t=0` snapshot is written, snapshot times start at `dt`,
SAC sample counts and header/first-step conventions are correct, and all
supported media types run end-to-end.

Benchmark verification compares output directories with
`tests/compare_baselines.py`, reporting per-component
`max_abs / max|ref|` and relative L2 `||err||_2 / ||ref||_2` with target
`<= 5e-5` and upper limit `<= 1e-4`:

```bash
python3 tests/compare_baselines.py --all \
    --ref-root /data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline \
    --new-root benchmark/output \
    --report benchmark/COMPARISON.md
```

The repository contains 102 benchmark cases: 9 elastic isotropic `b01`-`b09`
cases and 93 media `p2_*` cases covering `acoustic_iso`,
`elastic_vti`, and `elastic_aniso` across code/import/layer/grid media,
equivalent methods, boundaries, and sources. All 102 cases pass structural
checks and the FP32 criteria; elastic isotropic worst errors are
`max_abs/max|ref| = 3.588474e-05` and `rel_L2 = 1.767434e-05`; media
per-medium worst errors are:

| Medium | Cases | Worst max_abs/max|ref| | Worst rel_L2 | Failed |
|---|---|---|---|---|
| `acoustic_iso` | 22 | 4.124528e-06 | 1.650663e-06 | 0 |
| `elastic_vti` | 28 | 6.740574e-06 | 3.859172e-06 | 0 |
| `elastic_aniso` | 43 | 6.277926e-06 | 3.596506e-06 | 0 |

The comparison aligns SAC candidate sample `k` with reference sample `k+2`
over the common `N-2` overlap, and shifts reference snapshot `time` by `+dt`;
snapshot field variables are structurally checked and marked N/A because the
reference frames and candidate frames save states separated by two time
steps while the snapshot stride is larger than the alignment shift. Full
details and per-component results are in `benchmark/COMPARISON.md`.

## Unsupported features

- `elastic_viscoelastic_iso` (Graves Qs / GMB): no attenuation kernels are
  implemented in the CUDA solver; viscoelastic configurations are rejected.
- Snapshot `save_strain` for non-elastic-isotropic media: strain is computed
  only for `elastic_iso`; acoustic `Eii` snapshot output is not implemented
  and VTI/anisotropic snapshot strain is not implemented.
- Direct anisotropic layer/grid inputs with
  `equivalent_medium_method="tti"`: no-op/unimplemented.
- `elastic_vti` media type with `equivalent_medium_method="tti"`: rejected.
- `elastic_aniso` with VTI grid input and
  `equivalent_medium_method="tti"`: rejected/unsupported.
- Binary media input (`medium.input_way="binfile"`): not implemented in
  `cgfd2d-cuda`.

## Repository layout

```text
cgfd2d/                 Python package
  config.py             configuration parsing/validation
  solver.py             setup, solver invocation, and output writing
  io_netcdf.py          NetCDF input/output
  media_io.py           .md2lay/.md2grd parsers
  source_io.py          .src parser
  sac.py                SAC writer/reader
  post/                 gather/plot helpers
src_cuda/
  include/              host C++ headers
  host/                 grid/metric/media/source/boundary setup
  cuda/                 CUDA kernels and device headers
  solver_cuda.cu        CUDA time-stepping driver
  pybind_module.cpp     pybind11 module
tests/                  unit tests and comparison tool
benchmark/              cases, assets, reference baselines, comparison report
example/                example grid/config files
```
