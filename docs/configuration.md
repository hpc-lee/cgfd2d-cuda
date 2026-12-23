# Configuration Reference

`cgfd2d` is configured with a single standard JSON file. The file has the
following top-level sections:

```text
grid            required  grid size and coordinate source
metric          required  metric calculation or import
time            required  time step and duration
boundaries      required  boundary treatment for the four sides
medium          required  material type and input method
source          required  source input file
stations        optional  station JSON file
receiver_lines  optional  receiver-line sample definitions
snapshots       optional  snapshot output definitions
output          required  output directory and export switches
parallel        optional  manual MPI process grid (required under mpirun)
```

Unknown keys produce a warning listing the recognized keys for that object.
JSON comments are not supported; keep configuration files valid JSON.

## `grid`

| Key | Type | Description |
|---|---|---|
| `shape` | `[int, int]` | Physical interior grid points `[ni, nk]`, both `> 0` (ghost points are added internally). |
| `type` | string | `"cartesian"` or `"import"`. |

For `"cartesian"`:

| Key | Type | Description |
|---|---|---|
| `origin` | `[float, float]` | Physical coordinates of the first interior point `[x0, z0]` (m), default `[0, 0]`. |
| `spacing` | `[float, float]` | Grid spacing `[dx, dz]` (m), both `> 0`. |

For `"import"`:

| Key | Type | Description |
|---|---|---|
| `directory` | string | Directory containing `coord_px0_pz0.nc` with variables `x`, `z` of shape `(nk, ni)`. |

## `metric`

| Key | Type | Description |
|---|---|---|
| `type` | string | `"calculate"` or `"import"`. |
| `directory` | string | Required for `"import"`: directory containing `metric_px0_pz0.nc` with `jac`, `xi_x`, `xi_z`, `zeta_x`, `zeta_z`. |

## `time`

| Key | Type | Description |
|---|---|---|
| `dt` | float or omitted/null | Time step (s). If positive, it must not exceed the stability estimate when `check_stability` is true. If omitted or `null`, `dt` is estimated from stability and rounded to three significant digits. |
| `steps` | int | Number of time steps. Specify either `steps` or `duration` when `dt` is given. |
| `duration` | float | Physical duration (s). If `steps` is omitted, `steps = round(duration / dt)` when `dt` is given; required when `dt` is omitted. |
| `start` | float | Start time `t0` (s), default `0.0`, must be `>= 0`. |
| `check_stability` | bool | Default `true`. Enables the CFL stability estimate; required to be `true` when `dt` is omitted. |

The solver runs exactly `steps` time steps and writes one post-step sample
per step, starting at `t0 + dt` and ending at `t0 + steps * dt`. When `dt` is
omitted, the solver chooses `dt` from the stability limit and sets
`steps = round(duration / dt)`.

## `parallel`

Optional for serial runs and required under `mpirun`. The process grid is
configured manually; there is no automatic factorization selection.

| Key | Type | Description |
|---|---|---|
| `process_grid` | `[int, int]` | `[npx, npz]`: number of process blocks in x and z. Both must be `> 0`; under MPI their product must equal the MPI process count. |

Example for `mpirun -np 4` with a 2x2 decomposition:

```json
"parallel": {
  "process_grid": [2, 2]
}
```

## `boundaries`

`boundaries` has four side entries: `x_left`, `x_right`, `z_bottom`, and
`z_top`. A missing side defaults to `{"type": "none"}`. Each side has a
`type` of:

- `"none"`: no boundary condition;
- `"cfspml"`: complex-frequency-shift PML;
- `"ablexp"`: exponential absorbing layer;
- `"free"`: free surface, valid only on `z_top`.

Fields for `cfspml`:

| Key | Type | Description |
|---|---|---|
| `number_of_layers` | int | PML thickness in grid cells, `> 0`. |
| `alpha_max` | float | Frequency-shift coefficient, `>= 0`. |
| `beta_max` | float | Damping profile exponent/coefficient, `> 0`. |
| `ref_vel` | float | Reference wave speed (m/s), `> 0`. |

Fields for `ablexp`:

| Key | Type | Description |
|---|---|---|
| `number_of_layers` | int | Layer thickness in grid cells, `> 0`. |
| `ref_vel` | float | Reference wave speed (m/s), `> 0`. |

`free` and `none` take only the `type` field.

## `medium`

| Key | Type | Description |
|---|---|---|
| `type` | string | `acoustic_iso`, `elastic_iso`, `elastic_vti`, `elastic_aniso`, or `viscoelastic_iso`. |
| `input` | string | `code`, `import`, `grid`, or `layer`. |

Input-specific fields:

- `input: "code"` uses the built-in synthetic medium definitions.
- `input: "import"` requires `directory` containing `media_px0_pz0.nc`.
- `input: "grid"` requires `grid_file` (a `.md2grd` layered regular-grid media table) and accepts optional `equivalent_method` (default `"loc"`).
- `input: "layer"` requires `layer_file` (a `.md2lay` interface/layer description) and accepts optional `equivalent_method` (default `"loc"`).

Python reads `.md2grd` and `.md2lay` files (`cgfd2d/io/media.py`),
imported `media_px0_pz0.nc` components (`cgfd2d/io/netcdf.py`), and builds
the medium with CPU PyTorch (`cgfd2d/medium.py`, `cgfd2d/medium_grid.py`,
`cgfd2d/medium_layer.py`).  `build_medium` performs pointwise interpolation,
the `loc`/`har`/`ari` equivalent-medium averaging, and stiffness conversion
on CPU; the final component arrays are uploaded once to the GPU before time
stepping.  Medium files for both formats can be generated in
`preprocess/prep_medium/`; see [Medium file preparation]
(#medium-file-preparation).

`equivalent_method` is one of `loc` (pointwise interpolation, default),
`har` (harmonic averaging), or `ari` (arithmetic averaging). The former
`tti` equivalent method has been removed and is rejected; TTI media types
(`elastic_tti_thomsen`, `elastic_tti_bond`, and `elastic_aniso_cij`) remain
supported as property formats, including their `dip`/stiffness conversion.
When a `.md2grd` file contains only one layer (`NL == 1`), `har` and `ari`
have no inter-layer interface to average across; the run emits a runtime
warning and the result is the same as `loc`.  For `layer` input, `har`/`ari`
average cells whose four half-grid corners belong to different interface
regions; interface points are excluded from the 81-subpoint average.

Interface/elevation matching and coordinate-node snapping use the legacy
fixed length tolerance `|a - b| < 1.0` (in the model's length units). This
tolerance is not scale-invariant and depends on the length unit: models built
in metres with metre-scale grid spacing are unaffected, while models using
kilometres or grids with spacing far smaller than 1 should take care because
values within 1.0 model unit of an interface or snap coordinate can be
treated as coincident. The fixed value is kept to match the reference
results and is not configurable.

`viscoelastic_iso` media are not supported by the CUDA time-stepping
kernels: configuring them raises an explicit error before the simulation
starts. The configuration schema still describes the viscoelastic fields
for validation:

For `type: "viscoelastic_iso"`, a `viscoelastic` object is required:

| Key | Type | Description |
|---|---|---|
| `type` | string | `gmb` or `graves`. |
| `Qs_freq` | float | Reference frequency for Qs scaling, `> 0`. |
| `number_of_maxwell` | int | Required for `gmb`, `> 0`. |
| `reference_frequency` | float | Required for `gmb`, center frequency (Hz), `> 0`. |
| `min_frequency` | float | Required for `gmb`, lower band edge (Hz), `> 0`. |
| `max_frequency` | float | Required for `gmb`, upper band edge (Hz), `min_frequency <= max_frequency`. |

Medium coefficient storage: the Python `Medium` container keeps physical
density in its `rho` tensor; before time stepping, the simulation converts it
to slowness `1/rho`, which is read by the velocity update kernels.

### Medium input methods

There are four ways to provide material properties, all supported directly
by the simulation.

1. **`code` — built-in synthetic medium.** Python (`cgfd2d/medium.py`)
   defines the properties directly on the computation grid (same formulas
   as the former `Medium::set_code`). There is no interpolation and no
   input file.
2. **`layer` (`.md2lay`) — layered interface description.** The file
   describes horizontal/curved interfaces, each as a set of points with an
   `x` coordinate, an elevation, and base property values plus `_grad` and
   `_pow` columns.  For a point `(x, z)`, active interfaces are those whose
   `x` range contains `x`; the elevation curve is linearly interpolated along
   each active interface and the top-to-bottom interface with elevation
   `>= z` is selected.  The property profile at depth
   `dz = interface_elevation - z` is
   `base + pow(dz, pow) * grad`, with `base`, `grad`, and `pow` linearly
   interpolated along `x`.  Points above the first interface use the first
   active interface's base values.  When `|dz| < 1.0` (the fixed matching
   tolerance described below), `loc` averages the selected side with the
   adjacent upper side; `har`/`ari` average the 81 subpoints of each cell
   whose four half-grid corners lie in different interface regions, excluding
   subpoints that lie on an interface.  A point whose `x` lies outside every
   interface range is an error.  This direct evaluation is implemented in
   Python + CPU torch (`cgfd2d/medium_layer.py`) following the reference C
   layer-media implementation.  `preprocess/prep_medium/` provides
   C-compatible writers and model generators for both `.md2lay` and
   `.md2grd`; see [Medium file preparation](#medium-file-preparation).
3. **`grid` (`.md2grd`) — layered regular-grid table.** The file stores a
   media type, layer count `NL`, the row count `NGz[i]` of each layer, the
   horizontal header `NX MINX DX`, and then `NI * NX` entries grouped by
   layer and row (top to bottom, decreasing elevation) and then by column;
   every entry contains an elevation followed by the property values for that
   media type. Adjacent layers repeat the interface elevation row (the last
   row of layer `i` and the first row of layer `i + 1` have the same
   elevation), which is how the solver identifies interfaces. A layer in the
   file is a writing convention, not a geological classification. At a
   computation point the solver interpolates linearly along `x` on each row
   and then linearly between adjacent rows according to elevation. Above the
   first row or below the last row the first/last row value is used; `x`
   outside `[MINX, MINX + (NX - 1) * DX]` is an error.
   - `loc` uses this pointwise interpolation directly; at a repeated-elevation
     interface row it averages the two sides.
   - `har`/`ari` first fill the pointwise medium, then detect computation
     cells whose four corners lie in different layers. Each such cell is
     subdivided into `(NG_SUB + 1)^2 = 81` subpoints; subpoints lying on an
     interface are excluded, and the remaining values are combined with a
     harmonic (`har`) or arithmetic (`ari`) average. Density is always
     arithmetic averaged; elastic bulk/shear or stiffness parameters follow
     the chosen rule. For anisotropic media, harmonic averaging of `c13` is
     numerically unstable when `c13` is near zero or changes sign across an
     interface (the reciprocal can diverge); such media should use `ari` or
     `loc` instead of `har`.
4. **`import` — NetCDF on the computation grid.** The file `media_px0_pz0.nc`
   already has one value per computation-grid point `(nk, ni)`. It is copied
   loaded into the Python medium tensors without interpolation or equivalent
   averaging; see [NetCDF inputs](#netcdf-inputs) for component names.

The `har` and `ari` cell loops run in Python + CPU torch and scale with the
number of interface-crossing cells times 81 subpoints times the media rows;
`loc` is the pointwise evaluation. There is no `tti` cell-angle averaging or
interface-intersection rotation. The TTI media types remain parameter formats
converted to anisotropic coefficients in the usual way.

### Medium file preparation

`preprocess/prep_medium/` contains Python tools and model generators
following the reference 3-D MATLAB `example/prep_medium` workflow:

- `media_io.py`: `write_layer_file` / `write_grid_file` for C-compatible
  `.md2lay` and `.md2grd` files.  Property names and column order follow
  `cgfd2d.io.media` / the C reference readers; reading is done by
  `cgfd2d.io.media` during simulation setup.
- `gen_1cmp_lay.py`: `one_component` -> `basin_1cmp.md2lay`.
- `gen_aciso_lay.py`: `acoustic_isotropic` -> `basin_ac_iso.md2lay`.
- `gen_eliso_lay.py`: `elastic_isotropic` -> `basin_el_iso.md2lay`.
- `gen_elvti_prem_lay.py`: `elastic_vti_prem` ->
  `basin_el_vti_prem.md2lay`.
- `gen_elvti_lay.py`: `elastic_vti_thomsen` -> `basin_el_vti.md2lay`.
- `gen_elvti_cij_lay.py`: `elastic_vti_cij` -> `basin_el_vti_cij.md2lay`.
- `gen_eltti_lay.py`: `elastic_tti_thomsen` -> `basin_el_tti.md2lay`.
- `gen_eltti_bond_lay.py`: `elastic_tti_bond` ->
  `basin_el_tti_bond.md2lay`.
- `gen_elaniso_lay.py`: `elastic_aniso_cij` (`c11, c13, c15, c33, c35,
  c55`) -> `basin_el_aniso.md2lay`.
- Grid-format generators: `gen_1cmp_grid.py`, `gen_aciso_grid.py`,
  `gen_eliso_grid.py`, `gen_elvti_prem_grid.py`, `gen_elvti_grid.py`,
  `gen_elvti_cij_grid.py`, `gen_eltti_grid.py`,
  `gen_eltti_bond_grid.py`, `gen_elaniso_grid.py`, writing
  `topolay_*.md2grd` for the corresponding media types.

Run them from the repository root:

```bash
python3 preprocess/prep_medium/gen_1cmp_lay.py
python3 preprocess/prep_medium/gen_aciso_lay.py
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_medium/gen_elvti_prem_lay.py
python3 preprocess/prep_medium/gen_elvti_lay.py
python3 preprocess/prep_medium/gen_elvti_cij_lay.py
python3 preprocess/prep_medium/gen_eltti_lay.py
python3 preprocess/prep_medium/gen_eltti_bond_lay.py
python3 preprocess/prep_medium/gen_elaniso_lay.py
python3 preprocess/prep_medium/gen_1cmp_grid.py
python3 preprocess/prep_medium/gen_aciso_grid.py
python3 preprocess/prep_medium/gen_eliso_grid.py
python3 preprocess/prep_medium/gen_elvti_prem_grid.py
python3 preprocess/prep_medium/gen_elvti_grid.py
python3 preprocess/prep_medium/gen_elvti_cij_grid.py
python3 preprocess/prep_medium/gen_eltti_grid.py
python3 preprocess/prep_medium/gen_eltti_bond_grid.py
python3 preprocess/prep_medium/gen_elaniso_grid.py
```

Running the scripts creates the files for direct simulation input:
`preprocess/prep_medium/basin_el_iso.md2lay` with `medium.input: "layer"`
(the runnable example uses this file), the anisotropic layer files
`basin_el_vti.md2lay`, `basin_el_tti.md2lay`, `basin_el_aniso.md2lay`
(with `medium.type` `elastic_vti`/`elastic_aniso`), and the grid files
`topolay_el_iso.md2grd`/`topolay_el_vti.md2grd` with `medium.input: "grid"`.
For another model, adapt a generator script to build the interface/layer
arrays and call `write_layer_file` or `write_grid_file`.  The layered grid
writer receives `ngz`, `nx`, `minx`, `dx`, the `(sum(ngz), nx)` elevation
array, and property arrays of the same shape; adjacent layers repeat the
shared boundary elevation row, as in the C grid table.

### `.md2grd` table format

Tokens (blank/comment lines skipped):

1. Media type (`one_component`, `acoustic_isotropic`, `elastic_isotropic`,
   `elastic_vti_prem`, `elastic_vti_thomsen`, `elastic_vti_cij`,
   `elastic_tti_thomsen`, `elastic_tti_bond`, `elastic_aniso_cij`).
2. Number of layers `NL`.
3. `NL` integers `NGz[0] ... NGz[NL - 1]`, rows per layer; `NI = sum(NGz)`.
4. `NX MINX DX` (number of columns, left `x` coordinate, spacing).
5. `NI * NX` lines/tokens of `elevation prop_1 ... prop_p` ordered by layer,
   by row within each layer (top to bottom), and by increasing column.
   Adjacent layers must have identical elevation rows at their shared
   boundary. Property columns follow the media type:
   - `one_component`: `var`;
   - `acoustic_isotropic`: `rho`, `vp`;
   - `elastic_isotropic`: `rho`, `vp`, `vs`;
   - `elastic_vti_prem`: `rho`, `vph`, `vpv`, `vsv`, `eta`;
   - `elastic_vti_thomsen`: `rho`, `vp0`, `vs0`, `epsilon`, `delta`;
   - `elastic_vti_cij`: `rho`, `c11`, `c33`, `c55`, `c13`;
   - `elastic_tti_thomsen`: `rho`, `vp0`, `vs0`, `epsilon`, `delta`, `dip`;
   - `elastic_tti_bond`: `rho`, `c11`, `c33`, `c55`, `c13`, `dip`;
   - `elastic_aniso_cij`: `rho`, `c11`, `c13`, `c15`, `c33`, `c35`, `c55`.

The simulation restricts the table to the computation grid's x range before
building the medium.

## `source` and `stations`

| Section | Key | Type | Description |
|---|---|---|---|
| `source` | `file` | string | Required path to the JSON source file. |
| `stations` | `file` | string | Optional path to the station JSON file; omit the section for no stations. |

## `receiver_lines` and `snapshots`

Each `receiver_lines` item:

```json
{"name": "line_x_1", "start": [10, 30],
 "increment": [10, 0], "count": 5}
```

`start` and `increment` are 0-based physical grid `[i, k]` values; `count` is
non-negative. Indices in `start` must be `>= 0`. Points outside the grid are
skipped with a warning before the solver starts.

Each `snapshots` item:

```json
{
  "name": "volume",
  "start": [0, 0],
  "count": [61, 41],
  "increment": [1, 1],
  "time_start": 0,
  "time_increment": 25,
  "save_velocity": true,
  "save_stress": true,
  "save_strain": false
}
```

| Key | Type | Description |
|---|---|---|
| `name` | string | Output file base name (`<name>.nc`). |
| `start` | `[int, int]` | Starting physical grid index, `>= 0`. |
| `count` | `[int, int]` | Number of sampled points, `>= 0`. |
| `increment` | `[int, int]` | Grid stride, elements `> 0`. |
| `time_start` | int | First time-loop index to save, `>= 0`. |
| `time_increment` | int | Save interval in time-loop iterations, `> 0`. |
| `save_velocity` | bool | Save `Vx`, `Vz`. |
| `save_stress` | bool | Save stress (`Tii` for acoustic; `Txx`, `Tzz`, `Txz` for elastic). |
| `save_strain` | bool | Save elastic-isotropic strain (`Exx`, `Ezz`, `Exz`); acoustic creates an unpopulated `Eii` variable. |

At least one `save_*` field must be `true`.

## `output`

| Key | Type | Default | Description |
|---|---|---|---|
| `directory` | string | required | Directory for snapshot and station/line NetCDF files. |
| `grid_directory` | string | `directory` | Directory for exported coordinate/metric files. |
| `medium_directory` | string | `directory` | Directory for exported medium files. |
| `export_grid` | bool | `true` | Write `coord_px0_pz0.nc`. |
| `export_metric` | bool | `true` | Write `metric_px0_pz0.nc`. |
| `export_medium` | bool | `true` | Write `media_px0_pz0.nc`. |
| `chunk_steps` | int | `10` | Number of time steps buffered in memory before appending outputs to NetCDF; must be `>= 1`. |

## Output files and time convention

The solver writes:

- `<output.directory>/<snapshot.name>.nc`: NetCDF3 classic with dimensions
  `(time, k, i)`; `time` stores the actual saved time `t_end`, and requested
  variables are included.
- `<output.directory>/<evt>.stations.nc`: station traces with dimensions
  `time`, `station`, `name_len`; variables `time(time)`,
  `station_name(station, name_len)`, `x(station)`, `z(station)`, and each
  component as `(time, station)`. Elastic isotropic media also include
  `Exx/Ezz/Exz`.
- `<output.directory>/<evt>.<line>.nc`: receiver-line traces with dimensions
  `time`, `record`; variables `time(time)`, `seq(record)`, `x(record)`,
  `z(record)`, and each component as `(time, record)`.
- `coord_px0_pz0.nc` and `metric_px0_pz0.nc` in `grid_directory`, and
  `media_px0_pz0.nc` in `medium_directory`, when their export flags are set.

Output files are created before time stepping and appended every
`output.chunk_steps` steps (default `10`), so simulation memory does not grow
with the number of saved frames or trace samples.

No `t=0` state is written. Snapshot and station/line `time` entries are
`t_end = (it + 1)*dt + t0`, starting at `t0 + dt` and ending at
`t0 + steps * dt`. In post-processing, snapshot layer `0` (or
`include_t0=True` for station/line plots) returns an all-zero field at `t0`,
while stored entries start from the first post-step sample.

## Input file formats

### Source `.json`

The 2D source file is a JSON object with the following fields:

| Key | Type | Description |
|---|---|---|
| `event` | string | Event name used in output NetCDF filenames. |
| `coordinate_type` | string | `physical` for physical `x,z` or `index` for absolute grid indices. |
| `mechanism` | string | `force`, `moment`, or `both`. |
| `stf` | object | Source-time function mode: `{"type":"analytic","length":...}` or `{"type":"discrete","dt":...,"nt":...}`. |
| `sources` | list | One object per source. |

Analytic source item:

```json
{
  "x": 300.0,
  "z": -100.0,
  "tstart": 0.0,
  "wavelet": {"type": "ricker", "coefficients": [5.0, 0.08]},
  "moment": {"xx": 1.0e10, "zz": 1.0e10, "xz": 0.0}
}
```

- `wavelet.type` is the wavelet name (`ricker`, `ricker_deriv`, etc.);
  `wavelet.coefficients` is a list of at most 10 numbers, padded with zeros.
- For `mechanism: "force"`, provide `"force": {"x": ..., "z": ...}`.
- For `mechanism: "moment"`, provide `"moment": {"xx": ..., "zz": ...,
  "xz": ...}`.
- For `mechanism: "both"`, provide both objects.

Discrete source item:

```json
{
  "x": 300.0,
  "z": -100.0,
  "tstart": 0.0,
  "samples": {
    "moment_xx": [ ... nt values ... ],
    "moment_zz": [ ... nt values ... ],
    "moment_xz": [ ... nt values ... ]
  }
}
```

For force sources use `force_x`/`force_z`; for `both` provide all five sample
arrays. Each sample array must have exactly `stf.nt` values.

### Station JSON

```json
{
  "coordinate_type": "physical",
  "stations": [
    {"name": "recv01", "x": 340.0, "z": -100.0},
    {"name": "recv02", "x": 370.0, "z": -100.0}
  ]
}
```

| Key | Type | Description |
|---|---|---|
| `coordinate_type` | string | `physical` for physical `x,z` or `index` for absolute grid indices. |
| `stations` | list | Non-empty list of `{"name", "x", "z"}` station entries. Station names must be unique. |

Source and station JSON files have no depth-from-surface field;
`coordinate_type` selects absolute physical coordinates (`physical`) or
absolute grid indices (`index`).  To convert and check a combined set of
points (for example station and source positions) with per-point flags
(`1` = depth below the grid top surface, `0` = already physical), run the
standalone script with one point file:

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid <grid-or-config-json> points.txt \
  --converted-out converted_points.dat \
  --log-out prepare_physical_coordinates.log
```

Each input line is `x z flag` (`1` = depth, `0` = physical; blank/`#` lines
are ignored).  Depth points are converted to absolute physical `z` using the
grid top surface row (`depth_to_axis_values`); physical points stay
unchanged.  Every resulting physical point is checked against the grid
domain.  Depth-converted physical points go to `--converted-out` (default
`converted_points.dat`) as `point_index x z` lines and are also printed to
stdout.  The log file `--log-out` (default
`prepare_physical_coordinates.log`) includes both the converted depth-point
records and the out-of-grid diagnostics; out-of-grid messages are also
printed to stderr with the 1-based point ordinal, source line number, and
resolved physical `(x, z)` coordinates.  `point_index` counts actual input
points only, ignoring comments and blank lines; no separate bad-points data
file is written.  The tool handles physical
points only, not grid-index points or source/station JSON files.
### Layer media `.md2lay`

This format is read directly by the simulation for `medium.input: "layer"`
and written by `preprocess/prep_medium/media_io.py` / model generators
such as `gen_eliso_lay.py`. Tokens (blank/comment lines skipped):

1. Media type (the same names as the `.md2grd` table).
2. Number of interfaces `NI`.
3. For each interface: `npoint`, then `npoint` rows containing
   `x elevation prop prop_grad prop_pow ...` for every base property, sorted
   by increasing `x`.

The layer property at depth `dz = interface_elevation - z` is
`base + pow(dz, pow) * grad`, with `base`, `grad`, and `pow` linearly
interpolated along the interface `x` coordinates.  Interface elevations are
ordered top to bottom; the selected interface's property curve describes the
layer below it until the next interface, and points above the top interface
use the top interface's base values.  The `|a - b| < 1.0` matching tolerance
is used for interface snapping and smoothing as described under
[`medium`](#medium).

### Grid media `.md2grd`

Layered regular-grid table with header `media_type`, `NL`, `NGz[0..NL-1]`,
`NX MINX DX`, followed by `NI * NX` entries (`elevation` + properties)
grouped by layer and row, with repeated boundary elevation rows between
adjacent layers. See [`.md2grd` table format](#md2grd-table-format) and
[Medium file preparation](#medium-file-preparation).

### NetCDF inputs

- `coord_px0_pz0.nc`: `x`, `z` with shape `(k, i)` and
  `count_of_physical_points = [ni, nk]`.
- `metric_px0_pz0.nc`: `jac`, `xi_x`, `xi_z`, `zeta_x`, `zeta_z`.
- `media_px0_pz0.nc` component names by medium:
  - acoustic: `rho`, `kappa`;
  - elastic isotropic: `rho`, `lambda`, `mu`;
  - VTI: `rho`, `c11`, `c13`, `c33`, `c55`;
  - anisotropic: `rho`, `c11`, `c13`, `c15`, `c33`, `c35`, `c55`;
  - viscoelastic GMB import: `rho`, `lambda`, `mu`, `Qp`, `Qs`, `Ylam1`,
    `Ymu1`, ... per Maxwell mechanism.

## Configuration examples

### Boundary blocks

CFSPML on three sides with a free top:

```json
"boundaries": {
  "x_left":   {"type": "cfspml", "number_of_layers": 10, "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 5000.0},
  "x_right":  {"type": "cfspml", "number_of_layers": 10, "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 5000.0},
  "z_bottom": {"type": "cfspml", "number_of_layers": 10, "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 5000.0},
  "z_top":    {"type": "free"}
}
```

ABLEXP instead:

```json
"boundaries": {
  "x_left":   {"type": "ablexp", "number_of_layers": 8, "ref_vel": 5000.0},
  "x_right":  {"type": "ablexp", "number_of_layers": 8, "ref_vel": 5000.0},
  "z_bottom": {"type": "ablexp", "number_of_layers": 8, "ref_vel": 5000.0},
  "z_top":    {"type": "free"}
}
```

Use `{"type": "none"}` for a side without a boundary condition.

### Medium choices

```json
"medium": {"type": "elastic_iso",  "input": "code"}
"medium": {"type": "acoustic_iso", "input": "code"}
"medium": {"type": "elastic_vti",  "input": "code"}
"medium": {"type": "elastic_aniso","input": "code"}
```

Viscoelastic medium:

```json
"medium": {
  "type": "viscoelastic_iso",
  "input": "code",
  "viscoelastic": {
    "type": "gmb",
    "Qs_freq": 1.0,
    "number_of_maxwell": 2,
    "reference_frequency": 5.0,
    "min_frequency": 1.0,
    "max_frequency": 15.0
  }
}
```

or `{"type": "graves", "Qs_freq": 1.0}`.

Imported NetCDF medium:

```json
"medium": {
  "type": "elastic_vti",
  "input": "import",
  "directory": "path/to/import_media_dir"
}
```

Layer file (evaluated directly):

```json
"medium": {
  "type": "elastic_vti",
  "input": "layer",
  "layer_file": "path/to/model.md2lay",
  "equivalent_method": "har"
}
```

```json
"medium": {
  "type": "elastic_aniso",
  "input": "layer",
  "layer_file": "path/to/model.md2lay",
  "equivalent_method": "ari"
}
```

Grid file:

```json
"medium": {
  "type": "elastic_vti",
  "input": "grid",
  "grid_file": "path/to/model.md2grd",
  "equivalent_method": "har"
}
```

```json
"medium": {
  "type": "elastic_aniso",
  "input": "grid",
  "grid_file": "path/to/model.md2grd",
  "equivalent_method": "ari"
}
```

### Grid and metric choices

```json
"grid": {
  "shape": [61, 41],
  "type": "cartesian",
  "origin": [0.0, -400.0],
  "spacing": [10.0, 10.0]
}
```

```json
"grid": {
  "shape": [801, 401],
  "type": "import",
  "directory": "preprocess/prep_grid"
}
```

A simple grid generator is provided in `preprocess/prep_grid/gen_grid.py`.
Its grid counts (`NX`, `NZ`), bottom boundary, and Gaussian mountain
topography are set inside the script; it interpolates linearly between the
bottom boundary and top surface and writes `coord_px0_pz0.nc` in the format
read by `grid.type: "import"`.  The generator does not read the simulation
JSON.  For full elliptic/hyperbolic/parabolic grid
generation, the separate `2d_grid_generate_python` project can produce the
same NetCDF layout.

```json
"metric": {"type": "calculate"}
"metric": {"type": "import", "directory": "path/to/metric_dir"}
```

## Adding a medium

Medium support combines configuration and setup in Python
(`cgfd2d/config/`, `cgfd2d/io/media.py`, `cgfd2d/medium.py`,
`cgfd2d/medium_grid.py`, `cgfd2d/medium_layer.py`) with the CUDA
time-stepping kernels in `src_cuda/cuda/`.

See also [`docs/numerical_methods.md`](numerical_methods.md) for the spatial
and temporal discretization and precision notes.
