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
| `input` | string | `code`, `import`, or `grid`. |

Input-specific fields:

- `input: "code"` uses the built-in synthetic medium definitions.
- `input: "import"` requires `directory` containing `media_px0_pz0.nc`.
- `input: "grid"` requires `grid_file` (a `.md2grd` layered regular-grid media table) and accepts optional `equivalent_method` (default `"loc"`).

The simulation accepts only these three input modes. Python reads the
`.md2grd` table (`cgfd2d/io/media.py`) or imported `media_px0_pz0.nc`
components (`cgfd2d/io/netcdf.py`) and passes the arrays to the extension's
`build_medium`, which performs the pointwise grid interpolation and
`loc`/`har`/`ari` averaging on the grid. A layered `.md2lay`
file is used only as an input to the standalone conversion script before a
run; see [Medium input methods](#medium-input-methods). Setting
`medium.input` to `"layer"` (or supplying `layer_file`) is rejected with a
message pointing to the converter.

`equivalent_method` is one of `loc` (pointwise interpolation, default),
`har` (harmonic averaging), or `ari` (arithmetic averaging). The former
`tti` equivalent method has been removed and is rejected; TTI media types
(`elastic_tti_thomsen`, `elastic_tti_bond`, and `elastic_aniso_cij`) remain
supported as property formats, including their `dip`/stiffness conversion.
When `grid_file` contains only one layer (`NL == 1`), `har` and `ari` have
no inter-layer interface to average across; the run emits a runtime warning
and the result is the same as `loc`.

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

Medium coefficient storage: the C++ `Medium` object keeps physical density
in its `rho` array; before time stepping, the simulation converts it to
slowness `1/rho`, which is read by the velocity update kernels.

### Medium input methods

There are four conceptual ways to provide material properties. Only `code`,
`import`, and `grid` are simulation inputs; layer descriptions are converted
to a grid table outside the simulation.

1. **`code` — built-in synthetic medium.** C++ defines the properties
   directly on the computation grid (`Medium::set_code`). There is no
   interpolation and no input file.
2. **Layer description (`.md2lay`) — external converter only.** The file
   describes horizontal/curved interfaces, each as a set of points with an
   `x` coordinate, an elevation, and base property values plus `_grad` and
   `_pow` columns. The standalone `cgfd2d-prepare-medium layer` command
   evaluates each layer's property profile
   `base + (interface_elevation - z)^pow * grad`, samples it onto a regular
   `x` grid and vertically within each layer, and writes a `.md2grd` table.
   Each `.md2lay` layer becomes one `.md2grd` layer whose first and last rows
   lie exactly on the adjacent interfaces. The simulation itself never reads
   `.md2lay` files and performs no layer lookup; this conversion is the only
   medium processing performed in Python and runs outside the simulation.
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
   directly into the C++ medium arrays without interpolation or equivalent
   averaging; see [NetCDF inputs](#netcdf-inputs) for component names.

The `har` and `ari` cell loop runs in C++ and scales with the number of
interface-crossing cells times 81 subpoints times the media rows; `loc` is the
pointwise table interpolation. There is no `tti` cell-angle averaging or
interface-intersection rotation. The TTI media types remain parameter formats
converted to anisotropic coefficients in the usual way.

### Standalone medium conversion

The conversion tool is a standalone Python/torch module in the package
(`cgfd2d/prepare_medium.py`, console command `cgfd2d-prepare-medium`). It is
not part of simulation startup.

Convert a layer file to a `.md2grd` table:

```bash
python3 -m cgfd2d.prepare_medium layer model.md2lay model.md2grd \
    --vertical-spacing 10
# or, after installation:
cgfd2d-prepare-medium layer model.md2lay model.md2grd --vertical-spacing 10
```

Important options for `layer`:

- `--vertical-spacing D` (default `10`, in elevation units): for each layer
  the number of vertical samples is
  `max(2, ceil(max_x(top(x) - bottom(x)) / D) + 1)`. Smaller values increase
  vertical sampling density and reduce sampling error for nonlinear property
  profiles; `--samples-per-layer N` (`N >= 2`) fixes the sample count for
  every layer instead. Both interfaces (top/bottom of a layer) are always
  sampled exactly, and the output writes one `.md2grd` layer per `.md2lay`
  layer with `NGz[i]` equal to its sample count.
- `--bottom-elevation Z`: constant bottom elevation for the last layer. By
  default the last layer extends below its last interface by
  `max(100, previous-layer vertical span)`; set this option explicitly when
  properties with nonzero gradients must be preserved down to a specific
  depth.
- `--dx DX`, `--x-min XMIN`, `--x-max XMAX`: output horizontal columns. By
  default the converter uses the common uniform interface `x` grid when all
  interfaces share it; otherwise `--dx` is required, and the default range is
  the intersection of all interface `x` ranges. Interface elevation and
  property profiles are linearly resampled at the output columns.

Convert a raw regular Cartesian-grid medium (for example a `.bin` property
array) to a `.md2grd` table:

```bash
python3 -m cgfd2d.prepare_medium regular model.bin model.md2grd \
    --media-type elastic_isotropic --nx 201 --nz 101 \
    --x0 0 --dx 10 --z0 0 --dz 10 --z-order descending \
    --fields rho,vp,vs --layout zxf --dtype float32 --byte-order little
```

The input is a headerless contiguous binary array with axes `z` (vertical),
`x` (horizontal), and `f` (property channel), in the order named by
`--layout` (any permutation of `z`, `x`, `f`; default `zxf`). `--fields`
lists property names in file channel order; it must match the media type's
property set, and the output is written in the media type's canonical column
order. `--dtype` is `float32` or `float64`; `--byte-order` is `little` or
`big`. The vertical coordinates are `z0 + k*dz` for `--z-order ascending`
(first sample at the bottom) and `z0 - k*dz` for `descending` (first sample
at the top). The converter orders the `nz` sample heights from top to bottom
and writes each adjacent pair of heights as one layer of two rows: the upper
height with its properties, then the lower height with its properties. Thus
`NL = nz - 1`, every `NGz[i] = 2`, and adjacent layers repeat the shared
boundary height row. This mechanical conversion lets `har` and `ari` treat
every input sample height as an interface between rows; no manual geological
layer partition is needed. Consequently, for regular-grid input every
adjacent pair of sample heights is treated as an interface: `har`/`ari`
subdivide and average every computation cell crossed by these rows. For a
uniform medium this has no effect; for a vertically graded medium it adds one
extra per-cell averaging pass compared with `loc` (and can slightly smooth
gradients). Because all interfaces produced this way are horizontal (the
elevation is constant across columns), `tti`-style angle averaging would not
be meaningful (and `tti` is removed).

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
python3 -m cgfd2d.prepare_physical_coordinates \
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
### Layer media `.md2lay` (converter input only)

The simulation no longer parses this format; it is read only by
`cgfd2d-prepare-medium layer`. Tokens (blank/comment lines skipped):

1. Media type (the same names as the `.md2grd` table).
2. Number of interfaces `NI`.
3. For each interface: `npoint`, then `npoint` rows containing
   `x elevation prop prop_grad prop_pow ...` for every base property, sorted
   by increasing `x`.

The layer property at depth `dz = interface_elevation - z` is
`base + pow(dz, pow) * grad`, with `base`, `grad`, and `pow` linearly
interpolated along the interface `x` coordinates.

### Grid media `.md2grd`

Layered regular-grid table with header `media_type`, `NL`, `NGz[0..NL-1]`,
`NX MINX DX`, followed by `NI * NX` entries (`elevation` + properties)
grouped by layer and row, with repeated boundary elevation rows between
adjacent layers. See [`.md2grd` table format](#md2grd-table-format) and
[Standalone medium conversion](#standalone-medium-conversion).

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

Grid file (convert `.md2lay` first with `cgfd2d-prepare-medium layer`):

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
  "shape": [61, 41],
  "type": "import",
  "directory": "example/my_model/inputs/grid"
}
```

```json
"metric": {"type": "calculate"}
"metric": {"type": "import", "directory": "path/to/metric_dir"}
```

## Adding a medium

Medium support combines configuration and setup in Python
(`cgfd2d/config/`, `cgfd2d/io/media.py`, `cgfd2d/boundary.py`) with the
medium container and pointwise evaluation in `src_cuda/host/` and the CUDA
time-stepping kernels in `src_cuda/cuda/`.

See also [`docs/numerical_methods.md`](numerical_methods.md) for the spatial
and temporal discretization and precision notes.
