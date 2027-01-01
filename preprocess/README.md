# cgfd2d-cuda Preprocessing

`preprocess/` is the preparation/example stage of `cgfd2d-cuda`.  The
repository is organized as three stages:

- `preprocess/`: example simulation inputs and preparation tools (medium
  files, coordinates, source/station inputs).
- `cgfd2d/`: the simulation runtime package (`python3 -m cgfd2d CONFIG`).
- `post/`: post-processing helpers and plotting scripts for NetCDF outputs.

Simulation output is written to the directory selected by `output.directory`
in the JSON configuration (the example uses `output/` at the repository
root), not inside `preprocess/`.

## Contents

- `config.json`: self-consistent default example: imported 5001 x 3001
  curvilinear grid (flat free surface), homogeneous elastic isotropic medium
  (`rho=1500`, `vp=3000`, `vs=1700`), 40-layer CFSPML (400 m; inside the 5001 x 3001 grid, effective x interior 4921 points) on left/right/bottom
  plus a free top, an explosion moment source at `(25000, -15000) m` with a
  5 Hz Ricker wavelet, 17 surface and 7 vertical stations, 3000 steps at
  `dt = 0.002 s`, and velocity snapshots every 100 steps.
- `source.json`, `station.json`: source and station definitions used by
  `config.json`.
- `prep_grid/`: configuration-driven curvilinear grid generator:
  - `config.json`: grid parameters (5001 x 3001 points, 10 m spacing, flat
    bottom boundary, `flag_topo: 0` for the flat example top; the retained
    two-Gaussian topography `x0=15000`, `x1=35000`, `a=3000`, `h=4000` is
    enabled when `flag_topo` is 1; output directory).
  - `gen_grid.py`: reads `config.json` (or `--config FILE`), builds the
    linearly interpolated grid between the bottom boundary and the topography
    top surface, validates the configuration and Jacobian, and writes
    `coord_px0_pz0.nc` and `grid.png`.
- `prep_source/gen_source.py`: generates `source.json` from the source
  parameters set at the top of the script (event name, position, analytic
  Ricker wavelet, moment/force mechanism).  Run:
  ```bash
  python3 preprocess/prep_source/gen_source.py
  python3 preprocess/prep_source/gen_source.py --output some_source.json
  ```
- `prep_station/gen_station.py`: generates `station.json` from the station
  layout set at the top of the script (line of stations, count, spacing,
  depth).  Run:
  ```bash
  python3 preprocess/prep_station/gen_station.py
  python3 preprocess/prep_station/gen_station.py --output some_station.json
  ```
- `prep_medium/`: medium-file preparation package, following the reference
  3-D MATLAB `example/prep_medium` model-generation workflow:
  - `media_io.py`: write C-compatible `.md2lay` and `.md2grd` files for all
    media types (property order follows the C readers).  Reading is handled
    by `cgfd2d.io.media` at simulation time.
  - `gen_1cmp_lay.py`: `one_component` -> `basin_1cmp.md2lay`.
  - `gen_aciso_lay.py`: `acoustic_isotropic` -> `basin_ac_iso.md2lay`.
  - `gen_eliso_lay.py`: `elastic_isotropic` -> `basin_el_iso.md2lay`.
  - `gen_elvti_prem_lay.py`: `elastic_vti_prem` ->
    `basin_el_vti_prem.md2lay`.
  - `gen_elvti_lay.py`: `elastic_vti_thomsen` ->
    `basin_el_vti.md2lay`.
  - `gen_elvti_cij_lay.py`: `elastic_vti_cij` ->
    `basin_el_vti_cij.md2lay`.
  - `gen_eltti_lay.py`: `elastic_tti_thomsen` ->
    `basin_el_tti.md2lay`.
  - `gen_eltti_bond_lay.py`: `elastic_tti_bond` ->
    `basin_el_tti_bond.md2lay`.
  - `gen_elaniso_lay.py`: `elastic_aniso_cij` (2-D CIJ including
    `c15`/`c35`) -> `basin_el_aniso.md2lay`.
  - Grid-format generators one per media type:
    `gen_1cmp_grid.py`, `gen_aciso_grid.py`, `gen_eliso_grid.py`,
    `gen_elvti_prem_grid.py`, `gen_elvti_grid.py`,
    `gen_elvti_cij_grid.py`, `gen_eltti_grid.py`,
    `gen_eltti_bond_grid.py`, `gen_elaniso_grid.py`, writing
    `topolay_1cmp.md2grd`, `topolay_ac_iso.md2grd`,
    `topolay_el_iso.md2grd`, `topolay_el_vti_prem.md2grd`,
    `topolay_el_vti.md2grd`, `topolay_el_vti_cij.md2grd`,
    `topolay_el_tti.md2grd`, `topolay_el_tti_bond.md2grd`, and
    `topolay_el_aniso.md2grd`.
  - `model_common.py`: shared basin geometry, interface helpers, and grid
    row construction.
  - All nine C-supported media types (`one_component`,
    `acoustic_isotropic`, `elastic_isotropic`, `elastic_vti_prem`,
    `elastic_vti_thomsen`, `elastic_vti_cij`, `elastic_tti_thomsen`,
    `elastic_tti_bond`, `elastic_aniso_cij`) have both `.md2lay` and
    `.md2grd` generator scripts and ready-to-use files.
- `prepare_physical_coordinates.py`: standalone converter/checker for
  station/source point files with depth flags.

## Run the example

From the repository root, generate the grid and inputs, run, and plot:

```bash
python3 preprocess/prep_grid/gen_grid.py
python3 preprocess/prep_source/gen_source.py
python3 preprocess/prep_station/gen_station.py
CUDA_VISIBLE_DEVICES=0 python3 -m cgfd2d preprocess/config.json
python3 post/plot_example.py
```

The default example uses physical coordinates only:

| Item | Default value |
|---|---|
| Grid | imported curvilinear `5001 x 3001`, spacing 10 m, `x = 0..50000 m`, `z = -30000..0 m` (flat free surface `z = 0`); 40-layer CFSPML (400 m) is inside these points, leaving an effective x interior of 4921 points (5001 - 80) |
| Source | `(25000, -15000) m`, `Mxx = Mzz = 1e10`, Ricker `f0 = 5 Hz`, delay `0.2 s` |
| Stations | 17 surface stations `h00..h16` at `z = 0`, `x = 5000..45000 m` (step 2500 m); 7 vertical stations `v00..v06` at `x = 25000 m`, `z = -2000..-14000 m` (step -2000 m) |
| Medium | homogeneous `elastic_iso`, `rho = 1500`, `vp = 3000`, `vs = 1700` |
| Time and snapshot | `dt = 0.002 s`, 6000 steps (12 s); full-grid `5001 x 3001` sampled every 5 grid points (`1001 x 601` points), velocity only (`Vx`, `Vz`) every 100 steps (0.2 s), 60 frames, about 0.3 GB |
| Runtime | about 2-4 minutes on one NVIDIA A40 (6000 steps plus about 0.3 GB snapshot I/O) |

The generated grid files (`preprocess/prep_grid/coord_px0_pz0.nc`,
`preprocess/prep_grid/grid.png`) and the `output/` directory are ignored by
git.  The solver writes `coord_px0_pz0.nc`, `metric_px0_pz0.nc`,
`media_px0_pz0.nc`, `volume.nc`, and `event_example.stations.nc` to
`output/`; `post/plot_example.py` writes `post/example_figure.png`.

Snapshot output is controlled by `snapshots[0].time_increment` and the
spatial `increment`: the default saves velocity only (`save_velocity: true`,
`save_stress: false`, `save_strain: false`) every 100 steps (0.2 s) with
`time_start = 99` and `increment = [5, 5]`, producing 60 frames through
12 s.  Each frame samples `1001 x 601 = 601,601` points; with `Vx` and `Vz`
this is about 4.8 MB per frame, about 0.29 GB (`0.27 GiB`) total.  Increase
the time or spatial interval to save less; set `save_stress: true` if stress
is also needed.  The 5 Hz source has a shear wavelength of 1700/5 = 340 m,
about 34 grid points per wavelength at `dx = 10 m` (about 17 points at
10 Hz).

## Medium files

The simulation supports five `medium.input` ways: `homogeneous`, `import`,
`grid` (`.md2grd`), `layer` (`.md2lay`), and `binfile` (raw float32 fields).
A homogeneous medium is configured directly in the `medium` JSON section
with `"input": "homogeneous"` and scalar properties (`rho`, `vp`, `vs`,
etc.); no medium file is needed.  The default example uses a homogeneous
medium (`rho=1500`, `vp=3000`, `vs=1700`).  A layered configuration example:

```json
"medium": {
  "type": "elastic_iso",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_iso.md2lay",
  "equivalent_method": "loc"
}
```

To regenerate the grid from `preprocess/prep_grid/config.json`:

```bash
python3 preprocess/prep_grid/gen_grid.py
python3 preprocess/prep_grid/gen_grid.py --config some_config.json
```

The generator writes `coord_px0_pz0.nc` and `grid.png` to the
`grid_export_dir` field of the configuration.  Set `flag_topo: 0` for a
horizontal top (default example) or `flag_topo: 1` for the retained
two-Gaussian topography, then rerun
`python3 preprocess/prep_grid/gen_grid.py` to regenerate the grid.  The
imported-grid simulation configuration uses `"type": "import"` and
`"directory": "preprocess/prep_grid"`.

To regenerate the example medium files:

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

The layered `.md2lay` format stores a media type, the number of interfaces,
and for each interface its point count followed by
`xloc elevation prop prop_grad prop_pow ...` rows.  The layered grid
`.md2grd` format stores `media_type`, `NL`, `NGz[0..NL-1]`, `NX MINX DX`,
and `elevation prop ...` rows; adjacent layers repeat the shared boundary
elevation row.  `media_io.py` validates and writes both formats in the same
token order as the C reference readers.  To use the grid file instead of the
layer file, set:

```json
"medium": {
  "type": "elastic_iso",
  "input": "grid",
  "grid_file": "preprocess/prep_medium/topolay_el_iso.md2grd",
  "equivalent_method": "loc"
}
```

Anisotropic media are also supplied through medium files.  For example:

```json
"medium": {
  "type": "elastic_vti",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_vti.md2lay",
  "equivalent_method": "loc"
}
```

```json
"medium": {
  "type": "elastic_aniso",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_tti.md2lay",
  "equivalent_method": "har"
}
```

```json
"medium": {
  "type": "elastic_aniso",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_aniso.md2lay",
  "equivalent_method": "loc"
}
```

`basin_el_vti_prem.md2lay` uses `elastic_vti_prem` fields
(`rho, vph, vpv, vsv, eta`), `basin_el_vti.md2lay` uses
`elastic_vti_thomsen` (`rho, vp0, vs0, epsilon, delta`),
`basin_el_vti_cij.md2lay` uses `elastic_vti_cij`
(`rho, c11, c33, c55, c13`), `basin_el_tti.md2lay` adds `dip`
(`elastic_tti_thomsen`), `basin_el_tti_bond.md2lay` uses
`elastic_tti_bond` (`rho, c11, c33, c55, c13, dip`), and
`basin_el_aniso.md2lay` uses the 2-D CIJ anisotropic fields
(`rho, c11, c13, c15, c33, c35, c55`).  The field order matches the C
reader for every media type.  Every media type also has a grid-format
equivalent `topolay_*.md2grd` file used with `input: "grid"`.

## Physical-coordinate preparation

`prepare_physical_coordinates.py` converts depth-type station/source points
to absolute physical `z` and checks points against the grid domain:

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid preprocess/config.json points.dat
```

## Create your own model

Edit `config.json`, `source.json`, and `station.json` directly (or place
your own files elsewhere and reference them in `config.json`).  Update
`output.directory` to wherever outputs should be written.  For a different
medium, adapt a script in `prep_medium/` or write a new `.md2lay`/`.md2grd`
file with `prep_medium.media_io` and reference it from `medium`.  See
[`../docs/user_manual/manual_CGFD2D.pdf`](../docs/user_manual/manual_CGFD2D.pdf)
for all configuration options and numerical methods.
