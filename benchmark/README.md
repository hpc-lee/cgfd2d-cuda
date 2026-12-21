# Benchmarks and Reference Outputs

This directory contains benchmark configurations, input assets, precomputed
reference outputs, and validation instructions for `cgfd2d-cuda`.

## Reference outputs

Precomputed reference outputs are read from a reference root (default:
`/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline`):

- Elastic isotropic (`b01`-`b09`): `benchmark/gpu_baseline/b01..b09`
- Media cases (`p2_*`, 93 cases): `benchmark/gpu_baseline/p2_*`

The reference outputs are kept unchanged. Use `--ref-root` to select a
different reference directory.

## Cases

### Elastic isotropic cases (`b01`-`b09`)

| Case | Grid | Boundary | Source | Medium |
|---|---|---|---|---|
| b01 | Cartesian | CFSPML | analytic (`ricker_deriv`) | `code` |
| b02 | Cartesian | ABLEXP | analytic (`ricker_deriv`) | `code` |
| b03 | imported topography | CFSPML | analytic (`ricker_deriv`) | `code` |
| b04 | imported topography | ABLEXP | analytic (`ricker_deriv`) | `code` |
| b05 | Cartesian | CFSPML | discrete | `code` |
| b06 | Cartesian | CFSPML | analytic (`ricker_deriv`) | NetCDF import |
| b07 | Cartesian | CFSPML | analytic (`ricker_deriv`) | `.md2lay` |
| b08 | Cartesian | CFSPML | analytic (`ricker_deriv`) | `.md2grd` |
| b09 | imported topography | ABLEXP | discrete | `.md2lay` |

Configurations are in `benchmark/cases/b01_*` through `b09_*`; inputs are in
`benchmark/assets/`; the imported topographic grid is in
`example/grid_import/`. GPU configurations use 1-based `grid_index_start`
values for receiver lines and snapshots; `cgfd2d/config.py` converts them to
0-based indices internally. The b06 configuration includes the
`grid_generation_method.import` key used for its media import path.

### Media cases (`p2_*`): acoustic_iso, elastic_vti, elastic_aniso

93 small-grid cases (61x41, `dt=0.002` s, 100 steps, free top surface,
Cartesian grid) are stored in `benchmark/cases/p2_*/config.json`, with
metadata in `benchmark/cases_phase2_manifest.json` and assets in
`benchmark/assets/phase2/`.

- **22 `acoustic_iso` cases**: code (4 boundary x analytic/discrete moment
  combinations + 2 force-source cases), NetCDF import (4 combinations), layer
  `acoustic_isotropic` (`loc`/`har`/`ari`, both boundaries, analytic/
  discrete), grid `acoustic_isotropic` (`loc`/`har`/`ari`, both boundaries,
  analytic/discrete).
- **28 `elastic_vti` cases**: code (4 combinations + 2 force-source), import
  (4 combinations), layer/grid formats `elastic_vti_prem`,
  `elastic_vti_thomsen`, `elastic_vti_cij` x `loc`/`har`/`ari`; CFSPML/ABLEXP
  boundaries and analytic/discrete/force sources.
- **43 `elastic_aniso` cases**: code (4 combinations + 2 force-source),
  import (4 combinations), direct layer/grid formats `elastic_aniso_cij`,
  `elastic_tti_thomsen`, `elastic_tti_bond` x `loc`/`har`/`ari`;
  layer/grid isotropic inputs with `loc`/`har`/`ari`/`tti`, layer VTI inputs
  with `loc`/`har`/`ari`/`tti`, and grid VTI inputs with `loc`/`har`/`ari`;
  CFSPML/ABLEXP boundaries and analytic/discrete/force sources.

The per-category counts are also printed in `benchmark/COMPARISON.md`.

## Running

Run from the repository root (all runs serial, one at a time):

```bash
python3 -m cgfd2d benchmark/cases/b01_cart_cfspml_analytic_code/config.json --quiet
python3 -m cgfd2d benchmark/cases/p2_acoustic_code_loc_cfspml_analytic/config.json --quiet
```

Or run all 93 media cases serially:

```bash
python3 benchmark/run_phase2_cases.py
```

Each run writes to `benchmark/output/<case>/`: coordinate, metric and media
NetCDF files, the snapshot NetCDF (`volume.nc` or `volume_vel.nc`), and
station/line SAC files (`event_p2.*.sac` or `event_bench.*.sac`).

## Comparing with reference outputs

```bash
python3 tests/compare_baselines.py --all \
    --ref-root /data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline \
    --new-root benchmark/output \
    --report benchmark/COMPARISON.md
```

The report computes per-component `max_abs / max|ref|` and relative L2
`||err||_2 / ||ref||_2` with target `<= 5e-5` and upper limit `<= 1e-4`;
thresholds are not relaxed.

Output convention and alignment:

- Candidate outputs sample after RK stages and ABLEXP damping
  (`S1..S_nt_total`), snapshot times use `t_end=(it+1)*dt`, no `t=0`
  snapshot is written, and SAC traces have `nt_total` samples with
  `delta=dt`, `b=0`, `e=delta*(npts-1)`.
- Reference outputs use pre-time-step sampling (`[S0, S0, S1, ..., S_{N-2}]`
  for SAC; snapshot times `it*dt`) and are kept unchanged.
- SAC alignment: candidate sample `k` <-> reference sample `k+2` (offset 2),
  comparing the common `N-2` overlap; reference first 2 and candidate last
  2 samples are unpaired/excluded. Headers are compared directly.
- Snapshot `time`: candidate time = reference time + `dt`; reference time is
  shifted by `+dt` before comparison.
- Snapshot fields: reference frames store pre-RK states and candidate frames
  store post-step states; since snapshot stride > 2, no constant frame offset
  aligns them. Fields are structurally checked and marked N/A for numeric
  comparison; thresholds are unchanged for all compared components.

## Results

All 102 cases (9 elastic isotropic + 93 media) pass structural checks and
all compared components are within the target `<= 5e-5` (snapshot fields are N/A
per the alignment note above; structures are checked).

- Elastic isotropic (`b01`-`b09`): worst `max_abs/max|ref| = 3.588474e-05`
  (b01/b07/b08 receiver-line `Txz`), worst `rel_L2 = 1.767434e-05` (b06).
- Media cases (`p2_*`):

| Medium | Cases | Worst max_abs/max|ref| | Worst rel_L2 | Passed/Failed |
|---|---|---|---|---|
| `acoustic_iso` | 22 | 4.124528e-06 | 1.650663e-06 | 22/0 |
| `elastic_vti` | 28 | 6.740574e-06 | 3.859172e-06 | 28/0 |
| `elastic_aniso` | 43 | 6.277926e-06 | 3.596506e-06 | 43/0 |

Coordinate, metric, media and aligned snapshot `time` variables match the
reference outputs with `0.0` error in every case. Waveform residuals are
small floating-point differences from host/device arithmetic order. No
compared component exceeds `5e-5`, and no threshold was relaxed. Snapshot
field variables are not numerically compared because reference saved states
cannot be index-aligned to candidate frames by a constant frame offset.

## Unsupported features

The following features are excluded from the benchmark cases because they
are not implemented in `cgfd2d-cuda`:

- `elastic_viscoelastic_iso` (`Graves Qs`, `GMB`): viscoelastic attenuation
  kernels are absent; configurations are rejected.
- Snapshot `save_strain` for non-elastic-isotropic media: strain is computed
  only for `elastic_iso`; acoustic `Eii` is not implemented and VTI/aniso
  snapshot strain is not implemented.
- Direct anisotropic (`aniso_cij`/`elastic_tti_thomsen`/`elastic_tti_bond`)
  layer/grid inputs with `equivalent_medium_method="tti"`: unsupported no-op.
- `elastic_vti` with `equivalent_medium_method="tti"`: rejected.
- `elastic_aniso` with VTI grid media and `equivalent_medium_method="tti"`:
  unsupported dispatch combination.
- Binary media input (`medium.input_way = "binfile"`): not implemented.
