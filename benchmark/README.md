# GPU Benchmark Cases and Accuracy Reports

This directory contains the benchmark configurations for `cgfd2d-cuda` and
the script-generated comparison against the original CUDA solver baselines.

## Reference baselines

Reference outputs are produced by the unmodified original CUDA solver in
`/data/lihl/code/gpu-CGFD2D-elastic` and stored in its repository:

- Phase 1 (`b01`-`b09`): `benchmark/gpu_baseline/b01..b09`
- Phase 2 media cases (`p2_*`, 93 cases):
  `benchmark/gpu_baseline/p2_*`

The task-2 `b01`-`b09` baseline outputs (~229 MB) are read from the external
repository path. The 93 small-grid `p2_*` reference outputs are stored in the
same external repository and were generated serially by its
`benchmark/run_phase2_gpu_baselines.py`.

## Cases

### Phase 1 (`b01`-`b09`): elastic_iso

| Case | Grid | Boundary | Source | Medium |
|---|---|---|---|---|
| b01 | Cartesian | CFSPML | analytic (`ricker_deriv`) | `code` |
| b02 | Cartesian | ABLEXP | analytic (`ricker_deriv`) | `code` |
| b03 | imported (topography) | CFSPML | analytic (`ricker_deriv`) | `code` |
| b04 | imported (topography) | ABLEXP | analytic (`ricker_deriv`) | `code` |
| b05 | Cartesian | CFSPML | discrete | `code` |
| b06 | Cartesian | CFSPML | analytic (`ricker_deriv`) | NetCDF import |
| b07 | Cartesian | CFSPML | analytic (`ricker_deriv`) | `.md2lay` |
| b08 | Cartesian | CFSPML | analytic (`ricker_deriv`) | `.md2grd` |
| b09 | imported (topography) | ABLEXP | discrete | `.md2lay` |

The `b01`-`b09` configs preserve the GPU solver's 1-based
`grid_index_start` convention for receiver lines and snapshots
(`cgfd2d/config.py` subtracts 1 internally, matching original CUDA
`par_t.cu`). The b06 workaround key `grid_generation_method.import` is
retained.

### Phase 2 (`p2_*`): acoustic_iso, elastic_vti, elastic_aniso

93 small-grid cases (61x41, dt=0.002 s, 100 steps, top free surface,
Cartesian grid) are stored in `benchmark/cases/p2_*/config.json`, with the
manifest in `benchmark/cases_phase2_manifest.json` and assets in
`benchmark/assets/phase2/`. They cover the combinations actually supported by
the original CUDA media/solver code:

- **22 acoustic_iso cases**
  - code (4 boundary x analytic/discrete moment combos + 2 force-source cases)
  - NetCDF import (4 boundary x analytic/discrete combos)
  - layer `acoustic_isotropic` (`loc`/`har`/`ari`, both boundaries, analytic/discrete)
  - grid `acoustic_isotropic` (`loc`/`har`/`ari`, both boundaries, analytic/discrete)
- **28 elastic_vti cases**
  - code (4 combos + 2 force-source)
  - NetCDF import (4 combos)
  - layer formats `elastic_vti_prem`, `elastic_vti_thomsen`,
    `elastic_vti_cij` x `loc`/`har`/`ari`
  - grid formats `elastic_vti_prem`, `elastic_vti_thomsen`,
    `elastic_vti_cij` x `loc`/`har`/`ari`
  - boundaries CFSPML/ABLEXP and analytic/discrete/force sources distributed
    across the matrix
- **43 elastic_aniso cases**
  - code (4 combos + 2 force-source)
  - NetCDF import (4 combos)
  - layer direct anisotropic formats `elastic_aniso_cij`,
    `elastic_tti_thomsen`, `elastic_tti_bond` x `loc`/`har`/`ari`
  - grid versions of the same direct formats x `loc`/`har`/`ari`
  - layer/grid isotropic (`elastic_isotropic`) inputs with
    `loc`/`har`/`ari`/`tti`; layer VTI (`elastic_vti_thomsen`) inputs with
    `loc`/`har`/`ari`/`tti`; grid VTI inputs with `loc`/`har`/`ari`
  - boundaries CFSPML/ABLEXP and analytic/discrete/force sources distributed
    across the matrix

The per-category counts are also generated in `benchmark/COMPARISON.md`
(Phase-2 case coverage table).

## Running

Run from the repository root (all runs serial, one at a time):

```bash
python3 -m cgfd2d benchmark/cases/b01_cart_cfspml_analytic_code/config.json --quiet
python3 -m cgfd2d benchmark/cases/p2_acoustic_code_loc_cfspml_analytic/config.json --quiet
```

Or run all 93 phase-2 cases serially:

```bash
python3 benchmark/run_phase2_cases.py
```

Each run writes to `benchmark/output/<case>/`: coordinate, metric and media
NetCDF files, the snapshot NetCDF (`volume.nc` or `volume_vel.nc`), and
station/line SAC files (`event_p2.*.sac` or `event_bench.*.sac`).

## Comparing with the GPU baseline

```bash
python3 tests/compare_baselines.py --all \
    --ref-root /data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline \
    --new-root benchmark/output \
    --report benchmark/COMPARISON.md
```

The report computes per-component `max_abs / max|ref|` and relative L2
`||err||_2 / ||ref||_2` with target `<= 5e-5` and upper limit `<= 1e-4`.
Thresholds are not relaxed.

Output convention and alignment against the unchanged GPU baseline:

- `cgfd2d-cuda` now follows the CPU save convention: sampling happens after
  RK stages and ABLEXP damping (`S1..S_nt_total`), snapshot times use
  `t_end=(it+1)*dt` and no `t=0` snapshot is written; SAC traces have
  `nt_total` samples with `delta=dt`, `b=0`, `e=delta*(npts-1)`.
- The original CUDA baseline sampled pre-RK (`[S0, S0, S1, ..., S_{N-2}]`
  for SAC; snapshot times `it*dt`). The baseline and original solver were
  not modified.
- SAC alignment: new sample `k` ↔ baseline sample `k+2` (offset 2),
  comparing the common `N-2` overlap; baseline first 2 and new last 2
  samples are unpaired/excluded. Headers are compared directly.
- Snapshot `time`: new time = baseline time + `dt`; baseline time is
  shifted by `+dt` before comparison.
- Snapshot fields: baseline stores pre-RK states while new output stores
  post-step states; since snapshot stride > 2 no constant frame offset
  aligns them. Fields are structurally checked and marked N/A for numeric
  comparison; thresholds are unchanged for all compared components.

## Results (script-generated in COMPARISON.md)

All 102 cases (9 phase-1 + 93 phase-2) pass structural checks and all
compared components are within the target `<= 5e-5` (snapshot fields are
N/A per the alignment note above; structures are checked).

Phase-1 (`b01`-`b09`): worst `max_abs/max|ref| = 3.588474e-05`
(b01/b07/b08 receiver-line `Txz`), worst `rel_L2 = 1.767434e-05` (b06).

Phase-2 (`p2_*`):

| Medium | Cases | Worst max_abs/max|ref| | Worst rel_L2 | Passed/Failed |
|---|---|---|---|---|
| acoustic_iso | 22 | 4.124528e-06 | 1.650663e-06 | 22/0 |
| elastic_vti | 28 | 6.740574e-06 | 3.859172e-06 | 28/0 |
| elastic_aniso | 43 | 6.277926e-06 | 3.596506e-06 | 43/0 |

Coordinate, metric, media and aligned snapshot `time` variables match the
GPU baseline bitwise (`0.0` error) in every case. Waveform residuals are
small floating-point differences from host/device arithmetic order (the
same mechanism as phase 1). No compared component exceeds `5e-5`, so no
fix rounds were required and no threshold was relaxed. Snapshot field
variables are not numerically compared because the old baseline's saved
states cannot be index-aligned by a constant frame offset.

## Unsupported features (not added)

These features are not supported by the original CUDA solver or are not
implemented in the refactored solver, and are therefore excluded from the
accuracy cases:

- `elastic_viscoelastic_iso` (`Graves Qs`, `GMB`): original CUDA only parses
  configuration/allocates placeholder fields; attenuation kernels are
  commented out/no-op. Per the user instruction, viscoelastic work is not
  done; the refactored extension rejects viscoelastic configurations.
- Snapshot `save_strain` for non-elastic-isotropic media: original CUDA
  computes Exx/Ezz/Exz only for `elastic_iso` (`io_snap_nc_put` branch);
  acoustic `Eii` snapshot output is an unimplemented stub in original CUDA
  (`need to implement`), and VTI/aniso snapshot strain is not implemented.
- Direct anisotropic (`aniso_cij`/`elastic_tti_thomsen`/`elastic_tti_bond`)
  layer/grid inputs with `equivalent_medium_method="tti"`: original CUDA
  code contains a `// TODO: tti equivalent medium for tti` no-op.
- `elastic_vti` media type with `equivalent_medium_method="tti"`:
  original CUDA layer/grid dispatchers reject this method.
- `elastic_aniso` with VTI grid media input and `equivalent_medium_method
  ="tti"`: original CUDA `media_grid2model_el_aniso` mis-dispatches to
  `parametrization_grid_el_iso_tti`; our probe of the unmodified original
  solver exits with SIGSEGV. (The CPU refactor's corrected `vti_tti` path
  remains in the refactored host code but is not used against a GPU
  baseline.)
- Binary media input (`medium.input_way = "binfile"`): supported by the
  original CUDA media reader, but not part of the benchmark scope and not
  implemented in `cgfd2d-cuda`.
