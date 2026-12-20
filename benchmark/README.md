# GPU Benchmark Cases (b01-b09)

This directory contains the nine benchmark configurations for the refactored
CUDA solver (`cgfd2d-cuda`) and the accuracy report against the GPU baselines
built in task 2.

## Reference baseline

The reference outputs are the unmodified original CUDA solver outputs from
task 2:

`/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b01..b09`

The reference outputs are not duplicated here (about 229 MB); the comparison
script reads them from that directory.

## Cases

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

The configs preserve the GPU solver's 1-based `grid_index_start` convention
for receiver lines and snapshots (`cgfd2d/config.py` subtracts 1 internally,
matching the original CUDA `par_t.cu`). Output/export directories are changed
to `benchmark/output/<case>` so the task-2 GPU baselines are never
overwritten. The b06 config retains the original workaround key
`grid_generation_method.import`; the Python package also honors
`medium.import` directly.

## Running

Run from the repository root (all runs serial, one at a time):

```bash
python3 -m cgfd2d benchmark/cases/b01_cart_cfspml_analytic_code/config.json --quiet
```

Or run all nine serially:

```bash
for d in benchmark/cases/b0*; do
    python3 -m cgfd2d "$d/config.json" --quiet || exit 1
done
```

Each run writes to `benchmark/output/<case>/`: coordinate, metric and media
NetCDF files, the snapshot NetCDF (`volume_vel.nc`), and station/line SAC
files (`event_bench.*.sac`).

## Comparing with the GPU baseline

```bash
python3 tests/compare_baselines.py --all --pattern 'b0*' \
    --ref-root /data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline \
    --new-root benchmark/output \
    --report benchmark/COMPARISON.md
```

The report computes per-component `max_abs / max|ref|` and relative L2
`||err||_2 / ||ref||_2` with target `<= 5e-5` and upper limit `<= 1e-4`.
Thresholds are not relaxed.

## Result (script-generated in COMPARISON.md)

All nine cases pass with structural compatibility (dimensions, variables,
attributes, file sets, SAC headers) and all components within the target
`<= 5e-5`:

| Case | Worst max_abs/max|ref| | Worst rel_L2 | Result |
|---|---|---|---|
| b01 | 3.588474e-05 | 8.528956e-06 | PASS |
| b02 | 3.588474e-05 | 8.539007e-06 | PASS |
| b03 | 6.950965e-06 | 4.738362e-06 | PASS |
| b04 | 6.950965e-06 | 4.753989e-06 | PASS |
| b05 | 2.602545e-05 | 1.519261e-05 | PASS |
| b06 | 1.931285e-05 | 1.767434e-05 | PASS |
| b07 | 3.588474e-05 | 8.528956e-06 | PASS |
| b08 | 3.588474e-05 | 8.528956e-06 | PASS |
| b09 | 8.329251e-06 | 5.273813e-06 | PASS |

Coordinate, metric, media and snapshot `time` variables match the GPU
baseline bitwise (`0.0` error). Seismograms/snapshots differ by small
floating-point residuals from host/device compilation and arithmetic order
(worst component: receiver-line `Txz`, an aggregated near-symmetry-zero
component). The original CUDA driver's pre-RK sampling order, pointer swap,
snapshot time (`t_cur`), GPU FD coefficients, mirror metric ghost filling and
source formula are preserved in the refactor (see `REFACTOR_PLAN.md`).
