# Benchmarks and reference comparison

This directory contains the benchmark cases, input assets, and comparison
tools for `cgfd2d-cuda`.

## Cases

- `cases/b01_*` ... `cases/b09_*`: 801 x 401 elastic isotropic cases covering
  Cartesian/imported topography grids, CFSPML/ABLEXP boundaries, analytic and
  discrete sources, and code/import/grid media inputs.
- `cases/p2_*`: 93 small 61 x 41 media cases for acoustic isotropic, VTI, and
  anisotropic media with CFSPML/ABLEXP boundaries, analytic/discrete/force
  sources, and code/import/grid media inputs.
- `cases_large/large_cart_5000x3000`: 5000 x 3000 Cartesian elastic
  isotropic timing case (no reference output; see the main `README.md`
  performance section).
- Three benchmark cases use the unsupported `tti` equivalent-medium method
  and are skipped by `run_all_cases.py`:
  `p2_aniso_grid_iso_tti_ablexp_analytic`,
  `p2_aniso_layer_iso_tti_ablexp_analytic`, and
  `p2_aniso_layer_vti_tti_ablexp_analytic`.

All cases use the same JSON configuration format, input formats, CLI, and
NetCDF output format as the CPU package: JSON source and station files,
regular-grid `.md2grd` media tables, NetCDF coordinates/metric/media/snapshot
files, and NetCDF station/line traces. Layer `.md2lay` files are converted
by the generators in `preprocess/prep_medium/`; both `.md2lay` (`medium.input: "layer"`) and `.md2grd` (`medium.input: "grid"`) files are accepted directly.

## Running

Run one case from the repository root:

```bash
python3 -m cgfd2d benchmark/cases/b01_cart_cfspml_analytic_code/config.json
```

Run all supported cases serially (the three removed `tti` cases are reported
as skipped):

```bash
python3 benchmark/run_all_cases.py
```

Outputs are written under `benchmark/output/<case>/`.

## MPI case runs

`benchmark/run_mpi_cases.sh` runs `b01_cart_cfspml_analytic_code`,
`b03_import_cfspml_analytic_code`, and `large_cart_5000x3000` under `mpirun`,
compares each output directory byte for byte with a serial reference run,
and prints a timing table:

```bash
# Validate arguments and print planned paths/commands without running
benchmark/run_mpi_cases.sh --check 4 2 2

# One visible GPU, one process
CUDA_VISIBLE_DEVICES=3 benchmark/run_mpi_cases.sh 1 1 1

# Two or four visible GPUs (use when that many GPUs are free)
CUDA_VISIBLE_DEVICES=0,1 benchmark/run_mpi_cases.sh 2 1 2
CUDA_VISIBLE_DEVICES=0,1,2,3 benchmark/run_mpi_cases.sh 4 2 2
```

Arguments are `<nprocs> <npx> <npz>`; their product must satisfy
`npx * npz == nprocs`. The serial reference is generated without `mpirun`
using `process_grid [1, 1]`; MPI outputs, logs, generated configs, and the
`timing_<nprocs>_<npx>x<npz>.tsv` table are written under
`benchmark/output/mpi_test` by default (`CGFD2D_WORK_ROOT` overrides it).
See `--help` for the `REUSE_SERIAL` and `RERUN_SERIAL` options.

## Reference comparison

`tests/compare_baselines.py` compares candidate NetCDF outputs against the
precomputed GPU reference outputs in
`/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline` with target
`5e-5` and upper limit `1e-4` for `max_abs/max|ref|` and `rel_L2`:

```bash
python3 tests/compare_baselines.py --all --allow-missing \
    --ref-root /data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline \
    --new-root benchmark/output --report benchmark/COMPARISON.md
```

The reference outputs sample before each RK update while this solver samples
after each step (no `t=0` state is saved). Reference SAC samples are aligned
with candidate NetCDF samples using offset 2 (`candidate[k]` vs
`reference[k+2]`); snapshot times are compared with the reference shifted by
`+dt`; snapshot fields are structurally checked and marked N/A because their
pre/post-step saved states are not index-alignable at the snapshot stride.

## CPU comparison

`benchmark/CPU_COMPARISON.md` records the per-variable differences between
the CUDA outputs for the 63 compatible CPU benchmark cases and the
`cgfd2d-cpu` outputs. The four viscoelastic CPU cases are not supported by
the GPU kernels and are excluded. These differences are informational and
have no pass threshold.
