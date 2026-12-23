# Performance measurements

Measurements use one NVIDIA A40 (`CUDA_VISIBLE_DEVICES=3`), CUDA 11.8,
FP32, serial execution, and one case at a time.

## Baseline (commit 9381e6a)

The baseline was recorded before changing the inner solve kernel memory
access and before moving state/RK operations to PyTorch.

### End-to-end cases

| Case | Grid | Steps | Preprocess | Solve | Total wall | Solve / step | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| `b01_cart_cfspml_analytic_code` | 801 x 401 | 801 | 0.768 s | 0.887 s | 1.65 s | 1.11 ms | 38.7 MiB allocated, 48.0 MiB reserved (torch); 0.56 GB host RSS |
| `large_cart_5000x3000` | 5000 x 3000 | 5001 | 3.633 s | 109.298 s | 112.93 s | 21.86 ms | 1976 MiB process GPU memory (nvidia-smi sampling) |

For the large case, 21.86 ms/step corresponds to 7.29 ms per RK stage
(3 stages per step).

### NCU profile of the inner solve kernel

Profile configuration: 5000 x 3000 elastic isotropic case, first launch of
`sv_curv_col_el_iso_rhs_inner_gpu` (a 2-step run with output exports
disabled).

| Metric | Value |
|---|---|
| Kernel duration | 2.37 ms |
| DRAM bytes | 1.58 GB |
| DRAM throughput | 95.71% of peak sustained |
| L1/TEX throughput | 32.08% |
| L2 throughput | 45.13% |
| SM throughput | 26.67% |
| Grid size | 58,844 blocks |
| Block size | 256 threads (16 x 16) |
| Registers per thread | 40 |

### Commands

```bash
CUDA_VISIBLE_DEVICES=3 python3 -m cgfd2d -v 0 \
    benchmark/cases/b01_cart_cfspml_analytic_code/config.json
CUDA_VISIBLE_DEVICES=3 python3 -m cgfd2d -v 0 \
    benchmark/cases_large/large_cart_5000x3000/config.json
```

NCU metrics were collected with `gpu__time_duration.sum`,
`dram__bytes.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`,
`sm__throughput.avg.pct_of_peak_sustained_elapsed`,
`l1tex__throughput.avg.pct_of_peak_sustained_elapsed`,
`lts__throughput.avg.pct_of_peak_sustained_elapsed`,
`launch__registers_per_thread`, `launch__grid_size`, and
`launch__block_size`.
