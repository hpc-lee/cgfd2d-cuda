# Optimization decisions and H100 measurements

This document records the optimization conclusions from the H100/H800 study
and their resolution in this repository.  The kernel uses FP32 on explicit
finite-difference stencils and is limited by memory traffic and cache
latency; the decisions below follow from measured hardware counters.

## Hardware baseline and limiting factors

H800 single-GPU baseline: 5000 x 3000 curvilinear elastic-isotropic grid,
501 steps, solve time 2.482 s (4.96 ms/step).

- **Byte lower bound:** each point and RK stage must read about 65 bytes
  (5 wavefield components, 3 medium components, 4 metric components).  NCU
  DRAM traffic is at 99% of this mathematical lower bound.
- **Reuse is already realized:** each wavefield value is read about 10 times
  per step (5 along x and 5 along z), but memory sees one read.  The x reuse
  hits L1 (contiguous warp addresses; a 64 x 4 block works on about 6 KB of
  wavefield), and the z reuse is held in registers.  Explicit shared-memory
  staging duplicates this work and measured 34% slower.
- **Latency masking is saturated:** a warp issues an instruction every 36.2
  cycles and 86.7% of waits are data-return waits; doubling the prefetch
  window gives no improvement.  Remaining stalls are L2-to-L1 latency.
- **Occupancy is not the limiter:** 64.4% occupancy; the warp block limit is
  reached.  Registers use 40 per thread.
- **Limiter differs by GPU:** on H800 the limiter is L2 throughput (79.6%)
  while DRAM is 63.6%; on A40 the limiter is DRAM (93.6%).  Reducing L2
  transaction count with float4-interleaved metrics gives zero benefit.
- **Intermediate RK stages** are about 25% slower than stage 0 without unit
  saturation; the cause is the write/read dependency between RK stages.
- **Per-step GPU time distribution** (about 1184 us): inner kernel 75%,
  torch pointwise operations (middle-stage tmp update + ABLEXP) 16%, other
  torch kernels 9%, sampling gather less than 0.5%.

## Decisions

| Direction | Decision | Reason |
|---|---|---|
| FP16/BF16 storage | FP16 low-memory mode is optional (default off); BF16 and mixed precision are not used | For the strict 1e-2 budget, FP16 precision risk remains (lambda about 1.5e9, strain about 1e-6, BF16 7-bit mantissa too coarse).  Under the 5e-2 low-memory budget, full-field FP16 storage with per-array power-of-two scaling, FP32 arithmetic, and `CGFD2D_LOWMEM=fp16` is implemented as an opt-in path; the default FP32 path is bitwise unchanged. |
| Striping / time tiling | Do not use | High complexity: PML, free surface, sources, and MPI halo exchange all need redesign. |
| Shared-memory blocking | Do not use | Measured 34% slower than the L1/register path. |
| CUDA Graph | Do not use | Expected benefit only 2-4%. |
| Metric float4 interleaving | Do not use | Zero gain on H800 (2.499/2.503/2.508 ms vs 2.496 ms) and breaks bitwise agreement (FMA contraction changes, relative error about 5e-5). |
| z-window doubling | Do not use | Higher register pressure (66-72 registers), lower occupancy, higher DRAM traffic on A40. |
| Quantization | Do not use | Precision risk documented above. |
| Time blocking | Do not use | Complexity and halo growth outweigh the cache benefit. |
| RK stage-kind kernel template | Do not retain | Measured on A40 (201-step large case, 3 runs): average 3.622 s vs 3.614 s before (less than 2% gain); outputs were bitwise identical, so the runtime-branch version remains. |
| Cartesian control-equation specialization | Do not use | See ADR-1 and ADR-2. |
| `__launch_bounds__(256)` | Keep | Added to all four inner kernels; block size is 256 threads and outputs remain bitwise identical. |
| Parallel nvcc build | Keep | `setup.py` compiles the CUDA sources with a ThreadPoolExecutor and appends `CGFD2D_NVCC_EXTRA` options to nvcc. |
| CUDA error checking | Keep | All solver CUDA memory transfers, stream/event calls, device selection, and kernel launches are covered by `CUDACHECK`. |
| Sampling batch transfer | Keep as implemented | Each chunk accumulates on device without per-step host synchronization; `finish_chunk` copies back once and unpacks on the host.  No redesign is required. |
| Multi-GPU execution | Keep C++ MPI halo | H800 dual-GPU parallel efficiency is 92.1%; two-rank physical multi-GPU runs on this repository (`[2,1]` and `[1,2]` process grids) are bitwise identical to serial, including stations, receiver lines, and multi-frame snapshots. |

## ADR-1: One curvilinear governing equation

The project has one set of control equations: first-order velocity-stress in
curvilinear coordinates with DRP/MacCormack RK.  A Cartesian grid is the
metric-degenerate special case (`xi_x = 1/dx`, `zeta_z = 1/dz`,
`xi_z = zeta_x = 0`); no separate Cartesian equation is implemented.

## ADR-2: Keep `grid.type: "cartesian"` input, remove CART kernel specialization

- The input form `"cartesian"` remains for coordinate generation; it does not
  select a different numerical path.
- All grids execute the generic curvilinear kernel.  The implementation
  removes the 1-D metric tables, `metric_cart` buffers/flags/pointer entries,
  the kernel template `CART` parameter and branches, `fd_t.h` Cartesian
  fields, and separable-table detection in `device.py`/`prepare_metric`.
- The measured cost on `large_cart_5000x3000` is 16.36 to 17.98 ms/step on
  the 201-step timing case and 17.03 to 18.01 ms/step on the 5001-step case;
  all supported Cartesian benchmark outputs remain bitwise identical.

## Related H100 evidence chain

The H100-side document `OPTIMIZATION_PLAN.md` (maintained in the external
design-document collection) provides an independent evidence chain based on
31 measured precision/storage combinations, including mixed-precision
component selection and the K=1/K=8/K=64 rounding experiments.  Its
conclusions agree with this repository's recorded decisions: full-field FP16
storage with FP32 arithmetic is the only viable low-memory route under the
5e-2 error budget, K=8/K=64 require time tiling, and mixed-precision storage,
double-FP16 residuals, BF16, tensor cores, matrix-multiply finite differences,
and unscaled metric storage are rejected.  The two documents record different
measurement sets and are kept as cross-references rather than duplicated data.


## FP16 low-memory implementation note

The opt-in `CGFD2D_LOWMEM=fp16` path stores wavefield (four layers), metric
(5 arrays), and medium components as scaled FP16 while keeping arithmetic,
PML auxiliary state, source/PML coefficients, sampling buffers, and NetCDF
I/O in FP32.  Measured b03 (801 steps) relative-L2 and main-signal errors are in the
documented 5e-2 budget (stress-family relative L2 about 1.2e-2 to 1.8e-2,
velocity about 3e-3); the strict per-trace allclose item is not met under
K=1 (see `docs/performance.md`); details and large-case memory/time
measurements are in `docs/performance.md`.
