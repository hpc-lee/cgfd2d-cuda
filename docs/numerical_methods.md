# Numerical Methods

This document summarizes the discretization and time-stepping scheme used by
`cgfd2d`, together with practical guidance for stability, absorbing
boundaries, and adding a new medium.

## Spatial discretization

The solver advances the velocity-stress system on a 2D curvilinear grid
(`x(ξ, ζ)`, `z(ξ, ζ)`). Grid generation/import, ghost-cell geometric
symmetry, and metric derivatives (`xi_x`, `xi_z`, `zeta_x`, `zeta_z`) and
the Jacobian are implemented with vectorized FP32 PyTorch operations in
`cgfd2d/grid.py` (or metrics can be imported from a NetCDF file). The
finite-difference operator tables are generated in `cgfd2d/fd.py`; the fixed
coefficient values are compiled into CUDA `__constant__` memory
(`src_cuda/cuda/fd_const.cuh`), while index/shift/length metadata is passed
through `SolverInputs`.

The interior spatial derivative uses a five-point DRP (dispersion-relation-
preserving) stencil in both directions, evaluated in the reference
coordinates and transformed by the metric terms. Near the top free surface,
the vertical operator switches to the shorter boundary stencils:

| Vertical layer (from free surface) | Stencil width |
|---|---|
| Surface row | 2-point one-sided |
| Second row | 2-point one-sided |
| Third row | 3-point one-sided |
| Interior | 5-point DRP |

The maximum supported stencil length is `kMaxStencil = 5`; the scheme
constructor checks the configured operators against this bound.

For an elastic medium with stiffness components `C_ij`, the constitutive
rate at a point is

```
T_xx = C_11 * (xi_x*Vx_xi + zeta_x*Vx_zeta)
     + C_13 * (xi_z*Vz_xi + zeta_z*Vz_zeta)      (isotropic/VTI form)
...
```

The formulas are implemented in the CUDA kernels
`src_cuda/cuda/sv_curv_col_el_*_gpu.cu` and
`src_cuda/cuda/sv_curv_col_ac_iso_gpu.cu`:

- `elastic_iso`: `lambda`, `mu`
- `elastic_vti`: `c11`, `c13`, `c33`, `c55`
- `elastic_aniso`: `c11`, `c13`, `c15`, `c33`, `c35`, `c55`
- `acoustic_iso`: scalar pressure update with `kappa`, slowness

The interior, boundary, source, and RK update kernels are selected by medium
kind in the extension's time-stepping operator.

## Floating-point precision

The time-stepping path, wavefield storage, snapshots, station/line traces,
source wavelets, and station strain conversion use FP32 (`float` /
`torch.float32`) arithmetic. Geometry and metric setup, media
conversion/discretization, and PML/ABLEXP profile initialization compute
analytic intermediate quantities in double precision before storing
their results as FP32 coefficients; those setup routines do not execute
inside the time loop. This distinction is intentional and keeps setup
expressions close to their mathematical definitions while preserving an FP32
stepping path. Station strain in Python follows the same FP32 formula/order
as the C++ snapshot strain conversion.

## Time stepping

Time integration uses a four-stage Runge-Kutta scheme with the coefficients

```
a = (0.5, 0.5, 1.0),    b = (1/6, 1/3, 1/3, 1/6)
```

and stage times `(0, 0.5, 0.5, 1) * dt`. The MacCormack forward/backward
pairing alternates the sign of the one-sided difference operators across
stages and pairs (`num_of_pairs = 4`). Each RK stage computes the
velocity-stress right-hand side, updates the intermediate level, and the
end-of-step level is formed from the weighted combination of stage rates.
Receiver, line, and snapshot samples are recorded after the complete step
and boundary damping, so no `t = 0` state is written.

## Stability and time-step selection

With `check_stability = 1`, the code estimates the maximum stable time step
from the local maximum wave speed (`Vp`) and the smallest grid spacing
measured along the two curvilinear coordinate directions, using a CFL
factor of `1.3`:

```
dt_max = CFL * d_min / Vp
```

If `time.dt` is omitted, the solver chooses `dt` from the first three
significant digits of `dt_max` and derives the number of steps from
`time.duration`; `time.check_stability` must be true in this mode. If
`time.dt` is positive, it must not exceed `dt_max`; otherwise the run stops
with an error. For anisotropic media, `dt` estimation is not implemented, so
an explicit positive `time.dt` is required.

## Absorbing boundaries

### CFSPML

Each side can be configured independently as `cfspml`:

```json
"boundaries": {
  "x_left": {
    "type": "cfspml",
    "number_of_layers": 10,
    "alpha_max": 3.14,
    "beta_max": 2.0,
    "ref_vel": 5000.0
  }
}
```

Parameters:

- `number_of_layers`: thickness of the absorbing layer in grid cells. A
  typical value is 8-20 layers; the layer width should be several times the
  dominant wavelength.
- `ref_vel`: reference velocity used to scale the damping profile. It should
  approximate the fastest wave speed near that boundary.
- `beta_max`: damping profile coefficient; `2.0` is the usual starting value
  for a quadratic profile.
- `alpha_max`: frequency-shift coefficient; `3.14` (pi) is a common default.

The reflection coefficient is computed from the number of layers using the
standard polynomial profile; the damping coefficient `D`, frequency shift
`A`, and scaling `B` are evaluated at initialization and normalized by the
local geometric length. `D` increases with the profile power while `A`
decreases toward the inner boundary.

### ABLEXP

`ablexp` is a simple exponential damping sponge controlled by
`number_of_layers` and `ref_vel`. It is cheaper than CFSPML and is useful as
a quick absorbing layer, but CFSPML generally gives lower reflections. The
damping mask is applied to the end-of-step wavefield.

### Free surface

`boundaries.z_top` may be configured as `{"type": "free"}`. The free surface is
implemented by mirroring/zeroing the normal pressure component for acoustic
media and by solving the 2x2 face-velocity matrix for elastic media. For
elastic isotropic media, the local stiffness at the surface is also
evaluated at station locations to output `Exx/Ezz/Exz` strain traces.

## Adding a new medium

The Python time loop in `cgfd2d/solver/runner.py` calls the extension
operators and does not need to be modified when a medium is added.

Medium support combines Python configuration and setup
(`cgfd2d/config/`, `cgfd2d/io/media.py`, `cgfd2d/boundary.py`) with the
CUDA kernels in `src_cuda/cuda/`.  A new medium requires its configuration
entry, medium components and pointwise conversion in the Python medium
modules, and a CUDA time-stepping kernel selected by medium kind.

The complete configuration reference is in
[`docs/configuration.md`](configuration.md).


## Parallel execution (MPI)

Serial execution without `mpirun` is the default and initializes no MPI.
With `mpirun -np N python3 -m cgfd2d config.json`, each process runs
single-threaded on the 2D Cartesian process grid explicitly configured by
`parallel.process_grid = [npx, npz]` in the JSON configuration; `npx * npz`
must equal `N` and no automatic factorization selection is performed.

Each axis is partitioned by the reference `gd_info_set` rule: the effective
count `total + pml_low + pml_high` is divided by the process count, the
remainder goes to lower process coordinates, physical boundary processes
subtract their PML layers, and every local block must have at least
`2*nghosts = 6` points and at least its PML layer count. The local solver
arrays are sized `(local_ni + 6) x (local_nk + 6)`, with 3 ghost layers on
each side. Physical outer sides use geometric symmetry; split-side ghosts
hold neighbor values.

Preparation and localization are local:

- Grid coordinates, metric terms, and media are generated/read and evaluated
  only on the local block (with a temporary padded margin for metric
  stencils and metric-split ghosts); the temporary padded coordinates are
  released before time stepping.
- Source/station JSON inputs use absolute physical coordinates or absolute
  grid indices and have no depth field.  Mixed depth/physical point files can
  be converted and checked offline with `preprocess.prepare_physical_coordinates`,
  which takes the grid description and `x z flag` points (`1`=depth,
  `0`=physical), outputs physical points, and checks grid containment.
  Absolute-coordinate points are located with `coord_to_local_index` on each
  local block and claimed only once. Station claiming resolves the containing
  cell's lower-left node by shifting a negative fractional offset and claims
  the station when that lower-left node is inside the local interior; source
  claiming (`localize_sources_local`) uses the same containing-cell
  lower-left rule based on the sign of the fractional nearest-node offset.
  Full/serial grids keep the legacy nearest-node-interior rule. Grid-index
  input supports absolute indices only; index+depth is rejected.
- Boundary profiles (CFSPML/ABLEXP) use geometry sums reduced across the
  global physical boundary extent, so curvilinear boundary coefficients match
  serial. Only physical boundary processes enable those sides; only top-row
  processes enable the free surface.

Time stepping is orchestrated in Python (`cgfd2d/solver/runner.py`) while the
CUDA `Simulation` object references the PyTorch-owned device wavefield arrays
and exposes non-looping operators.  The operator call order is part of the
interface contract:

1. Python `HaloExchange.begin()` calls the extension's `halo_begin()`, which
   posts nonblocking CUDA-aware MPI receives for the x faces directly into
   device receive buffers before the stage kernel;
2. `onestage(it, istage)` computes the right-hand side on the GPU;
3. `rk_combine(coef_a, coef_b, stage_kind)` updates intermediate/end levels
   and PML auxiliary levels (`stage_kind`: 0=first, 1=middle, 2=final);
4. Python `HaloExchange.send(stage_kind)` calls `halo_send(stage_kind)`,
   which packs the x slabs on the device and posts nonblocking CUDA-aware
   MPI sends (the final stage calls `apply_ablexp()` before this send);
5. Python `HaloExchange.finish(stage_kind)` calls `halo_finish(stage_kind)`,
   which waits for and unpacks the x faces, then posts receives, packs,
   sends, waits for, and unpacks the z faces on the device;
6. after the last RK stage: `sample_step(it)`,
   `rotate_levels()`; `finish_chunk()` gathers and returns the output chunk.

`run_rk_stage` / `run_time_step` in `runner.py` are the Python helpers
implementing this order; time stepping always uses this Python loop (serial
and MPI, with `HaloExchange` for distributed runs).

All halo transport is implemented inside the extension with CUDA-aware MPI
and device buffers; `cgfd2d/solver/distributed.py:HaloExchange` only calls
`halo_begin`, `halo_send`, and `halo_finish`.  The x-face exchange is
registered before the stage kernel and full z rows are sent after the
wavefield update, so the stage computation runs while x messages are in
flight.  The z-face exchange follows the x wait/unpack step: full x columns
are packed (including the updated x ghost columns), exchanged, and unpacked
into the z ghost rows.  This sequential order populates all four diagonal
corner ghost blocks, which are read by bilinear station interpolation for
stations in an interior process corner cell; finite-difference operators
themselves are axis-aligned and do not use corner ghosts.  PML auxiliary
arrays remain local because they depend only on local point updates.  The
final-level exchange is posted after ABLEXP damping.  Without an MPI
launcher, the serial path creates no MPI context, the extension does not
initialize MPI, and no MPI or halo calls are made.

Stations, receiver lines, and snapshots are sampled on local owned
blocks/points.  Receiver stiffness and line coordinates are combined across
ranks with an `mpi4py` allgather; each output chunk is gathered to rank 0
with `mpi4py`, using buffer-based `Gatherv` for snapshot fields so large
grids avoid Python pickling overhead. Rank 0 writes output files in the same
format as serial runs.  Grid coordinates, metric terms, and media are
generated/read only on the local block; exported coordinates, metrics, and
media are gathered to rank 0 with `_gather_blocks` only for writing files in
serial format, which is an output-only exception to local storage.  The
stability timestep is reduced as the minimum local `dtmax` over all
processes; only rank 0 prints progress logs.  Boundary geometry reductions
use the communicator created by Python (`mpi4py`) during one-time setup.

## Python/C++ data exchange

Prepared solver inputs live in `cgfd2d/solver/inputs.py` (`SolverInputs`):
CPU torch tensors (`x`, `z`, `jac`, `xi_x`, `xi_z`, `zeta_x`, `zeta_z`)
covering the full grid in serial or the local block (including ghosts) under
MPI, finite-difference tables (`cgfd2d/fd.py`), source injection arrays
(`cgfd2d/source.py`, built from wavelets/localization in Python), and MPI
partition/layout metadata. Setup reads only metadata and precomputed line-coordinate lookups from
Python; coordinate and metric arrays stay on the CPU until uploaded to the
device buffers. Input arrays must be contiguous torch tensors with the
expected dtype (float32 or int32/int64 index tables).

All persistent GPU buffers are separate CUDA torch tensors allocated once in
`cgfd2d/solver/device.py:allocate_device_buffers`: the four wavefield levels,
metric arrays (including the optional separable Cartesian 1-D tables), medium
components, source arrays, boundary/PML coefficients and auxiliary levels,
finite-difference index/shift/length tables (fixed coefficients live in CUDA
constant memory), MPI halo buffers, compact sampling buffers
(`sample_weights` of shape `[points, ncmp, 4]`, `sample_accum` of shape
`[chunk_steps, points, ncmp]`), source footprint masks/combine indices, and
snapshot staging tensors of shape `[max_frames, ncomp, frame_elems]`.
`simulation_setup(inputs, medium, params, device_buffers)` validates the
tensors and flattens all grid/boundary/source/output metadata and device
tensor addresses into primitive integer, double, address, and name vectors.
The extension receives only those vectors, calls the kernels with raw tensor
addresses and scalar integers, and performs no CUDA allocations or per-stage
host-to-device copies. Python keeps the buffer dictionary alive for the
lifetime of the `Simulation`, and the finite-difference operators are selected
by compile-time constant-memory coefficient offsets for each RK stage. The
extension module `cgfd2d._cuda` exposes `build_medium`, `Medium.export`,
`Medium.row_component`, `Medium.estimate_dtmax`,
`Simulation(inputs, medium, params, device_buffers)` (device buffers are
required and owned by Python), its stepping operators (`onestage`,
`set_levels`, `sample_step`, `finish_chunk`), `metadata`, `fused_rk`, and the
C++ MPI halo methods (`halo_plan`, `halo_begin`, `halo_send`, `halo_finish`).
Python reads wavefield level views directly from the `wave` tensor in the
device buffer dictionary.

Grid-media `.md2grd` text reading, format checking and FP32 x-range selection
are implemented in Python (`cgfd2d/io/media.py`), as is imported medium
NetCDF reading (`cgfd2d/io/netcdf.py`, including MPI local slicing and
physical ghost symmetry).  Boundary coefficients (CFSPML profiles, ABLEXP
masks, free-surface matrices) are computed once in `cgfd2d/boundary.py`;
the free-surface elastic matrix uses the same FP32/FMA operation order as
the CUDA kernels so the prepared values agree bit for bit.  The Python GMB
Viscoelastic media are not supported by the CUDA time-stepping kernels and
are rejected with an explicit error before medium setup.  The medium
container, `code`/`import` construction, export/row access, `rho_to_slow`,
and `estimate_dtmax` are implemented in Python + CPU torch
(`cgfd2d/medium.py`); the grid-medium reader is Python (`cgfd2d.io.media`),
and the pointwise `loc` evaluation, harmonic/arithmetic cell averaging
(`har`/`ari`), and parameter-to-stiffness conversion (Thomsen/Bond/CIJ) are
implemented in Python + CPU torch (`cgfd2d/medium_grid.py`).  Direct
`.md2lay` layer input (`medium.input: "layer"`) is also evaluated in Python +
CPU torch (`cgfd2d/io/media.py` reads the file and `cgfd2d/medium_layer.py`
implements interface interpolation, gradients, and `loc`/`har`/`ari`). These
one-time operations run on the CPU before the selected components are
uploaded once to the GPU; `har`/`ari` subdivide cells crossing an interface
into 81 subpoints and average the non-interface values. The `tti` equivalent
method is not available; TTI media types remain supported as parameter
formats. C-compatible `.md2lay`/`.md2grd` writers and model generators live
in `preprocess/prep_medium/`.
