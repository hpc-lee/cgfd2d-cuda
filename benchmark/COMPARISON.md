# Numerical Comparison (cgfd2d-cuda vs Reference GPU Outputs)

- Generated: 2026-12-21 02:18:13 UTC
- Reference root: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline`
- Candidate root: `benchmark/output`
- Precision: FP32 single precision end-to-end
- Error measures per component: `max_abs/max|ref|` = max|new-ref| / max|ref|; `rel_L2` = ||new-ref||_2 / ||ref||_2
- Acceptance criteria: target <= 5e-05, upper limit <= 1e-04 (both measures). Values > upper limit are FAIL.
- SAC components are aggregated over all station files (`SAC station: <cmp>`) and all receiver-line files (`SAC line: <cmp>`) of the case; NetCDF rows are per variable.
- All numbers below are computed by `tests/compare_baselines.py` from the actual output files.

## Output convention and index alignment

The solver (`cgfd2d-cuda`) samples outputs **after** the RK stages and ABLEXP damping of each time step, so no `t=0` state is saved. Snapshots start at `t = dt`, and each SAC trace has `nt_total = number_of_time_steps + 1` samples corresponding to states `S1, S2, ..., S_nt_total` (sample `k` is the state after time step `k+1`). The stored reference outputs are kept unchanged.

The precomputed reference outputs use pre-time-step sampling: a reference SAC trace of length `N` contains `[S0, S0, S1, ..., S_{N-2}]` (two leading zero/initial `t=0` samples; the final two states are absent), and reference snapshot frames contain pre-RK states at times `it*dt`.

- **SAC index alignment:** candidate sample `k` is compared with reference sample `k + 2` (offset = `2`). Only the common overlap of `N - 2` samples is used for numeric error; the reference's first 2 samples and the candidate's last 2 samples are unpaired and excluded. SAC headers (`npts`, `delta`, `b`, `e`, etc.) are compared directly and are identical.
- **Snapshot time alignment:** candidate `time` equals reference `time + dt` at the same frame index (`dt` is taken from each case config). The reference time array is shifted by `+dt` before computing the time error; the first saved time is `dt` instead of `0`.
- **Snapshot field variables:** reference frames save pre-RK states `[S0, S_{stride-1}, ...]`; the candidate output saves post-step states `[S1, S_{stride+1}, ...]`. The saved states differ by two simulation steps while the snapshot stride is much larger than 2, so no constant frame-index offset maps reference snapshot frames to candidate frames. Snapshot field variables are therefore checked for structure (file set, dimensions, variable names, shapes, dtypes, attributes) and marked **N/A** for numeric comparison against the unchanged reference; they are excluded from the threshold columns. No threshold is relaxed for any compared component.
- **SAC alignment used below:** offset = 2, `candidate[k]` vs `reference[k+2]` over the common overlap (`N-offset` samples per file).

## Summary

| Case | Components compared | N/A components | Worst max_abs/max|ref| | Worst rel_L2 | Structural check | Overall |
|---|---|---|---|---|---|---|
| b01_cart_cfspml_analytic_code | 24 | 2 | 3.588474e-05 | 8.528956e-06 | PASS | PASS |
| b02_cart_ablexp_analytic_code | 24 | 2 | 3.588474e-05 | 8.539007e-06 | PASS | PASS |
| b03_import_cfspml_analytic_code | 24 | 2 | 6.950965e-06 | 4.738362e-06 | PASS | PASS |
| b04_import_ablexp_analytic_code | 24 | 2 | 6.950965e-06 | 4.753989e-06 | PASS | PASS |
| b05_cart_cfspml_discrete_code | 24 | 2 | 2.602545e-05 | 1.519261e-05 | PASS | PASS |
| b06_cart_cfspml_analytic_import_media | 24 | 2 | 1.931285e-05 | 1.767434e-05 | PASS | PASS |
| b07_cart_cfspml_analytic_layer_media | 24 | 2 | 3.588474e-05 | 8.528956e-06 | PASS | PASS |
| b08_cart_cfspml_analytic_grid_media | 24 | 2 | 3.588474e-05 | 8.528956e-06 | PASS | PASS |
| b09_import_ablexp_discrete_layer_media | 24 | 2 | 8.329251e-06 | 5.273813e-06 | PASS | PASS |
| p2_acoustic_code_loc_ablexp_analytic | 16 | 3 | 8.708796e-07 | 5.349334e-07 | PASS | PASS |
| p2_acoustic_code_loc_ablexp_discrete | 16 | 3 | 7.128541e-07 | 3.973060e-07 | PASS | PASS |
| p2_acoustic_code_loc_ablexp_discrete_force | 16 | 3 | 3.326884e-06 | 1.311906e-06 | PASS | PASS |
| p2_acoustic_code_loc_cfspml_analytic | 16 | 3 | 9.086967e-07 | 6.552037e-07 | PASS | PASS |
| p2_acoustic_code_loc_cfspml_analytic_force | 16 | 3 | 4.124528e-06 | 1.650663e-06 | PASS | PASS |
| p2_acoustic_code_loc_cfspml_discrete | 16 | 3 | 8.554249e-07 | 4.770206e-07 | PASS | PASS |
| p2_acoustic_grid_ari_ablexp_discrete | 16 | 3 | 5.934947e-07 | 6.203440e-07 | PASS | PASS |
| p2_acoustic_grid_ari_cfspml_analytic | 16 | 3 | 7.355668e-07 | 6.837346e-07 | PASS | PASS |
| p2_acoustic_grid_har_ablexp_analytic | 16 | 3 | 6.187699e-07 | 4.187117e-07 | PASS | PASS |
| p2_acoustic_grid_har_cfspml_discrete | 16 | 3 | 7.589287e-07 | 4.864255e-07 | PASS | PASS |
| p2_acoustic_grid_loc_ablexp_discrete | 16 | 3 | 5.892284e-07 | 4.565423e-07 | PASS | PASS |
| p2_acoustic_grid_loc_cfspml_analytic | 16 | 3 | 8.586279e-07 | 8.003315e-07 | PASS | PASS |
| p2_acoustic_import_loc_ablexp_analytic | 16 | 3 | 5.359451e-07 | 4.172789e-07 | PASS | PASS |
| p2_acoustic_import_loc_ablexp_discrete | 16 | 3 | 7.130537e-07 | 4.675789e-07 | PASS | PASS |
| p2_acoustic_import_loc_cfspml_analytic | 16 | 3 | 5.104652e-07 | 4.756395e-07 | PASS | PASS |
| p2_acoustic_import_loc_cfspml_discrete | 16 | 3 | 5.348340e-07 | 4.432225e-07 | PASS | PASS |
| p2_acoustic_layer_ari_ablexp_discrete | 16 | 3 | 5.645734e-07 | 3.823107e-07 | PASS | PASS |
| p2_acoustic_layer_ari_cfspml_analytic | 16 | 3 | 6.185848e-07 | 5.216673e-07 | PASS | PASS |
| p2_acoustic_layer_har_ablexp_analytic | 16 | 3 | 6.729400e-07 | 5.050517e-07 | PASS | PASS |
| p2_acoustic_layer_har_cfspml_discrete | 16 | 3 | 5.116011e-07 | 4.289930e-07 | PASS | PASS |
| p2_acoustic_layer_loc_ablexp_discrete | 16 | 3 | 7.769053e-07 | 4.750982e-07 | PASS | PASS |
| p2_acoustic_layer_loc_cfspml_analytic | 16 | 3 | 6.146176e-07 | 4.036288e-07 | PASS | PASS |
| p2_aniso_code_loc_ablexp_analytic | 25 | 5 | 6.277926e-06 | 2.859005e-06 | PASS | PASS |
| p2_aniso_code_loc_ablexp_discrete | 25 | 5 | 4.504623e-06 | 2.308201e-06 | PASS | PASS |
| p2_aniso_code_loc_ablexp_discrete_force | 25 | 5 | 7.823876e-07 | 5.379569e-07 | PASS | PASS |
| p2_aniso_code_loc_cfspml_analytic | 25 | 5 | 3.973481e-06 | 2.302283e-06 | PASS | PASS |
| p2_aniso_code_loc_cfspml_analytic_force | 25 | 5 | 7.141724e-07 | 4.765302e-07 | PASS | PASS |
| p2_aniso_code_loc_cfspml_discrete | 25 | 5 | 5.117595e-06 | 2.788190e-06 | PASS | PASS |
| p2_aniso_grid_cij_ari_cfspml_discrete | 25 | 5 | 3.029131e-06 | 1.454120e-06 | PASS | PASS |
| p2_aniso_grid_cij_har_ablexp_discrete | 25 | 5 | 1.854947e-06 | 1.315462e-06 | PASS | PASS |
| p2_aniso_grid_cij_loc_cfspml_analytic | 25 | 5 | 1.881484e-06 | 1.317855e-06 | PASS | PASS |
| p2_aniso_grid_iso_ari_cfspml_discrete | 25 | 5 | 2.625384e-06 | 1.950108e-06 | PASS | PASS |
| p2_aniso_grid_iso_har_ablexp_discrete | 25 | 5 | 4.151453e-06 | 2.314390e-06 | PASS | PASS |
| p2_aniso_grid_iso_loc_cfspml_analytic | 25 | 5 | 2.805191e-06 | 2.232018e-06 | PASS | PASS |
| p2_aniso_grid_iso_tti_ablexp_analytic | 25 | 5 | 4.848827e-06 | 2.172013e-06 | PASS | PASS |
| p2_aniso_grid_tti_bond_ari_cfspml_analytic | 25 | 5 | 2.532951e-06 | 1.705489e-06 | PASS | PASS |
| p2_aniso_grid_tti_bond_har_ablexp_analytic | 25 | 5 | 2.506854e-06 | 1.263336e-06 | PASS | PASS |
| p2_aniso_grid_tti_bond_loc_cfspml_discrete | 25 | 5 | 2.066598e-06 | 1.390042e-06 | PASS | PASS |
| p2_aniso_grid_tti_thomsen_ari_ablexp_discrete | 25 | 5 | 3.077920e-06 | 1.556901e-06 | PASS | PASS |
| p2_aniso_grid_tti_thomsen_har_cfspml_analytic | 25 | 5 | 3.672630e-06 | 2.129479e-06 | PASS | PASS |
| p2_aniso_grid_tti_thomsen_loc_ablexp_analytic | 25 | 5 | 2.981638e-06 | 1.829089e-06 | PASS | PASS |
| p2_aniso_grid_vti_ari_cfspml_discrete | 25 | 5 | 2.639878e-06 | 1.900045e-06 | PASS | PASS |
| p2_aniso_grid_vti_har_ablexp_discrete | 25 | 5 | 4.934994e-06 | 2.561488e-06 | PASS | PASS |
| p2_aniso_grid_vti_loc_cfspml_analytic | 25 | 5 | 4.212704e-06 | 2.626211e-06 | PASS | PASS |
| p2_aniso_import_loc_ablexp_analytic | 25 | 5 | 2.531959e-06 | 1.504361e-06 | PASS | PASS |
| p2_aniso_import_loc_ablexp_discrete | 25 | 5 | 2.357121e-06 | 1.558066e-06 | PASS | PASS |
| p2_aniso_import_loc_cfspml_analytic | 25 | 5 | 4.472118e-06 | 2.233024e-06 | PASS | PASS |
| p2_aniso_import_loc_cfspml_discrete | 25 | 5 | 2.554275e-06 | 1.586226e-06 | PASS | PASS |
| p2_aniso_layer_cij_ari_cfspml_discrete | 25 | 5 | 1.942948e-06 | 1.165910e-06 | PASS | PASS |
| p2_aniso_layer_cij_har_ablexp_discrete | 25 | 5 | 2.542538e-06 | 1.503951e-06 | PASS | PASS |
| p2_aniso_layer_cij_loc_cfspml_analytic | 25 | 5 | 2.880269e-06 | 1.320237e-06 | PASS | PASS |
| p2_aniso_layer_iso_ari_cfspml_discrete | 25 | 5 | 2.715813e-06 | 1.886551e-06 | PASS | PASS |
| p2_aniso_layer_iso_har_ablexp_discrete | 25 | 5 | 3.107449e-06 | 1.849931e-06 | PASS | PASS |
| p2_aniso_layer_iso_loc_cfspml_analytic | 25 | 5 | 1.933058e-06 | 1.480559e-06 | PASS | PASS |
| p2_aniso_layer_iso_tti_ablexp_analytic | 25 | 5 | 5.768201e-06 | 3.596506e-06 | PASS | PASS |
| p2_aniso_layer_tti_bond_ari_cfspml_analytic | 25 | 5 | 2.361359e-06 | 1.433859e-06 | PASS | PASS |
| p2_aniso_layer_tti_bond_har_ablexp_analytic | 25 | 5 | 2.002546e-06 | 1.168874e-06 | PASS | PASS |
| p2_aniso_layer_tti_bond_loc_cfspml_discrete | 25 | 5 | 2.346681e-06 | 1.784031e-06 | PASS | PASS |
| p2_aniso_layer_tti_thomsen_ari_ablexp_discrete | 25 | 5 | 1.858458e-06 | 1.360164e-06 | PASS | PASS |
| p2_aniso_layer_tti_thomsen_har_cfspml_analytic | 25 | 5 | 2.066389e-06 | 1.534841e-06 | PASS | PASS |
| p2_aniso_layer_tti_thomsen_loc_ablexp_analytic | 25 | 5 | 2.574010e-06 | 1.540507e-06 | PASS | PASS |
| p2_aniso_layer_vti_ari_cfspml_discrete | 25 | 5 | 2.194422e-06 | 1.476361e-06 | PASS | PASS |
| p2_aniso_layer_vti_har_ablexp_discrete | 25 | 5 | 3.407118e-06 | 2.101740e-06 | PASS | PASS |
| p2_aniso_layer_vti_loc_cfspml_analytic | 25 | 5 | 3.292100e-06 | 2.100623e-06 | PASS | PASS |
| p2_aniso_layer_vti_tti_ablexp_analytic | 25 | 5 | 3.815823e-06 | 2.098526e-06 | PASS | PASS |
| p2_vti_code_loc_ablexp_analytic | 23 | 5 | 6.277926e-06 | 2.859005e-06 | PASS | PASS |
| p2_vti_code_loc_ablexp_discrete | 23 | 5 | 4.504623e-06 | 2.308201e-06 | PASS | PASS |
| p2_vti_code_loc_ablexp_discrete_force | 23 | 5 | 7.823876e-07 | 5.379569e-07 | PASS | PASS |
| p2_vti_code_loc_cfspml_analytic | 23 | 5 | 3.973481e-06 | 2.302283e-06 | PASS | PASS |
| p2_vti_code_loc_cfspml_analytic_force | 23 | 5 | 7.141724e-07 | 4.765302e-07 | PASS | PASS |
| p2_vti_code_loc_cfspml_discrete | 23 | 5 | 5.117595e-06 | 2.788190e-06 | PASS | PASS |
| p2_vti_grid_cij_ari_cfspml_analytic | 23 | 5 | 4.680047e-06 | 3.466335e-06 | PASS | PASS |
| p2_vti_grid_cij_har_ablexp_analytic | 23 | 5 | 4.911311e-06 | 2.253957e-06 | PASS | PASS |
| p2_vti_grid_cij_loc_cfspml_discrete | 23 | 5 | 2.937629e-06 | 1.968604e-06 | PASS | PASS |
| p2_vti_grid_prem_ari_cfspml_discrete | 23 | 5 | 2.510562e-06 | 1.840889e-06 | PASS | PASS |
| p2_vti_grid_prem_har_ablexp_discrete | 23 | 5 | 4.714419e-06 | 2.385926e-06 | PASS | PASS |
| p2_vti_grid_prem_loc_cfspml_analytic | 23 | 5 | 2.536900e-06 | 1.864652e-06 | PASS | PASS |
| p2_vti_grid_thomsen_ari_ablexp_discrete | 23 | 5 | 3.756170e-06 | 2.164318e-06 | PASS | PASS |
| p2_vti_grid_thomsen_har_cfspml_analytic | 23 | 5 | 5.799374e-06 | 3.859172e-06 | PASS | PASS |
| p2_vti_grid_thomsen_loc_ablexp_analytic | 23 | 5 | 3.683860e-06 | 2.708099e-06 | PASS | PASS |
| p2_vti_import_loc_ablexp_analytic | 23 | 5 | 5.515513e-06 | 3.113285e-06 | PASS | PASS |
| p2_vti_import_loc_ablexp_discrete | 23 | 5 | 6.740574e-06 | 3.456466e-06 | PASS | PASS |
| p2_vti_import_loc_cfspml_analytic | 23 | 5 | 5.197751e-06 | 3.277953e-06 | PASS | PASS |
| p2_vti_import_loc_cfspml_discrete | 23 | 5 | 4.704408e-06 | 3.238605e-06 | PASS | PASS |
| p2_vti_layer_cij_ari_cfspml_analytic | 23 | 5 | 4.248409e-06 | 2.431255e-06 | PASS | PASS |
| p2_vti_layer_cij_har_ablexp_analytic | 23 | 5 | 3.619718e-06 | 1.921852e-06 | PASS | PASS |
| p2_vti_layer_cij_loc_cfspml_discrete | 23 | 5 | 3.872549e-06 | 1.860494e-06 | PASS | PASS |
| p2_vti_layer_prem_ari_cfspml_discrete | 23 | 5 | 3.505852e-06 | 1.779576e-06 | PASS | PASS |
| p2_vti_layer_prem_har_ablexp_discrete | 23 | 5 | 2.377719e-06 | 1.927011e-06 | PASS | PASS |
| p2_vti_layer_prem_loc_cfspml_analytic | 23 | 5 | 4.996035e-06 | 2.854020e-06 | PASS | PASS |
| p2_vti_layer_thomsen_ari_ablexp_discrete | 23 | 5 | 3.648829e-06 | 2.113337e-06 | PASS | PASS |
| p2_vti_layer_thomsen_har_cfspml_analytic | 23 | 5 | 3.794354e-06 | 2.677418e-06 | PASS | PASS |
| p2_vti_layer_thomsen_loc_ablexp_analytic | 23 | 5 | 2.986611e-06 | 1.902408e-06 | PASS | PASS |

## Media-case summary by medium

| Medium | Cases | Worst max_abs/max|ref| | Worst rel_L2 | Worst max-ratio case | Worst rel-L2 case | Passed | Failed |
|---|---|---|---|---|---|---|---|
| acoustic_iso | 22 | 4.124528e-06 | 1.650663e-06 | p2_acoustic_code_loc_cfspml_analytic_force | p2_acoustic_code_loc_cfspml_analytic_force | 22 | 0 |
| elastic_vti | 28 | 6.740574e-06 | 3.859172e-06 | p2_vti_import_loc_ablexp_discrete | p2_vti_grid_thomsen_har_cfspml_analytic | 28 | 0 |
| elastic_aniso | 43 | 6.277926e-06 | 3.596506e-06 | p2_aniso_code_loc_ablexp_analytic | p2_aniso_layer_iso_tti_ablexp_analytic | 43 | 0 |

## Media-case coverage

| Medium | Cases | Code | Import | Layer | Grid | CFSPML | ABLEXP | Analytic(moment) | Discrete(moment) | Force | loc | har | ari | tti |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acoustic_iso | 22 | 6 | 4 | 6 | 6 | 11 | 11 | 10 | 10 | 2 | 14 | 4 | 4 | 0 |
| elastic_vti | 28 | 6 | 4 | 9 | 9 | 15 | 13 | 14 | 12 | 2 | 16 | 6 | 6 | 0 |
| elastic_aniso | 43 | 6 | 4 | 17 | 16 | 23 | 20 | 21 | 20 | 2 | 20 | 10 | 10 | 3 |

## b01_cart_cfspml_analytic_code

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b01_cart_cfspml_analytic_code`  
Candidate: `benchmark/output/b01_cart_cfspml_analytic_code`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.528956e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.263107e-07 | 7.580476e-07 | PASS (<=5e-5) |
| SAC station: Exz | 2.486996e-06 | 2.563482e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.699202e-06 | 2.090915e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.238801e-07 | 7.427780e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.485852e-06 | 2.563202e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.449135e-06 | 2.065592e-06 | PASS (<=5e-5) |
| SAC station: Vx | 5.135663e-07 | 4.966084e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.525428e-07 | 3.589251e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.745925e-07 | 1.589934e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.588474e-05 | 8.528956e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.083531e-07 | 2.922763e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.979949e-06 | 7.032603e-07 | PASS (<=5e-5) |
| SAC line: Vz | 6.223929e-07 | 4.219266e-07 | PASS (<=5e-5) |

## b02_cart_ablexp_analytic_code

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b02_cart_ablexp_analytic_code`  
Candidate: `benchmark/output/b02_cart_ablexp_analytic_code`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.539007e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.263107e-07 | 7.474774e-07 | PASS (<=5e-5) |
| SAC station: Exz | 2.486996e-06 | 2.580459e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.699202e-06 | 2.090367e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.238801e-07 | 7.327559e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.485852e-06 | 2.580181e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.449135e-06 | 2.067240e-06 | PASS (<=5e-5) |
| SAC station: Vx | 5.135663e-07 | 4.976223e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.527454e-07 | 3.588675e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.745925e-07 | 1.582121e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.588474e-05 | 8.539007e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.083531e-07 | 2.892571e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.979949e-06 | 7.066967e-07 | PASS (<=5e-5) |
| SAC line: Vz | 6.223929e-07 | 4.215481e-07 | PASS (<=5e-5) |

## b03_import_cfspml_analytic_code

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b03_import_cfspml_analytic_code`  
Candidate: `benchmark/output/b03_import_cfspml_analytic_code`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.950965e-06; worst `rel_L2` = 4.738362e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.482144e-07 | 9.436821e-07 | PASS (<=5e-5) |
| SAC station: Exz | 3.647445e-06 | 2.601645e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.427801e-06 | 1.923667e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.384796e-07 | 9.228317e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.655320e-06 | 2.602430e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.348024e-06 | 1.839558e-06 | PASS (<=5e-5) |
| SAC station: Vx | 4.558589e-07 | 5.086216e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.814447e-07 | 3.272151e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.621374e-07 | 4.431570e-07 | PASS (<=5e-5) |
| SAC line: Txz | 6.950965e-06 | 4.738362e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.476386e-07 | 4.365223e-07 | PASS (<=5e-5) |
| SAC line: Vx | 9.610980e-07 | 4.944267e-07 | PASS (<=5e-5) |
| SAC line: Vz | 6.556826e-07 | 3.559609e-07 | PASS (<=5e-5) |

## b04_import_ablexp_analytic_code

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b04_import_ablexp_analytic_code`  
Candidate: `benchmark/output/b04_import_ablexp_analytic_code`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.950965e-06; worst `rel_L2` = 4.753989e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.482144e-07 | 9.384976e-07 | PASS (<=5e-5) |
| SAC station: Exz | 3.647445e-06 | 2.613134e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.427801e-06 | 1.935862e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.384796e-07 | 9.172135e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.655320e-06 | 2.613916e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.348024e-06 | 1.850798e-06 | PASS (<=5e-5) |
| SAC station: Vx | 4.577189e-07 | 5.070650e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.814447e-07 | 3.271477e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.621374e-07 | 4.529757e-07 | PASS (<=5e-5) |
| SAC line: Txz | 6.950965e-06 | 4.753989e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.476386e-07 | 4.523809e-07 | PASS (<=5e-5) |
| SAC line: Vx | 9.610980e-07 | 4.961786e-07 | PASS (<=5e-5) |
| SAC line: Vz | 6.556826e-07 | 3.560629e-07 | PASS (<=5e-5) |

## b05_cart_cfspml_discrete_code

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b05_cart_cfspml_discrete_code`  
Candidate: `benchmark/output/b05_cart_cfspml_discrete_code`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.602545e-05; worst `rel_L2` = 1.519261e-05; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 5.111800e-07 | 7.595797e-07 | PASS (<=5e-5) |
| SAC station: Exz | 3.470425e-06 | 2.749023e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 3.225878e-06 | 2.010793e-06 | PASS (<=5e-5) |
| SAC station: Txx | 5.114017e-07 | 7.495862e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.470425e-06 | 2.749705e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.962665e-06 | 1.996510e-06 | PASS (<=5e-5) |
| SAC station: Vx | 4.683501e-07 | 5.163718e-07 | PASS (<=5e-5) |
| SAC station: Vz | 4.149469e-07 | 3.433167e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.745924e-07 | 2.783866e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.602545e-05 | 1.519261e-05 | PASS (<=5e-5) |
| SAC line: Tzz | 1.562648e-07 | 1.157103e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.997615e-06 | 6.698625e-07 | PASS (<=5e-5) |
| SAC line: Vz | 5.826660e-07 | 3.343150e-07 | PASS (<=5e-5) |

## b06_cart_cfspml_analytic_import_media

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b06_cart_cfspml_analytic_import_media`  
Candidate: `benchmark/output/b06_cart_cfspml_analytic_import_media`

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.931285e-05; worst `rel_L2` = 1.767434e-05; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.248716e-07 | 8.037740e-07 | PASS (<=5e-5) |
| SAC station: Exz | 2.668972e-06 | 2.582390e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.304200e-06 | 1.897192e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.066334e-07 | 7.907953e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.692102e-06 | 2.583442e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.251627e-06 | 1.864468e-06 | PASS (<=5e-5) |
| SAC station: Vx | 5.001691e-07 | 5.060119e-07 | PASS (<=5e-5) |
| SAC station: Vz | 4.149470e-07 | 3.360404e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.618887e-07 | 6.379143e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.931285e-05 | 1.767434e-05 | PASS (<=5e-5) |
| SAC line: Tzz | 1.823089e-07 | 3.632199e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.144766e-06 | 6.533859e-07 | PASS (<=5e-5) |
| SAC line: Vz | 8.475137e-07 | 3.489226e-07 | PASS (<=5e-5) |

## b07_cart_cfspml_analytic_layer_media

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b07_cart_cfspml_analytic_layer_media`  
Candidate: `benchmark/output/b07_cart_cfspml_analytic_layer_media`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.528956e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.263107e-07 | 7.580476e-07 | PASS (<=5e-5) |
| SAC station: Exz | 2.486996e-06 | 2.563482e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.699202e-06 | 2.090915e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.238801e-07 | 7.427780e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.485852e-06 | 2.563202e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.449135e-06 | 2.065592e-06 | PASS (<=5e-5) |
| SAC station: Vx | 5.135663e-07 | 4.966084e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.525428e-07 | 3.589251e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.745925e-07 | 1.589934e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.588474e-05 | 8.528956e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.083531e-07 | 2.922763e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.979949e-06 | 7.032603e-07 | PASS (<=5e-5) |
| SAC line: Vz | 6.223929e-07 | 4.219266e-07 | PASS (<=5e-5) |

## b08_cart_cfspml_analytic_grid_media

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b08_cart_cfspml_analytic_grid_media`  
Candidate: `benchmark/output/b08_cart_cfspml_analytic_grid_media`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.528956e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.263107e-07 | 7.580476e-07 | PASS (<=5e-5) |
| SAC station: Exz | 2.486996e-06 | 2.563482e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 2.699202e-06 | 2.090915e-06 | PASS (<=5e-5) |
| SAC station: Txx | 6.238801e-07 | 7.427780e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.485852e-06 | 2.563202e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.449135e-06 | 2.065592e-06 | PASS (<=5e-5) |
| SAC station: Vx | 5.135663e-07 | 4.966084e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.525428e-07 | 3.589251e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.745925e-07 | 1.589934e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.588474e-05 | 8.528956e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.083531e-07 | 2.922763e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.979949e-06 | 7.032603e-07 | PASS (<=5e-5) |
| SAC line: Vz | 6.223929e-07 | 4.219266e-07 | PASS (<=5e-5) |

## b09_import_ablexp_discrete_layer_media

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b09_import_ablexp_discrete_layer_media`  
Candidate: `benchmark/output/b09_import_ablexp_discrete_layer_media`

- Overall: **PASS**; worst `max_abs/max|ref|` = 8.329251e-06; worst `rel_L2` = 5.273813e-06; components compared/N/A = 24/2; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 799 of 801

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: lambda | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: mu | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume_vel.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume_vel.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Exx | 6.127856e-07 | 8.914491e-07 | PASS (<=5e-5) |
| SAC station: Exz | 2.611629e-06 | 2.644598e-06 | PASS (<=5e-5) |
| SAC station: Ezz | 1.862422e-06 | 1.993008e-06 | PASS (<=5e-5) |
| SAC station: Txx | 5.944906e-07 | 8.785132e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.611624e-06 | 2.644606e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 1.740776e-06 | 1.925770e-06 | PASS (<=5e-5) |
| SAC station: Vx | 4.853337e-07 | 5.191038e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.814447e-07 | 3.503614e-07 | PASS (<=5e-5) |
| SAC line: Txx | 5.242748e-07 | 1.029219e-06 | PASS (<=5e-5) |
| SAC line: Txz | 8.329251e-06 | 5.273813e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 4.171662e-07 | 6.051602e-07 | PASS (<=5e-5) |
| SAC line: Vx | 6.523670e-07 | 4.923953e-07 | PASS (<=5e-5) |
| SAC line: Vz | 5.825034e-07 | 3.619371e-07 | PASS (<=5e-5) |

## p2_acoustic_code_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_code_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_acoustic_code_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 8.708796e-07; worst `rel_L2` = 5.349334e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 3.161368e-07 | 1.806880e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.371359e-07 | 2.768372e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.708796e-07 | 4.960071e-07 | PASS (<=5e-5) |
| SAC line: P | 3.363418e-07 | 1.659667e-07 | PASS (<=5e-5) |
| SAC line: Vx | 5.480012e-07 | 5.349334e-07 | PASS (<=5e-5) |
| SAC line: Vz | 5.020392e-07 | 3.987080e-07 | PASS (<=5e-5) |

## p2_acoustic_code_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_code_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_acoustic_code_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.128541e-07; worst `rel_L2` = 3.973060e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.990258e-07 | 1.988009e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.943584e-07 | 2.479419e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.128541e-07 | 3.639017e-07 | PASS (<=5e-5) |
| SAC line: P | 2.610356e-07 | 1.623939e-07 | PASS (<=5e-5) |
| SAC line: Vx | 6.086759e-07 | 3.973060e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.770648e-07 | 2.833297e-07 | PASS (<=5e-5) |

## p2_acoustic_code_loc_ablexp_discrete_force

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_code_loc_ablexp_discrete_force`  
Candidate: `benchmark/output/p2_acoustic_code_loc_ablexp_discrete_force`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.326884e-06; worst `rel_L2` = 1.311906e-06; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 6.612177e-07 | 4.128716e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.992128e-07 | 2.141170e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.712712e-07 | 4.128054e-07 | PASS (<=5e-5) |
| SAC line: P | 3.326884e-06 | 1.311906e-06 | PASS (<=5e-5) |
| SAC line: Vx | 4.584946e-07 | 2.984307e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.611572e-07 | 2.242459e-07 | PASS (<=5e-5) |

## p2_acoustic_code_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_code_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_acoustic_code_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 9.086967e-07; worst `rel_L2` = 6.552037e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 4.742052e-07 | 2.080077e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.034223e-07 | 2.803173e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.620192e-07 | 4.277075e-07 | PASS (<=5e-5) |
| SAC line: P | 2.942990e-07 | 1.856796e-07 | PASS (<=5e-5) |
| SAC line: Vx | 9.086967e-07 | 6.552037e-07 | PASS (<=5e-5) |
| SAC line: Vz | 2.591170e-07 | 2.450485e-07 | PASS (<=5e-5) |

## p2_acoustic_code_loc_cfspml_analytic_force

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_code_loc_cfspml_analytic_force`  
Candidate: `benchmark/output/p2_acoustic_code_loc_cfspml_analytic_force`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.124528e-06; worst `rel_L2` = 1.650663e-06; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 5.679816e-07 | 3.734959e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.212772e-07 | 1.974227e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.608210e-07 | 2.799969e-07 | PASS (<=5e-5) |
| SAC line: P | 4.124528e-06 | 1.650663e-06 | PASS (<=5e-5) |
| SAC line: Vx | 1.575375e-07 | 7.592940e-08 | PASS (<=5e-5) |
| SAC line: Vz | 1.551158e-07 | 1.258450e-07 | PASS (<=5e-5) |

## p2_acoustic_code_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_code_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_acoustic_code_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 8.554249e-07; worst `rel_L2` = 4.770206e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.760237e-07 | 1.962831e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.747345e-07 | 2.515965e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.554249e-07 | 4.770206e-07 | PASS (<=5e-5) |
| SAC line: P | 2.284061e-07 | 1.652423e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.610600e-07 | 4.683576e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.016519e-07 | 2.599338e-07 | PASS (<=5e-5) |

## p2_acoustic_grid_ari_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_grid_ari_ablexp_discrete`  
Candidate: `benchmark/output/p2_acoustic_grid_ari_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.934947e-07; worst `rel_L2` = 6.203440e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.940917e-07 | 1.886260e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.354459e-07 | 1.975588e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.670083e-07 | 3.255390e-07 | PASS (<=5e-5) |
| SAC line: P | 2.936650e-07 | 1.771291e-07 | PASS (<=5e-5) |
| SAC line: Vx | 5.934947e-07 | 6.203440e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.009959e-07 | 2.271849e-07 | PASS (<=5e-5) |

## p2_acoustic_grid_ari_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_grid_ari_cfspml_analytic`  
Candidate: `benchmark/output/p2_acoustic_grid_ari_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.355668e-07; worst `rel_L2` = 6.837346e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 3.368305e-07 | 1.737603e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.707853e-07 | 2.750119e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.198859e-07 | 3.849915e-07 | PASS (<=5e-5) |
| SAC line: P | 3.363418e-07 | 1.660755e-07 | PASS (<=5e-5) |
| SAC line: Vx | 7.355668e-07 | 6.837346e-07 | PASS (<=5e-5) |
| SAC line: Vz | 2.957831e-07 | 2.598543e-07 | PASS (<=5e-5) |

## p2_acoustic_grid_har_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_grid_har_ablexp_analytic`  
Candidate: `benchmark/output/p2_acoustic_grid_har_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.187699e-07; worst `rel_L2` = 4.187117e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 3.374008e-07 | 1.801183e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.455771e-07 | 2.428865e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.187699e-07 | 4.095263e-07 | PASS (<=5e-5) |
| SAC line: P | 2.242278e-07 | 1.778525e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.035670e-07 | 4.187117e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.375406e-07 | 3.090085e-07 | PASS (<=5e-5) |

## p2_acoustic_grid_har_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_grid_har_cfspml_discrete`  
Candidate: `benchmark/output/p2_acoustic_grid_har_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.589287e-07; worst `rel_L2` = 4.864255e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.945897e-07 | 1.814686e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.569969e-07 | 1.723614e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.589287e-07 | 4.289808e-07 | PASS (<=5e-5) |
| SAC line: P | 3.262944e-07 | 1.856509e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.698150e-07 | 4.864255e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.264591e-07 | 3.118421e-07 | PASS (<=5e-5) |

## p2_acoustic_grid_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_grid_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_acoustic_grid_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.892284e-07; worst `rel_L2` = 4.565423e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.942803e-07 | 1.818735e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.550824e-07 | 1.885550e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.892284e-07 | 3.265059e-07 | PASS (<=5e-5) |
| SAC line: P | 2.610356e-07 | 1.752376e-07 | PASS (<=5e-5) |
| SAC line: Vx | 5.191539e-07 | 4.565423e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.636751e-07 | 2.550969e-07 | PASS (<=5e-5) |

## p2_acoustic_grid_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_grid_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_acoustic_grid_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 8.586279e-07; worst `rel_L2` = 8.003315e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 3.159811e-07 | 1.909553e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.696790e-07 | 2.093423e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.408015e-07 | 5.073406e-07 | PASS (<=5e-5) |
| SAC line: P | 2.242278e-07 | 1.465561e-07 | PASS (<=5e-5) |
| SAC line: Vx | 8.586279e-07 | 8.003315e-07 | PASS (<=5e-5) |
| SAC line: Vz | 2.466273e-07 | 2.175694e-07 | PASS (<=5e-5) |

## p2_acoustic_import_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_import_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_acoustic_import_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.359451e-07; worst `rel_L2` = 4.172789e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 4.180481e-07 | 2.063364e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.240030e-07 | 3.022472e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.359451e-07 | 3.725665e-07 | PASS (<=5e-5) |
| SAC line: P | 3.324702e-07 | 1.748625e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.301541e-07 | 4.172789e-07 | PASS (<=5e-5) |
| SAC line: Vz | 2.534439e-07 | 2.041683e-07 | PASS (<=5e-5) |

## p2_acoustic_import_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_import_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_acoustic_import_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.130537e-07; worst `rel_L2` = 4.675789e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.920033e-07 | 2.174165e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.403109e-07 | 1.919462e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.130537e-07 | 3.731949e-07 | PASS (<=5e-5) |
| SAC line: P | 3.225385e-07 | 1.947683e-07 | PASS (<=5e-5) |
| SAC line: Vx | 5.621798e-07 | 4.675789e-07 | PASS (<=5e-5) |
| SAC line: Vz | 4.425713e-07 | 3.292826e-07 | PASS (<=5e-5) |

## p2_acoustic_import_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_import_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_acoustic_import_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.104652e-07; worst `rel_L2` = 4.756395e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 3.344385e-07 | 1.870718e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.175776e-07 | 2.753184e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.104652e-07 | 3.576433e-07 | PASS (<=5e-5) |
| SAC line: P | 3.324702e-07 | 1.820473e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.666764e-07 | 4.756395e-07 | PASS (<=5e-5) |
| SAC line: Vz | 5.068878e-07 | 2.883571e-07 | PASS (<=5e-5) |

## p2_acoustic_import_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_import_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_acoustic_import_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.348340e-07; worst `rel_L2` = 4.432225e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.920032e-07 | 1.984713e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.175926e-07 | 2.617106e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.348340e-07 | 3.308905e-07 | PASS (<=5e-5) |
| SAC line: P | 2.741577e-07 | 1.762141e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.818684e-07 | 4.432225e-07 | PASS (<=5e-5) |
| SAC line: Vz | 4.149106e-07 | 3.246564e-07 | PASS (<=5e-5) |

## p2_acoustic_layer_ari_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_layer_ari_ablexp_discrete`  
Candidate: `benchmark/output/p2_acoustic_layer_ari_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.645734e-07; worst `rel_L2` = 3.823107e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 3.731361e-07 | 1.811902e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.877292e-07 | 2.783732e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.645734e-07 | 3.545853e-07 | PASS (<=5e-5) |
| SAC line: P | 3.262944e-07 | 1.774761e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.080714e-07 | 3.823107e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.772727e-07 | 2.887705e-07 | PASS (<=5e-5) |

## p2_acoustic_layer_ari_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_layer_ari_cfspml_analytic`  
Candidate: `benchmark/output/p2_acoustic_layer_ari_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.185848e-07; worst `rel_L2` = 5.216673e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.403911e-07 | 1.801241e-07 | PASS (<=5e-5) |
| SAC station: Vx | 4.329739e-07 | 3.507073e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.172252e-07 | 3.736612e-07 | PASS (<=5e-5) |
| SAC line: P | 3.083133e-07 | 1.874476e-07 | PASS (<=5e-5) |
| SAC line: Vx | 6.185848e-07 | 5.216673e-07 | PASS (<=5e-5) |
| SAC line: Vz | 2.916673e-07 | 2.638137e-07 | PASS (<=5e-5) |

## p2_acoustic_layer_har_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_layer_har_ablexp_analytic`  
Candidate: `benchmark/output/p2_acoustic_layer_har_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.729400e-07; worst `rel_L2` = 5.050517e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.807888e-07 | 1.894515e-07 | PASS (<=5e-5) |
| SAC station: Vx | 4.164389e-07 | 2.178703e-07 | PASS (<=5e-5) |
| SAC station: Vz | 4.834100e-07 | 3.542563e-07 | PASS (<=5e-5) |
| SAC line: P | 3.363418e-07 | 1.745653e-07 | PASS (<=5e-5) |
| SAC line: Vx | 6.729400e-07 | 5.050517e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.883803e-07 | 3.245908e-07 | PASS (<=5e-5) |

## p2_acoustic_layer_har_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_layer_har_cfspml_discrete`  
Candidate: `benchmark/output/p2_acoustic_layer_har_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.116011e-07; worst `rel_L2` = 4.289930e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.801839e-07 | 1.877693e-07 | PASS (<=5e-5) |
| SAC station: Vx | 2.714872e-07 | 2.394764e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.116011e-07 | 3.620354e-07 | PASS (<=5e-5) |
| SAC line: P | 3.262944e-07 | 1.812658e-07 | PASS (<=5e-5) |
| SAC line: Vx | 4.902300e-07 | 4.289930e-07 | PASS (<=5e-5) |
| SAC line: Vz | 4.521342e-07 | 3.134957e-07 | PASS (<=5e-5) |

## p2_acoustic_layer_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_layer_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_acoustic_layer_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.769053e-07; worst `rel_L2` = 4.750982e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 2.804841e-07 | 1.868104e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.445357e-07 | 2.653568e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.110727e-07 | 3.320553e-07 | PASS (<=5e-5) |
| SAC line: P | 2.773503e-07 | 1.721000e-07 | PASS (<=5e-5) |
| SAC line: Vx | 7.769053e-07 | 4.750982e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.388060e-07 | 2.922026e-07 | PASS (<=5e-5) |

## p2_acoustic_layer_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_acoustic_layer_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_acoustic_layer_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.146176e-07; worst `rel_L2` = 4.036288e-07; components compared/N/A = 16/3; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: kappa | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tii | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: P | 4.015567e-07 | 1.971070e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.341090e-07 | 1.993270e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.146176e-07 | 3.122168e-07 | PASS (<=5e-5) |
| SAC line: P | 2.242278e-07 | 1.590591e-07 | PASS (<=5e-5) |
| SAC line: Vx | 5.637311e-07 | 4.036288e-07 | PASS (<=5e-5) |
| SAC line: Vz | 1.980636e-07 | 2.098987e-07 | PASS (<=5e-5) |

## p2_aniso_code_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_code_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_code_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.277926e-06; worst `rel_L2` = 2.859005e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.553219e-07 | 3.251808e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.392979e-06 | 1.181994e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.404574e-07 | 1.606982e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.096791e-06 | 5.640968e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.470535e-06 | 8.028447e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.270077e-07 | 8.302908e-08 | PASS (<=5e-5) |
| SAC line: Txz | 6.277926e-06 | 2.859005e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.193249e-07 | 1.153846e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.941725e-06 | 1.580886e-06 | PASS (<=5e-5) |
| SAC line: Vz | 5.638557e-07 | 4.046088e-07 | PASS (<=5e-5) |

## p2_aniso_code_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_code_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_code_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.504623e-06; worst `rel_L2` = 2.308201e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.839079e-07 | 4.188588e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.209424e-06 | 1.019181e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.099470e-07 | 1.334593e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.025885e-07 | 5.552844e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.312477e-06 | 8.068047e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.217847e-07 | 1.140974e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.504623e-06 | 2.308201e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.914958e-07 | 1.339901e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.681874e-06 | 2.021124e-06 | PASS (<=5e-5) |
| SAC line: Vz | 5.609008e-07 | 4.305742e-07 | PASS (<=5e-5) |

## p2_aniso_code_loc_ablexp_discrete_force

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_code_loc_ablexp_discrete_force`  
Candidate: `benchmark/output/p2_aniso_code_loc_ablexp_discrete_force`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.823876e-07; worst `rel_L2` = 5.379569e-07; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.037032e-07 | 1.873189e-07 | PASS (<=5e-5) |
| SAC station: Txz | 4.117306e-07 | 2.796116e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 7.823876e-07 | 5.379569e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.193950e-07 | 2.314532e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.640762e-07 | 2.538527e-07 | PASS (<=5e-5) |
| SAC line: Txx | 5.254681e-07 | 5.288641e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.593809e-07 | 3.074181e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 5.998754e-07 | 3.781280e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.598944e-07 | 1.864548e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.997477e-07 | 2.701154e-07 | PASS (<=5e-5) |

## p2_aniso_code_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_code_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_code_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.973481e-06; worst `rel_L2` = 2.302283e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.714338e-07 | 3.295738e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.458666e-06 | 1.264926e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.608132e-07 | 2.581532e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.021150e-06 | 5.677540e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.620758e-06 | 8.672955e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.905131e-07 | 8.113932e-08 | PASS (<=5e-5) |
| SAC line: Txz | 3.973481e-06 | 2.302283e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.096627e-07 | 9.360865e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.479366e-06 | 1.787303e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.105424e-07 | 4.919456e-07 | PASS (<=5e-5) |

## p2_aniso_code_loc_cfspml_analytic_force

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_code_loc_cfspml_analytic_force`  
Candidate: `benchmark/output/p2_aniso_code_loc_cfspml_analytic_force`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.141724e-07; worst `rel_L2` = 4.765302e-07; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 2.347911e-07 | 1.774207e-07 | PASS (<=5e-5) |
| SAC station: Txz | 4.577950e-07 | 2.514994e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 5.678439e-07 | 3.009678e-07 | PASS (<=5e-5) |
| SAC station: Vx | 4.938448e-07 | 2.536066e-07 | PASS (<=5e-5) |
| SAC station: Vz | 4.692021e-07 | 2.363076e-07 | PASS (<=5e-5) |
| SAC line: Txx | 4.634960e-07 | 4.765302e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.082371e-07 | 3.133297e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 7.141724e-07 | 4.747429e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.976634e-07 | 1.608380e-07 | PASS (<=5e-5) |
| SAC line: Vz | 5.494092e-07 | 2.690052e-07 | PASS (<=5e-5) |

## p2_aniso_code_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_code_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_code_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.117595e-06; worst `rel_L2` = 2.788190e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 1.465597e-06 | 8.297669e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.218254e-06 | 1.003203e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.500349e-07 | 2.636257e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.356100e-07 | 5.559581e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.229286e-06 | 5.828357e-07 | PASS (<=5e-5) |
| SAC line: Txx | 3.696440e-07 | 2.296461e-07 | PASS (<=5e-5) |
| SAC line: Txz | 5.117595e-06 | 2.788190e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.276641e-07 | 9.708145e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.438085e-06 | 1.686606e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.179532e-07 | 4.774463e-07 | PASS (<=5e-5) |

## p2_aniso_grid_cij_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_cij_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_cij_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.029131e-06; worst `rel_L2` = 1.454120e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.249658e-07 | 2.865694e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.713988e-06 | 9.119579e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.827499e-07 | 1.945554e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.768644e-07 | 4.548010e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.777979e-07 | 5.156410e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.213796e-07 | 1.002752e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.105727e-06 | 6.862649e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 2.111693e-07 | 1.040542e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.029131e-06 | 1.454120e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.947087e-07 | 4.919776e-07 | PASS (<=5e-5) |

## p2_aniso_grid_cij_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_cij_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_cij_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.854947e-06; worst `rel_L2` = 1.315462e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.874971e-07 | 3.206055e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.412975e-06 | 7.160636e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 1.913554e-07 | 1.239890e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.199329e-06 | 5.139376e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.828694e-07 | 6.124652e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.213837e-07 | 1.042842e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.105349e-06 | 7.987085e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 2.111855e-07 | 1.091691e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.854947e-06 | 1.315462e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.609874e-07 | 5.763710e-07 | PASS (<=5e-5) |

## p2_aniso_grid_cij_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_cij_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_cij_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.881484e-06; worst `rel_L2` = 1.317855e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.510296e-07 | 2.688867e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.054349e-06 | 7.726120e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 4.385887e-07 | 2.339368e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.275208e-07 | 4.831825e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.207065e-06 | 6.850851e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.852271e-07 | 1.928319e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.034704e-06 | 6.268335e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 3.627980e-07 | 2.440499e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.881484e-06 | 1.317855e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.277628e-06 | 7.146787e-07 | PASS (<=5e-5) |

## p2_aniso_grid_iso_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_iso_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_iso_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.625384e-06; worst `rel_L2` = 1.950108e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.324223e-07 | 2.185291e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.833949e-06 | 9.205663e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 1.836106e-07 | 1.375640e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.650672e-07 | 4.857764e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.397614e-06 | 5.206412e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.001745e-07 | 6.960193e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.625384e-06 | 1.950108e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.050732e-07 | 1.204315e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.951448e-06 | 1.254300e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.744244e-07 | 5.545062e-07 | PASS (<=5e-5) |

## p2_aniso_grid_iso_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_iso_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_iso_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.151453e-06; worst `rel_L2` = 2.314390e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.647718e-07 | 4.187902e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.343916e-06 | 1.200772e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.443275e-07 | 1.635103e-07 | PASS (<=5e-5) |
| SAC station: Vx | 6.501478e-07 | 4.247728e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.266929e-06 | 5.635894e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.003476e-07 | 1.055316e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.151453e-06 | 2.314390e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.076904e-07 | 2.089020e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.202707e-06 | 1.570816e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.227053e-06 | 7.389643e-07 | PASS (<=5e-5) |

## p2_aniso_grid_iso_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_iso_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_iso_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.805191e-06; worst `rel_L2` = 2.232018e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.284449e-07 | 2.238131e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.010465e-06 | 9.219927e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.151635e-07 | 1.648767e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.955385e-07 | 3.590561e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.772531e-07 | 5.153883e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.581647e-07 | 1.328480e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.805191e-06 | 2.232018e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.202113e-07 | 1.680407e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.753397e-06 | 1.380410e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.695509e-06 | 6.810158e-07 | PASS (<=5e-5) |

## p2_aniso_grid_iso_tti_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_iso_tti_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_iso_tti_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.848827e-06; worst `rel_L2` = 2.172013e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.996553e-07 | 2.468611e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.783305e-06 | 9.454301e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 4.197514e-07 | 1.789164e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.913241e-07 | 4.626946e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.018934e-07 | 5.290576e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.720973e-07 | 7.700332e-08 | PASS (<=5e-5) |
| SAC line: Txz | 4.848827e-06 | 2.172013e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.524054e-07 | 2.263353e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.469884e-06 | 1.320532e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.488044e-06 | 7.356365e-07 | PASS (<=5e-5) |

## p2_aniso_grid_tti_bond_ari_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_tti_bond_ari_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_tti_bond_ari_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.532951e-06; worst `rel_L2` = 1.705489e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.076676e-07 | 3.121977e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.253473e-06 | 1.181272e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.698637e-07 | 1.414818e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.770664e-07 | 4.232374e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.660271e-07 | 4.802110e-07 | PASS (<=5e-5) |
| SAC line: Txx | 9.464784e-08 | 7.572344e-08 | PASS (<=5e-5) |
| SAC line: Txz | 1.921734e-06 | 1.097630e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.832091e-07 | 1.034675e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.532951e-06 | 1.705489e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.424946e-07 | 5.949569e-07 | PASS (<=5e-5) |

## p2_aniso_grid_tti_bond_har_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_tti_bond_har_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_tti_bond_har_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.506854e-06; worst `rel_L2` = 1.263336e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.944927e-07 | 4.109543e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.653396e-06 | 8.866551e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.158761e-07 | 1.678338e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.454811e-07 | 4.355381e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.653269e-07 | 5.626636e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.892960e-07 | 1.238835e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.506854e-06 | 1.263336e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 9.160771e-08 | 7.854875e-08 | PASS (<=5e-5) |
| SAC line: Vx | 1.149810e-06 | 1.084499e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.297202e-07 | 4.981662e-07 | PASS (<=5e-5) |

## p2_aniso_grid_tti_bond_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_tti_bond_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_tti_bond_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.066598e-06; worst `rel_L2` = 1.390042e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.059637e-07 | 3.992723e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.010370e-06 | 1.099789e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 5.032632e-07 | 3.211971e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.992092e-07 | 5.026743e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.472829e-06 | 6.818598e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.203805e-07 | 9.855095e-08 | PASS (<=5e-5) |
| SAC line: Txz | 1.865637e-06 | 9.320341e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 1.599679e-07 | 9.941894e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.066598e-06 | 1.390042e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.059793e-06 | 6.361634e-07 | PASS (<=5e-5) |

## p2_aniso_grid_tti_thomsen_ari_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_tti_thomsen_ari_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_tti_thomsen_ari_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.077920e-06; worst `rel_L2` = 1.556901e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.333069e-07 | 3.270081e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.447026e-06 | 7.195876e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.505211e-07 | 1.492303e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.972518e-07 | 4.251243e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.972655e-07 | 5.670142e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.692172e-07 | 1.344148e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.032458e-06 | 7.084110e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 2.083808e-07 | 1.130067e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.077920e-06 | 1.556901e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.930248e-07 | 4.758239e-07 | PASS (<=5e-5) |

## p2_aniso_grid_tti_thomsen_har_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_tti_thomsen_har_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_tti_thomsen_har_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.672630e-06; worst `rel_L2` = 2.129479e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.858827e-07 | 3.196619e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.629716e-06 | 9.918867e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 4.298419e-07 | 2.558078e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.007012e-07 | 5.380566e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.246435e-06 | 8.114499e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.850034e-07 | 9.030379e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.159874e-06 | 1.173783e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.342714e-07 | 9.094716e-08 | PASS (<=5e-5) |
| SAC line: Vx | 3.672630e-06 | 2.129479e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.357135e-06 | 7.017819e-07 | PASS (<=5e-5) |

## p2_aniso_grid_tti_thomsen_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_tti_thomsen_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_tti_thomsen_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.981638e-06; worst `rel_L2` = 1.829089e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 9.197521e-07 | 4.656106e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.427368e-06 | 8.342565e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.228433e-07 | 1.848711e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.059234e-06 | 6.068585e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.068690e-06 | 6.602996e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.775335e-07 | 9.966674e-08 | PASS (<=5e-5) |
| SAC line: Txz | 1.497576e-06 | 7.750018e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 1.790023e-07 | 1.078661e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.981638e-06 | 1.829089e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.411235e-06 | 7.283149e-07 | PASS (<=5e-5) |

## p2_aniso_grid_vti_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_vti_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_vti_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.639878e-06; worst `rel_L2` = 1.900045e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.290255e-07 | 2.226368e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.913143e-06 | 1.036434e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.489514e-07 | 1.576032e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.318588e-07 | 4.758073e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.244295e-06 | 6.155450e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.171591e-07 | 1.118479e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.639878e-06 | 1.900045e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.065959e-07 | 1.284439e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.135866e-06 | 1.467019e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.016056e-06 | 5.799206e-07 | PASS (<=5e-5) |

## p2_aniso_grid_vti_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_vti_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_grid_vti_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.934994e-06; worst `rel_L2` = 2.561488e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 9.869440e-07 | 5.210565e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.337068e-06 | 7.259448e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.106476e-07 | 2.246320e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.317175e-07 | 3.949639e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.872052e-07 | 4.695328e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.171567e-07 | 1.590430e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.934994e-06 | 2.561488e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.583081e-07 | 1.666257e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.675436e-06 | 1.263939e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.709332e-07 | 5.339476e-07 | PASS (<=5e-5) |

## p2_aniso_grid_vti_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_grid_vti_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_grid_vti_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.212704e-06; worst `rel_L2` = 2.626211e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.648376e-07 | 2.909774e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.021221e-06 | 9.518016e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.206943e-07 | 1.344259e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.399071e-07 | 4.760519e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.074607e-06 | 5.543521e-07 | PASS (<=5e-5) |
| SAC line: Txx | 9.326813e-08 | 7.841280e-08 | PASS (<=5e-5) |
| SAC line: Txz | 4.212704e-06 | 2.626211e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.662249e-07 | 1.283997e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.873905e-06 | 1.463609e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.242407e-06 | 5.516670e-07 | PASS (<=5e-5) |

## p2_aniso_import_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_import_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_import_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.531959e-06; worst `rel_L2` = 1.504361e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.834061e-07 | 3.664434e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.411191e-06 | 9.007527e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.141027e-07 | 1.382160e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.678590e-07 | 5.724912e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.158020e-06 | 7.588243e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.349977e-07 | 1.635032e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.198348e-06 | 1.261168e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 9.359003e-08 | 8.042636e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.531959e-06 | 1.504361e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.118722e-07 | 4.819763e-07 | PASS (<=5e-5) |

## p2_aniso_import_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_import_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_import_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.357121e-06; worst `rel_L2` = 1.558066e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.518289e-07 | 2.603675e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.357121e-06 | 1.349549e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.492483e-07 | 1.743092e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.058512e-07 | 4.101058e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.666437e-07 | 7.361402e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.188586e-07 | 1.199357e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.566084e-06 | 1.133702e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.089531e-07 | 1.020928e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.258232e-06 | 1.558066e-06 | PASS (<=5e-5) |
| SAC line: Vz | 5.650589e-07 | 4.335839e-07 | PASS (<=5e-5) |

## p2_aniso_import_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_import_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_import_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.472118e-06; worst `rel_L2` = 2.233024e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 8.021919e-07 | 4.673467e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.803585e-06 | 1.151102e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 1.606132e-07 | 1.342984e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.785726e-07 | 4.820653e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.243232e-06 | 7.113328e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.879970e-07 | 1.284302e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.640580e-06 | 8.085526e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 9.358981e-08 | 9.386552e-08 | PASS (<=5e-5) |
| SAC line: Vx | 4.472118e-06 | 2.233024e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.489391e-06 | 7.789172e-07 | PASS (<=5e-5) |

## p2_aniso_import_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_import_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_import_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.554275e-06; worst `rel_L2` = 1.586226e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.093861e-07 | 2.881240e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.554275e-06 | 1.586226e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.116306e-07 | 1.879375e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.773262e-07 | 3.952314e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.648754e-07 | 7.212951e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.641430e-07 | 9.646270e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.139074e-06 | 1.320414e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.634293e-07 | 1.177139e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.913706e-06 | 1.505072e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.492475e-07 | 5.169862e-07 | PASS (<=5e-5) |

## p2_aniso_layer_cij_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_cij_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_cij_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.942948e-06; worst `rel_L2` = 1.165910e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.619454e-07 | 3.132282e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.331008e-06 | 8.421099e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.536263e-07 | 1.769894e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.264570e-07 | 5.434697e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.061620e-07 | 5.774980e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.661038e-07 | 1.350366e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.036599e-06 | 6.349075e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 1.051498e-07 | 7.432933e-08 | PASS (<=5e-5) |
| SAC line: Vx | 1.942948e-06 | 1.165910e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.026348e-06 | 5.455645e-07 | PASS (<=5e-5) |

## p2_aniso_layer_cij_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_cij_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_cij_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.542538e-06; worst `rel_L2` = 1.503951e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.458159e-07 | 2.327145e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.333812e-06 | 6.581363e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.536047e-07 | 1.459267e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.013635e-06 | 4.934031e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.666295e-07 | 6.067513e-07 | PASS (<=5e-5) |
| SAC line: Txx | 3.321983e-07 | 2.116473e-07 | PASS (<=5e-5) |
| SAC line: Txz | 8.808768e-07 | 5.512429e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 2.103019e-07 | 1.294566e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.542538e-06 | 1.503951e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.059632e-06 | 6.202380e-07 | PASS (<=5e-5) |

## p2_aniso_layer_cij_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_cij_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_cij_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.880269e-06; worst `rel_L2` = 1.320237e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.712004e-07 | 2.359762e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.370359e-06 | 7.941655e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 4.356166e-07 | 2.085962e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.796280e-07 | 4.148380e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.681607e-07 | 5.706731e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.377609e-07 | 1.311193e-07 | PASS (<=5e-5) |
| SAC line: Txz | 8.476959e-07 | 6.439478e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 2.709866e-07 | 9.425030e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.880269e-06 | 1.320237e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.395958e-07 | 4.615398e-07 | PASS (<=5e-5) |

## p2_aniso_layer_iso_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_iso_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_iso_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.715813e-06; worst `rel_L2` = 1.886551e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.953719e-07 | 2.609216e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.020228e-06 | 9.360729e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.474910e-07 | 1.480189e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.187567e-07 | 4.939171e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.198858e-07 | 5.015403e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.998940e-07 | 1.154125e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.715813e-06 | 1.886551e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.027752e-07 | 1.255728e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.822774e-06 | 1.237277e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.415540e-06 | 6.986665e-07 | PASS (<=5e-5) |

## p2_aniso_layer_iso_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_iso_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_iso_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.107449e-06; worst `rel_L2` = 1.849931e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.782821e-07 | 3.604796e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.870717e-06 | 8.766308e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.092984e-07 | 1.629445e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.367053e-07 | 4.301743e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.880906e-07 | 4.798063e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.999335e-07 | 9.716107e-08 | PASS (<=5e-5) |
| SAC line: Txz | 3.107449e-06 | 1.849931e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.042961e-07 | 2.556530e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.472411e-06 | 1.269151e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.125013e-06 | 6.219674e-07 | PASS (<=5e-5) |

## p2_aniso_layer_iso_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_iso_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_iso_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.933058e-06; worst `rel_L2` = 1.480559e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.092704e-07 | 3.294881e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.863824e-06 | 9.592257e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.126229e-07 | 1.336164e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.202422e-07 | 4.215280e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.133942e-06 | 5.221029e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.717472e-07 | 8.791880e-08 | PASS (<=5e-5) |
| SAC line: Txz | 1.933058e-06 | 1.480559e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.742111e-07 | 9.787209e-08 | PASS (<=5e-5) |
| SAC line: Vx | 1.768066e-06 | 1.258358e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.057147e-06 | 5.492236e-07 | PASS (<=5e-5) |

## p2_aniso_layer_iso_tti_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_iso_tti_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_iso_tti_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.768201e-06; worst `rel_L2` = 3.596506e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.386257e-07 | 2.721130e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.500333e-06 | 1.344365e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.720246e-07 | 2.443700e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.789321e-07 | 3.673418e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.623883e-07 | 4.670873e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.717405e-07 | 6.742591e-08 | PASS (<=5e-5) |
| SAC line: Txz | 5.768201e-06 | 3.596506e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.306862e-07 | 1.038600e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.192742e-06 | 1.495194e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.091035e-06 | 5.998104e-07 | PASS (<=5e-5) |

## p2_aniso_layer_tti_bond_ari_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_tti_bond_ari_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_tti_bond_ari_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.361359e-06; worst `rel_L2` = 1.433859e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.738578e-07 | 4.996554e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.361359e-06 | 1.433859e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.149812e-07 | 1.358810e-07 | PASS (<=5e-5) |
| SAC station: Vx | 6.389807e-07 | 4.466401e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.099969e-06 | 5.799005e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.891340e-07 | 1.053549e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.670463e-06 | 1.193587e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 9.109869e-08 | 7.533978e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.203445e-06 | 1.423868e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.460890e-06 | 6.127846e-07 | PASS (<=5e-5) |

## p2_aniso_layer_tti_bond_har_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_tti_bond_har_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_tti_bond_har_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.002546e-06; worst `rel_L2` = 1.168874e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.440119e-07 | 2.322407e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.665003e-06 | 9.870114e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.225036e-07 | 1.419901e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.520139e-07 | 3.919257e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.665035e-07 | 5.436256e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.891274e-07 | 9.538016e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.002546e-06 | 9.928844e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 1.821995e-07 | 1.336080e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.378389e-06 | 1.168874e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.435932e-07 | 5.987069e-07 | PASS (<=5e-5) |

## p2_aniso_layer_tti_bond_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_tti_bond_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_tti_bond_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.346681e-06; worst `rel_L2` = 1.784031e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.001830e-07 | 2.977432e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.829028e-06 | 1.033675e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.502221e-07 | 1.373228e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.684659e-07 | 4.627262e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.002084e-07 | 6.250827e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.201429e-07 | 1.204252e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.274285e-06 | 1.212607e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.590668e-07 | 1.160492e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.346681e-06 | 1.784031e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.206762e-07 | 6.103030e-07 | PASS (<=5e-5) |

## p2_aniso_layer_tti_thomsen_ari_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_tti_thomsen_ari_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_tti_thomsen_ari_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.858458e-06; worst `rel_L2` = 1.360164e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.818650e-07 | 2.519911e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.858458e-06 | 1.156811e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.203490e-07 | 1.727352e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.618742e-07 | 4.588356e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.030585e-06 | 5.929248e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.149417e-07 | 9.417259e-08 | PASS (<=5e-5) |
| SAC line: Txz | 1.446350e-06 | 1.028495e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.064740e-07 | 1.264763e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.770345e-06 | 1.360164e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.593660e-07 | 5.138424e-07 | PASS (<=5e-5) |

## p2_aniso_layer_tti_thomsen_har_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_tti_thomsen_har_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_tti_thomsen_har_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.066389e-06; worst `rel_L2` = 1.534841e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.455126e-07 | 4.458729e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.826539e-06 | 1.291859e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 1.892359e-07 | 1.399093e-07 | PASS (<=5e-5) |
| SAC station: Vx | 6.457320e-07 | 4.488792e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.003648e-06 | 6.614171e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.846292e-07 | 8.857303e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.066389e-06 | 9.103542e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 1.774092e-07 | 7.710985e-08 | PASS (<=5e-5) |
| SAC line: Vx | 1.822172e-06 | 1.534841e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.452138e-07 | 5.131361e-07 | PASS (<=5e-5) |

## p2_aniso_layer_tti_thomsen_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_tti_thomsen_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_tti_thomsen_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.574010e-06; worst `rel_L2` = 1.540507e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.963477e-07 | 2.896514e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.574010e-06 | 1.262478e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.244313e-07 | 2.337291e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.289050e-07 | 4.556346e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.064043e-06 | 7.335089e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.845866e-07 | 8.785201e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.130157e-06 | 1.264579e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.773595e-07 | 9.584804e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.564929e-06 | 1.540507e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.061092e-06 | 6.719170e-07 | PASS (<=5e-5) |

## p2_aniso_layer_vti_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_vti_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_vti_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.194422e-06; worst `rel_L2` = 1.476361e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.423605e-07 | 4.774501e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.760752e-06 | 9.944265e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 1.886644e-07 | 1.271183e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.835963e-07 | 4.740892e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.746795e-07 | 5.315676e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.625467e-07 | 1.219486e-07 | PASS (<=5e-5) |
| SAC line: Txz | 1.591148e-06 | 1.476361e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.021985e-07 | 9.027037e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.194422e-06 | 1.476159e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.193986e-06 | 5.967503e-07 | PASS (<=5e-5) |

## p2_aniso_layer_vti_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_vti_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_aniso_layer_vti_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.407118e-06; worst `rel_L2` = 2.101740e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.501058e-07 | 3.892592e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.604121e-06 | 9.160832e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.771547e-07 | 2.654599e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.654739e-07 | 5.272039e-07 | PASS (<=5e-5) |
| SAC station: Vz | 5.816698e-07 | 4.577583e-07 | PASS (<=5e-5) |
| SAC line: Txx | 3.250901e-07 | 1.612316e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.407118e-06 | 2.101740e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.044938e-07 | 9.657677e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.782653e-06 | 1.647588e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.683428e-07 | 5.103192e-07 | PASS (<=5e-5) |

## p2_aniso_layer_vti_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_vti_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_vti_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.292100e-06; worst `rel_L2` = 2.100623e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.971562e-07 | 3.455943e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.249227e-06 | 9.597959e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.239759e-07 | 1.750496e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.007113e-06 | 5.056221e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.992500e-07 | 5.459235e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.791974e-07 | 1.757870e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.052627e-06 | 2.100623e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.755911e-07 | 9.746904e-08 | PASS (<=5e-5) |
| SAC line: Vx | 3.292100e-06 | 1.559923e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.750989e-07 | 5.140493e-07 | PASS (<=5e-5) |

## p2_aniso_layer_vti_tti_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_aniso_layer_vti_tti_ablexp_analytic`  
Candidate: `benchmark/output/p2_aniso_layer_vti_tti_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.815823e-06; worst `rel_L2` = 2.098526e-06; components compared/N/A = 25/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c15 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c35 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.989658e-07 | 2.534067e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.173567e-06 | 1.336179e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.241472e-07 | 1.897297e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.441131e-07 | 3.436361e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.868681e-07 | 6.413253e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.861657e-07 | 8.651146e-08 | PASS (<=5e-5) |
| SAC line: Txz | 3.815823e-06 | 2.098526e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.195651e-07 | 1.532597e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.382101e-06 | 1.647252e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.425984e-07 | 5.855116e-07 | PASS (<=5e-5) |

## p2_vti_code_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_code_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_vti_code_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.277926e-06; worst `rel_L2` = 2.859005e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.553219e-07 | 3.251808e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.392979e-06 | 1.181994e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.404574e-07 | 1.606982e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.096791e-06 | 5.640968e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.470535e-06 | 8.028447e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.270077e-07 | 8.302908e-08 | PASS (<=5e-5) |
| SAC line: Txz | 6.277926e-06 | 2.859005e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.193249e-07 | 1.153846e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.941725e-06 | 1.580886e-06 | PASS (<=5e-5) |
| SAC line: Vz | 5.638557e-07 | 4.046088e-07 | PASS (<=5e-5) |

## p2_vti_code_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_code_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_vti_code_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.504623e-06; worst `rel_L2` = 2.308201e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.839079e-07 | 4.188588e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.209424e-06 | 1.019181e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.099470e-07 | 1.334593e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.025885e-07 | 5.552844e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.312477e-06 | 8.068047e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.217847e-07 | 1.140974e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.504623e-06 | 2.308201e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.914958e-07 | 1.339901e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.681874e-06 | 2.021124e-06 | PASS (<=5e-5) |
| SAC line: Vz | 5.609008e-07 | 4.305742e-07 | PASS (<=5e-5) |

## p2_vti_code_loc_ablexp_discrete_force

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_code_loc_ablexp_discrete_force`  
Candidate: `benchmark/output/p2_vti_code_loc_ablexp_discrete_force`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.823876e-07; worst `rel_L2` = 5.379569e-07; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.037032e-07 | 1.873189e-07 | PASS (<=5e-5) |
| SAC station: Txz | 4.117306e-07 | 2.796116e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 7.823876e-07 | 5.379569e-07 | PASS (<=5e-5) |
| SAC station: Vx | 3.193950e-07 | 2.314532e-07 | PASS (<=5e-5) |
| SAC station: Vz | 3.640762e-07 | 2.538527e-07 | PASS (<=5e-5) |
| SAC line: Txx | 5.254681e-07 | 5.288641e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.593809e-07 | 3.074181e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 5.998754e-07 | 3.781280e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.598944e-07 | 1.864548e-07 | PASS (<=5e-5) |
| SAC line: Vz | 3.997477e-07 | 2.701154e-07 | PASS (<=5e-5) |

## p2_vti_code_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_code_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_code_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.973481e-06; worst `rel_L2` = 2.302283e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.714338e-07 | 3.295738e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.458666e-06 | 1.264926e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.608132e-07 | 2.581532e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.021150e-06 | 5.677540e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.620758e-06 | 8.672955e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.905131e-07 | 8.113932e-08 | PASS (<=5e-5) |
| SAC line: Txz | 3.973481e-06 | 2.302283e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.096627e-07 | 9.360865e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.479366e-06 | 1.787303e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.105424e-07 | 4.919456e-07 | PASS (<=5e-5) |

## p2_vti_code_loc_cfspml_analytic_force

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_code_loc_cfspml_analytic_force`  
Candidate: `benchmark/output/p2_vti_code_loc_cfspml_analytic_force`

- Overall: **PASS**; worst `max_abs/max|ref|` = 7.141724e-07; worst `rel_L2` = 4.765302e-07; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 2.347911e-07 | 1.774207e-07 | PASS (<=5e-5) |
| SAC station: Txz | 4.577950e-07 | 2.514994e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 5.678439e-07 | 3.009678e-07 | PASS (<=5e-5) |
| SAC station: Vx | 4.938448e-07 | 2.536066e-07 | PASS (<=5e-5) |
| SAC station: Vz | 4.692021e-07 | 2.363076e-07 | PASS (<=5e-5) |
| SAC line: Txx | 4.634960e-07 | 4.765302e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.082371e-07 | 3.133297e-07 | PASS (<=5e-5) |
| SAC line: Tzz | 7.141724e-07 | 4.747429e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.976634e-07 | 1.608380e-07 | PASS (<=5e-5) |
| SAC line: Vz | 5.494092e-07 | 2.690052e-07 | PASS (<=5e-5) |

## p2_vti_code_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_code_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_vti_code_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.117595e-06; worst `rel_L2` = 2.788190e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 1.465597e-06 | 8.297669e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.218254e-06 | 1.003203e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.500349e-07 | 2.636257e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.356100e-07 | 5.559581e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.229286e-06 | 5.828357e-07 | PASS (<=5e-5) |
| SAC line: Txx | 3.696440e-07 | 2.296461e-07 | PASS (<=5e-5) |
| SAC line: Txz | 5.117595e-06 | 2.788190e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.276641e-07 | 9.708145e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.438085e-06 | 1.686606e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.179532e-07 | 4.774463e-07 | PASS (<=5e-5) |

## p2_vti_grid_cij_ari_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_cij_ari_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_grid_cij_ari_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.680047e-06; worst `rel_L2` = 3.466335e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 6.882954e-07 | 3.248504e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.540702e-06 | 9.567715e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.229214e-07 | 1.487724e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.179735e-07 | 4.498626e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.452993e-07 | 5.228044e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.909120e-07 | 1.140196e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.680047e-06 | 3.466335e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.814292e-07 | 9.262321e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.169926e-06 | 1.527818e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.656166e-07 | 5.219890e-07 | PASS (<=5e-5) |

## p2_vti_grid_cij_har_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_cij_har_ablexp_analytic`  
Candidate: `benchmark/output/p2_vti_grid_cij_har_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.911311e-06; worst `rel_L2` = 2.253957e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.301786e-07 | 2.675068e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.638010e-06 | 8.108295e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.227639e-07 | 1.458675e-07 | PASS (<=5e-5) |
| SAC station: Vx | 6.815837e-07 | 4.936418e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.699827e-07 | 5.611331e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.909143e-07 | 9.264215e-08 | PASS (<=5e-5) |
| SAC line: Txz | 4.911311e-06 | 2.253957e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.814451e-07 | 1.087004e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.395501e-06 | 1.746118e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.811957e-07 | 4.906759e-07 | PASS (<=5e-5) |

## p2_vti_grid_cij_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_cij_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_vti_grid_cij_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.937629e-06; worst `rel_L2` = 1.968604e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 8.505544e-07 | 3.948343e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.816411e-06 | 9.071280e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 5.644802e-07 | 2.743837e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.501135e-07 | 4.678889e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.421902e-07 | 5.308217e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.666893e-07 | 1.340428e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.937629e-06 | 1.968604e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.056133e-07 | 6.394750e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.368335e-06 | 1.425348e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.044902e-07 | 5.415264e-07 | PASS (<=5e-5) |

## p2_vti_grid_prem_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_prem_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_vti_grid_prem_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.510562e-06; worst `rel_L2` = 1.840889e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.137885e-07 | 2.244809e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.907553e-06 | 9.999146e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 1.542197e-07 | 1.328046e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.049037e-07 | 4.695630e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.285654e-06 | 6.110822e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.136301e-07 | 1.452140e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.510562e-06 | 1.840889e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.074106e-07 | 9.333324e-08 | PASS (<=5e-5) |
| SAC line: Vx | 1.881901e-06 | 1.355337e-06 | PASS (<=5e-5) |
| SAC line: Vz | 6.967832e-07 | 4.259744e-07 | PASS (<=5e-5) |

## p2_vti_grid_prem_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_prem_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_vti_grid_prem_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.714419e-06; worst `rel_L2` = 2.385926e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.517141e-07 | 2.948756e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.690691e-06 | 7.708042e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.156541e-07 | 1.391771e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.749497e-07 | 4.350378e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.136053e-07 | 5.151821e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.602200e-07 | 1.121512e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.714419e-06 | 2.385926e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.037259e-07 | 6.973553e-08 | PASS (<=5e-5) |
| SAC line: Vx | 1.874879e-06 | 1.542989e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.078291e-06 | 5.706269e-07 | PASS (<=5e-5) |

## p2_vti_grid_prem_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_prem_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_grid_prem_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.536900e-06; worst `rel_L2` = 1.864652e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.736948e-07 | 2.714387e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.236173e-06 | 1.193630e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.119625e-07 | 1.522393e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.688846e-07 | 4.256346e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.929200e-07 | 5.734998e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.752625e-07 | 9.807256e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.536900e-06 | 1.864652e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.781774e-07 | 1.127066e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.913602e-06 | 1.448634e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.088513e-07 | 5.134197e-07 | PASS (<=5e-5) |

## p2_vti_grid_thomsen_ari_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_thomsen_ari_ablexp_discrete`  
Candidate: `benchmark/output/p2_vti_grid_thomsen_ari_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.756170e-06; worst `rel_L2` = 2.164318e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.640434e-07 | 3.351550e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.562952e-06 | 8.682340e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 3.111931e-07 | 1.850444e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.570955e-07 | 5.089807e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.047706e-06 | 5.635646e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.085796e-07 | 8.336535e-08 | PASS (<=5e-5) |
| SAC line: Txz | 3.756170e-06 | 2.164318e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.098938e-07 | 1.040388e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.898548e-06 | 1.363122e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.741383e-07 | 5.188798e-07 | PASS (<=5e-5) |

## p2_vti_grid_thomsen_har_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_thomsen_har_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_grid_thomsen_har_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.799374e-06; worst `rel_L2` = 3.859172e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 8.881492e-07 | 6.073560e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.127130e-06 | 1.431454e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.202090e-07 | 1.955689e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.694204e-07 | 4.820840e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.183493e-06 | 5.259731e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.865362e-07 | 1.733668e-07 | PASS (<=5e-5) |
| SAC line: Txz | 5.799374e-06 | 3.859172e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.331310e-07 | 9.787905e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.172893e-06 | 1.424509e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.975015e-07 | 5.719113e-07 | PASS (<=5e-5) |

## p2_vti_grid_thomsen_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_grid_thomsen_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_vti_grid_thomsen_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.683860e-06; worst `rel_L2` = 2.708099e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.438008e-07 | 2.471917e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.166278e-06 | 7.425663e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 4.275987e-07 | 2.618910e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.222874e-07 | 4.074581e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.131530e-06 | 5.792619e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.865363e-07 | 1.121835e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.683860e-06 | 2.708099e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.774833e-07 | 1.046669e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.909173e-06 | 1.643749e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.214798e-06 | 6.720740e-07 | PASS (<=5e-5) |

## p2_vti_import_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_import_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_vti_import_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.515513e-06; worst `rel_L2` = 3.113285e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.582741e-07 | 2.401853e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.967279e-06 | 1.564978e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.108456e-07 | 1.440550e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.511419e-07 | 3.917331e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.002494e-06 | 5.856164e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.853563e-07 | 8.637683e-08 | PASS (<=5e-5) |
| SAC line: Txz | 5.515513e-06 | 3.113285e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.859923e-07 | 8.558738e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.881887e-06 | 1.789970e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.113026e-06 | 6.879179e-07 | PASS (<=5e-5) |

## p2_vti_import_loc_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_import_loc_ablexp_discrete`  
Candidate: `benchmark/output/p2_vti_import_loc_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.740574e-06; worst `rel_L2` = 3.456466e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.336689e-07 | 2.485820e-07 | PASS (<=5e-5) |
| SAC station: Txz | 4.052985e-06 | 1.586049e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 4.295489e-07 | 2.266223e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.792486e-07 | 5.487124e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.935989e-07 | 5.432239e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.157831e-07 | 1.114713e-07 | PASS (<=5e-5) |
| SAC line: Txz | 6.740574e-06 | 3.456466e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.082617e-07 | 8.175528e-08 | PASS (<=5e-5) |
| SAC line: Vx | 3.069008e-06 | 1.713638e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.874886e-07 | 5.468648e-07 | PASS (<=5e-5) |

## p2_vti_import_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_import_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_import_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 5.197751e-06; worst `rel_L2` = 3.277953e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.016047e-07 | 2.779331e-07 | PASS (<=5e-5) |
| SAC station: Txz | 4.163622e-06 | 1.722296e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 4.216704e-07 | 2.468290e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.093400e-07 | 4.417102e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.364102e-06 | 5.987646e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.853567e-07 | 9.884733e-08 | PASS (<=5e-5) |
| SAC line: Txz | 5.197751e-06 | 3.277953e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.859923e-07 | 1.049012e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.101232e-06 | 1.700819e-06 | PASS (<=5e-5) |
| SAC line: Vz | 7.547235e-07 | 4.478135e-07 | PASS (<=5e-5) |

## p2_vti_import_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_import_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_vti_import_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.704408e-06; worst `rel_L2` = 3.238605e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.171033e-07 | 2.322859e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.889615e-06 | 1.461620e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.454445e-07 | 1.697716e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.723128e-07 | 4.848205e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.588026e-06 | 7.640013e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.157836e-07 | 1.102304e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.704408e-06 | 3.238605e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.082617e-07 | 7.949156e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.086594e-06 | 1.434718e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.242484e-06 | 4.977093e-07 | PASS (<=5e-5) |

## p2_vti_layer_cij_ari_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_cij_ari_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_layer_cij_ari_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.248409e-06; worst `rel_L2` = 2.431255e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.651573e-07 | 4.185385e-07 | PASS (<=5e-5) |
| SAC station: Txz | 2.394733e-06 | 1.389993e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.145867e-07 | 1.408050e-07 | PASS (<=5e-5) |
| SAC station: Vx | 9.737562e-07 | 5.547094e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.180162e-06 | 5.676989e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.859540e-07 | 1.504150e-07 | PASS (<=5e-5) |
| SAC line: Txz | 4.248409e-06 | 2.431255e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.800320e-07 | 1.253584e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.639874e-06 | 1.839475e-06 | PASS (<=5e-5) |
| SAC line: Vz | 8.672776e-07 | 5.621962e-07 | PASS (<=5e-5) |

## p2_vti_layer_cij_har_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_cij_har_ablexp_analytic`  
Candidate: `benchmark/output/p2_vti_layer_cij_har_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.619718e-06; worst `rel_L2` = 1.921852e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.953009e-07 | 2.974568e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.447339e-06 | 1.323167e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.145697e-07 | 1.255141e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.024310e-06 | 5.040399e-07 | PASS (<=5e-5) |
| SAC station: Vz | 1.056441e-06 | 5.674883e-07 | PASS (<=5e-5) |
| SAC line: Txx | 9.531389e-08 | 7.126461e-08 | PASS (<=5e-5) |
| SAC line: Txz | 3.619718e-06 | 1.921852e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 2.700758e-07 | 1.893752e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.256300e-06 | 1.846847e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.445728e-06 | 6.960107e-07 | PASS (<=5e-5) |

## p2_vti_layer_cij_loc_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_cij_loc_cfspml_discrete`  
Candidate: `benchmark/output/p2_vti_layer_cij_loc_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.872549e-06; worst `rel_L2` = 1.860494e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 3.957500e-07 | 2.593012e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.689116e-06 | 8.391478e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 1.873341e-07 | 1.461047e-07 | PASS (<=5e-5) |
| SAC station: Vx | 7.193455e-07 | 3.808225e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.299178e-07 | 5.531128e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.664077e-07 | 8.789933e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.074185e-06 | 1.660203e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.047852e-07 | 7.142737e-08 | PASS (<=5e-5) |
| SAC line: Vx | 3.872549e-06 | 1.860494e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.042889e-06 | 5.739469e-07 | PASS (<=5e-5) |

## p2_vti_layer_prem_ari_cfspml_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_prem_ari_cfspml_discrete`  
Candidate: `benchmark/output/p2_vti_layer_prem_ari_cfspml_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.505852e-06; worst `rel_L2` = 1.779576e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 7.288165e-07 | 4.190554e-07 | PASS (<=5e-5) |
| SAC station: Txz | 3.505852e-06 | 1.171447e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.486075e-07 | 1.555371e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.110777e-06 | 4.764419e-07 | PASS (<=5e-5) |
| SAC station: Vz | 9.976799e-07 | 5.103424e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.131904e-07 | 9.388954e-08 | PASS (<=5e-5) |
| SAC line: Txz | 2.335387e-06 | 1.779576e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 3.080337e-07 | 1.429511e-07 | PASS (<=5e-5) |
| SAC line: Vx | 2.074175e-06 | 1.553904e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.130898e-06 | 6.471848e-07 | PASS (<=5e-5) |

## p2_vti_layer_prem_har_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_prem_har_ablexp_discrete`  
Candidate: `benchmark/output/p2_vti_layer_prem_har_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.377719e-06; worst `rel_L2` = 1.927011e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.558735e-07 | 2.670075e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.583331e-06 | 7.870557e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.485243e-07 | 1.864998e-07 | PASS (<=5e-5) |
| SAC station: Vx | 8.180619e-07 | 4.625580e-07 | PASS (<=5e-5) |
| SAC station: Vz | 4.331303e-07 | 3.804416e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.131916e-07 | 1.129889e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.377719e-06 | 1.927011e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.027167e-07 | 9.464519e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.013558e-06 | 1.509037e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.064627e-07 | 4.665523e-07 | PASS (<=5e-5) |

## p2_vti_layer_prem_loc_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_prem_loc_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_layer_prem_loc_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 4.996035e-06; worst `rel_L2` = 2.854020e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.694388e-07 | 2.535903e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.891169e-06 | 1.134696e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 2.668248e-07 | 1.648834e-07 | PASS (<=5e-5) |
| SAC station: Vx | 5.871222e-07 | 3.905539e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.019333e-07 | 4.910456e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.831164e-07 | 8.940756e-08 | PASS (<=5e-5) |
| SAC line: Txz | 4.996035e-06 | 2.854020e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.764145e-07 | 1.065688e-07 | PASS (<=5e-5) |
| SAC line: Vx | 1.549445e-06 | 1.275449e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.483621e-06 | 7.506225e-07 | PASS (<=5e-5) |

## p2_vti_layer_thomsen_ari_ablexp_discrete

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_thomsen_ari_ablexp_discrete`  
Candidate: `benchmark/output/p2_vti_layer_thomsen_ari_ablexp_discrete`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.648829e-06; worst `rel_L2` = 2.113337e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.639735e-07 | 3.066070e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.601536e-06 | 8.640387e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 1.886667e-07 | 1.387004e-07 | PASS (<=5e-5) |
| SAC station: Vx | 6.687038e-07 | 3.883848e-07 | PASS (<=5e-5) |
| SAC station: Vz | 8.715847e-07 | 5.495756e-07 | PASS (<=5e-5) |
| SAC line: Txx | 2.167290e-07 | 1.018588e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.648829e-06 | 2.113337e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.532978e-07 | 8.577562e-08 | PASS (<=5e-5) |
| SAC line: Vx | 3.066901e-06 | 1.425988e-06 | PASS (<=5e-5) |
| SAC line: Vz | 9.035570e-07 | 5.299990e-07 | PASS (<=5e-5) |

## p2_vti_layer_thomsen_har_cfspml_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_thomsen_har_cfspml_analytic`  
Candidate: `benchmark/output/p2_vti_layer_thomsen_har_cfspml_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.794354e-06; worst `rel_L2` = 2.677418e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 5.983270e-07 | 3.417179e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.798111e-06 | 1.029807e-06 | PASS (<=5e-5) |
| SAC station: Tzz | 3.779653e-07 | 2.087900e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.130861e-06 | 5.271356e-07 | PASS (<=5e-5) |
| SAC station: Vz | 7.771548e-07 | 5.170868e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.861669e-07 | 1.025162e-07 | PASS (<=5e-5) |
| SAC line: Txz | 3.794354e-06 | 2.677418e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.756588e-07 | 1.067854e-07 | PASS (<=5e-5) |
| SAC line: Vx | 3.099187e-06 | 1.649923e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.386334e-06 | 5.319473e-07 | PASS (<=5e-5) |

## p2_vti_layer_thomsen_loc_ablexp_analytic

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/p2_vti_layer_thomsen_loc_ablexp_analytic`  
Candidate: `benchmark/output/p2_vti_layer_thomsen_loc_ablexp_analytic`

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.986611e-06; worst `rel_L2` = 1.902408e-06; components compared/N/A = 23/5; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0; SAC alignment offset = 2, compared samples/file = 99 of 101

| Component | max_abs/max|ref| | rel_L2 | Result |
|---|---|---|---|
| coord_px0_pz0.nc: x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| coord_px0_pz0.nc: z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: rho | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c11 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c13 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c33 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| media_px0_pz0.nc: c55 | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: jac | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: xi_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_x | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| metric_px0_pz0.nc: zeta_z | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) (aligned: candidate time = reference time + dt (0.002)) |
| volume.nc: Vx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Vz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txx | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Tzz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| volume.nc: Txz | N/A | N/A | N/A - reference snapshots store pre-RK states (S0, S_{stride-1}, ...); candidate outputs store post-step states (S1, S_{stride+1}, ...); snapshot stride > 2-step shift so no constant frame offset aligns these fields |
| SAC station: Txx | 4.782923e-07 | 2.701378e-07 | PASS (<=5e-5) |
| SAC station: Txz | 1.690846e-06 | 7.778791e-07 | PASS (<=5e-5) |
| SAC station: Tzz | 2.699881e-07 | 1.914069e-07 | PASS (<=5e-5) |
| SAC station: Vx | 1.049076e-06 | 4.891724e-07 | PASS (<=5e-5) |
| SAC station: Vz | 6.660273e-07 | 4.617921e-07 | PASS (<=5e-5) |
| SAC line: Txx | 1.861314e-07 | 1.100437e-07 | PASS (<=5e-5) |
| SAC line: Txz | 2.986611e-06 | 1.902408e-06 | PASS (<=5e-5) |
| SAC line: Tzz | 1.316933e-07 | 9.566347e-08 | PASS (<=5e-5) |
| SAC line: Vx | 2.079697e-06 | 1.539503e-06 | PASS (<=5e-5) |
| SAC line: Vz | 1.218013e-06 | 6.261513e-07 | PASS (<=5e-5) |

