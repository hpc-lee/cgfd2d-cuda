# Numerical Comparison (cgfd2d-cuda vs GPU baseline / original CUDA solver)

- Generated: 2026-12-20 16:33:12 UTC
- Reference root: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline`
- Candidate root: `benchmark/output`
- Precision: FP32 single precision end-to-end
- Error measures per component: `max_abs/max|ref|` = max|new-ref| / max|ref|; `rel_L2` = ||new-ref||_2 / ||ref||_2
- Acceptance criteria: target <= 5e-05, upper limit <= 1e-04 (both measures). Values > upper limit are FAIL.
- SAC components are aggregated over all station files (`SAC station: <cmp>`) and all receiver-line files (`SAC line: <cmp>`) of the case; NetCDF rows are per variable.
- All numbers below are computed by `tests/compare_baselines.py` from the actual output files.

## Summary

| Case | Components checked | Worst max_abs/max|ref| | Worst rel_L2 | Structural check | Overall |
|---|---|---|---|---|---|
| b01_cart_cfspml_analytic_code | 26 | 3.588474e-05 | 8.528956e-06 | PASS | PASS |
| b02_cart_ablexp_analytic_code | 26 | 3.588474e-05 | 8.539007e-06 | PASS | PASS |
| b03_import_cfspml_analytic_code | 26 | 6.950965e-06 | 4.738362e-06 | PASS | PASS |
| b04_import_ablexp_analytic_code | 26 | 6.950965e-06 | 4.753989e-06 | PASS | PASS |
| b05_cart_cfspml_discrete_code | 26 | 2.602545e-05 | 1.519261e-05 | PASS | PASS |
| b06_cart_cfspml_analytic_import_media | 26 | 1.931285e-05 | 1.767434e-05 | PASS | PASS |
| b07_cart_cfspml_analytic_layer_media | 26 | 3.588474e-05 | 8.528956e-06 | PASS | PASS |
| b08_cart_cfspml_analytic_grid_media | 26 | 3.588474e-05 | 8.528956e-06 | PASS | PASS |
| b09_import_ablexp_discrete_layer_media | 26 | 8.329251e-06 | 5.273813e-06 | PASS | PASS |

## b01_cart_cfspml_analytic_code

Reference: `/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline/b01_cart_cfspml_analytic_code`  
Candidate: `benchmark/output/b01_cart_cfspml_analytic_code`

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.528956e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 1.299295e-06 | 5.162030e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 8.304239e-07 | 5.752874e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.539007e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 1.299295e-06 | 5.168539e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 8.304239e-07 | 5.748159e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.950965e-06; worst `rel_L2` = 4.738362e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 8.603666e-07 | 5.110987e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 1.124364e-06 | 5.493629e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 6.950965e-06; worst `rel_L2` = 4.753989e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 8.603666e-07 | 5.143175e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 1.124364e-06 | 5.496049e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 2.602545e-05; worst `rel_L2` = 1.519261e-05; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 7.795778e-07 | 5.045021e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 9.649581e-07 | 5.656954e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 1.931285e-05; worst `rel_L2` = 1.767434e-05; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 1.147712e-06 | 5.060494e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 1.067054e-06 | 5.658858e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.528956e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 1.299295e-06 | 5.162030e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 8.304239e-07 | 5.752874e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 3.588474e-05; worst `rel_L2` = 8.528956e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 1.299295e-06 | 5.162030e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 8.304239e-07 | 5.752874e-07 | PASS (<=5e-5) |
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

- Overall: **PASS**; worst `max_abs/max|ref|` = 8.329251e-06; worst `rel_L2` = 5.273813e-06; structural check (dims/vars/attrs/file sets/SAC headers): PASS; SAC header-difference files: 0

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
| volume_vel.nc: time | 0.000000e+00 | 0.000000e+00 | PASS (<=5e-5) |
| volume_vel.nc: Vx | 1.290551e-06 | 5.151996e-07 | PASS (<=5e-5) |
| volume_vel.nc: Vz | 1.124362e-06 | 5.561058e-07 | PASS (<=5e-5) |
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

