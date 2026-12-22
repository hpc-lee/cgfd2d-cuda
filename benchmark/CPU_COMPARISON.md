# CPU vs CUDA Numerical Comparison (63 CPU benchmark cases)

- Reference: `/data/lihl/code/cgfd2d-cpu/dev/benchmark/output`
- Candidate: CUDA serial outputs for the same case configurations
- Error measures: per variable `max_abs/max|ref|` and `rel_L2` (FP32)
- Informational only: no pass threshold is applied to CPU-vs-CUDA differences

| Case | Components | Worst max_abs/max|ref| | Worst rel_L2 | Worst variable | Issues |
|---|---:|---:|---:|---|---|
| b01_cart_cfspml_analytic_code | 42 | 1.352510e-01 | 1.292015e-01 | event_bench.line_z_1.nc:Vx |  |
| b02_cart_ablexp_analytic_code | 42 | 1.352510e-01 | 1.292015e-01 | event_bench.line_z_1.nc:Vx |  |
| b03_import_cfspml_analytic_code | 42 | 1.855696e-01 | 1.750787e-01 | event_bench.line_z_1.nc:Txz |  |
| b04_import_ablexp_analytic_code | 42 | 1.855696e-01 | 1.750786e-01 | event_bench.line_z_1.nc:Txz |  |
| b05_cart_cfspml_discrete_code | 42 | 1.352642e-01 | 1.292064e-01 | event_bench.line_z_1.nc:Vx |  |
| b06_cart_cfspml_analytic_import_media | 42 | 1.352736e-01 | 1.292068e-01 | event_bench.line_z_1.nc:Vx |  |
| b07_cart_cfspml_analytic_layer_media | 42 | 1.352510e-01 | 1.292015e-01 | event_bench.line_z_1.nc:Vx |  |
| b08_cart_cfspml_analytic_grid_media | 42 | 1.352510e-01 | 1.292015e-01 | event_bench.line_z_1.nc:Vx |  |
| b09_import_ablexp_discrete_layer_media | 42 | 1.856018e-01 | 1.750957e-01 | event_bench.line_z_1.nc:Txz |  |
| p2_acoustic_code | 33 | 1.162386e-01 | 1.127583e-01 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_force | 33 | 1.600690e-02 | 1.569484e-02 | volume.nc:Vz |  |
| p2_acoustic_grid_ari | 33 | 9.132727e-02 | 4.562300e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_grid_har | 33 | 9.358429e-02 | 4.717200e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_grid_loc | 33 | 9.212360e-02 | 4.613914e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_import | 33 | 2.400848e-02 | 1.347404e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_layer_ari | 33 | 3.793125e-02 | 1.958404e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_layer_har | 33 | 3.796033e-02 | 1.942840e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_layer_loc | 33 | 3.600994e-02 | 1.892273e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_acoustic_snapshot_strain | 31 | 1.162386e-01 | 1.127583e-01 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_code | 46 | 3.307090e-01 | 2.791500e-01 | event_p2.line_z_1.nc:Txz |  |
| p2_aniso_grid_cij_ari | 46 | 1.662551e-02 | 1.589277e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_cij_har | 46 | 1.662268e-02 | 1.589299e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_cij_loc | 46 | 1.659556e-02 | 1.588438e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_tti_bond_ari | 46 | 1.930342e-02 | 1.634808e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_tti_bond_har | 46 | 1.937296e-02 | 1.634893e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_tti_bond_loc | 46 | 1.917757e-02 | 1.635125e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_tti_thomsen_ari | 46 | 1.731281e-02 | 1.575939e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_tti_thomsen_har | 46 | 1.733342e-02 | 1.575943e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_grid_tti_thomsen_loc | 46 | 1.709808e-02 | 1.576372e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_import | 46 | 2.075522e-02 | 1.687223e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_layer_cij_ari | 46 | 1.653172e-02 | 1.573016e-02 | volume.nc:Txx |  |
| p2_aniso_layer_cij_har | 46 | 1.653075e-02 | 1.573017e-02 | volume.nc:Txx |  |
| p2_aniso_layer_cij_loc | 46 | 1.651799e-02 | 1.573192e-02 | volume.nc:Txx |  |
| p2_aniso_layer_tti_bond_ari | 46 | 1.827021e-02 | 1.617229e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_layer_tti_bond_har | 46 | 1.826245e-02 | 1.617294e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_layer_tti_bond_loc | 46 | 1.833376e-02 | 1.616165e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_aniso_layer_tti_thomsen_ari | 46 | 1.627290e-02 | 1.568326e-02 | volume.nc:Txx |  |
| p2_aniso_layer_tti_thomsen_har | 46 | 1.627095e-02 | 1.567973e-02 | volume.nc:Txx |  |
| p2_aniso_layer_tti_thomsen_loc | 46 | 1.626414e-02 | 1.567604e-02 | volume.nc:Txx |  |
| p2_eliso_grid_ari | 45 | 7.014547e-02 | 3.700152e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_eliso_grid_har | 45 | 7.040654e-02 | 3.718427e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_eliso_layer_ari | 45 | 3.462022e-02 | 2.367651e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_eliso_layer_har | 45 | 3.436717e-02 | 2.361608e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_code | 44 | 3.307090e-01 | 2.791500e-01 | event_p2.line_z_1.nc:Txz |  |
| p2_vti_grid_cij_ari | 44 | 6.569143e-02 | 4.543584e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_cij_har | 44 | 6.600762e-02 | 4.542278e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_cij_loc | 44 | 6.192928e-02 | 4.223748e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_prem_ari | 44 | 5.633548e-02 | 2.992621e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_prem_har | 44 | 5.664125e-02 | 3.016244e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_prem_loc | 44 | 5.409128e-02 | 2.747921e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_thomsen_ari | 44 | 6.538158e-02 | 3.559246e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_thomsen_har | 44 | 6.547563e-02 | 3.585132e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_grid_thomsen_loc | 44 | 5.326623e-02 | 3.136120e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_import | 44 | 5.895335e-02 | 3.564097e-02 | event_p2.line_z_1.nc:Txz |  |
| p2_vti_layer_cij_ari | 44 | 3.456453e-02 | 2.997740e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_cij_har | 44 | 3.463332e-02 | 2.995786e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_cij_loc | 44 | 3.355279e-02 | 2.872112e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_prem_ari | 44 | 3.099147e-02 | 2.051560e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_prem_har | 44 | 3.112323e-02 | 2.057834e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_prem_loc | 44 | 2.977023e-02 | 1.996926e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_thomsen_ari | 44 | 3.483871e-02 | 2.411061e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_thomsen_har | 44 | 3.529770e-02 | 2.409786e-02 | event_p2.line_z_1.nc:Vx |  |
| p2_vti_layer_thomsen_loc | 44 | 3.315675e-02 | 2.314283e-02 | event_p2.line_z_1.nc:Vx |  |

Cases: 63; worst max_abs/max|ref| = 3.307090e-01; worst rel_L2 = 2.791500e-01
Unsupported viscoelastic CPU cases (4): p2_visco_gmb_ablexp, p2_visco_gmb_code, p2_visco_gmb_import, p2_visco_graves_code
