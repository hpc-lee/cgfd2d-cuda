import glob
import json
import os
import tempfile
import unittest

import numpy as np
from netCDF4 import Dataset

from cgfd2d import config, solver


def _write_smoke_inputs(td, ablexp=False, discrete=False):
    source_path = os.path.join(td, "source.src")
    if discrete:
        lines = ["evt_smoke", "1", "1 0.001 21", "2 0", "1 0",
                 "250 -150", "0.0"]
        for it in range(21):
            v = np.sin(2.0 * np.pi * 20.0 * it * 0.001) ** 3
            lines.append(f"{v:.8e} {v:.8e} 0")
        with open(source_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    else:
        content = """evt_smoke
1
0 0.04
2 0
1 0
250 -150
0.0 ricker_deriv 20 0.01 0 0 0 0 0 0 0 0
1e+08 1e+08 0
"""
        with open(source_path, "w") as f:
            f.write(content)

    station_path = os.path.join(td, "station.list")
    with open(station_path, "w") as f:
        f.write("2\n")
        f.write("sta1 1 1 250.000 10.000\n")
        f.write("sta2 1 1 150.000 20.000\n")

    if ablexp:
        xb = {"ablexp": {"number_of_layers": 5, "ref_vel": 3000.0}}
        zb = {"ablexp": {"number_of_layers": 5, "ref_vel": 3000.0}}
    else:
        xb = {"cfspml": {"number_of_layers": 5, "alpha_max": 3.14,
                         "beta_max": 2.0, "ref_vel": 3000.0}}
        zb = {"cfspml": {"number_of_layers": 5, "alpha_max": 3.14,
                         "beta_max": 2.0, "ref_vel": 3000.0}}

    cfg = {
        "number_of_total_grid_points_x": 51,
        "number_of_total_grid_points_z": 31,
        "size_of_time_step": 0.001,
        "number_of_time_steps": 20,
        "check_stability": 1,
        "boundary_x_left": xb,
        "boundary_x_right": xb,
        "boundary_z_bottom": zb,
        "boundary_z_top": {"free": "timg"},
        "grid_generation_method": {
            "cartesian": {"origin": [0.0, -300.0], "inteval": [10.0, 10.0]}
        },
        "is_export_grid": 1,
        "grid_export_dir": td,
        "metric_calculation_method": {"calculate": 1},
        "is_export_metric": 1,
        "is_export_media": 1,
        "media_export_dir": td,
        "in_source_file": source_path,
        "output_dir": td,
        "in_station_file": station_path,
        "receiver_line": [
            {"name": "line_x", "grid_index_start": [6, 16],
             "grid_index_incre": [10, 0], "grid_index_count": 4}
        ],
        "snapshot": [
            {"name": "snap_vel", "grid_index_start": [1, 1],
             "grid_index_count": [51, 31], "grid_index_incre": [1, 1],
             "time_index_start": 0, "time_index_incre": 10,
             "save_velocity": 1, "save_stress": 0, "save_strain": 0},
            {"name": "snap_all", "grid_index_start": [1, 1],
             "grid_index_count": [51, 31], "grid_index_incre": [1, 1],
             "time_index_start": 0, "time_index_incre": 20,
             "save_velocity": 0, "save_stress": 1, "save_strain": 1},
        ],
        "medium": {"type": "elastic_iso", "input_way": "code",
                   "equivalent_medium_method": "loc"},
    }
    return cfg


class TestSolverSmoke(unittest.TestCase):
    def test_cfspml_analytic_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = config.parse_config(_write_smoke_inputs(td))
            res = solver.run_config(cfg, verbose=False)
            self.assertEqual(len(res["receivers"]), 2)
            self.assertEqual(len(res["lines"]), 1)
            self.assertEqual(len(res["snapshots"]), 2)
            self.assertEqual(res["nt_total"], 21)
            for recv in res["receivers"]:
                s = np.asarray(recv["seismo"])
                self.assertTrue(np.all(np.isfinite(s)))
                self.assertGreater(np.max(np.abs(s)), 0.0)
            # expected files: coord, metric, media, 2 snapshots, SACs
            names = [os.path.basename(p) for p in glob.glob(td + "/*")]
            self.assertIn("coord_px0_pz0.nc", names)
            self.assertIn("metric_px0_pz0.nc", names)
            self.assertIn("media_px0_pz0.nc", names)
            self.assertIn("snap_vel.nc", names)
            self.assertIn("snap_all.nc", names)
            # stations: 2 (5+3)=16 SACs; line: 4*5=20 SACs
            self.assertEqual(len(glob.glob(td + "/*.sac")), 36)
            with Dataset(os.path.join(td, "snap_vel.nc"), "r") as ds:
                self.assertEqual(ds.variables["Vx"].shape, (3, 31, 51))
                self.assertEqual(list(ds.dimensions), ["time", "k", "i"])
                self.assertEqual(list(ds.variables), ["time", "Vx", "Vz"])
            with Dataset(os.path.join(td, "snap_all.nc"), "r") as ds:
                self.assertEqual(
                    list(ds.variables),
                    ["time", "Txx", "Tzz", "Txz", "Exx", "Ezz", "Exz"],
                )

    def test_ablexp_discrete_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = config.parse_config(
                _write_smoke_inputs(td, ablexp=True, discrete=True)
            )
            res = solver.run_config(cfg, verbose=False)
            self.assertEqual(len(res["receivers"]), 2)
            self.assertEqual(len(res["lines"]), 1)
            for recv in res["receivers"]:
                s = np.asarray(recv["seismo"])
                self.assertTrue(np.all(np.isfinite(s)))
                self.assertGreater(np.max(np.abs(s)), 0.0)


if __name__ == "__main__":
    unittest.main()
