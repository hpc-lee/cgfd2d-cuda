import glob
import json
import os
import tempfile
import unittest

import numpy as np
from netCDF4 import Dataset

from cgfd2d import config, solver


def _write_smoke_inputs(td, ablexp=False, discrete=False):
    source_path = os.path.join(td, "source.json")
    if discrete:
        values = [
            float(np.sin(2.0 * np.pi * 20.0 * it * 0.001) ** 3)
            for it in range(21)
        ]
        source = {
            "event": "evt_smoke",
            "coordinate_type": "physical",
                "mechanism": "moment",
            "stf": {"type": "discrete", "dt": 0.001, "nt": 21},
            "sources": [{
                "x": 250.0,
                "z": -150.0,
                "tstart": 0.0,
                "samples": {
                    "moment_xx": values,
                    "moment_zz": values,
                    "moment_xz": [0.0] * 21,
                },
            }],
        }
    else:
        source = {
            "event": "evt_smoke",
            "coordinate_type": "physical",
                "mechanism": "moment",
            "stf": {"type": "analytic", "length": 0.04},
            "sources": [{
                "x": 250.0,
                "z": -150.0,
                "tstart": 0.0,
                "wavelet": {
                    "type": "ricker_deriv",
                    "coefficients": [20.0, 0.01],
                },
                "moment": {"xx": 1e8, "zz": 1e8, "xz": 0.0},
            }],
        }
    with open(source_path, "w", encoding="utf-8") as f:
        json.dump(source, f)

    station_path = os.path.join(td, "station.json")
    station = {
        "coordinate_type": "physical",
        "stations": [
            {"name": "sta1", "x": 250.0, "z": -10.0},
            {"name": "sta2", "x": 150.0, "z": -20.0},
        ],
    }
    with open(station_path, "w", encoding="utf-8") as f:
        json.dump(station, f)

    if ablexp:
        xb = {"type": "ablexp", "number_of_layers": 5, "ref_vel": 3000.0}
        zb = {"type": "ablexp", "number_of_layers": 5, "ref_vel": 3000.0}
    else:
        xb = {"type": "cfspml", "number_of_layers": 5, "alpha_max": 3.14,
              "beta_max": 2.0, "ref_vel": 3000.0}
        zb = {"type": "cfspml", "number_of_layers": 5, "alpha_max": 3.14,
              "beta_max": 2.0, "ref_vel": 3000.0}

    cfg = {
        "grid": {
            "shape": [51, 31],
            "type": "cartesian",
            "origin": [0.0, -300.0],
            "spacing": [10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {
            "dt": 0.001,
            "steps": 20,
            "check_stability": True,
        },
        "boundaries": {
            "x_left": xb,
            "x_right": xb,
            "z_bottom": zb,
            "z_top": {"type": "free"},
        },
        "medium": {"type": "elastic_iso", "input": "code"},
        "source": {"file": source_path},
        "stations": {"file": station_path},
        "receiver_lines": [
            {"name": "line_x", "start": [5, 15],
             "increment": [10, 0], "count": 4}
        ],
        "snapshots": [
            {"name": "snap_vel", "start": [0, 0], "count": [51, 31],
             "increment": [1, 1], "time_start": 0, "time_increment": 10,
             "save_velocity": True, "save_stress": False,
             "save_strain": False},
            {"name": "snap_all", "start": [0, 0], "count": [51, 31],
             "increment": [1, 1], "time_start": 0, "time_increment": 20,
             "save_velocity": False, "save_stress": True,
             "save_strain": True},
        ],
        "output": {
            "directory": td,
            "grid_directory": td,
            "medium_directory": td,
            "export_grid": True,
            "export_metric": True,
            "export_medium": True,
        },
    }
    return cfg


class TestSolverSmoke(unittest.TestCase):
    def test_cfspml_analytic_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = config.parse_config(_write_smoke_inputs(td))
            res = solver.run_simulation(cfg)
            self.assertEqual(len(res["receivers"]), 2)
            self.assertEqual(len(res["lines"]), 1)
            self.assertEqual(len(res["snapshots"]), 2)
            self.assertEqual(res["steps"], 20)
            names = [os.path.basename(p) for p in glob.glob(td + "/*")]
            self.assertIn("coord_px0_pz0.nc", names)
            self.assertIn("metric_px0_pz0.nc", names)
            self.assertIn("media_px0_pz0.nc", names)
            self.assertIn("snap_vel.nc", names)
            self.assertIn("snap_all.nc", names)
            self.assertIn("evt_smoke.stations.nc", names)
            self.assertIn("evt_smoke.line_x.nc", names)
            self.assertEqual(len(glob.glob(td + "/*.sac")), 0)
            with Dataset(os.path.join(td, "evt_smoke.stations.nc"), "r") as ds:
                vx = np.asarray(ds["Vx"][:], dtype=np.float32)
                self.assertEqual(vx.shape, (20, 2))
                self.assertTrue(np.all(np.isfinite(vx)))
                self.assertGreater(float(np.max(np.abs(vx))), 0.0)
                self.assertEqual(
                    list(ds.variables),
                    ["time", "station_name", "x", "z", "Vx", "Vz",
                     "Txx", "Tzz", "Txz", "Exx", "Ezz", "Exz"],
                )
            with Dataset(os.path.join(td, "evt_smoke.line_x.nc"), "r") as ds:
                vx = np.asarray(ds["Vx"][:], dtype=np.float32)
                self.assertEqual(vx.shape, (20, 4))
                self.assertTrue(np.all(np.isfinite(vx)))
                self.assertGreater(float(np.max(np.abs(vx))), 0.0)
                self.assertEqual(
                    list(ds.variables),
                    ["time", "seq", "x", "z", "Vx", "Vz",
                     "Txx", "Tzz", "Txz"],
                )
            with Dataset(os.path.join(td, "snap_vel.nc"), "r") as ds:
                self.assertEqual(ds.variables["Vx"].shape, (2, 31, 51))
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
            res = solver.run_simulation(cfg)
            self.assertEqual(len(res["receivers"]), 2)
            self.assertEqual(len(res["lines"]), 1)
            with Dataset(os.path.join(td, "evt_smoke.stations.nc"), "r") as ds:
                vx = np.asarray(ds["Vx"][:], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(vx)))
                self.assertGreater(float(np.max(np.abs(vx))), 0.0)


if __name__ == "__main__":
    unittest.main()
