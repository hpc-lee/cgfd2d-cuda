"""CLI, validation, convergence, and boundary-condition regression tests."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
import warnings

import numpy as np
from netCDF4 import Dataset

from cgfd2d import config, solver
from cgfd2d.__main__ import main as cli_main
from cgfd2d.solver.progress import log_detail, log_diagnostic, log_info
from cgfd2d.solver.outputs import estimate_snapshot_bytes


def _write_source(path, event="evt_test", x=150.0, z=-100.0,
                  cmp_type=2, moment=(1e8, 1e8, 0.0), freq=10.0,
                  tlen=0.06):
    mechanism = "moment" if cmp_type == 2 else "force"
    source_item = {
        "x": x,
        "z": z,
        "tstart": 0.0,
        "wavelet": {"type": "ricker", "coefficients": [freq, tlen]},
    }
    if mechanism == "moment":
        source_item["moment"] = {
            "xx": moment[0], "zz": moment[1], "xz": moment[2],
        }
    else:
        source_item["force"] = {"x": moment[0], "z": moment[1]}
    source = {
        "event": event,
        "coordinate_type": "physical",
        "mechanism": mechanism,
        "stf": {"type": "analytic", "length": 0.12},
        "sources": [source_item],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(source, f)


def _write_station(path, x, z):
    data = {
        "coordinate_type": "physical",
        "stations": [{"name": "recv", "x": x, "z": z}],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _base_raw(td, source_path, station_path, output_dir,
              ni=31, nk=21, steps=4, boundary=None):
    if boundary is None:
        pml = {
            "type": "cfspml",
            "number_of_layers": 4,
            "alpha_max": 3.14,
            "beta_max": 2.0,
            "ref_vel": 3000.0,
        }
        boundary = {
            "x_left": pml,
            "x_right": pml,
            "z_bottom": pml,
            "z_top": {"type": "free"},
        }
    return {
        "grid": {
            "shape": [ni, nk],
            "type": "cartesian",
            "origin": [0.0, -200.0],
            "spacing": [10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {
            "dt": 0.001,
            "steps": steps,
            "check_stability": False,
        },
        "boundaries": boundary,
        "medium": {"type": "elastic_iso", "input": "code"},
        "source": {"file": source_path},
        "stations": {"file": station_path},
        "receiver_lines": [],
        "snapshots": [],
        "output": {
            "directory": output_dir,
            "export_grid": False,
            "export_metric": False,
            "export_medium": False,
        },
    }


def _read_station_seismo(directory, cmp_names, station=0):
    import glob
    path = glob.glob(os.path.join(directory, "*.stations.nc"))[0]
    with Dataset(path) as ds:
        return np.asarray(
            [ds[name][:, station] for name in cmp_names], dtype=np.float64
        )


class TestConfigValidation(unittest.TestCase):
    def _valid_raw(self, td):
        source_path = os.path.join(td, "source.json")
        station_path = os.path.join(td, "station.json")
        _write_source(source_path)
        _write_station(station_path, 180.0, -50.0)
        return _base_raw(td, source_path, station_path,
                         os.path.join(td, "out"))

    def test_invalid_values(self):
        with tempfile.TemporaryDirectory() as td:
            raw = self._valid_raw(td)
            raw["grid"]["shape"] = [0, 21]
            with self.assertRaises(ValueError):
                config.parse_config(raw)

            raw = self._valid_raw(td)
            raw["boundaries"]["x_left"] = {
                "type": "cfspml", "number_of_layers": 0,
                "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 3000.0,
            }
            with self.assertRaises(ValueError):
                config.parse_config(raw)

            raw = self._valid_raw(td)
            raw["snapshots"] = [{
                "name": "snap", "start": [0, 0], "count": [10, 10],
                "increment": [1, 1], "time_increment": 0,
                "save_velocity": True,
            }]
            with self.assertRaises(ValueError):
                config.parse_config(raw)

            raw = self._valid_raw(td)
            raw["time"]["start"] = -1.0
            with self.assertRaises(ValueError):
                config.parse_config(raw)

            raw = self._valid_raw(td)
            raw["output"]["chunk_steps"] = 0
            with self.assertRaises(ValueError):
                config.parse_config(raw)

    def test_missing_required_values(self):
        with tempfile.TemporaryDirectory() as td:
            raw = self._valid_raw(td)
            del raw["source"]
            with self.assertRaises(ValueError):
                config.parse_config(raw)

            raw = self._valid_raw(td)
            del raw["output"]
            with self.assertRaises(ValueError):
                config.parse_config(raw)

            raw = self._valid_raw(td)
            raw["medium"] = {"type": "nope", "input": "code"}
            with self.assertRaises(ValueError):
                config.parse_config(raw)

    def test_unknown_key_warning_lists_valid_keys(self):
        with tempfile.TemporaryDirectory() as td:
            raw = self._valid_raw(td)
            raw["grid"]["interval"] = [10.0, 10.0]
            raw["medium"]["imput"] = "code"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cfg = config.parse_config(raw)
            messages = [str(item.message) for item in caught]
            self.assertTrue(any("interval" in m for m in messages))
            self.assertTrue(any("valid keys:" in m for m in messages))
            self.assertTrue(any("medium.imput" in m for m in messages))
            self.assertEqual(cfg.grid.shape, tuple(raw["grid"]["shape"]))


class TestSnapshotMemoryEstimate(unittest.TestCase):
    def test_estimate_detects_large_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            source_path = os.path.join(td, "source.json")
            station_path = os.path.join(td, "station.json")
            _write_source(source_path)
            _write_station(station_path, 180.0, -50.0)
            raw = _base_raw(td, source_path, station_path,
                            os.path.join(td, "out"), ni=801, nk=401,
                            steps=1000)
            raw["snapshots"] = [{
                "name": "volume", "start": [0, 0],
                "count": [801, 401], "increment": [1, 1],
                "time_start": 0, "time_increment": 1,
                "save_velocity": True, "save_stress": True,
                "save_strain": False,
            }]
            cfg = config.parse_config(raw)
            estimate = estimate_snapshot_bytes(cfg, 1001)
            expected = 1001 * 801 * 401 * (2 + 3) * 4
            self.assertEqual(estimate, expected)


class TestReceiverLineBounds(unittest.TestCase):
    def test_out_of_grid_line_points_warn_before_solver(self):
        with tempfile.TemporaryDirectory() as td:
            source_path = os.path.join(td, "source.json")
            station_path = os.path.join(td, "station.json")
            _write_source(source_path)
            _write_station(station_path, 180.0, -50.0)
            raw = _base_raw(td, source_path, station_path,
                            os.path.join(td, "out"))
            raw["receiver_lines"] = [{
                "name": "edge_line", "start": [30, 0],
                "increment": [1, 0], "count": 3,
            }]
            cfg = config.parse_config(raw)
            buf = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with contextlib.redirect_stdout(buf):
                    solver.run_simulation(cfg)
            messages = [str(item.message) for item in caught]
            self.assertTrue(
                any("receiver line 'edge_line': 2 of 3" in m for m in messages)
            )
            self.assertIn("start solver ...", buf.getvalue())


class TestProgressVerbosity(unittest.TestCase):
    def _capture(self, fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        return buf.getvalue()

    def test_numeric_thresholds(self):
        self.assertEqual(self._capture(lambda: log_info("info", 1)), "info\n")
        self.assertEqual(self._capture(lambda: log_info("info", 0)), "info\n")
        self.assertEqual(self._capture(lambda: log_detail("detail", 100)), "")
        self.assertEqual(
            self._capture(lambda: log_detail("detail", 101)), "detail\n"
        )
        self.assertEqual(
            self._capture(lambda: log_diagnostic("diag", 1000)), ""
        )
        self.assertEqual(
            self._capture(lambda: log_diagnostic("diag", 1001)), "diag\n"
        )


class TestCLI(unittest.TestCase):
    def _make_config(self, td):
        source_path = os.path.join(td, "source.json")
        station_path = os.path.join(td, "station.json")
        _write_source(source_path)
        _write_station(station_path, 180.0, -50.0)
        out_dir = os.path.join(td, "out")
        cfg_path = os.path.join(td, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(_base_raw(td, source_path, station_path, out_dir), f)
        return cfg_path, out_dir

    def test_error_returns_nonzero(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli_main(["missing.json"])
        self.assertNotEqual(rc, 0)
        text = err.getvalue()
        self.assertIn("error", text)
        self.assertIn("configuration file not found", text)
        self.assertIn("missing.json", text)

    def test_small_run(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path, out_dir = self._make_config(td)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main([cfg_path])
            self.assertEqual(rc, 0)
            self.assertIn("running:", buf.getvalue())
            self.assertTrue(os.path.exists(
                os.path.join(out_dir, "evt_test.stations.nc")
            ))


class TestConvergenceAndBoundaries(unittest.TestCase):
    @staticmethod
    def _run_sim(td, tag, raw, source_path, station_path):
        raw["source"] = {"file": source_path}
        raw["stations"] = {"file": station_path}
        raw["output"]["directory"] = os.path.join(td, tag)
        cfg = config.parse_config(raw)
        return solver.run_simulation(cfg)

    def test_grid_and_time_refinement_convergence(self):
        src_cfg = {
            "event": "evt_conv",
            "coordinate_type": "physical",
                "mechanism": "moment",
            "stf": {"type": "analytic", "length": 0.12},
            "sources": [{
                "x": 100.0,
                "z": -70.0,
                "tstart": 0.0,
                "wavelet": {"type": "ricker", "coefficients": [8.0, 0.04]},
                "moment": {"xx": 1e8, "zz": 1e8, "xz": 0.0},
            }],
        }
        sta_cfg = {
            "coordinate_type": "physical",
                "stations": [{"name": "recv", "x": 140.0, "z": -60.0}],
        }
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src.json")
            sta = os.path.join(td, "sta.json")
            with open(src, "w", encoding="utf-8") as f:
                json.dump(src_cfg, f)
            with open(sta, "w", encoding="utf-8") as f:
                json.dump(sta_cfg, f)
            cases = [
                ("coarse", 21, 16, 10.0, 10.0, 4, 0.002, 20),
                ("medium", 41, 31, 5.0, 5.0, 8, 0.001, 40),
                ("fine", 81, 61, 2.5, 2.5, 16, 0.0005, 80),
            ]
            traces = {}
            for tag, ni, nk, dx, dz, layers, dt, steps in cases:
                lpm = {
                    "type": "cfspml",
                    "number_of_layers": layers,
                    "alpha_max": 3.14,
                    "beta_max": 2.0,
                    "ref_vel": 3000.0,
                }
                raw = {
                    "grid": {
                        "shape": [ni, nk],
                        "type": "cartesian",
                        "origin": [0.0, -150.0],
                        "spacing": [dx, dz],
                    },
                    "metric": {"type": "calculate"},
                    "time": {
                        "dt": dt,
                        "steps": steps,
                        "check_stability": False,
                    },
                    "boundaries": {
                        "x_left": lpm, "x_right": lpm, "z_bottom": lpm,
                        "z_top": {"type": "free"},
                    },
                    "medium": {"type": "elastic_iso", "input": "code"},
                    "receiver_lines": [],
                    "snapshots": [],
                    "output": {
                        "directory": "",
                        "export_grid": False,
                        "export_metric": False,
                        "export_medium": False,
                    },
                }
                res = self._run_sim(td, tag, raw, src, sta)
                traces[tag] = _read_station_seismo(
                    os.path.join(td, tag), res["cmp_names"]
                )
            n = 20
            coarse = traces["coarse"][:, :n]
            medium = traces["medium"][:, 1:2 * n:2]
            fine = traces["fine"][:, 3:4 * n:4]
            ref_norm = np.linalg.norm(fine)
            err_coarse = np.linalg.norm(coarse - fine) / ref_norm
            err_medium = np.linalg.norm(medium - fine) / ref_norm
            self.assertGreater(err_coarse, 0.0)
            self.assertLess(err_medium, 0.75 * err_coarse)
            self.assertLess(err_medium, 0.2)

    def _elastic_trace(self, td, tag, ni, nk, origin, src_xy, recv_xy):
        src = os.path.join(td, f"{tag}.json")
        sta = os.path.join(td, f"{tag}.list")
        _write_source(src, event="evt_bc", x=src_xy[0], z=src_xy[1],
                      cmp_type=2, moment=(1e8, 1e8, 0.0), freq=10.0,
                      tlen=0.06)
        _write_station(sta, recv_xy[0], recv_xy[1])
        pml = {
            "type": "cfspml",
            "number_of_layers": 8,
            "alpha_max": 3.14,
            "beta_max": 2.0,
            "ref_vel": 3000.0,
        }
        raw = {
            "grid": {
                "shape": [ni, nk],
                "type": "cartesian",
                "origin": list(origin),
                "spacing": [10.0, 10.0],
            },
            "metric": {"type": "calculate"},
            "time": {
                "dt": 0.002,
                "steps": 150,
                "check_stability": False,
            },
            "boundaries": {
                "x_left": pml, "x_right": pml, "z_bottom": pml, "z_top": pml,
            },
            "medium": {"type": "elastic_iso", "input": "code"},
            "receiver_lines": [],
            "snapshots": [],
            "output": {
                "directory": "",
                "export_grid": False,
                "export_metric": False,
                "export_medium": False,
            },
        }
        res = self._run_sim(td, tag, raw, src, sta)
        return _read_station_seismo(os.path.join(td, tag), res["cmp_names"])

    def test_pml_reflection_energy_below_threshold(self):
        with tempfile.TemporaryDirectory() as td:
            small = self._elastic_trace(
                td, "small", 81, 61, (0.0, -300.0),
                (400.0, -150.0), (440.0, -150.0),
            )
            large = self._elastic_trace(
                td, "large", 161, 121, (0.0, -600.0),
                (800.0, -300.0), (840.0, -300.0),
            )
            # Vx, Txx, Tzz are the non-negligible components for this setup.
            for idx in (0, 2, 3):
                rel = np.linalg.norm(small[idx] - large[idx]) / np.linalg.norm(
                    large[idx]
                )
                self.assertLess(rel, 1e-3)

    def test_free_surface_acoustic_pressure_zero(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "free.json")
            sta = os.path.join(td, "free.list")
            _write_source(src, event="evt_free", x=300.0, z=-100.0,
                          cmp_type=2, moment=(1e8, 0.0, 0.0),
                          freq=10.0, tlen=0.06)
            _write_station(sta, 300.0, -50.0)
            pml = {
                "type": "cfspml",
                "number_of_layers": 8,
                "alpha_max": 3.14,
                "beta_max": 2.0,
                "ref_vel": 3000.0,
            }
            steps = 60
            raw = {
                "grid": {
                    "shape": [61, 41],
                    "type": "cartesian",
                    "origin": [0.0, -400.0],
                    "spacing": [10.0, 10.0],
                },
                "metric": {"type": "calculate"},
                "time": {
                    "dt": 0.002,
                    "steps": steps,
                    "check_stability": False,
                },
                "boundaries": {
                    "x_left": pml, "x_right": pml, "z_bottom": pml,
                    "z_top": {"type": "free"},
                },
                "medium": {"type": "acoustic_iso", "input": "code"},
                "receiver_lines": [],
                "snapshots": [{
                    "name": "snap_p",
                    "start": [0, 0],
                    "count": [61, 41],
                    "increment": [1, 1],
                    "time_start": steps - 1,
                    "time_increment": steps,
                    "save_velocity": False,
                    "save_stress": True,
                    "save_strain": False,
                }],
                "output": {
                    "directory": "",
                    "export_grid": False,
                    "export_metric": False,
                    "export_medium": False,
                },
            }
            res = self._run_sim(td, "free", raw, src, sta)
            with Dataset(os.path.join(td, "free", "snap_p.nc")) as ds:
                pressure = np.asarray(ds["Tii"][0], dtype=np.float64)
            top_ratio = (
                np.max(np.abs(pressure[-1])) / np.max(np.abs(pressure))
            )
            self.assertLess(top_ratio, 1e-5)
            trace = _read_station_seismo(
                os.path.join(td, "free"), res["cmp_names"]
            )
            self.assertGreater(np.max(np.abs(trace)), 0.0)




if __name__ == "__main__":
    unittest.main()
