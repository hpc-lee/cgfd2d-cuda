import unittest

import numpy as np

from cgfd2d import config
from cgfd2d.solver.time import _keep_three_digits


def _pml_side():
    return {
        "type": "cfspml",
        "number_of_layers": 5,
        "alpha_max": 3.14,
        "beta_max": 2.0,
        "ref_vel": 3000.0,
    }


def _minimal_raw():
    return {
        "grid": {
            "shape": [51, 31],
            "type": "cartesian",
            "origin": [0.0, -300.0],
            "spacing": [10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {
            "dt": 0.001,
            "steps": 10,
            "check_stability": True,
        },
        "boundaries": {
            "x_left": _pml_side(),
            "x_right": _pml_side(),
            "z_bottom": _pml_side(),
            "z_top": {"type": "free"},
        },
        "medium": {
            "type": "elastic_iso",
            "input": "code",
        },
        "source": {"file": "source.json"},
        "stations": {"file": "station.json"},
        "receiver_lines": [],
        "snapshots": [],
        "output": {
            "directory": "out",
            "export_grid": False,
            "export_metric": False,
            "export_medium": False,
        },
    }


class TestConfig(unittest.TestCase):
    def test_basic_fields_and_time(self):
        cfg = config.parse_config(_minimal_raw())
        self.assertEqual(cfg.grid.shape, (51, 31))
        self.assertEqual(cfg.time.steps, 10)
        self.assertAlmostEqual(cfg.time.duration, 0.01, places=7)
        self.assertEqual(cfg.grid.type, "cartesian")
        self.assertEqual(cfg.boundaries.z_top.type, "free")
        self.assertEqual(cfg.boundaries.x_left.type, "cfspml")
        self.assertEqual(cfg.medium.type, "elastic_iso")

    def test_time_from_duration(self):
        raw = _minimal_raw()
        raw["time"] = {"dt": 0.001, "duration": 0.1}
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.time.steps, 100)
        self.assertAlmostEqual(cfg.time.duration, 0.1, places=7)

    def test_auto_dt_requires_stability(self):
        raw = _minimal_raw()
        raw["time"] = {"duration": 0.1, "check_stability": True}
        cfg = config.parse_config(raw)
        self.assertIsNone(cfg.time.dt)
        self.assertAlmostEqual(cfg.time.duration, 0.1, places=7)

        raw["time"] = {"duration": 0.1, "check_stability": False}
        with self.assertRaises(ValueError):
            config.parse_config(raw)

    def test_supported_media_types(self):
        raw = _minimal_raw()
        raw["medium"]["type"] = "elastic_vti"
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.medium.kind, 3)
        raw["medium"]["type"] = "elastic_aniso"
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.medium.kind, 4)
        raw["medium"]["type"] = "acoustic_iso"
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.medium.kind, 1)
        raw["medium"] = {
            "type": "viscoelastic_iso",
            "input": "code",
            "viscoelastic": {
                "type": "gmb",
                "Qs_freq": 1.0,
                "number_of_maxwell": 2,
                "reference_frequency": 1.0,
                "min_frequency": 0.2,
                "max_frequency": 5.0,
            },
        }
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.medium.kind, 5)
        self.assertEqual(cfg.medium.viscoelastic.kind, 2)
        raw["medium"]["viscoelastic"] = {
            "type": "graves",
            "Qs_freq": 1.0,
        }
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.medium.viscoelastic.kind, 1)
        raw["medium"]["type"] = "unknown_media"
        with self.assertRaises(ValueError):
            config.parse_config(raw)

    def test_layer_grid_and_equivalent_methods(self):
        for method in ("loc", "har", "ari"):
            raw = _minimal_raw()
            raw["medium"] = {
                "type": "elastic_iso",
                "input": "layer",
                "layer_file": "m.md2lay",
                "equivalent_method": method,
            }
            cfg = config.parse_config(raw)
            self.assertEqual(cfg.medium.input, "layer")
            self.assertEqual(cfg.medium.layer_file, "m.md2lay")
            self.assertEqual(cfg.medium.equivalent_method, method)
        for method in ("loc", "har", "ari"):
            raw = _minimal_raw()
            raw["medium"] = {
                "type": "elastic_iso",
                "input": "grid",
                "grid_file": "m.md2grd",
                "equivalent_method": method,
            }
            cfg = config.parse_config(raw)
            self.assertEqual(cfg.medium.equivalent_method, method)
        raw = _minimal_raw()
        raw["medium"] = {
            "type": "elastic_iso",
            "input": "grid",
            "grid_file": "m.md2grd",
            "equivalent_method": "tti",
        }
        with self.assertRaises(ValueError) as ctx:
            config.parse_config(raw)
        self.assertIn("tti", str(ctx.exception))
        raw = _minimal_raw()
        raw["medium"] = {
            "type": "elastic_iso",
            "input": "layer",
            "layer_file": "m.md2lay",
            "equivalent_method": "tti",
        }
        with self.assertRaises(ValueError) as ctx:
            config.parse_config(raw)
        self.assertIn("tti", str(ctx.exception))
        raw = _minimal_raw()
        raw["medium"] = {
            "type": "elastic_iso",
            "input": "layer",
            "layer_file": "m.md2lay",
            "grid_file": "m.md2grd",
        }
        with self.assertRaises(ValueError):
            config.parse_config(raw)
        raw = _minimal_raw()
        raw["medium"] = {
            "type": "elastic_iso",
            "input": "layer",
        }
        with self.assertRaises(ValueError):
            config.parse_config(raw)
        raw = _minimal_raw()
        raw["medium"] = {
            "type": "elastic_iso",
            "input": "code",
            "equivalent_method": "har",
        }
        with self.assertRaises(ValueError):
            config.parse_config(raw)

    def test_parallel_process_grid(self):
        raw = _minimal_raw()
        raw["parallel"] = {"process_grid": [2, 2]}
        cfg = config.parse_config(raw)
        self.assertEqual(cfg.parallel.process_grid, (2, 2))

        raw = _minimal_raw()
        raw["parallel"] = {}
        with self.assertRaises(ValueError):
            config.parse_config(raw)

        for grid in ([0, 2], [2], [2, 2, 1], "2x2"):
            raw = _minimal_raw()
            raw["parallel"] = {"process_grid": grid}
            with self.assertRaises(ValueError):
                config.parse_config(raw)

    def test_keep_three_digits(self):
        dt = np.float32(0.003064)
        self.assertEqual(_keep_three_digits(dt), float(np.float32(0.00306)))


if __name__ == "__main__":
    unittest.main()
