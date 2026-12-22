import json
import os
import tempfile
import unittest

import numpy as np

from cgfd2d.io import source as source_io


class TestSourceIO(unittest.TestCase):
    def test_parse_analytic(self):
        raw = {
            "event": "event_test",
            "coordinate_type": "physical",
                "mechanism": "moment",
            "stf": {"type": "analytic", "length": 1.2},
            "sources": [{
                "x": 4000.0,
                "z": -1000.0,
                "tstart": 0.0,
                "wavelet": {
                    "type": "ricker_deriv",
                    "coefficients": [5.0, 0.3],
                },
                "moment": {"xx": 1e10, "zz": 1e10, "xz": 0.0},
            }],
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            s = source_io.parse_source_file(path)
        self.assertEqual(s.evtnm, "event_test")
        self.assertEqual(s.in_num_source, 1)
        self.assertEqual(s.stf_given, 0)
        self.assertEqual(s.cmp_type, 2)
        self.assertEqual(s.is_coord, 1)
        rec = s.sources[0]
        self.assertEqual(rec["x"], 4000.0)
        self.assertEqual(rec["z"], -1000.0)
        self.assertEqual(rec["wavelet_name"], "ricker_deriv")
        self.assertEqual(rec["coefs"][0], 5.0)
        self.assertEqual(rec["coefs"][1], float(np.float32(0.3)))
        self.assertEqual(rec["coefs"][2], 0.0)
        self.assertEqual(rec["mxx"], float(np.float32(1e10)))
        self.assertEqual(rec["mxz"], 0.0)

    def test_parse_discrete(self):
        raw = {
            "event": "evt",
            "coordinate_type": "index",
                "mechanism": "force",
            "stf": {"type": "discrete", "dt": 0.5, "nt": 3},
            "sources": [{
                "x": 10.0,
                "z": -20.0,
                "tstart": 0.0,
                "samples": {
                    "force_x": [1.0, 3.0, 5.0],
                    "force_z": [2.0, 4.0, 6.0],
                },
            }],
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "d.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            s = source_io.parse_source_file(path)
        self.assertEqual(s.stf_given, 1)
        self.assertEqual(s.stf_dt, 0.5)
        self.assertEqual(s.stf_nt, 3)
        self.assertEqual(s.cmp_type, 1)
        self.assertEqual(s.is_coord, 0)
        rec = s.sources[0]
        np.testing.assert_array_equal(rec["f1"], [1.0, 3.0, 5.0])
        np.testing.assert_array_equal(rec["f3"], [2.0, 4.0, 6.0])
        np.testing.assert_array_equal(rec["m11"], [0.0, 0.0, 0.0])

    def test_depth_from_surface_field_is_rejected(self):
        raw = {
            "event": "evt_index",
            "coordinate_type": "physical",
            "depth_from_surface": False,
            "mechanism": "force",
            "stf": {"type": "analytic", "length": 1.0},
            "sources": [{
                "x": 3,
                "z": 5,
                "wavelet": {"type": "ricker", "coefficients": [5.0, 0.1]},
                "force": {"x": 1.0, "z": 0.0},
            }],
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "index.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            with self.assertRaises(ValueError) as cm:
                source_io.parse_source_file(path)
        self.assertIn("depth_from_surface", str(cm.exception))
        self.assertIn("unsupported field", str(cm.exception))

    def test_invalid_source(self):
        raw = {
            "event": "evt",
            "coordinate_type": "physical",
            "mechanism": "moment",
            "stf": {"type": "analytic", "length": 1.0},
            "sources": [{
                "x": 0.0,
                "z": 0.0,
                "wavelet": {"type": "ricker", "coefficients": [5.0]},
            }],
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            with self.assertRaises(ValueError) as cm:
                source_io.parse_source_file(path)
        self.assertIn("source.sources[0].moment", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
