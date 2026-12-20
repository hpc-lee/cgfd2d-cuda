import os
import tempfile
import unittest

import numpy as np

from cgfd2d import media_io


class TestMediaIO(unittest.TestCase):
    def test_parse_layer_uniform(self):
        content = """elastic_isotropic
1
3
-100 0 1500 0 1 3000 0 1 2000 0 1
 0   0 1500 0 1 3000 0 1 2000 0 1
 100 0 1500 0 1 3000 0 1 2000 0 1
"""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2lay")
            with open(path, "w") as f:
                f.write(content)
            lm = media_io.parse_layer_file(path)
        self.assertEqual(lm["NI"], 1)
        self.assertEqual(lm["interfaces"][0]["npoint"], 3)
        np.testing.assert_array_equal(
            lm["interfaces"][0]["xloc"],
            np.array([-100.0, 0.0, 100.0], dtype=np.float32),
        )
        self.assertEqual(lm["interfaces"][0]["vp"][1], np.float32(3000.0))

    def test_layer_unsorted_error(self):
        content = """elastic_isotropic
1
2
0 0 1500 0 1 3000 0 1 2000 0 1
-1 0 1500 0 1 3000 0 1 2000 0 1
"""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.md2lay")
            with open(path, "w") as f:
                f.write(content)
            with self.assertRaises(ValueError):
                media_io.parse_layer_file(path)

    def test_parse_grid_subrange(self):
        # file grid: NX=5, MINX=-10, DX=10; domain Xmin=0, Xmax=20
        lines = ["elastic_isotropic", "1", "1", "5 -10 10"]
        for ix in range(5):
            lines.append("0 1500 3000 2000")
        content = "\n".join(lines) + "\n"
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            with open(path, "w") as f:
                f.write(content)
            gm = media_io.parse_grid_file(path, 0.0, 20.0)
        # ix0=(0-(-10))/10=1, ix1=ceil((20+10)/10)=3, nx=3
        self.assertEqual(gm["NX"], 3)
        self.assertEqual(gm["NI"], 1)
        self.assertAlmostEqual(gm["MINX"], 0.0, places=6)
        self.assertEqual(gm["elevation"].shape, (3,))
        # value at x=0 should come from original ix=1 (all uniform)
        self.assertEqual(float(gm["rho"][0]), 1500.0)

    def test_acoustic_layer_parse(self):
        content = (
            "acoustic_isotropic\n1\n2\n"
            "0 0 1000 0 1 1500 0 1\n"
            "100 0 1000 0 1 1500 0 1\n"
        )
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2lay")
            with open(path, "w") as f:
                f.write(content)
            lm = media_io.parse_layer_file(path)
        self.assertEqual(lm["media_type_code"], 10)
        self.assertEqual(lm["interfaces"][0]["npoint"], 2)
        self.assertEqual(float(lm["interfaces"][0]["vp"][0]), 1500.0)

    def test_unknown_media_type(self):
        content = "bogus_type\n1\n2\n0 0 1 1\n0 1 1 1\n"
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2lay")
            with open(path, "w") as f:
                f.write(content)
            with self.assertRaises(ValueError):
                media_io.parse_layer_file(path)

    def test_parse_vti_thomsen_layer(self):
        content = (
            "elastic_vti_thomsen\n1\n2\n"
            "0 0 1500 0 1 3000 0 1 1700 0 1 0.15 0 1 0.05 0 1\n"
            "100 0 1500 0 1 3000 0 1 1700 0 1 0.15 0 1 0.05 0 1\n"
        )
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "vti.md2lay")
            with open(path, "w") as f:
                f.write(content)
            lm = media_io.parse_layer_file(path)
        self.assertEqual(lm["media_type_code"], 23)
        self.assertAlmostEqual(
            float(lm["interfaces"][0]["delta"][1]), 0.05, places=6
        )

    def test_parse_aniso_cij_grid(self):
        lines = ["elastic_aniso_cij", "1", "1", "5 -10 10"]
        for ix in range(5):
            lines.append(
                "0 1500 20e9 6e9 1e9 15e9 0.5e9 4.5e9"
            )
        content = "\n".join(lines) + "\n"
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.md2grd")
            with open(path, "w") as f:
                f.write(content)
            gm = media_io.parse_grid_file(path, 0.0, 20.0)
        self.assertEqual(gm["media_type_code"], 27)
        self.assertEqual(float(gm["c15"][0]), 1.0e9)


if __name__ == "__main__":
    unittest.main()
