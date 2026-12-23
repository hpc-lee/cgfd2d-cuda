"""Tests for the standalone physical-coordinate preparation script."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from unittest import mock

from cgfd2d import grid as grid_mod
from cgfd2d.numeric import f32
from preprocess.prepare_physical_coordinates import main


class TestPreparePhysicalCoordinates(unittest.TestCase):
    def _write_json(self, path, raw):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2)

    def _grid_path(self, td):
        grid_path = os.path.join(td, "grid.json")
        self._write_json(grid_path, {
            "grid": {
                "shape": [801, 401],
                "type": "cartesian",
                "origin": [0.0, -4000.0],
                "spacing": [10.0, 10.0],
            }
        })
        return grid_path

    def _expected_z(self, points):
        ni, nk = 801, 401
        dx = dz = 10.0
        x0, z0 = 0.0, -4000.0
        gd = grid_mod.generate_cartesian(ni, nk, dx, dz, x0, z0)
        xs = gd.x[gd.nk2, gd.ni1:gd.ni2 + 1]
        zs = gd.z[gd.nk2, gd.ni1:gd.ni2 + 1]
        xmin, xmax = float(gd.xmin), float(gd.xmax)
        return [
            grid_mod.depth_to_axis_values(xs, zs, xmin, xmax, x, depth)
            for x, depth in points
        ]

    def test_converts_depth_points_and_ignores_physical_in_stdout(self):
        with tempfile.TemporaryDirectory() as td:
            grid_path = self._grid_path(td)
            points_path = os.path.join(td, "points.txt")
            log_path = os.path.join(td, "run.log")
            converted_path = os.path.join(td, "converted.txt")
            points = [(3000.0, 10.0), (4500.0, 20.0)]
            with open(points_path, "w", encoding="utf-8") as f:
                f.write("# x z z_type\n")
                f.write(f"{points[0][0]} {points[0][1]} 1\n")
                f.write("4200 -50 0\n")
                f.write(f"{points[1][0]}, {points[1][1]}, 1\n")
            out = io.StringIO()
            with mock.patch("sys.stdout", out):
                rc = main([
                    "--grid", grid_path, points_path,
                    "--converted-out", converted_path,
                    "--log-out", log_path,
                ])
            self.assertEqual(rc, 0)
            lines = [line.split() for line in out.getvalue().splitlines()
                     if line.strip()]
            self.assertEqual(len(lines), 2)
            expected = self._expected_z(points)
            expected_indices = ["1", "3"]
            for (idx_tok, x_tok, z_tok), idx, (x_in, _), z_expected in zip(
                lines, expected_indices, points, expected
            ):
                self.assertEqual(idx_tok, idx)
                self.assertEqual(f32(float(x_tok)), f32(x_in))
                self.assertEqual(f32(float(z_tok)), f32(z_expected))
            with open(log_path, encoding="utf-8") as f:
                empty_log = f.read()
            self.assertIn("converted depth point: 1 3000.0 -10", empty_log)
            self.assertIn("converted depth point: 3 4500.0 -20", empty_log)
            self.assertIn("converted depth points: 2", empty_log)
            self.assertNotIn("outside grid point", empty_log)
            with open(converted_path, encoding="utf-8") as f:
                saved_converted = [
                    line.split() for line in f if line.strip()
                ]
            self.assertEqual(saved_converted, lines)

    def test_outside_points_are_printed_and_saved(self):
        with tempfile.TemporaryDirectory() as td:
            grid_path = self._grid_path(td)
            points_path = os.path.join(td, "points.txt")
            log_path = os.path.join(td, "run.log")
            converted_path = os.path.join(td, "converted.txt")
            with open(points_path, "w", encoding="utf-8") as f:
                f.write("4000 5000 1\n")
                f.write("-100 -10 0\n")
            out = io.StringIO()
            err = io.StringIO()
            with mock.patch("sys.stdout", out), \
                    mock.patch("sys.stderr", err):
                rc = main([
                    "--grid", grid_path, points_path,
                    "--converted-out", converted_path,
                    "--log-out", log_path,
                ])
            self.assertEqual(rc, 0)
            # The depth point is converted and printed even when out of grid.
            lines = [line.split() for line in out.getvalue().splitlines()
                     if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0][0], "1")
            self.assertEqual(f32(float(lines[0][1])), 4000.0)
            self.assertEqual(f32(float(lines[0][2])), -5000.0)
            # Out-of-grid diagnostics go to the log file and stderr.
            with open(log_path, encoding="utf-8") as f:
                log_text = f.read()
            self.assertIn("converted depth point: 1 4000 -5000", log_text)
            self.assertIn("converted depth points: 1", log_text)
            self.assertIn("outside grid point 1 (line 1): (4000, -5000)",
                          log_text)
            self.assertIn("outside grid point 2 (line 2): (-100, -10)",
                          log_text)
            self.assertIn("outside grid points: 2", log_text)
            self.assertIn("outside grid point 1", err.getvalue())
            self.assertIn("outside grid point 2", err.getvalue())
            with open(converted_path, encoding="utf-8") as f:
                saved_converted = [line.split() for line in f if line.strip()]
            self.assertEqual(saved_converted, lines)

    def test_reads_stdin_and_writes_stdout(self):
        with tempfile.TemporaryDirectory() as td:
            grid_path = self._grid_path(td)
            log_path = os.path.join(td, "run.log")
            converted_path = os.path.join(td, "converted.txt")
            out = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO("4000 100 1\n")), \
                    mock.patch("sys.stdout", out):
                rc = main([
                    "--grid", grid_path,
                    "--converted-out", converted_path,
                    "--log-out", log_path,
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(out.getvalue().strip().splitlines()), 1)
            idx_tok, x_tok, z_tok = out.getvalue().split()
            self.assertEqual(idx_tok, "1")
            self.assertEqual(f32(float(x_tok)), 4000.0)
            self.assertEqual(
                f32(float(z_tok)),
                f32(self._expected_z([(4000.0, 100.0)])[0]),
            )

    def test_invalid_point_line_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            grid_path = self._grid_path(td)
            log_path = os.path.join(td, "run.log")
            converted_path = os.path.join(td, "converted.txt")
            with mock.patch("sys.stdin", io.StringIO("3000\n")):
                self.assertEqual(
                    main([
                        "--grid", grid_path,
                        "--converted-out", converted_path,
                        "--log-out", log_path,
                    ]),
                    1,
                )


if __name__ == "__main__":
    unittest.main()
