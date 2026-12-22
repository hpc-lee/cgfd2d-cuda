import os
import tempfile
import unittest

import numpy as np

from cgfd2d import _cuda as _core
from cgfd2d import fd as fd_mod
from cgfd2d import grid as grid_mod
from cgfd2d.io import media as media_io
from cgfd2d.solver.inputs import SolverInputs


def _make_inputs(gd):
    if not gd.has_metric():
        grid_mod.calc_metric(gd)
    return SolverInputs.from_grid_and_fd(gd, fd_mod.build_fd_tables())


def _build_grid_medium(gd, path, **overrides):
    params = {
        "kind": 2,
        "visco_kind": 0,
        "nmaxwell": 0,
        "Qs_freq": 0.0,
        "refer_freq": 0.0,
        "min_freq": 0.0,
        "max_freq": 0.0,
        "input": "grid",
        "grid_file": str(path),
        "equivalent_method": "loc",
    }
    params.update(overrides)
    inputs = _make_inputs(gd)
    gxmin = float(params.get("global_xmin", inputs.xmin))
    gxmax = float(params.get("global_xmax", inputs.xmax))
    params["grid_model"] = media_io.read_grid_media_file(
        params["grid_file"], float(inputs.xmin), float(inputs.xmax),
        gxmin, gxmax,
    )
    return _core.build_medium(inputs, params)


class TestMediaIO(unittest.TestCase):
    def test_grid_x_subrange_selection(self):
        # gd full x range is [-30, 130]; table covers [-40, 150] with
        # column-dependent density.  Columns for x=-30..130 are indices 1..17.
        lines = ["elastic_isotropic", "1", "1", "20 -40 10"]
        for ix in range(20):
            lines.append(f"0 {1000 + ix} 3000 2000")
        content = "\n".join(lines) + "\n"
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -60.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            with open(path, "w") as f:
                f.write(content)
            md = _build_grid_medium(gd, path)
        rho = np.asarray(md.export()["rho"])
        np.testing.assert_array_equal(
            rho[0], np.arange(4, 15, dtype=np.float32) + np.float32(1000.0)
        )

    def test_grid_multiple_rows_interpolation(self):
        # Interior z = -100, -90, ..., -40; media rows at 0 and -200.
        lines = ["elastic_isotropic", "1", "2", "17 -30 10"]
        for elev, rho in ((0.0, 1500.0), (-200.0, 1800.0)):
            for _ in range(17):
                lines.append(f"{elev} {rho} 3000 2000")
        content = "\n".join(lines) + "\n"
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -100.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            with open(path, "w") as f:
                f.write(content)
            md = _build_grid_medium(gd, path)
        rho = np.asarray(md.export()["rho"])
        # At z=-100 interpolation fraction is 0.5 -> 1650; z=-40 -> 1560.
        np.testing.assert_allclose(rho[0], 1650.0, rtol=1e-6)
        np.testing.assert_allclose(rho[-1], 1560.0, rtol=1e-6)

    def test_grid_boundary_elevation_mismatch(self):
        lines = ["elastic_isotropic", "2", "1 1", "7 -30 10"]
        for row in range(2):
            for _ in range(7):
                lines.append(f"{100 - row * 100} 1500 3000 2000")
        gd = grid_mod.generate_cartesian(1, 1, 10.0, 10.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.md2grd")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            with self.assertRaises(ValueError):
                _build_grid_medium(gd, path)

    def test_grid_range_beyond_last_column_rejected(self):
        lines = ["elastic_isotropic", "1", "1", "3 0 10"]
        for _ in range(3):
            lines.append("0 1500 3000 2000")
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -60.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.md2grd")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            with self.assertRaises(ValueError):
                _build_grid_medium(gd, path)

    def test_unknown_media_type(self):
        content = "bogus_type\n1\n1\n2 0 10\n0 1 1\n0 1 1\n"
        gd = grid_mod.generate_cartesian(1, 1, 10.0, 10.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            with open(path, "w") as f:
                f.write(content)
            with self.assertRaises(ValueError):
                _build_grid_medium(gd, path)

    def test_parse_aniso_cij_grid(self):
        lines = ["elastic_aniso_cij", "1", "1", "17 -30 10"]
        for _ in range(17):
            lines.append("0 1500 20e9 6e9 1e9 15e9 0.5e9 4.5e9")
        gd = grid_mod.generate_cartesian(1, 1, 10.0, 10.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.md2grd")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            md = _build_grid_medium(gd, path, kind=4)
        self.assertAlmostEqual(
            float(md.export()["c15"].reshape(-1)[0]), 1.0e9, places=3
        )


if __name__ == "__main__":
    unittest.main()
