"""Regression tests for the torch preprocessing modules (grid/fd/source)."""

from __future__ import annotations

import math
import unittest

import torch

from cgfd2d import fd as fd_mod
from cgfd2d import grid as grid_mod
from cgfd2d import locate as locate_mod
from cgfd2d import source as source_mod
from cgfd2d.config.models import SourceConfig


class TestFdTables(unittest.TestCase):
    def test_operator_tables_match_reference_values(self):
        tables = fd_mod.build_fd_tables()
        self.assertEqual(tables.num_of_pairs, 4)
        self.assertEqual(tables.num_rk_stages, 4)
        self.assertEqual(tables.num_of_fdz_op, 4)
        self.assertEqual(tables.rk_a.tolist(), [0.5, 0.5, 1.0])
        self.assertEqual(tables.rk_rhs_time.tolist(), [0.0, 0.5, 0.5, 1.0])
        # Pair 0, stage 0: forward/backward flags (0, 0) -> idir=0, kdir=0.
        self.assertEqual(
            tables.pair_fdx_indx[0, 0, 0, :5].tolist(),
            [-1, 0, 1, 2, 3],
        )
        self.assertEqual(int(tables.pair_fdx_len[0, 0, 0]), 5)
        self.assertAlmostEqual(
            float(tables.pair_fdx_coef[0, 0, 0, 0]), -0.291647, places=5
        )
        self.assertEqual(
            tables.pair_fdz_indx[0, 0, 3, :5].tolist(),
            [-1, 0, 1, 2, 3],
        )
        self.assertEqual(int(tables.pair_fdz_len[0, 0, 0]), 2)
        self.assertEqual(int(tables.pair_fdz_len[0, 0, 2]), 3)
        self.assertEqual(
            tables.fdc_indx.tolist(), [-3, -2, -1, 0, 1, 2, 3]
        )
        self.assertAlmostEqual(float(tables.fdc_coef[2]), -0.7709, places=6)


class TestGridPreprocessing(unittest.TestCase):
    def test_cartesian_grid_and_metric_match_reference(self):
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -60.0)
        self.assertEqual((gd.ni, gd.nk, gd.nx, gd.nz), (11, 7, 17, 13))
        self.assertAlmostEqual(gd.xmin, -30.0, places=4)
        self.assertAlmostEqual(gd.xmax, 130.0, places=4)
        self.assertAlmostEqual(gd.zmin, -90.0, places=4)
        self.assertAlmostEqual(gd.zmax, 30.0, places=4)
        grid_mod.calc_metric(gd)
        metric = grid_mod.export_metric(gd)
        for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
            self.assertEqual(metric[name].shape, (7, 11))
            self.assertEqual(metric[name].dtype, torch.float32)
        torch.testing.assert_close(
            metric["jac"], torch.full((7, 11), 100.008), rtol=1e-4, atol=1e-3
        )
        torch.testing.assert_close(
            metric["xi_x"], torch.full((7, 11), 0.100004),
            rtol=1e-4, atol=1e-6,
        )
        torch.testing.assert_close(
            metric["xi_z"], torch.zeros((7, 11)), atol=1e-7, rtol=0
        )
        torch.testing.assert_close(
            metric["zeta_x"], torch.zeros((7, 11)), atol=1e-7, rtol=0
        )

    def test_import_coords_and_metric_symmetry(self):
        ni, nk = 5, 4
        xs = torch.arange(ni, dtype=torch.float32) * 10.0
        zs = -100.0 + torch.arange(nk, dtype=torch.float32) * 10.0
        x = xs.unsqueeze(0).repeat(nk, 1)
        z = zs.unsqueeze(1).repeat(1, ni)
        gd = grid_mod.import_coords(ni, nk, x, z)
        torch.testing.assert_close(grid_mod.export_coord_x(gd), x)
        torch.testing.assert_close(grid_mod.export_coord_z(gd), z)
        self.assertEqual(gd.nx, ni + 6)
        self.assertEqual(gd.nz, nk + 6)

    def test_coordinate_localization_and_stations(self):
        gd = grid_mod.generate_cartesian(21, 11, 10.0, 10.0, 0.0, -100.0)
        inside, i, k, di, dk = locate_mod.coord_to_local_index(gd, 50.0, -50.0)
        self.assertEqual(inside, 1)
        self.assertEqual((i, k), (8, 8))
        self.assertAlmostEqual(di, 0.0, places=5)
        self.assertAlmostEqual(dk, 0.0, places=5)
        stations = [
            {"name": "s1", "is_coord": 1,
             "x": 50.0, "z": -50.0},
            {"name": "out", "is_coord": 1,
             "x": 10000.0, "z": 0.0},
        ]
        res = locate_mod.resolve_stations(gd, stations)
        self.assertEqual(len(res["stations"]), 1)
        self.assertEqual(res["skipped"], ["out"])
        self.assertEqual(res["stations"][0]["name"], "s1")


class TestSourcePreprocessing(unittest.TestCase):
    def _src_cfg(self, **overrides):
        rec = {
            "x": 50.0, "z": -50.0, "tstart": 0.0,
            "wavelet_name": "ricker", "coefs": [10.0, 0.02] + [0.0] * 8,
            "fx": 0.0, "fz": 0.0, "mxx": 1.0e8, "mzz": 1.0e8, "mxz": 0.0,
            "f1": torch.zeros(0), "f3": torch.zeros(0),
            "m11": torch.zeros(0), "m33": torch.zeros(0),
            "m13": torch.zeros(0),
        }
        rec.update(overrides)
        return SourceConfig(
            evtnm="evt", in_num_source=1, stf_given=0, stf_length=0.08,
            stf_dt=0.0, stf_nt=1, cmp_type=2, is_coord=1,
            sources=[rec],
        )

    def test_analytic_source_injection_arrays(self):
        gd = grid_mod.generate_cartesian(21, 11, 10.0, 10.0, 0.0, -100.0)
        fd = fd_mod.build_fd_tables()
        data = source_mod.build_source_data(gd, self._src_cfg(), 0.0, 0.001,
                                            fd.rk_rhs_time)
        self.assertEqual(data.total_number, 1)
        self.assertEqual(int(data.it_begin[0]), 0)
        self.assertEqual(int(data.it_end[0]), data.max_nt - 1)
        self.assertGreater(int(data.ext_num[0]), 0)
        self.assertLessEqual(int(data.ext_num[0]), data.max_ext)
        self.assertEqual(data.ext_indx.dtype, torch.int32)
        self.assertEqual(data.ext_coef.dtype, torch.float32)
        coef_sum = float(
            data.ext_coef[:int(data.ext_num[0])].to(torch.float64).sum()
        )
        self.assertAlmostEqual(coef_sum, 1.0, places=4)
        self.assertTrue(bool(torch.isfinite(data.Mxx).all()))
        self.assertGreater(float(data.Mxx.abs().max()), 0.0)

    def test_source_localization_and_skipped(self):
        gd = grid_mod.generate_cartesian(21, 11, 10.0, 10.0, 0.0, -100.0)
        fd = fd_mod.build_fd_tables()
        cfg = self._src_cfg()
        cfg.in_num_source = 2
        cfg.sources.append(dict(cfg.sources[0], x=10000.0))
        data = source_mod.build_source_data(gd, cfg, 0.0, 0.001,
                                            fd.rk_rhs_time)
        self.assertEqual(data.total_number, 1)
        self.assertEqual(data.skipped_source_indices, [1])
        self.assertEqual(data.si, [8])
        self.assertEqual(data.sk, [8])

    def test_discrete_interpolation_piecewise(self):
        t = torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=torch.float32)
        z = [0.0, 1.0, 4.0, 9.0]
        val = source_mod.lag_interp_piecewise_1d(
            t, z, 3, 0.0, 0.1, 0.2
        )
        self.assertAlmostEqual(val, 4.0, places=4)
        mid = source_mod.lag_interp_piecewise_1d(
            t, z, 3, 0.0, 0.1, 0.2
        )
        self.assertTrue(math.isfinite(mid))

    def test_wavelet_value_matches_formula(self):
        t, fc, t0 = 0.02, 10.0, 0.02
        u = (t - t0) * 2.0 * math.pi * fc
        expected = (1.0 - u * u / 2.0) * math.exp(-u * u / 4.0)
        got = source_mod.cal_wavelet(t, "ricker", [fc, t0])
        self.assertAlmostEqual(got, expected, places=5)


if __name__ == "__main__":
    unittest.main()
