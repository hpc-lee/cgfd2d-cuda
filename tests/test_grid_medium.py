import json
import os
import tempfile
import unittest
import warnings

import numpy as np
import torch

from cgfd2d import _cuda as _core
from cgfd2d import config, solver
from cgfd2d import fd as fd_mod
from cgfd2d import grid as grid_mod
from cgfd2d.solver.inputs import SolverInputs
from cgfd2d.io import netcdf as io_netcdf
from cgfd2d.io import media as media_io
from preprocess.prep_medium import media_io as prep_media


def make_inputs(gd):
    if not gd.has_metric():
        grid_mod.calc_metric(gd)
    return SolverInputs.from_grid_and_fd(gd, fd_mod.build_fd_tables())


def build_medium(gd, **overrides):
    params = {
        "kind": 2,
        "visco_kind": 0,
        "nmaxwell": 0,
        "Qs_freq": 0.0,
        "refer_freq": 0.0,
        "min_freq": 0.0,
        "max_freq": 0.0,
        "input": "code",
        "equivalent_method": "loc",
    }
    params.update(overrides)
    inputs = make_inputs(gd)
    if params.get("input") == "import":
        io_netcdf.attach_imported_medium_components(inputs, params)
    elif params.get("input") == "grid":
        gxmin = float(params.get("global_xmin", inputs.xmin))
        gxmax = float(params.get("global_xmax", inputs.xmax))
        params["grid_model"] = media_io.read_grid_media_file(
            params["grid_file"], float(inputs.xmin), float(inputs.xmax),
            gxmin, gxmax,
        )
    elif params.get("input") == "layer":
        params["layer_model"] = media_io.read_layer_media_file(
            params["layer_file"])
    return _core.build_medium(inputs, params)


class TestGridMedium(unittest.TestCase):
    def test_cartesian_grid_and_metric(self):
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -60.0)
        self.assertAlmostEqual(float(gd.xmin), -30.0, places=5)
        self.assertAlmostEqual(float(gd.xmax), 130.0, places=5)
        self.assertAlmostEqual(float(gd.zmin), -90.0, places=5)
        self.assertAlmostEqual(float(gd.zmax), 30.0, places=5)
        grid_mod.calc_metric(gd)
        x = grid_mod.export_coord_x(gd)
        z = grid_mod.export_coord_z(gd)
        np.testing.assert_array_equal(
            x[0], np.arange(11, dtype=np.float32) * np.float32(10.0)
        )
        np.testing.assert_array_equal(
            z[:, 0],
            np.float32(-60.0) + np.arange(7, dtype=np.float32) * 10.0,
        )
        metric = grid_mod.export_metric(gd)
        jac = metric["jac"]
        xix = metric["xi_x"]
        xiz = metric["xi_z"]
        ztx = metric["zeta_x"]
        ztz = metric["zeta_z"]
        # DRP centered stencil derivative of a linear function is ~1.00004
        np.testing.assert_allclose(jac, 100.008, rtol=1e-4)
        np.testing.assert_allclose(xix, 0.100004, rtol=1e-4)
        np.testing.assert_allclose(xiz, 0.0, atol=1e-7)
        np.testing.assert_allclose(ztx, 0.0, atol=1e-7)
        np.testing.assert_allclose(ztz, 0.100004, rtol=1e-4)

    def test_import_coords_symmetry(self):
        ni, nk = 5, 4
        x = np.tile(
            (np.arange(ni, dtype=np.float32) * np.float32(10.0)), (nk, 1)
        )
        z = np.tile(
            (-100.0 + np.arange(nk, dtype=np.float32) * 10.0)[:, None],
            (1, ni),
        )
        gd = grid_mod.import_coords(ni, nk, x, z)
        np.testing.assert_array_equal(grid_mod.export_coord_x(gd), x)
        np.testing.assert_array_equal(grid_mod.export_coord_z(gd), z)
        self.assertAlmostEqual(float(gd.xmin), -30.0, places=5)
        self.assertAlmostEqual(float(gd.xmax), 70.0, places=5)

    def test_code_medium_and_dtmax(self):
        gd = grid_mod.generate_cartesian(51, 31, 10.0, 10.0, 0.0, -300.0)
        grid_mod.calc_metric(gd)
        md = build_medium(gd)
        exported = md.export()
        rho = exported["rho"]
        lam = exported["lambda"]
        mu = exported["mu"]
        np.testing.assert_array_equal(rho, np.full_like(rho, 1500.0))
        np.testing.assert_array_equal(mu, np.full_like(mu, 6.0e9))
        np.testing.assert_allclose(lam, 1.5e9, rtol=1e-6)
        est = md.estimate_dtmax(make_inputs(gd), float(np.float32(1.3)))
        self.assertAlmostEqual(float(est["dtmax"]), 0.003064, places=6)
        self.assertEqual(int(est["i"]), 3)
        self.assertEqual(int(est["k"]), 3)

    def test_layer_writer_uniform_matches_code(self):
        import torch
        xloc = torch.linspace(-100.0, 700.0, 2)
        itf = {
            "xloc": xloc,
            "elevation": torch.zeros(2),
        }
        for name, value in (("rho", 1500.0), ("vp", 3000.0), ("vs", 2000.0)):
            itf[name] = torch.full((2,), value)
            itf[name + "_grad"] = torch.zeros(2)
            itf[name + "_pow"] = torch.ones(2)
        gd = grid_mod.generate_cartesian(21, 11, 10.0, 10.0, 0.0, -100.0)
        with tempfile.TemporaryDirectory() as td:
            layer_path = os.path.join(td, "m.md2lay")
            prep_media.write_layer_file(
                layer_path, "elastic_isotropic", [itf])
            md = build_medium(gd, input="layer", layer_file=layer_path)
        md_code = build_medium(gd)
        e1, e2 = md.export(), md_code.export()
        for name in ("rho", "lambda", "mu"):
            np.testing.assert_array_equal(e1[name], e2[name])

    def test_layer_medium_direct_uniform_matches_code(self):
        content = """elastic_isotropic
1
2
-100 0 1500 0 1 3000 0 1 2000 0 1
 500 0 1500 0 1 3000 0 1 2000 0 1
"""
        gd = grid_mod.generate_cartesian(21, 11, 10.0, 10.0, 0.0, -100.0)
        with tempfile.TemporaryDirectory() as td:
            layer_path = os.path.join(td, "m.md2lay")
            with open(layer_path, "w") as f:
                f.write(content)
            md = build_medium(gd, input="layer", layer_file=layer_path)
        md_code = build_medium(gd)
        e1, e2 = md.export(), md_code.export()
        for name in ("rho", "lambda", "mu"):
            np.testing.assert_array_equal(e1[name], e2[name])

    def test_layer_medium_gradient_and_equivalent_methods(self):
        # Linear vertical gradient in each layer, horizontal interface z=0.
        content = """elastic_isotropic
2
2
-100 100 1500 0 1 3000 0 1 2000 0 1
 700 100 1500 0 1 3000 0 1 2000 0 1
2
-100 0 2000 0 1 3500 0 1 2500 0 1
 700 0 2000 0 1 3500 0 1 2500 0 1
"""
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -30.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2lay")
            with open(path, "w") as f:
                f.write(content)
            loc = build_medium(
                gd, input="layer", layer_file=path,
                equivalent_method="loc",
            ).export()
            har = build_medium(
                gd, input="layer", layer_file=path,
                equivalent_method="har",
            ).export()
            ari = build_medium(
                gd, input="layer", layer_file=path,
                equivalent_method="ari",
            ).export()
        # Interface at z=0 passes through half-grid cell centers at z=0?
        # grid physical rows are -30,-20,...,30; row 3 is the interface.
        mid = 3
        self.assertTrue(bool((har["mu"] <= ari["mu"]).all()))
        self.assertTrue(bool((ari["mu"] != loc["mu"]).any()))
        self.assertTrue(bool((har["mu"] < ari["mu"]).any()))
        # Lame parameters at the interface are averaged across both sides.
        top_mu = ((np.float32(2000.0) * np.float32(2000.0)) *
                  np.float32(1500.0))
        bot_mu = ((np.float32(2500.0) * np.float32(2500.0)) *
                  np.float32(2000.0))
        self.assertAlmostEqual(
            float(ari["mu"][mid, 5]), float((top_mu + bot_mu) / 2.0),
            delta=1e5,
        )

    def test_grid_medium_uniform_matches_code(self):
        lines = ["elastic_isotropic", "1", "1", "101 -30 10"]
        for _ in range(101):
            lines.append("0 1500 3000 2000")
        content = "\n".join(lines) + "\n"
        gd = grid_mod.generate_cartesian(21, 11, 10.0, 10.0, 0.0, -100.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            with open(path, "w") as f:
                f.write(content)
            md = build_medium(gd, input="grid", grid_file=path)
        md_code = build_medium(gd)
        e1, e2 = md.export(), md_code.export()
        for name in ("rho", "lambda", "mu"):
            np.testing.assert_array_equal(e1[name], e2[name])

    def test_imported_medium(self):
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -60.0)
        rho = np.full((7, 11), 1800.0, dtype=np.float32)
        lam = np.full((7, 11), 2.0e9, dtype=np.float32)
        mu = np.full((7, 11), 7.0e9, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            io_netcdf.write_media_file(
                td, {"rho": rho, "lambda": lam, "mu": mu}, 11, 7
            )
            md = build_medium(gd, input="import", directory=td)
        exported = md.export()
        np.testing.assert_array_equal(exported["rho"], rho)
        np.testing.assert_array_equal(exported["lambda"], lam)
        np.testing.assert_array_equal(exported["mu"], mu)

    def _write_two_layer_acoustic_grid(self, path):
        lines = ["acoustic_isotropic", "2", "2 2", "17 -30 10"]
        rows = [
            (50.0, 1500.0, 3000.0),
            (-5.0, 1500.0, 3000.0),
            (-5.0, 2000.0, 3500.0),
            (-100.0, 2000.0, 3500.0),
        ]
        for elev, rho, vp in rows:
            for _ in range(17):
                lines.append(f"{elev} {rho} {vp}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    def test_har_ari_acoustic_equivalent_media(self):
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -30.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            self._write_two_layer_acoustic_grid(path)
            loc = build_medium(
                gd, kind=1, input="grid", grid_file=path,
                equivalent_method="loc",
            ).export()
            har = build_medium(
                gd, kind=1, input="grid", grid_file=path,
                equivalent_method="har",
            ).export()
            ari = build_medium(
                gd, kind=1, input="grid", grid_file=path,
                equivalent_method="ari",
            ).export()
        torch.testing.assert_close(har["rho"], ari["rho"])
        self.assertTrue(bool((har["kappa"] <= ari["kappa"]).all()))
        self.assertTrue(bool((har["kappa"] < ari["kappa"]).any()))
        self.assertTrue(bool((ari["kappa"] != loc["kappa"]).any()))

    def test_har_ari_horizontal_interface_center_analytic(self):
        # Horizontal interface at z=0 passes through the center of the
        # half-grid cell around the computation node z=0.  The 9x9 submesh
        # has 36 subpoints above, 36 below (interface row of 9 subpoints is
        # excluded), so both media occupy volume fraction 0.5 of the cell.
        # Above: rho=1500, vp=3000 -> kappa=13.5e9; below: rho=2000,
        # vp=4000 -> kappa=32.0e9.
        lines = ["acoustic_isotropic", "2", "2 2", "17 -30 10"]
        rows = [
            (50.0, 1500.0, 3000.0),
            (0.0, 1500.0, 3000.0),
            (0.0, 2000.0, 4000.0),
            (-50.0, 2000.0, 4000.0),
        ]
        for elev, rho, vp in rows:
            for _ in range(17):
                lines.append(f"{elev} {rho} {vp}")
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -30.0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            ari = build_medium(
                gd, kind=1, input="grid", grid_file=path,
                equivalent_method="ari",
            ).export()
            har = build_medium(
                gd, kind=1, input="grid", grid_file=path,
                equivalent_method="har",
            ).export()
        rho_top, vp_top = 1500.0, 3000.0
        rho_bot, vp_bot = 2000.0, 4000.0
        kappa_top = rho_top * vp_top * vp_top
        kappa_bot = rho_bot * vp_bot * vp_bot
        w_top = w_bot = 0.5
        kappa_ari = w_top * kappa_top + w_bot * kappa_bot
        kappa_har = 1.0 / (w_top / kappa_top + w_bot / kappa_bot)
        rho_mean = w_top * rho_top + w_bot * rho_bot
        # The interface-centered physical node is z=0 -> physical row 3.
        for out in (ari, har):
            torch.testing.assert_close(
                out["rho"][3], torch.full((11,), rho_mean),
                rtol=1e-6, atol=1e-6,
            )
        torch.testing.assert_close(
            ari["kappa"][3], torch.full((11,), kappa_ari),
            rtol=1e-5, atol=1.0,
        )
        torch.testing.assert_close(
            har["kappa"][3], torch.full((11,), kappa_har),
            rtol=1e-5, atol=1.0,
        )

    def test_har_warns_for_single_layer_grid(self):
        with tempfile.TemporaryDirectory() as td:
            grid_path = os.path.join(td, "single.md2grd")
            lines = ["acoustic_isotropic", "1", "1", "17 -30 10"]
            for _ in range(17):
                lines.append("0 1500 3000")
            with open(grid_path, "w") as f:
                f.write("\n".join(lines) + "\n")
            src_path = os.path.join(td, "source.json")
            with open(src_path, "w") as f:
                json.dump({
                    "event": "evt_har",
                    "coordinate_type": "physical",
                                "mechanism": "moment",
                    "stf": {"type": "analytic", "length": 0.1},
                    "sources": [{
                        "x": 50.0, "z": -10.0, "tstart": 0.0,
                        "wavelet": {
                            "type": "ricker", "coefficients": [5.0, 0.08]
                        },
                        "moment": {"xx": 1e8, "zz": 1e8, "xz": 0.0},
                    }],
                }, f)
            out_dir = os.path.join(td, "out")
            raw = {
                "grid": {"shape": [11, 7], "type": "cartesian",
                         "origin": [0.0, -30.0], "spacing": [10.0, 10.0]},
                "metric": {"type": "calculate"},
                "time": {"dt": 0.002, "steps": 1, "check_stability": False},
                "boundaries": {s: {"type": "none"} for s in
                               ("x_left", "x_right", "z_bottom", "z_top")},
                "medium": {"type": "acoustic_iso", "input": "grid",
                           "grid_file": grid_path,
                           "equivalent_method": "har"},
                "source": {"file": src_path},
                "snapshots": [],
                "receiver_lines": [],
                "output": {"directory": out_dir, "export_grid": False,
                           "export_metric": False, "export_medium": False},
            }
            cfg = config.parse_config(raw)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                solver.run_simulation(cfg)
        messages = [str(w.message) for w in caught]
        self.assertTrue(any("no averaging" in m for m in messages))

    def test_medium_kind_components(self):
        gd = grid_mod.generate_cartesian(11, 7, 10.0, 10.0, 0.0, -60.0)
        # kind: 1 acoustic, 2 elastic iso, 3 vti, 4 aniso, 5 visco
        md_ac = build_medium(gd, kind=1)
        ac = md_ac.export()
        self.assertEqual(list(ac.keys()), ["rho", "kappa"])
        self.assertEqual(ac["kappa"].shape, (7, 11))
        md_vti = build_medium(gd, kind=3)
        vti = md_vti.export()
        for name in ("rho", "c11", "c13", "c33", "c55"):
            self.assertIn(name, vti)
        md_ani = build_medium(gd, kind=4)
        ani = md_ani.export()
        self.assertTrue(bool((ani["c15"] == 0.0).all()))
        with self.assertRaisesRegex(
            RuntimeError, "viscoelastic media are not supported"
        ):
            build_medium(
                gd, kind=5, visco_kind=2, nmaxwell=2,
                refer_freq=5.0, min_freq=1.0, max_freq=15.0,
            )


if __name__ == "__main__":
    unittest.main()
