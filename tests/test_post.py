import json
import os
import shutil
import tempfile
import unittest

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cgfd2d import config, sac, solver
from cgfd2d.post import (
    draw_grid_coord,
    draw_media,
    draw_metric,
    draw_snap,
    draw_seismo_line,
    draw_seismo_recv,
    gather_coord,
    gather_media,
    gather_metric,
    gather_snap,
)


def _make_post_case(td):
    source_path = os.path.join(td, "source.src")
    with open(source_path, "w") as f:
        f.write(
            "evt_post\n"
            "1\n"
            "0 0.04\n"
            "2 0\n"
            "1 0\n"
            "250 -150\n"
            "0.0 ricker_deriv 20 0.01 0 0 0 0 0 0 0 0\n"
            "1e+08 1e+08 0\n"
        )
    station_path = os.path.join(td, "station.list")
    with open(station_path, "w") as f:
        f.write(
            "2\n"
            "sta1 1 1 250.000 10.000\n"
            "sta2 1 1 150.000 20.000\n"
        )
    raw = {
        "number_of_total_grid_points_x": 51,
        "number_of_total_grid_points_z": 31,
        "size_of_time_step": 0.001,
        "number_of_time_steps": 20,
        "check_stability": 1,
        "boundary_x_left": {"cfspml": {"number_of_layers": 5,
                                       "alpha_max": 3.14,
                                       "beta_max": 2.0,
                                       "ref_vel": 3000.0}},
        "boundary_x_right": {"cfspml": {"number_of_layers": 5,
                                        "alpha_max": 3.14,
                                        "beta_max": 2.0,
                                        "ref_vel": 3000.0}},
        "boundary_z_bottom": {"cfspml": {"number_of_layers": 5,
                                         "alpha_max": 3.14,
                                         "beta_max": 2.0,
                                         "ref_vel": 3000.0}},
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
             "save_velocity": 1, "save_stress": 0, "save_strain": 0}
        ],
        "medium": {"type": "elastic_iso", "input_way": "code",
                   "equivalent_medium_method": "loc"},
    }
    cfg_path = os.path.join(td, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(raw, f)
    solver.run_from_config_file(cfg_path, verbose=False)
    return cfg_path


class TestPostProcessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp(prefix="cgfd2d_post_test_")
        cls.cfg_path = _make_post_case(cls.td)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)
        plt.close("all")

    def test_gather_netcdf(self):
        subs, subc, subt = (1, 1), (-1, -1), (1, 1)
        x, z = gather_coord(self.td, subs, subc, subt)
        self.assertEqual(x.shape, (31, 51))
        self.assertEqual(z.shape, (31, 51))
        self.assertAlmostEqual(float(x[0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(z[0, 0]), -300.0, places=4)
        self.assertAlmostEqual(float(z[-1, 0]), 0.0, places=4)
        rho = gather_media(self.td, "rho", subs, subc, subt)
        self.assertTrue(np.all(rho == np.float32(1500.0)))
        jac = gather_metric(self.td, "jac", subs, subc, subt)
        self.assertGreater(float(jac[0, 0]), 0.0)
        v, t = gather_snap(
            self.cfg_path, self.td, 2, "Vx", subs, subc, subt, snap_id=1
        )
        self.assertEqual(v.shape, (31, 51))
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertAlmostEqual(t, 0.011, places=5)

    def test_sac_reader(self):
        fn = os.path.join(self.td, "evt_post.sta1.Vx.sac")
        tr = sac.read_sac(fn)
        self.assertEqual(tr.data.shape, (21,))
        self.assertAlmostEqual(tr.delta, 0.001, places=7)
        self.assertAlmostEqual(tr.get("STLA"), 250.0, places=4)
        self.assertAlmostEqual(tr.get("STEL"), -10.0, places=4)
        self.assertEqual(int(tr.get("NPTS")), 21)
        self.assertEqual(tr.t.shape, (21,))
        self.assertAlmostEqual(float(tr.t[-1]), 0.02, places=6)

    def test_draw_grid_media_metric(self):
        fig, ax = draw_grid_coord(
            self.td, flag_print=1,
            output_path=os.path.join(self.td, "grid.png"),
        )
        self.assertTrue(os.path.getsize(os.path.join(self.td, "grid.png")) > 0)
        plt.close(fig)

        for var in ("Vp", "Vs", "rho", "mu"):
            fig, ax = draw_media(
                self.td, varnm=var, flag_print=1,
                output_path=os.path.join(self.td, f"media_{var}.png"),
            )
            self.assertTrue(os.path.getsize(
                os.path.join(self.td, f"media_{var}.png")) > 0)
            plt.close(fig)

        for var in ("jac", "xi_x", "zeta_z"):
            fig, ax = draw_metric(
                self.td, varnm=var, flag_print=1,
                output_path=os.path.join(self.td, f"metric_{var}.png"),
            )
            self.assertTrue(os.path.getsize(
                os.path.join(self.td, f"metric_{var}.png")) > 0)
            plt.close(fig)

    def test_draw_snap(self):
        fig, ax, frames = draw_snap(
            self.cfg_path, self.td, id=1, varnm="Vx", ns=1, ne=3, nt=1,
            subs=(1, 1), subc=(-1, -1), subt=(1, 1), flag_km=0,
            flag_print=1, savegif=1, save_dir=self.td,
        )
        self.assertEqual(len(frames), 3)
        self.assertTrue(
            os.path.getsize(os.path.join(self.td, "Vx.gif")) > 0
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.td, "Vx_ndim_00001.png"))
        )
        plt.close(fig)

    def test_draw_seismo_recv_and_line(self):
        figs, data, t = draw_seismo_recv(
            self.cfg_path, self.td, varnm="Vx", startid=1, endid=2,
            flag_print=1, out_dir=self.td,
        )
        self.assertEqual(len(figs), 2)
        self.assertEqual(data.shape[1], 2)
        self.assertEqual(t.shape[1], 2)
        self.assertTrue(os.path.exists(
            os.path.join(self.td, "Vx_rec_no1.png")))
        self.assertTrue(os.path.exists(
            os.path.join(self.td, "seismodata1.mat")))
        self.assertTrue(os.path.exists(
            os.path.join(self.td, "seismot1.mat")))
        for fig in figs:
            plt.close(fig)

        fig, ax, ldata, lt = draw_seismo_line(
            self.cfg_path, self.td, lineid=1, recid=1, varnm="Vx",
            flag_print=1, out_dir=self.td,
        )
        self.assertEqual(ldata.shape[0], 4)
        self.assertEqual(lt.shape[0], 4)
        self.assertTrue(os.path.exists(
            os.path.join(self.td, "Vx_line_no1.png")))
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
