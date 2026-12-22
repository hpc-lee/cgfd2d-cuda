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
import torch

from cgfd2d import config, solver
from cgfd2d.solver.strain import compute_strain_traces
from netCDF4 import Dataset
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
    source_path = os.path.join(td, "source.json")
    source = {
        "event": "evt_post",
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
    raw = {
        "grid": {
            "shape": [51, 31],
            "type": "cartesian",
            "origin": [0.0, -300.0],
            "spacing": [10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {"dt": 0.001, "steps": 21, "check_stability": True},
        "boundaries": {
            "x_left": {"type": "cfspml", "number_of_layers": 5,
                       "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 3000.0},
            "x_right": {"type": "cfspml", "number_of_layers": 5,
                        "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 3000.0},
            "z_bottom": {"type": "cfspml", "number_of_layers": 5,
                         "alpha_max": 3.14, "beta_max": 2.0, "ref_vel": 3000.0},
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
             "save_strain": False}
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
    cfg_path = os.path.join(td, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(raw, f)
    solver.run_simulation(config.load_config(cfg_path))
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
        self.assertTrue(bool(torch.all(rho == 1500.0)))
        jac = gather_metric(self.td, "jac", subs, subc, subt)
        self.assertGreater(float(jac[0, 0]), 0.0)
        v, t = gather_snap(
            self.cfg_path, self.td, 2, "Vx", subs, subc, subt, snap_id=1
        )
        self.assertEqual(v.shape, (31, 51))
        self.assertTrue(bool(torch.isfinite(v).all()))
        self.assertAlmostEqual(t, 0.011, places=5)

        v0, t0 = gather_snap(
            self.cfg_path, self.td, 0, "Vx", subs, subc, subt, snap_id=1
        )
        self.assertEqual(v0.shape, (31, 51))
        self.assertEqual(v0.dtype, torch.float32)
        self.assertTrue(bool(torch.all(v0 == 0.0)))
        self.assertEqual(t0, 0.0)

    def test_strain_conversion_is_float32(self):
        data = np.arange(15, dtype=np.float32).reshape(5, 3)
        Exx, Ezz, Exz = compute_strain_traces(data, 1.5e9, 6.0e9)
        for arr in (Exx, Ezz, Exz):
            self.assertEqual(arr.dtype, torch.float32)

    def test_station_and_line_netcdf(self):
        sta_path = os.path.join(self.td, "evt_post.stations.nc")
        with Dataset(sta_path, "r") as ds:
            self.assertEqual(
                list(ds.variables),
                ["time", "station_name", "x", "z", "Vx", "Vz",
                 "Txx", "Tzz", "Txz", "Exx", "Ezz", "Exz"],
            )
            self.assertEqual(ds["Vx"].shape, (21, 2))
            self.assertEqual(ds["time"].shape, (21,))
            self.assertAlmostEqual(float(ds["time"][0]), 0.001, places=6)
            self.assertAlmostEqual(float(ds["time"][-1]), 0.021, places=6)
            names = [
                row.tobytes().decode("utf-8").rstrip(" \x00")
                for row in ds["station_name"][:]
            ]
            self.assertEqual(names, ["sta1", "sta2"])
            self.assertAlmostEqual(float(ds["x"][0]), 250.0, places=4)
            self.assertAlmostEqual(float(ds["z"][1]), -20.0, places=4)
        line_path = os.path.join(self.td, "evt_post.line_x.nc")
        with Dataset(line_path, "r") as ds:
            self.assertEqual(
                list(ds.variables),
                ["time", "seq", "x", "z", "Vx", "Vz",
                 "Txx", "Tzz", "Txz"],
            )
            self.assertEqual(ds["Vx"].shape, (21, 4))
            self.assertEqual(list(ds["seq"][:]), [0, 1, 2, 3])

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

        fig0, _, frames0 = draw_snap(
            self.cfg_path, self.td, id=1, varnm="Vx", ns=0, ne=1, nt=1,
            subs=(1, 1), subc=(-1, -1), subt=(1, 1), flag_km=0,
            flag_print=1, savegif=0, save_dir=self.td,
        )
        self.assertEqual(len(frames0), 0)
        self.assertTrue(
            os.path.exists(os.path.join(self.td, "Vx_ndim_00000.png"))
        )
        plt.close(fig0)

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
        for fig in figs:
            plt.close(fig)

        fig, ax, ldata, lt = draw_seismo_line(
            self.cfg_path, self.td, lineid=1, varnm="Vx",
            flag_print=1, out_dir=self.td,
        )
        self.assertEqual(ldata.shape[0], 4)
        self.assertEqual(lt.shape[0], 4)
        self.assertTrue(os.path.exists(
            os.path.join(self.td, "Vx_line_no1.png")))
        plt.close(fig)

        figs_t0, data_t0, t_t0 = draw_seismo_recv(
            self.cfg_path, self.td, varnm="Vx", startid=1, endid=1,
            include_t0=True, out_dir=self.td,
        )
        self.assertEqual(data_t0.shape, (22, 1))
        self.assertTrue(bool(torch.all(data_t0[0, :] == 0.0)))
        self.assertEqual(t_t0[0, 0], 0.0)
        self.assertAlmostEqual(float(t_t0[-1, 0]), 0.021, places=6)
        for f in figs_t0:
            plt.close(f)

        fig_t0, _, ldata_t0, lt_t0 = draw_seismo_line(
            self.cfg_path, self.td, lineid=1, varnm="Vx",
            include_t0=True, out_dir=self.td,
        )
        self.assertEqual(ldata_t0.shape, (4, 22))
        self.assertTrue(bool(torch.all(ldata_t0[:, 0] == 0.0)))
        self.assertEqual(lt_t0[0, 0], 0.0)
        self.assertAlmostEqual(float(lt_t0[0, -1]), 0.021, places=6)
        plt.close(fig_t0)


if __name__ == "__main__":
    unittest.main()
