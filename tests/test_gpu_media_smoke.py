import glob
import os
import tempfile
import unittest

import numpy as np
from netCDF4 import Dataset

from cgfd2d import config, sac, solver


def _run_case(mtype, ablexp=False, steps=8, snap_incre=4, work_dir=None,
              station_x=250.0, station_z=10.0, station_is_depth=1):
    tmp = None
    if work_dir is None:
        tmp = tempfile.TemporaryDirectory()
        work_dir = tmp.name
    td = work_dir
    try:
        src = os.path.join(td, "s.src")
        if mtype == "acoustic_iso":
            content = (
                "evt\n1\n0 0.04\n1 0\n1 0\n250 -150\n"
                "0.0 ricker 20 0.01 0 0 0 0 0 0 0 0\n1e+08 1e+08 0\n"
            )
        else:
            content = (
                "evt\n1\n0 0.04\n2 0\n1 0\n250 -150\n"
                "0.0 ricker_deriv 20 0.01 0 0 0 0 0 0 0 0\n"
                "1e+08 1e+08 0\n"
            )
        with open(src, "w") as f:
            f.write(content)
        st = os.path.join(td, "st.list")
        with open(st, "w") as f:
            f.write(
                f"1\nsta1 1 {station_is_depth} {station_x} {station_z}\n"
            )
        if ablexp:
            xb = {"ablexp": {"number_of_layers": 5, "ref_vel": 3000.0}}
            zb = {"ablexp": {"number_of_layers": 5, "ref_vel": 3000.0}}
        else:
            xb = {"cfspml": {"number_of_layers": 5, "alpha_max": 3.14,
                             "beta_max": 2.0, "ref_vel": 3000.0}}
            zb = {"cfspml": {"number_of_layers": 5, "alpha_max": 3.14,
                             "beta_max": 2.0, "ref_vel": 3000.0}}
        raw = {
            "number_of_total_grid_points_x": 41,
            "number_of_total_grid_points_z": 31,
            "size_of_time_step": 0.001,
            "number_of_time_steps": steps,
            "check_stability": 1,
            "boundary_x_left": xb,
            "boundary_x_right": xb,
            "boundary_z_bottom": zb,
            "boundary_z_top": {"free": "timg"},
            "grid_generation_method": {
                "cartesian": {"origin": [0.0, -300.0],
                              "inteval": [10.0, 10.0]}
            },
            "is_export_grid": 0,
            "metric_calculation_method": {"calculate": 1},
            "is_export_metric": 0,
            "is_export_media": 0,
            "in_source_file": src,
            "output_dir": td,
            "in_station_file": st,
            "receiver_line": [
                {"name": "line_x", "grid_index_start": [6, 16],
                 "grid_index_incre": [10, 0], "grid_index_count": 3}
            ],
            "snapshot": [
                {"name": "snap", "grid_index_start": [1, 1],
                 "grid_index_count": [41, 31], "grid_index_incre": [1, 1],
                 "time_index_start": 0, "time_index_incre": snap_incre,
                 "save_velocity": 1, "save_stress": 1, "save_strain": 0}
            ],
            "medium": {"type": mtype, "input_way": "code",
                       "equivalent_medium_method": "loc"},
        }
        cfg = config.parse_config(raw)
        res = solver.run_config(cfg, verbose=False)
        return res
    finally:
        if tmp is not None:
            tmp.cleanup()


class TestGpuMediaSmoke(unittest.TestCase):
    def _check(self, res, check_stress=True):
        vals = [np.asarray(r["seismo"]) for r in res["receivers"]]
        vals += [np.asarray(l["seismo"]) for l in res["lines"]]
        for v in vals:
            self.assertTrue(np.all(np.isfinite(v)))
        self.assertGreater(max(float(np.max(np.abs(v))) for v in vals), 0.0)
        snap = res["snapshots"][0]
        self.assertTrue(np.all(np.isfinite(np.asarray(snap["Vx"]))))
        if check_stress:
            self.assertTrue(np.all(np.isfinite(np.asarray(snap["Txx"]))))

    def test_acoustic_iso(self):
        res = _run_case("acoustic_iso")
        self.assertEqual(list(res["cmp_names"]), ["Vx", "Vz", "P"])
        self._check(res, check_stress=False)

    def test_elastic_vti(self):
        res = _run_case("elastic_vti")
        self.assertEqual(list(res["cmp_names"]),
                         ["Vx", "Vz", "Txx", "Tzz", "Txz"])
        self._check(res)

    def test_elastic_aniso(self):
        res = _run_case("elastic_aniso")
        self.assertEqual(list(res["cmp_names"]),
                         ["Vx", "Vz", "Txx", "Tzz", "Txz"])
        self._check(res)

    def test_ablexp_acoustic(self):
        self._check(_run_case("acoustic_iso", ablexp=True),
                    check_stress=False)

    def test_no_t0_snapshot_and_snapshot_time(self):
        with tempfile.TemporaryDirectory() as td:
            res = _run_case("elastic_iso", steps=5, snap_incre=1,
                            work_dir=td)
            nt_total = 6
            times = np.asarray(res["snapshots"][0]["times"])
            self.assertEqual(times.shape, (nt_total,))
            self.assertGreater(float(times[0]), 0.0)
            np.testing.assert_allclose(
                times, np.arange(1, nt_total + 1) * 0.001,
                rtol=0, atol=1e-6,
            )
            snap_path = os.path.join(td, "snap.nc")
            with Dataset(snap_path, "r") as ds:
                file_times = np.asarray(ds.variables["time"][:])
                self.assertEqual(file_times.shape, (nt_total,))
                self.assertGreater(float(file_times[0]), 0.0)
                np.testing.assert_allclose(
                    file_times, np.arange(1, nt_total + 1) * 0.001,
                    rtol=0, atol=1e-6,
                )
                self.assertEqual(ds.variables["Vx"].shape[0], nt_total)

    def test_sac_sample_count_and_first_step_start(self):
        with tempfile.TemporaryDirectory() as td:
            # Station at the source location so the first saved sample
            # (state S1 after time step 1) must be nonzero.  Under the old
            # pre-RK convention samples 0 and 1 were the zero t=0 state.
            res = _run_case("elastic_iso", steps=5, snap_incre=1,
                            work_dir=td, station_x=250.0, station_z=-150.0,
                            station_is_depth=0)
            nt_total = 6
            self.assertTrue(res["receivers"])
            for recv in res["receivers"]:
                seismo = np.asarray(recv["seismo"])
                self.assertEqual(seismo.shape[-1], nt_total)
                self.assertGreater(float(np.max(np.abs(seismo[:, 0]))), 0.0)
            for line in res["lines"]:
                seismo = np.asarray(line["seismo"])
                self.assertEqual(seismo.shape[-1], nt_total)
            # SAC files follow CPU convention: nt_total samples, delta=dt,
            # b=0, e=delta*(npts-1); sample 0 is post-step state S1.
            sac_files = sorted(glob.glob(os.path.join(td, "*.sac")))
            self.assertTrue(sac_files)
            for path in sac_files:
                tr = sac.read_sac(path)
                self.assertEqual(int(tr.get("NPTS")), nt_total)
                self.assertEqual(tr.data.shape, (nt_total,))
                self.assertAlmostEqual(tr.delta, 0.001, places=7)
                self.assertAlmostEqual(float(tr.get("B")), 0.0, places=7)
                self.assertAlmostEqual(
                    float(tr.get("E")), 0.001 * (nt_total - 1), places=7
                )
            sta_vx = sac.read_sac(os.path.join(td, "evt.sta1.Vx.sac"))
            self.assertGreater(float(np.max(np.abs(sta_vx.data[0]))), 0.0)

if __name__ == "__main__":
    unittest.main()
