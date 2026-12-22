"""MPI regression test for station interpolation in a process corner cell."""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from netCDF4 import Dataset

from cgfd2d.parallel import make_partition


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPIRUN = shutil.which("mpirun")
try:
    import mpi4py  # noqa: F401
    HAVE_MPI4PY = True
except ImportError:
    HAVE_MPI4PY = False


@unittest.skipUnless(
    os.environ.get("CGFD2D_RUN_MPI_TESTS") == "1"
    and MPIRUN and HAVE_MPI4PY,
    "multi-process GPU tests are run manually",
)
class TestMPICornerStation(unittest.TestCase):
    def test_station_in_process_corner_cell_matches_serial(self):
        # On the full 801x401 production grid, pick a process block with
        # both a right and a top neighbor; its top-right cell needs the
        # diagonal neighbor's corner value for bilinear station sampling.
        ni, nk = 801, 401
        part = make_partition(
            (ni, nk), 6, boundaries=None, process_grid=(3, 2)
        )
        corner_proc = None
        for ix in range(part.npx):
            for iz in range(part.npz):
                nbrs = part.neighbors(ix, iz)
                if (nbrs["x_high"] is not None and
                        nbrs["z_high"] is not None):
                    corner_proc = (ix, iz)
                    break
            if corner_proc is not None:
                break
        self.assertIsNotNone(corner_proc)
        gi0, gk0, lni, lnk = part.block(*corner_proc)
        ci, ck = gi0 + lni - 1, gk0 + lnk - 1

        dx = dz = 10.0
        with tempfile.TemporaryDirectory() as td:
            source_path = os.path.join(td, "source.json")
            station_path = os.path.join(td, "station.json")
            with open(source_path, "w", encoding="utf-8") as f:
                json.dump({
                    "event": "evt_corner",
                    "coordinate_type": "physical",
                                "mechanism": "moment",
                    "stf": {"type": "analytic", "length": 0.12},
                    "sources": [{
                        "x": (ci - 1.5) * dx,
                        "z": (ck - 1.5) * dz, "tstart": 0.0,
                        "wavelet": {
                            "type": "ricker", "coefficients": [20.0, 0.01],
                        },
                        "moment": {"xx": 1e8, "zz": 1e8, "xz": 0.0},
                    }],
                }, f)
            with open(station_path, "w", encoding="utf-8") as f:
                json.dump({
                    "coordinate_type": "physical",
                                "stations": [{
                        "name": "corner",
                        "x": (ci + 0.9) * dx,
                        "z": (ck + 0.9) * dz,
                    }],
                }, f)
            base = {
                "grid": {
                    "shape": [ni, nk], "type": "cartesian",
                    "origin": [0.0, 0.0], "spacing": [dx, dz],
                },
                "metric": {"type": "calculate"},
                "time": {
                    "dt": 0.001, "steps": 40, "start": 0.0,
                    "check_stability": False,
                },
                "boundaries": {
                    side: {"type": "none"} for side in (
                        "x_left", "x_right", "z_bottom", "z_top"
                    )
                },
                "medium": {"type": "elastic_iso", "input": "code"},
                "source": {"file": source_path},
                "stations": {"file": station_path},
                "parallel": {"process_grid": [3, 2]},
                "receiver_lines": [],
                "snapshots": [],
                "output": {
                    "export_grid": False, "export_metric": False,
                    "export_medium": False,
                },
            }
            runs = (
                ("serial", False),
                ("mpi", True),
            )
            cfg_paths = {}
            for tag, use_mpi in runs:
                out_dir = os.path.join(td, tag)
                cfg = json.loads(json.dumps(base))
                cfg["output"]["directory"] = out_dir
                cfg_path = os.path.join(td, f"{tag}.json")
                cfg_paths[tag] = cfg_path
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f)
                cmd = [sys.executable, "-m", "cgfd2d", cfg_path]
                if use_mpi:
                    cmd = [MPIRUN, "-np", "6"] + cmd
                proc = subprocess.run(
                    cmd, cwd=REPO, capture_output=True, text=True,
                    timeout=120,
                )
                self.assertEqual(
                    proc.returncode, 0,
                    f"{tag} failed:\n{proc.stdout}\n{proc.stderr}",
                )
            serial_files = glob.glob(
                os.path.join(td, "serial", "*.stations.nc")
            )
            self.assertEqual(len(serial_files), 1)
            with Dataset(serial_files[0]) as ds_serial:
                serial_values = {
                    name: np.asarray(ds_serial.variables[name][:])
                    for name in ("time", "Vx", "Vz", "Txx", "Tzz", "Txz")
                }
            self.assertGreater(
                float(np.max(np.abs(serial_values["Txx"]))), 0.0
            )
            for tag in ("mpi",):
                files = glob.glob(
                    os.path.join(td, tag, "*.stations.nc")
                )
                self.assertEqual(len(files), 1)
                with Dataset(files[0]) as ds:
                    for name, serial_value in serial_values.items():
                        value = np.asarray(ds.variables[name][:])
                        self.assertTrue(
                            np.array_equal(serial_value, value),
                            f"{tag} station variable {name} differs: "
                            f"max diff "
                            f"{float(np.max(np.abs(serial_value - value)))}",
                        )


if __name__ == "__main__":
    unittest.main()
