"""Local-domain preparation tests (no MPI launcher required)."""

from __future__ import annotations

import os
import tempfile
import unittest

import torch

from cgfd2d import _cuda as _core
from cgfd2d import fd as fd_mod
from cgfd2d import grid as grid_mod
from cgfd2d.config.models import (
    BoundaryConfig,
    BoundarySideConfig,
    GridConfig,
)
from cgfd2d.io import netcdf as io_netcdf
from cgfd2d.io import media as media_io
from cgfd2d.parallel import make_partition
from cgfd2d.solver.inputs import SolverInputs


def _boundaries():
    pml = dict(type="cfspml", number_of_layers=5, alpha_max=3.14,
               beta_max=2.0, ref_vel=3000.0)
    return BoundaryConfig(
        x_left=BoundarySideConfig(**pml),
        x_right=BoundarySideConfig(**pml),
        z_bottom=BoundarySideConfig(**pml),
        z_top=BoundarySideConfig(type="free"),
    )


def _coords(ni, nk):
    xs = torch.linspace(0.0, 300.0, ni, dtype=torch.float32)
    zs = torch.linspace(-200.0, 0.0, nk, dtype=torch.float32)
    x = torch.stack([xs] * nk)
    z = torch.stack([zs] * ni, dim=1)
    x = x + 0.02 * z * torch.sin(torch.linspace(0.0, 3.0, nk))[:, None]
    z = z + 2.0 * torch.sin(torch.linspace(0.0, 4.0, ni))[None, :]
    return x, z


class TestLocalPreparation(unittest.TestCase):
    def _check_grid_and_metric(self, grid_cfg, full_grid, full_grid_cfg):
        ni, nk = full_grid_cfg.shape if hasattr(full_grid_cfg, "shape") \
            else grid_cfg.shape
        boundaries = _boundaries()
        part = make_partition((ni, nk), 4, boundaries,
                              process_grid=(2, 2))
        tables = fd_mod.build_fd_tables()
        full = full_grid(ni, nk)
        grid_mod.calc_metric(full, tables.fdc_coef, tables.fdc_indx)
        for rank in range(4):
            ix, iz = part.coords(rank)
            gi0, gk0, lni, lnk = part.block(ix, iz)
            physical = (ix == 0, ix == part.npx - 1,
                        iz == 0, iz == part.npz - 1)
            lgd, (xp, zp) = grid_mod.generate_local_grid(
                grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
            )
            self.assertEqual((lgd.global_ni, lgd.global_nk), (ni, nk))
            self.assertEqual((lgd.gi0, lgd.gk0, lgd.ni, lgd.nk),
                             (gi0, gk0, lni, lnk))
            for name in ("x", "z"):
                local = getattr(lgd, name)
                sl = getattr(full, name)[
                    gk0:gk0 + lgd.nz, gi0:gi0 + lgd.nx
                ]
                self.assertTrue(torch.equal(local, sl), name)
            grid_mod.calc_metric_local(lgd, xp, zp,
                                       tables.fdc_coef, tables.fdc_indx)
            for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
                local = getattr(lgd, name)
                sl = getattr(full, name)[
                    gk0:gk0 + lgd.nz, gi0:gi0 + lgd.nx
                ]
                self.assertTrue(torch.equal(local, sl), name)

    def test_local_cartesian_grid_and_metric_match_serial(self):
        ni, nk = 31, 21
        grid_cfg = GridConfig(shape=(ni, nk), type="cartesian",
                              origin=(0.0, -200.0), spacing=(10.0, 10.0))

        def full_factory(a, b):
            return grid_mod.generate_cartesian(a, b, 10.0, 10.0, 0.0, -200.0)

        self._check_grid_and_metric(grid_cfg, full_factory, grid_cfg)

    def test_local_imported_grid_and_metric_match_serial(self):
        ni, nk = 31, 21
        x, z = _coords(ni, nk)
        tables = fd_mod.build_fd_tables()
        full = grid_mod.import_coords(ni, nk, x, z)
        grid_mod.calc_metric(full, tables.fdc_coef, tables.fdc_indx)
        with tempfile.TemporaryDirectory() as td:
            io_netcdf.write_coord_file(td, x, z, ni, nk)
            io_netcdf.write_metric_file(td, grid_mod.export_metric(full),
                                        ni, nk)
            grid_cfg = GridConfig(shape=(ni, nk), type="import",
                                  directory=td)

            def full_factory(a, b):
                return grid_mod.import_coords(a, b, x, z)

            self._check_grid_and_metric(grid_cfg, full_factory, grid_cfg)

            # imported metric on local grids (compare with serial import)
            full_import = grid_mod.import_coords(ni, nk, x, z)
            grid_mod.import_metric(full_import, grid_mod.export_metric(full))
            boundaries = _boundaries()
            part = make_partition((ni, nk), 4, boundaries,
                                  process_grid=(2, 2))
            for rank in range(4):
                ix, iz = part.coords(rank)
                gi0, gk0, lni, lnk = part.block(ix, iz)
                physical = (ix == 0, ix == part.npx - 1,
                            iz == 0, iz == part.npz - 1)
                lgd, _ = grid_mod.generate_local_grid(
                    grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
                )
                grid_mod.import_metric_local(lgd, td)
                for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
                    local = getattr(lgd, name)
                    sl = getattr(full_import, name)[
                        gk0:gk0 + lgd.nz, gi0:gi0 + lgd.nx
                    ]
                    self.assertTrue(torch.equal(local, sl), name)

    def test_local_media_match_serial_slices(self):
        ni, nk = 31, 21
        x, z = _coords(ni, nk)
        tables = fd_mod.build_fd_tables()
        boundaries = _boundaries()
        part = make_partition((ni, nk), 4, boundaries,
                              process_grid=(2, 2))
        with tempfile.TemporaryDirectory() as td:
            io_netcdf.write_coord_file(td, x, z, ni, nk)
            full = grid_mod.import_coords(ni, nk, x, z)
            grid_mod.calc_metric(full, tables.fdc_coef, tables.fdc_indx)
            grid_cfg = GridConfig(shape=(ni, nk), type="import",
                                  directory=td)
            full_inputs = SolverInputs.from_grid_and_fd(full, tables)

            # grid media loc/har/ari with a two-layer acoustic interface
            grid_path = os.path.join(td, "m.md2grd")
            lines = ["acoustic_isotropic", "2", "3 3", "81 -100 10"]
            rows = [
                (20.0, 1500.0, 3000.0),
                (-20.0, 1500.0, 3000.0),
                (-60.0, 1500.0, 3000.0),
                (-60.0, 2000.0, 3500.0),
                (-100.0, 2000.0, 3500.0),
                (-140.0, 2000.0, 3500.0),
            ]
            for elev, rho, vp in rows:
                for _ in range(81):
                    lines.append(f"{elev} {rho} {vp}")
            with open(grid_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            base_grid = {
                "kind": 1, "visco_kind": 0, "nmaxwell": 0,
                "Qs_freq": 0.0, "refer_freq": 0.0, "min_freq": 0.0,
                "max_freq": 0.0, "input": "grid", "grid_file": grid_path,
                "global_xmin": float(full.xmin),
                "global_xmax": float(full.xmax),
            }
            def attach_grid_model(inputs, params):
                p_copy = dict(params)
                p_copy["grid_model"] = media_io.read_grid_media_file(
                    params["grid_file"],
                    float(inputs.xmin), float(inputs.xmax),
                    float(params.get("global_xmin", inputs.xmin)),
                    float(params.get("global_xmax", inputs.xmax)),
                )
                return p_copy

            for method in ("loc", "har", "ari"):
                p = dict(base_grid, equivalent_method=method)
                p_full = attach_grid_model(full_inputs, p)
                full_export = _core.build_medium(full_inputs, p_full).export()
                for rank in range(4):
                    ix, iz = part.coords(rank)
                    gi0, gk0, lni, lnk = part.block(ix, iz)
                    physical = (ix == 0, ix == part.npx - 1,
                                iz == 0, iz == part.npz - 1)
                    lgd, (xp, zp) = grid_mod.generate_local_grid(
                        grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
                    )
                    grid_mod.calc_metric_local(
                        lgd, xp, zp, tables.fdc_coef, tables.fdc_indx
                    )
                    li = SolverInputs.from_grid_and_fd(lgd, tables)
                    p_local = attach_grid_model(li, p)
                    le = _core.build_medium(li, p_local).export()
                    for name in le:
                        sl = full_export[name][
                            gk0:gk0 + lnk, gi0:gi0 + lni
                        ]
                        self.assertTrue(torch.equal(le[name], sl),
                                        f"{method} {name} rank {rank}")

            # imported medium components
            media_dir = os.path.join(td, "media")
            os.makedirs(media_dir, exist_ok=True)
            rho = (1500.0 + 0.5 * x).contiguous()
            lam = (2.0e9 + 1.0e6 * z).contiguous()
            mu = (5.0e9 + 0.2e6 * x).contiguous()
            io_netcdf.write_media_file(
                media_dir, {"rho": rho, "lambda": lam, "mu": mu}, ni, nk
            )
            p = {
                "kind": 2, "visco_kind": 0, "nmaxwell": 0, "Qs_freq": 0.0,
                "refer_freq": 0.0, "min_freq": 0.0, "max_freq": 0.0,
                "input": "import", "directory": media_dir,
                "equivalent_method": "loc",
            }
            p_full = dict(p)
            io_netcdf.attach_imported_medium_components(full_inputs, p_full)
            full_export = _core.build_medium(full_inputs, p_full).export()
            for rank in range(4):
                ix, iz = part.coords(rank)
                gi0, gk0, lni, lnk = part.block(ix, iz)
                physical = (ix == 0, ix == part.npx - 1,
                            iz == 0, iz == part.npz - 1)
                lgd, (xp, zp) = grid_mod.generate_local_grid(
                    grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
                )
                grid_mod.calc_metric_local(
                    lgd, xp, zp, tables.fdc_coef, tables.fdc_indx
                )
                li = SolverInputs.from_grid_and_fd(lgd, tables)
                p_local = dict(p)
                io_netcdf.attach_imported_medium_components(li, p_local)
                le = _core.build_medium(li, p_local).export()
                for name in le:
                    sl = full_export[name][gk0:gk0 + lnk, gi0:gi0 + lni]
                    self.assertTrue(torch.equal(le[name], sl),
                                    f"import {name} rank {rank}")

    def test_local_preparation_releases_padded_coords(self):
        from cgfd2d.config.models import MetricConfig

        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "grid": {
                    "shape": [31, 21], "type": "cartesian",
                    "origin": [0.0, -200.0], "spacing": [10.0, 10.0],
                },
                "metric": {"type": "calculate"},
                "time": {"dt": 0.002, "steps": 1,
                         "check_stability": False},
                "boundaries": {
                    "x_left": {"type": "none"},
                    "x_right": {"type": "none"},
                    "z_bottom": {"type": "none"},
                    "z_top": {"type": "none"},
                },
                "medium": {"type": "elastic_iso", "input": "code"},
                "source": {"file": "source.json"},
                "stations": {"file": "station.json"},
                "output": {
                    "directory": td, "export_grid": False,
                    "export_metric": False, "export_medium": False,
                },
            }
            from cgfd2d.config import parse_config
            from cgfd2d.solver.setup import prepare_grid, prepare_metric
            cfg_model = parse_config(cfg)

            class FakeParallel:
                gi0 = 0
                gk0 = 0
                ni = 31
                nk = 21
                physical = (True, True, True, True)
                rank = 0
                size = 1
                partition = None

                def allreduce_min(self, value):
                    return value

                def allreduce_max(self, value):
                    return value

                def attach_grid(self, gd):
                    pass

                def gather_to_root(self, obj):
                    return [obj]

            gd = prepare_grid(cfg_model, parallel=FakeParallel())
            self.assertTrue(hasattr(gd, "_padded_coords"))
            prepare_metric(cfg_model, gd, parallel=FakeParallel())
            self.assertFalse(hasattr(gd, "_padded_coords"))
        del MetricConfig


if __name__ == "__main__":
    unittest.main()
