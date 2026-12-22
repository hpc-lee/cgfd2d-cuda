"""Tests for local cell claiming."""

from __future__ import annotations

import os
import tempfile
import unittest

import torch

from cgfd2d import grid as grid_mod
from cgfd2d import locate as locate_mod
from cgfd2d import source as source_mod
from cgfd2d.config.models import (
    BoundaryConfig,
    BoundarySideConfig,
    GridConfig,
    SourceConfig,
)
from cgfd2d.io import netcdf as io_netcdf
from cgfd2d.parallel import make_partition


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


def _source_cfg(is_coord, points):
    recs = []
    for x, z in points:
        recs.append({
            "x": x, "z": z, "tstart": 0.0,
            "wavelet_name": "ricker", "coefs": [10.0, 0.02] + [0.0] * 8,
            "fx": 0.0, "fz": 0.0, "mxx": 1e8, "mzz": 1e8, "mxz": 0.0,
            "f1": torch.zeros(0), "f3": torch.zeros(0),
            "m11": torch.zeros(0), "m33": torch.zeros(0),
            "m13": torch.zeros(0),
        })
    return SourceConfig(
        evtnm="evt", in_num_source=len(recs), stf_given=0,
        stf_length=0.08, stf_dt=0.0, stf_nt=1, cmp_type=2,
        is_coord=is_coord, sources=recs,
    )


def _station_records(x_values, z_values, is_coord=1):
    return [
        {"name": f"s{i}", "is_coord": is_coord, "x": x, "z": z}
        for i, (x, z) in enumerate(zip(x_values, z_values))
    ]


class TestLocalClaiming(unittest.TestCase):
    def _check_station_claims(self, grid_cfg, full, ni, nk):
        stations = [
            {"name": "node", "is_coord": 1,
             "x": 150.0, "z": -100.0},
            {"name": "frac", "is_coord": 1,
             "x": 155.0, "z": -95.0},
            {"name": "near_seam", "is_coord": 1,
             "x": 245.0, "z": -155.0},
            {"name": "near_corner", "is_coord": 1,
             "x": 205.0, "z": -125.0},
            {"name": "outside", "is_coord": 1,
             "x": 10000.0, "z": 0.0},
        ]
        expected = locate_mod.resolve_stations(full, stations)
        boundaries = _boundaries()
        part = make_partition((ni, nk), 4, boundaries,
                              process_grid=(2, 2))
        claims = {}
        for rank in range(4):
            ix, iz = part.coords(rank)
            gi0, gk0, lni, lnk = part.block(ix, iz)
            physical = (ix == 0, ix == part.npx - 1,
                        iz == 0, iz == part.npz - 1)
            lgd, _ = grid_mod.generate_local_grid(
                grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
            )
            res = locate_mod.resolve_stations(
                lgd, stations, local_claim=True, global_shape=(ni, nk)
            )
            for entry in res["stations"]:
                name = entry["name"]
                self.assertNotIn(name, claims)
                claims[name] = entry
        self.assertEqual(
            [claims[s["name"]] for s in stations if s["name"] in claims],
            expected["stations"],
        )
        self.assertEqual(
            [s["name"] for s in stations if s["name"] not in claims],
            expected["skipped"],
        )

    def test_local_station_claim_cartesian_and_curvilinear(self):
        ni, nk = 31, 21
        grid_cfg = GridConfig(
            shape=(ni, nk), type="cartesian",
            origin=(0.0, -200.0), spacing=(10.0, 10.0),
        )
        full = grid_mod.generate_cartesian(ni, nk, 10.0, 10.0, 0.0, -200.0)
        self._check_station_claims(grid_cfg, full, ni, nk)

        x, z = _coords(ni, nk)
        with tempfile.TemporaryDirectory() as td:
            io_netcdf.write_coord_file(td, x, z, ni, nk)
            full2 = grid_mod.import_coords(ni, nk, x, z)
            icfg = GridConfig(shape=(ni, nk), type="import", directory=td)
            # Use points in physical coordinates of this curvilinear grid.
            stations = [
                {"name": "n0", "is_coord": 1,
                 "x": float(full2.x[-4, 10]),
                 "z": float(full2.z[-4, 10])},
                {"name": "n1", "is_coord": 1,
                 "x": float(full2.x[5, 20]),
                 "z": float(full2.z[5, 20])},
            ]
            expected = locate_mod.resolve_stations(full2, stations)
            part = make_partition((ni, nk), 4, _boundaries(),
                                  process_grid=(2, 2))
            claims = {}
            for rank in range(4):
                ix, iz = part.coords(rank)
                gi0, gk0, lni, lnk = part.block(ix, iz)
                physical = (ix == 0, ix == part.npx - 1,
                            iz == 0, iz == part.npz - 1)
                lgd, _ = grid_mod.generate_local_grid(
                    icfg, gi0, lni, gk0, lnk, physical, (ni, nk)
                )
                res = locate_mod.resolve_stations(
                    lgd, stations, local_claim=True, global_shape=(ni, nk)
                )
                for entry in res["stations"]:
                    self.assertNotIn(entry["name"], claims)
                    claims[entry["name"]] = entry
            self.assertEqual(
                [claims[s["name"]] for s in stations if s["name"] in claims],
                expected["stations"],
            )

    def test_local_station_claim_index_mode(self):
        ni, nk = 31, 21
        grid_cfg = GridConfig(
            shape=(ni, nk), type="cartesian",
            origin=(0.0, -200.0), spacing=(10.0, 10.0),
        )
        full = grid_mod.generate_cartesian(ni, nk, 10.0, 10.0, 0.0, -200.0)
        stations = _station_records(
            [5.0, 25.0, 30.0, 100.0], [3.0, 12.0, 10.0, 1.0],
            is_coord=0,
        )
        expected = locate_mod.resolve_stations(full, stations)
        part = make_partition((ni, nk), 4, _boundaries(),
                              process_grid=(2, 2))
        claims = {}
        for rank in range(4):
            ix, iz = part.coords(rank)
            gi0, gk0, lni, lnk = part.block(ix, iz)
            physical = (ix == 0, ix == part.npx - 1,
                        iz == 0, iz == part.npz - 1)
            lgd, _ = grid_mod.generate_local_grid(
                grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
            )
            res = locate_mod.resolve_stations(
                lgd, stations, local_claim=True, global_shape=(ni, nk)
            )
            for entry in res["stations"]:
                self.assertNotIn(entry["name"], claims)
                claims[entry["name"]] = entry
        self.assertEqual(
            [claims[s["name"]] for s in stations if s["name"] in claims],
            expected["stations"],
        )
        self.assertEqual(
            [s["name"] for s in stations if s["name"] not in claims],
            expected["skipped"],
        )

    def test_local_station_weights_independent_of_index_origin(self):
        ni, nk = 801, 21
        grid_cfg = GridConfig(
            shape=(ni, nk), type="cartesian",
            origin=(0.0, -200.0), spacing=(10.0, 10.0),
        )
        full = grid_mod.generate_cartesian(
            ni, nk, 10.0, 10.0, 0.0, -200.0
        )
        # Far from the global origin, with fractional offsets near 0.95.
        stations = [{
            "name": "far", "is_coord": 1,
            "x": 7009.5, "z": -90.5,
        }]
        expected = locate_mod.resolve_stations(full, stations)
        self.assertEqual(len(expected["stations"]), 1)
        part = make_partition(
            (ni, nk), 4, boundaries=None, process_grid=(4, 1)
        )
        claims = {}
        for rank in range(4):
            ix, iz = part.coords(rank)
            gi0, gk0, lni, lnk = part.block(ix, iz)
            physical = (ix == 0, ix == part.npx - 1, True, True)
            lgd, _ = grid_mod.generate_local_grid(
                grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
            )
            res = locate_mod.resolve_stations(
                lgd, stations, local_claim=True, global_shape=(ni, nk)
            )
            for entry in res["stations"]:
                self.assertNotIn(entry["name"], claims)
                claims[entry["name"]] = entry
        self.assertEqual([claims["far"]], expected["stations"])

    def test_local_source_claim_matches_serial(self):
        ni, nk = 31, 21
        grid_cfg = GridConfig(
            shape=(ni, nk), type="cartesian",
            origin=(0.0, -200.0), spacing=(10.0, 10.0),
        )
        full = grid_mod.generate_cartesian(ni, nk, 10.0, 10.0, 0.0, -200.0)
        points = [
            (150.0, -100.0), (155.0, -95.0), (245.0, -155.0),
            (205.0, -125.0), (10000.0, 0.0),
        ]
        src = _source_cfg(1, points)
        expected = {}
        for idx, rec in enumerate(src.sources):
            inside, si, sk, sxi, ski = locate_mod.coord_to_local_index(
                full, rec["x"], rec["z"]
            )
            if inside and 3 <= si <= 3 + ni - 1 and 3 <= sk <= 3 + nk - 1:
                expected[idx] = (si, sk, sxi, ski)
        part = make_partition((ni, nk), 4, _boundaries(),
                              process_grid=(2, 2))
        claims = {}
        for rank in range(4):
            ix, iz = part.coords(rank)
            gi0, gk0, lni, lnk = part.block(ix, iz)
            physical = (ix == 0, ix == part.npx - 1,
                        iz == 0, iz == part.npz - 1)
            lgd, _ = grid_mod.generate_local_grid(
                grid_cfg, gi0, lni, gk0, lnk, physical, (ni, nk)
            )
            for idx, si, sk, sxi, ski in source_mod.localize_sources_local(
                lgd, src
            ):
                self.assertNotIn(idx, claims)
                claims[idx] = (si, sk, sxi, ski)
        self.assertEqual(claims, expected)


if __name__ == "__main__":
    unittest.main()
