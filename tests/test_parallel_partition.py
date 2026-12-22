import os
import unittest
from unittest import mock

from cgfd2d.config.models import (
    BoundaryConfig,
    BoundarySideConfig,
)
from cgfd2d.parallel import (
    NGHOSTS,
    AxisPartition,
    make_partition,
    mpi_launched,
    pml_layers_from_boundaries,
)


def _pml_boundaries(x=(20, 20), z=(20, 0), x_type="cfspml",
                    z_top_type="free"):
    return BoundaryConfig(
        x_left=BoundarySideConfig(
            type=x_type, number_of_layers=x[0],
            alpha_max=3.14, beta_max=2.0, ref_vel=5000.0,
        ),
        x_right=BoundarySideConfig(
            type=x_type, number_of_layers=x[1],
            alpha_max=3.14, beta_max=2.0, ref_vel=5000.0,
        ),
        z_bottom=BoundarySideConfig(
            type=x_type, number_of_layers=z[0],
            alpha_max=3.14, beta_max=2.0, ref_vel=5000.0,
        ),
        z_top=BoundarySideConfig(type=z_top_type),
    )


class TestAxisPartition(unittest.TestCase):
    def test_remainder_to_lower_processes(self):
        part = make_partition(
            (26, 26), 4, boundaries=None, process_grid=(4, 1)
        )
        self.assertEqual(part.x.sizes, (7, 7, 6, 6))
        self.assertEqual(part.x.starts, (0, 7, 14, 20))
        self.assertEqual(part.z.sizes, (26,))
        self.assertEqual(part.z.starts, (0,))

    def test_pml_layers_added_then_subtracted(self):
        boundaries = _pml_boundaries(x=(2, 3), z=(0, 0), x_type="cfspml")
        pml = pml_layers_from_boundaries(boundaries)
        self.assertEqual(pml, ((2, 3), (0, 0)))
        part = make_partition(
            (17, 24), 2, boundaries=boundaries, process_grid=(2, 1)
        )
        # x: effective=17+2+3=22, avg=11, rem=0
        # rank0=11-2=9, rank1=11-3=8 -> total 17
        self.assertEqual(part.x.sizes, (9, 8))
        self.assertEqual(part.x.starts, (0, 9))
        # z: effective=24, avg=12 each
        self.assertEqual(part.z.sizes, (24,))
        self.assertEqual(part.z.starts, (0,))

    def test_coverage_and_no_overlap(self):
        boundaries = _pml_boundaries(x=(20, 20), z=(20, 0))
        grids = {1: (1, 1), 2: (2, 1), 4: (2, 2),
                 8: (4, 2), 16: (4, 4)}
        for nprocs, grid in grids.items():
            part = make_partition(
                (801, 401), nprocs, boundaries=boundaries,
                process_grid=grid,
            )
            for axis in (part.x, part.z):
                covered = []
                for start, size in zip(axis.starts, axis.sizes):
                    self.assertGreaterEqual(size, 2 * NGHOSTS)
                    covered.extend(range(start, start + size))
                self.assertEqual(covered, list(range(axis.total)))
                self.assertEqual(len(covered), len(set(covered)))
            for iz in range(part.npz):
                for ix in range(part.npx):
                    rank = part.rank(ix, iz)
                    ix1, iz1 = part.coords(rank)
                    self.assertEqual((ix1, iz1), (ix, iz))
                    gi0, gk0, ni, nk = part.block(ix, iz)
                    self.assertGreaterEqual(ni, 6)
                    self.assertGreaterEqual(nk, 6)
                    self.assertEqual(part.owner(gi0, gk0), rank)
                    self.assertEqual(part.owner(gi0 + ni - 1, gk0 + nk - 1),
                                     rank)

    def test_b01_manual_process_grids_and_sizes(self):
        boundaries = _pml_boundaries(x=(20, 20), z=(20, 0))
        expected_grids = {1: (1, 1), 2: (2, 1), 4: (2, 2),
                          8: (4, 2), 16: (4, 4)}
        for nprocs, grid in expected_grids.items():
            part = make_partition(
                (801, 401), nprocs, boundaries=boundaries,
                process_grid=grid,
            )
            self.assertEqual((part.npx, part.npz), grid)
            # z axis: effective 401 + 20 = 421; verify low process PML trim.
            total_x = sum(part.x.sizes)
            total_z = sum(part.z.sizes)
            self.assertEqual((total_x, total_z), (801, 401))

    def test_neighbors(self):
        part = make_partition(
            (12, 12), 4, boundaries=None, process_grid=(2, 2)
        )
        self.assertEqual(
            part.neighbors(0, 0),
            {"x_low": None, "x_high": 2, "z_low": None, "z_high": 1},
        )
        self.assertEqual(
            part.neighbors(1, 0),
            {"x_low": 0, "x_high": None, "z_low": None, "z_high": 3},
        )
        self.assertEqual(
            part.neighbors(0, 1),
            {"x_low": None, "x_high": 3, "z_low": 0, "z_high": None},
        )
        self.assertEqual(
            part.neighbors(1, 1),
            {"x_low": 1, "x_high": None, "z_low": 2, "z_high": None},
        )

    def test_constraints_raise(self):
        with self.assertRaises(ValueError):
            make_partition((20, 20), 4, boundaries=None, process_grid=(4, 1))
        boundaries = _pml_boundaries(x=(5, 5), z=(0, 0))
        with self.assertRaises(ValueError):
            make_partition((5, 20), 1, boundaries=boundaries,
                           process_grid=(1, 1))
        with self.assertRaises(ValueError):
            make_partition((20, 20), 4, boundaries=None)
        with self.assertRaises(ValueError):
            make_partition((20, 20), 4, boundaries=None,
                           process_grid=(3, 1))

    def test_non_pml_layers_not_used_for_load_balance(self):
        boundaries = BoundaryConfig(
            x_left=BoundarySideConfig(type="ablexp", number_of_layers=5,
                                      ref_vel=3000.0),
            x_right=BoundarySideConfig(type="ablexp", number_of_layers=5,
                                       ref_vel=3000.0),
            z_bottom=BoundarySideConfig(type="none"),
            z_top=BoundarySideConfig(type="free"),
        )
        self.assertEqual(
            pml_layers_from_boundaries(boundaries), ((0, 0), (0, 0))
        )
        part = make_partition(
            (26, 26), 2, boundaries=boundaries, process_grid=(2, 1)
        )
        self.assertEqual(part.x.sizes, (13, 13))


class TestMPILaunchDetection(unittest.TestCase):
    def test_only_real_launcher_variables_enable_mpi(self):
        with mock.patch.dict(os.environ, {"SLURM_NTASKS": "4"}, clear=True):
            self.assertFalse(mpi_launched())
        for key in (
            "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK",
            "MV2_COMM_WORLD_SIZE",
        ):
            with mock.patch.dict(os.environ, {key: "2"}, clear=True):
                self.assertTrue(mpi_launched(), key)


if __name__ == "__main__":
    unittest.main()
