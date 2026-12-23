import os
import tempfile
import unittest

import torch

from cgfd2d.io import netcdf as io_netcdf
from preprocess.prep_grid import gen_grid


class TestPrepGrid(unittest.TestCase):
    def test_interpolate_between_boundaries(self):
        x = torch.tensor([0.0, 10.0, 20.0])
        top_z = torch.tensor([0.0, 5.0, 0.0])
        bot_z = torch.tensor([-100.0, -100.0, -100.0])
        gx, gz = gen_grid.interpolate_grid(x, top_z, x, bot_z, 5)
        self.assertEqual(gx.shape, (5, 3))
        self.assertEqual(gz.shape, (5, 3))
        torch.testing.assert_close(gz[0], bot_z)
        torch.testing.assert_close(gz[-1], top_z)
        torch.testing.assert_close(gz[2], (top_z + bot_z) / 2.0)
        torch.testing.assert_close(gx[:, 1], torch.full((5,), 10.0))

    def test_curved_columns_and_validation(self):
        top_x = torch.tensor([0.0, 10.0, 20.0])
        bot_x = torch.tensor([-5.0, 5.0, 15.0])
        top_z = torch.tensor([0.0, 10.0, 0.0])
        bot_z = torch.full((3,), -50.0)
        gx, gz = gen_grid.interpolate_grid(top_x, top_z, bot_x, bot_z, 3)
        torch.testing.assert_close(gx[0], bot_x)
        torch.testing.assert_close(gx[-1], top_x)
        torch.testing.assert_close(gx[1], (top_x + bot_x) / 2.0)
        with self.assertRaises(ValueError):
            gen_grid.interpolate_grid(
                top_x, bot_z, bot_x, top_z, 3)

    def test_main_writes_importable_coord_nc(self):
        nx = gen_grid.NX
        nz = gen_grid.NZ
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "grid")
            rc = gen_grid.main(["--output-dir", out])
            self.assertEqual(rc, 0)
            x, z = io_netcdf.read_coord_file(out)
        self.assertEqual(x.shape, (nz, nx))
        self.assertEqual(z.shape, (nz, nx))
        # Top row follows the Gaussian mountain; bottom row is flat.
        tx, tz, bx, bz = gen_grid.default_boundaries()
        torch.testing.assert_close(z[-1], gen_grid.top_surface(tx))
        torch.testing.assert_close(z[0], torch.full((nx,), gen_grid.BOTTOM_Z))
        self.assertGreater(float(tz.max()), float(tz[0]))

if __name__ == "__main__":
    unittest.main()
