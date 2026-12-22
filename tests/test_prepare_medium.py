import os
import tempfile
import unittest

import torch

from cgfd2d import prepare_medium as pm


def read_grid_tokens(path):
    with open(path, "r") as f:
        toks = f.read().split()
    media_type = toks[0]
    nl = int(toks[1])
    ngz = [int(toks[2 + i]) for i in range(nl)]
    pos = 2 + nl
    nx = int(toks[pos])
    minx = float(toks[pos + 1])
    dx = float(toks[pos + 2])
    pos += 3
    ni = sum(ngz)
    ncol = len(pm.GRID_FIELDS[media_type])
    vals = torch.tensor(
        [float(v) for v in toks[pos:]], dtype=torch.float32
    ).reshape(ni, nx, ncol)
    return media_type, nl, ngz, ni, nx, minx, dx, vals


class TestPrepareMedium(unittest.TestCase):
    def test_layer_conversion_samples_interfaces_and_gradient(self):
        content = """elastic_isotropic
2
3
-100 100 1500 0 1 3000 0 1 2000 0 1
0 100 1500 0 1 3000 0 1 2000 0 1
100 100 1500 0 1 3000 0 1 2000 0 1
3
-100 -100 2000 0 1 3400 1 1 2000 0 1
0 -100 2000 0 1 3400 1 1 2000 0 1
100 -100 2000 0 1 3400 1 1 2000 0 1
"""
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "m.md2lay")
            out = os.path.join(td, "m.md2grd")
            with open(inp, "w") as f:
                f.write(content)
            info = pm.convert_layer_file(
                inp, out, samples_per_layer=3
            )
            mt, nl, ngz, ni, nx, minx, dx, rows = read_grid_tokens(out)
        self.assertEqual(mt, "elastic_isotropic")
        self.assertEqual(nl, 2)
        self.assertEqual(ngz, [3, 3])
        self.assertEqual((ni, nx), (6, 3))
        self.assertAlmostEqual(minx, -100.0, places=5)
        self.assertAlmostEqual(dx, 100.0, places=5)
        self.assertEqual(info["NI"], 6)
        # layer 0 elevations 100, 0, -100; layer 1 -100, -200, -300
        torch.testing.assert_close(
            rows[:, 0, 0], torch.tensor(
                [100.0, 0.0, -100.0, -100.0, -200.0, -300.0]
            )
        )
        # duplicate interface elevation exactly at the layer boundary
        self.assertTrue(
            torch.equal(rows[2, :, 0], rows[3, :, 0])
        )
        torch.testing.assert_close(
            rows[3, 0, 1:3], torch.tensor([2000.0, 3400.0])
        )
        # dz = 100 at the middle row of layer 1: vp = 3400 + 100
        torch.testing.assert_close(
            rows[4, 0, 1:3], torch.tensor([2000.0, 3500.0])
        )
        torch.testing.assert_close(
            rows[5, 0, 1:3], torch.tensor([2000.0, 3600.0])
        )

    def test_regular_grid_conversion_reorders_layout_and_fields(self):
        # layout fzx: shape (nfields=2, nz=3, nx=2); fields listed vp, rho
        fzx = torch.tensor([
            [[3000.0, 3100.0], [3200.0, 3300.0], [3400.0, 3500.0]],
            [[1500.0, 1600.0], [1700.0, 1800.0], [1900.0, 2000.0]],
        ], dtype=torch.float32)
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "m.bin")
            out = os.path.join(td, "m.md2grd")
            with open(inp, "wb") as f:
                f.write(
                    fzx.contiguous().view(torch.uint8).numpy().tobytes()
                )
            info = pm.convert_regular_grid(
                inp, out, media_type="acoustic_isotropic",
                nx=2, nz=3, x0=0.0, dx=10.0,
                z0=-300.0, dz=10.0, z_order="ascending",
                fields=["vp", "rho"], layout="fzx",
            )
            mt, nl, ngz, ni, nx, minx, dx, rows = read_grid_tokens(out)
        self.assertEqual(mt, "acoustic_isotropic")
        self.assertEqual(nl, 2)
        self.assertEqual(ngz, [2, 2])
        self.assertEqual((ni, nx), (4, 2))
        self.assertEqual(info["NI"], 4)
        # pair of rows per interval: -280/-290 then -290/-300
        torch.testing.assert_close(
            rows[:, 0, 0], torch.tensor([-280.0, -290.0, -290.0, -300.0])
        )
        # channel order becomes rho, vp
        torch.testing.assert_close(
            rows[0, :, 1], torch.tensor([1900.0, 2000.0])
        )
        torch.testing.assert_close(
            rows[0, :, 2], torch.tensor([3400.0, 3500.0])
        )
        torch.testing.assert_close(rows[1], rows[2])

    def test_unknown_layer_media_type(self):
        content = "bogus_type\n1\n2\n0 0 1 1\n0 1 1 1\n"
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "bad.md2lay")
            out = os.path.join(td, "bad.md2grd")
            with open(inp, "w") as f:
                f.write(content)
            with self.assertRaises(ValueError):
                pm.convert_layer_file(inp, out)

    def test_cli_layer_and_regular(self):
        layer_text = """acoustic_isotropic
1
2
0 0 1000 0 1 1500 0 1
100 0 1000 0 1 1500 0 1
"""
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "m.md2lay")
            out = os.path.join(td, "m.md2grd")
            with open(inp, "w") as f:
                f.write(layer_text)
            rc = pm.main([
                "layer", inp, out, "--samples-per-layer", "2"
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out))
            # regular CLI
            raw = torch.tensor(
                [[[1000.0, 1500.0], [1000.0, 1500.0]]] * 2,
                dtype=torch.float32,
            )
            bin_path = os.path.join(td, "m.bin")
            out2 = os.path.join(td, "r.md2grd")
            with open(bin_path, "wb") as f:
                f.write(raw.contiguous().view(torch.uint8).numpy().tobytes())
            rc = pm.main([
                "regular", bin_path, out2,
                "--media-type", "acoustic_isotropic",
                "--nx", "2", "--nz", "2",
                "--x0", "0", "--dx", "10",
                "--z0", "100", "--dz", "10",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out2))


if __name__ == "__main__":
    unittest.main()
