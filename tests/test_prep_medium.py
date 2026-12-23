import os
import tempfile
import unittest

import torch

from preprocess.prep_medium import media_io as prep_media
from cgfd2d.io import media as media_io


class TestPrepMediumIO(unittest.TestCase):
    def test_write_layer_file_roundtrip_c_format(self):
        x = torch.linspace(-100.0, 300.0, 3)
        itf = {"xloc": x, "elevation": torch.tensor([0.0, -10.0, 0.0])}
        for name, base in (("rho", 1500.0), ("vp", 3000.0), ("vs", 2000.0)):
            itf[name] = torch.full((3,), base)
            itf[name + "_grad"] = torch.full((3,), 0.5)
            itf[name + "_pow"] = torch.ones(3)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2lay")
            prep_media.write_layer_file(path, "elastic_isotropic", [itf])
            with open(path) as f:
                tokens = f.read().split()
            self.assertEqual(tokens[0], "elastic_isotropic")
            self.assertEqual(int(tokens[1]), 1)
            self.assertEqual(int(tokens[2]), 3)
            self.assertEqual(len(tokens), 3 + 3 * (2 + 3 * 3))
            read = media_io.read_layer_media_file(path)
        self.assertEqual(read["media_type"], "elastic_isotropic")
        self.assertEqual(read["NI"], 1)
        for key in ("xloc", "elevation", "rho", "vp", "vs"):
            torch.testing.assert_close(read["interfaces"][0][key], itf[key])
        torch.testing.assert_close(
            read["interfaces"][0]["vp_grad"], itf["vp_grad"])

    def test_write_grid_file_roundtrip_c_format(self):
        ngz = [2, 2]
        nx = 3
        elevation = torch.tensor([
            [10.0, 10.0, 10.0],
            [0.0, 5.0, 0.0],
            [0.0, 5.0, 0.0],
            [-10.0, -5.0, -10.0],
        ])
        props = {
            "rho": torch.full((4, nx), 1500.0),
            "vp": torch.arange(4 * nx, dtype=torch.float32).reshape(4, nx),
            "vs": torch.full((4, nx), 2000.0),
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.md2grd")
            prep_media.write_grid_file(
                path, "elastic_isotropic", ngz, nx, -30.0, 10.0,
                elevation, props)
            with open(path) as f:
                tokens = f.read().split()
            self.assertEqual(tokens[0], "elastic_isotropic")
            self.assertEqual(int(tokens[1]), 2)
            self.assertEqual([int(tokens[2]), int(tokens[3])], ngz)
            self.assertEqual(tokens[4:7], ["3", "-30", "10"])
            read = media_io.read_grid_media_file(
                path, -30.0, -10.0, -30.0, -10.0)
        expected = {"elevation": elevation, **props}
        for key in ("elevation", "rho", "vp", "vs"):
            torch.testing.assert_close(read["fields"][key], expected[key])

    def test_generator_builders_produce_valid_models(self):
        from importlib import import_module

        layer_specs = [
            ("gen_1cmp_lay", "one_component"),
            ("gen_aciso_lay", "acoustic_isotropic"),
            ("gen_eliso_lay", "elastic_isotropic"),
            ("gen_elvti_prem_lay", "elastic_vti_prem"),
            ("gen_elvti_lay", "elastic_vti_thomsen"),
            ("gen_elvti_cij_lay", "elastic_vti_cij"),
            ("gen_eltti_lay", "elastic_tti_thomsen"),
            ("gen_eltti_bond_lay", "elastic_tti_bond"),
            ("gen_elaniso_lay", "elastic_aniso_cij"),
        ]
        grid_specs = [
            ("gen_1cmp_grid", "one_component"),
            ("gen_aciso_grid", "acoustic_isotropic"),
            ("gen_eliso_grid", "elastic_isotropic"),
            ("gen_elvti_prem_grid", "elastic_vti_prem"),
            ("gen_elvti_grid", "elastic_vti_thomsen"),
            ("gen_elvti_cij_grid", "elastic_vti_cij"),
            ("gen_eltti_grid", "elastic_tti_thomsen"),
            ("gen_eltti_bond_grid", "elastic_tti_bond"),
            ("gen_elaniso_grid", "elastic_aniso_cij"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for mod_name, media_type in layer_specs:
                mod = import_module(f"preprocess.prep_medium.{mod_name}")
                interfaces = mod.build_interfaces()
                self.assertEqual(len(interfaces), 4)
                path = os.path.join(td, media_type + ".md2lay")
                prep_media.write_layer_file(path, media_type, interfaces)
                read = media_io.read_layer_media_file(path)
                self.assertEqual(read["media_type"], media_type)
                self.assertEqual(read["NI"], 4)
                for field in media_io.MEDIA_FIELDS[media_type]:
                    self.assertIn(field, read["interfaces"][0])
                    self.assertIn(field + "_grad", read["interfaces"][0])
                    self.assertIn(field + "_pow", read["interfaces"][0])
            for mod_name, media_type in grid_specs:
                mod = import_module(f"preprocess.prep_medium.{mod_name}")
                ngz, nx, x0, dx, elevation, props = mod.build_grid_model()
                path = os.path.join(td, media_type + ".md2grd")
                prep_media.write_grid_file(
                    path, media_type, ngz, nx, x0, dx, elevation, props)
                xmax = x0 + (nx - 1) * dx
                read = media_io.read_grid_media_file(
                    path, x0, xmax, x0, xmax)
                self.assertEqual(int(read["media_type_code"]),
                                 media_io.MEDIA_TYPE_CODES[media_type])
                self.assertEqual(read["NL"], len(ngz))
                self.assertEqual(read["NGz"], list(ngz))
                self.assertEqual(read["NX"], nx)
                shape = (sum(ngz), nx)
                self.assertEqual(read["fields"]["elevation"].shape, shape)
                for field in media_io.MEDIA_FIELDS[media_type]:
                    self.assertEqual(read["fields"][field].shape, shape)


if __name__ == "__main__":
    unittest.main()
