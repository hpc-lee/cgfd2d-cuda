"""Unit tests for Python boundary coefficient preparation."""

from __future__ import annotations

import unittest

import torch

from cgfd2d import _cuda as _core
from cgfd2d import fd as fd_mod
from cgfd2d import grid as grid_mod
from cgfd2d.boundary import prepare_boundary
from cgfd2d.config.models import BoundaryConfig, BoundarySideConfig
from cgfd2d.solver.inputs import SolverInputs


def _make_inputs_and_medium():
    gd = grid_mod.generate_cartesian(21, 16, 10.0, 10.0, 0.0, -150.0)
    fd = fd_mod.build_fd_tables()
    grid_mod.calc_metric(gd, fd.fdc_coef, fd.fdc_indx)
    inputs = SolverInputs.from_grid_and_fd(gd, fd)
    md = _core.build_medium(inputs, {
        "kind": 2, "visco_kind": 0, "nmaxwell": 0,
        "Qs_freq": 0.0, "refer_freq": 0.0, "min_freq": 0.0,
        "max_freq": 0.0, "input": "code", "equivalent_method": "loc",
    })
    return inputs, md


class TestBoundaryPreparation(unittest.TestCase):
    def test_pml_and_free_surface_coefficients(self):
        inputs, md = _make_inputs_and_medium()
        pml = BoundarySideConfig(
            type="cfspml", number_of_layers=3, alpha_max=3.14,
            beta_max=2.0, ref_vel=3000.0,
        )
        boundaries = BoundaryConfig(
            x_left=pml, x_right=pml, z_bottom=pml,
            z_top=BoundarySideConfig(type="free"),
        )
        data = prepare_boundary(
            boundaries.to_dict(), inputs, md, 0.001, parallel=None
        )
        for idim in range(2):
            for iside in range(2):
                p = data["pml"][idim][iside]
                if p["is_pml"] == 1:
                    for key in ("A", "B", "D"):
                        arr = p[key]
                        self.assertEqual(arr.dtype, torch.float32)
                        self.assertEqual(arr.shape, (4,))
                        self.assertTrue(bool(torch.isfinite(arr).all()))
        self.assertEqual(len(data["blk"]), 4)
        self.assertEqual(data["ablexp_Ex"].shape, (inputs.nx,))
        self.assertEqual(data["ablexp_Ez"].shape, (inputs.nz,))
        self.assertEqual(data["vecVx2Vz"].shape, (inputs.nx * 4,))
        self.assertGreater(float(data["vecVx2Vz"].abs().max()), 0.0)

    def test_ablexp_masks_are_bounded(self):
        inputs, md = _make_inputs_and_medium()
        ab = BoundarySideConfig(
            type="ablexp", number_of_layers=4, ref_vel=3000.0
        )
        boundaries = BoundaryConfig(
            x_left=ab, x_right=ab, z_bottom=ab, z_top=ab
        )
        data = prepare_boundary(
            boundaries.to_dict(), inputs, md, 0.001, parallel=None
        )
        self.assertEqual(data["ablexp_Ex"].shape, (inputs.nx,))
        self.assertEqual(data["ablexp_Ez"].shape, (inputs.nz,))
        for arr in (data["ablexp_Ex"], data["ablexp_Ez"]):
            self.assertTrue(bool(torch.isfinite(arr).all()))
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 1.0)
        self.assertTrue(all(b["enable"] == 1 for b in data["blk"]))


if __name__ == "__main__":
    unittest.main()
