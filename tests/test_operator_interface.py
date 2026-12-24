"""Unit tests for the low-level time-stepping operators."""

from __future__ import annotations

import unittest

import torch

from cgfd2d import _cuda as _core
from cgfd2d import fd as fd_mod
from cgfd2d import grid as grid_mod
from cgfd2d import locate as locate_mod
from cgfd2d import source as source_mod
from cgfd2d.numeric import f32
from cgfd2d.config.models import (
    BoundaryConfig,
    BoundarySideConfig,
    SourceConfig,
)
from cgfd2d.solver.inputs import SolverInputs
from cgfd2d.boundary import prepare_boundary
from cgfd2d.solver.contract import (
    validate_chunk,
    validate_halo_plan,
    validate_metadata,
)
from cgfd2d.solver.runner import run_time_step
from cgfd2d.solver.device import allocate_device_buffers
from cgfd2d.solver.state import WaveLevels


def _make_simulation(steps=2, chunk_steps=2, outputs=False,
                     pml=True):
    gd = grid_mod.generate_cartesian(21, 16, 10.0, 10.0, 0.0, -150.0)
    fd = fd_mod.build_fd_tables()
    grid_mod.calc_metric(gd, fd.fdc_coef, fd.fdc_indx)
    inputs = SolverInputs.from_grid_and_fd(gd, fd)
    md = _core.build_medium(inputs, {
        "kind": 2, "visco_kind": 0, "nmaxwell": 0,
        "Qs_freq": 0.0, "refer_freq": 0.0, "min_freq": 0.0,
        "max_freq": 0.0, "input": "code", "equivalent_method": "loc",
    })
    rec = {
        "x": 100.0, "z": -75.0, "tstart": 0.0,
        "wavelet_name": "ricker", "coefs": [10.0, 0.02] + [0.0] * 8,
        "fx": 0.0, "fz": 0.0, "mxx": 1e8, "mzz": 1e8, "mxz": 0.0,
        "f1": torch.zeros(0), "f3": torch.zeros(0),
        "m11": torch.zeros(0), "m33": torch.zeros(0),
        "m13": torch.zeros(0),
    }
    src_cfg = SourceConfig(
        evtnm="evt", in_num_source=1, stf_given=0, stf_length=0.08,
        stf_dt=0.0, stf_nt=1, cmp_type=2, is_coord=1,
        sources=[rec],
    )
    inputs.source = source_mod.build_source_data(
        gd, src_cfg, 0.0, 0.001, fd.rk_rhs_time
    ).to_dict()
    none = BoundarySideConfig(type="none")
    if pml:
        layer = BoundarySideConfig(
            type="cfspml", number_of_layers=3, alpha_max=3.14,
            beta_max=2.0, ref_vel=3000.0,
        )
        boundaries = BoundaryConfig(
            x_left=layer, x_right=layer, z_bottom=layer, z_top=none
        )
    else:
        boundaries = BoundaryConfig(
            x_left=none, x_right=none, z_bottom=none, z_top=none
        )
    stations = []
    lines = []
    snapshots = []
    if outputs:
        stations = locate_mod.resolve_stations(gd, [{
            "name": "s1", "is_coord": 1,
            "x": 110.0, "z": -70.0,
        }])["stations"]
        lines = [{
            "name": "line1", "start_i": 5, "start_k": 8,
            "inc_i": 2, "inc_k": 0, "count": 4,
        }]
        snapshots = [{
            "name": "snap1", "start_i": 2, "start_k": 2,
            "count_i": 10, "count_k": 8, "inc_i": 1, "inc_k": 1,
            "time_start": 1, "time_incre": 2,
            "save_velocity": 1, "save_stress": 1, "save_strain": 1,
        }]
    boundary_params = boundaries.to_dict()
    boundary_data = prepare_boundary(
        boundary_params, inputs, md, 0.001, parallel=None
    )
    params = {
        "dt": 0.001, "steps": steps, "t0": 0.0,
        "boundary": boundary_params,
        "boundary_data": boundary_data,
        "stations": stations, "lines": lines, "snapshots": snapshots,
        "chunk_steps": chunk_steps,
    }
    md.rho_to_slow()
    buffers = allocate_device_buffers(inputs, md, params)
    sim = _core.Simulation(inputs, md, params, buffers)
    levels = WaveLevels.from_buffers(
        buffers, boundary_data, boundary_params, 5, gd.nz, gd.nx
    )
    sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)
    return sim, fd, levels


class TestOperatorInterface(unittest.TestCase):
    def test_onestage_and_rk_combine_three_stage_kinds(self):
        sim, fd, levels = _make_simulation()
        dt = 0.001
        n = levels.wave_numel
        for istage in range(fd.num_rk_stages):
            sim.onestage(0, istage)
            rhs = levels.rhs[:n].clone()
            pre = levels.pre[:n].clone()
            tmp_before = levels.tmp[:n].clone()
            end_before = levels.end[:n].clone()
            self.assertGreater(float(rhs.abs().max()), 0.0)
            if istage == 0:
                coef_a = f32(float(fd.rk_a[istage]) * dt)
                coef_b = f32(float(fd.rk_b[istage]) * dt)
                levels.rk_combine(coef_a, coef_b, 0)
                self.assertTrue(torch.allclose(
                    levels.tmp[:n], pre + coef_a * rhs,
                    rtol=1e-5, atol=0.0))
                self.assertTrue(torch.allclose(
                    levels.end[:n], pre + coef_b * rhs,
                    rtol=1e-5, atol=0.0))
            elif istage < fd.num_rk_stages - 1:
                coef_a = f32(float(fd.rk_a[istage]) * dt)
                coef_b = f32(float(fd.rk_b[istage]) * dt)
                levels.rk_combine(coef_a, coef_b, 1)
                self.assertTrue(torch.allclose(
                    levels.tmp[:n], pre + coef_a * rhs,
                    rtol=1e-5, atol=0.0))
                self.assertTrue(torch.allclose(
                    levels.end[:n], end_before + coef_b * rhs,
                    rtol=1e-5, atol=0.0))
            else:
                coef_b = f32(float(fd.rk_b[istage]) * dt)
                levels.rk_combine(0.0, coef_b, 2)
                self.assertTrue(torch.equal(levels.tmp[:n], tmp_before))
                self.assertTrue(torch.allclose(
                    levels.end[:n], end_before + coef_b * rhs,
                    rtol=1e-5, atol=0.0))

    def test_python_stepped_chunk_sequence(self):
        steps, chunk_steps = 7, 3
        sim, fd, levels = _make_simulation(
            steps=steps, chunk_steps=chunk_steps, outputs=True
        )
        dt = f32(0.001)
        for start in range(0, steps, chunk_steps):
            n = min(chunk_steps, steps - start)
            for it in range(start, start + n):
                run_time_step(sim, fd, dt, it, levels)
            chunk = sim.finish_chunk()
            self.assertEqual(chunk["start_step"], start)
            self.assertEqual(chunk["nsteps"], n)

    def test_interface_contract_metadata_chunk_and_halo_plan(self):
        sim, fd, levels = _make_simulation(
            steps=2, chunk_steps=2, outputs=True
        )
        meta = sim.metadata()
        validate_metadata(meta)
        validate_halo_plan(sim.halo_plan())
        dt = f32(0.001)
        for it in range(2):
            run_time_step(sim, fd, dt, it, levels)
        validate_chunk(sim.finish_chunk(), meta)

    def test_rotate_levels_swaps_pre_and_end(self):
        sim, fd, levels = _make_simulation()
        n = levels.wave_numel
        sim.onestage(0, 0)
        levels.rk_combine(0.5 * 0.001, 1.0 * 0.001, 0)
        pre = levels.pre[:n].clone()
        end = levels.end[:n].clone()
        self.assertFalse(torch.equal(pre, end))
        levels.rotate_levels()
        self.assertTrue(torch.equal(levels.pre[:n], end))
        self.assertTrue(torch.equal(levels.end[:n], pre))
        sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)

    def test_operator_index_validation(self):
        sim, _, levels = _make_simulation()
        with self.assertRaises(RuntimeError):
            sim.onestage(2, 0)
        with self.assertRaises(RuntimeError):
            sim.onestage(0, 4)
        with self.assertRaises(RuntimeError):
            levels.rk_combine(0.0, 0.0, 3)


if __name__ == "__main__":
    unittest.main()
