"""CPU-only tests for FP16 low-memory scaling and interface validation."""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import torch

from cgfd2d import fd as fd_mod
from cgfd2d.numeric import f32
from cgfd2d.source import _ricker_deriv
from cgfd2d.solver import interface
from cgfd2d.solver.runner import (
    _source_impulse_from_config,
    _source_peak_step,
)
from cgfd2d.solver.scaling import (
    quantize_half_cpu,
    scale_from_estimate,
    scale_from_max,
)


class FakeTensor:
    """CPU stand-in exposing only the attributes simulation_setup checks."""

    def __init__(self, dtype=torch.float32, numel=0, addr=0x1000):
        self.dtype = dtype
        self.is_cuda = True
        self._numel = int(numel)
        self._addr = int(addr)

    def is_contiguous(self):
        return True

    def numel(self):
        return self._numel

    def data_ptr(self):
        return self._addr

    def item(self):
        return 0


class TestFP16ScalingCPU(unittest.TestCase):
    def test_scale_from_max_power_of_two_and_range(self):
        for peak in (1.0, 1.5, 2.0 ** 14, 3.0, 1e-6, 1e9, 12345.0):
            scale = scale_from_max(peak)
            mant, exp = math.frexp(scale)
            self.assertAlmostEqual(mant, 0.5, places=12)
            ratio = peak / scale
            self.assertGreater(ratio, 2.0 ** 13 - 1e-9)
            self.assertLessEqual(ratio, 2.0 ** 14 + 1e-6)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            self.assertEqual(scale_from_max(bad), 1.0)

    def test_quantize_half_roundtrip_error(self):
        peak = 3.7e5
        scale = scale_from_max(peak)
        vals = torch.linspace(0.25, 1.0, 2048, dtype=torch.float32) * peak
        quant = quantize_half_cpu(vals, scale)
        self.assertEqual(quant.dtype, torch.float16)
        restored = quant.to(torch.float32) * scale
        rel = (restored - vals).abs() / vals.abs()
        self.assertLessEqual(float(rel.max()), 2.0 ** -11 + 1e-7)

    def test_scale_from_estimate_target_window(self):
        for est in (1.0, 2.0, 3.0, 100.0, 12345.0, 1e8):
            scale = scale_from_estimate(est, 8)
            mant, _ = math.frexp(scale)
            self.assertAlmostEqual(mant, 0.5, places=12)
            ratio = est / scale
            self.assertGreater(ratio, 2.0 ** 7 - 1e-9)
            self.assertLessEqual(ratio, 2.0 ** 8 + 1e-6)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            self.assertEqual(scale_from_estimate(bad, 8), 1.0)

    def test_source_impulse_from_config_uses_max_per_source(self):
        zeros = torch.zeros(2, dtype=torch.float32)
        src_a = {
            "f1": torch.tensor([1.0, -2.0]), "f3": zeros,
            "m11": torch.tensor([2.0, -2.0]), "m33": zeros,
            "m13": zeros,
        }
        src_b = {
            "f1": torch.tensor([4.0, 0.0]), "f3": zeros,
            "m11": torch.tensor([1.0, 1.0]), "m33": zeros,
            "m13": zeros,
        }
        cfg = SimpleNamespace(stf_given=1, stf_dt=0.5,
                              sources=[src_a, src_b])
        force_imp, moment_imp = _source_impulse_from_config(cfg, 0.002)
        self.assertAlmostEqual(force_imp, 4.0 * 0.5, places=7)
        self.assertAlmostEqual(moment_imp, 4.0 * 0.5, places=7)

    def test_source_peak_step_for_delayed_b03_wavelet(self):
        dt = float(f32(0.0020000000949949026))
        max_nt = 600
        max_stage = 4
        profile = torch.tensor(
            [
                _ricker_deriv(float(f32(i * dt)), 5.0, 0.3) * 1.0e10
                for i in range(max_nt)
            ],
            dtype=torch.float32,
        )
        mxx = profile.view(1, max_nt, 1).expand(1, max_nt, max_stage).reshape(-1)
        src = {
            "total_number": 1,
            "max_nt": max_nt,
            "max_stage": max_stage,
            "max_ext": 1,
            "it_begin": torch.tensor([0], dtype=torch.int32),
            "Fx": torch.zeros_like(mxx),
            "Fz": torch.zeros_like(mxx),
            "Mxx": mxx,
            "Mzz": mxx,
            "Mxz": torch.zeros_like(mxx),
        }
        inputs = SimpleNamespace(source=src)
        self.assertEqual(_source_peak_step(inputs), 133)

    def _lowmem_setup(self):
        ni, nk = 11, 9
        nx, nz = 17, 15
        ncmp = 5
        siz_icmp = nx * nz
        core_len = ncmp * siz_icmp
        pml = [[
            {"is_pml": 0, "num_layers": 0, "ni1": 0, "ni2": 0,
             "nk1": 0, "nk2": 0}
            for _ in range(2)
        ] for _ in range(2)]
        pml[0][0] = {"is_pml": 1, "num_layers": 3,
                     "ni1": 0, "ni2": 5, "nk1": 0, "nk2": 14}
        aux_len = ncmp * 6 * 15
        fd = fd_mod.build_fd_tables()
        inputs = SimpleNamespace(
            ni=ni, nk=nk, nx=nx, nz=nz,
            ni1=3, ni2=13, nk1=3, nk2=11,
            fdx_nghosts=3, fdz_nghosts=3,
            global_ni=ni, global_nk=nk, gi0=0, gk0=0,
            mpi_rank=0, mpi_size=1, mpi_launched=False,
            neigh_x_low=-1, neigh_x_high=-1,
            neigh_z_low=-1, neigh_z_high=-1,
            fd=fd,
            source={
                "total_number": 0, "max_nt": 0, "max_stage": 0,
                "max_ext": 0, "force_actived": 0, "moment_actived": 0,
            },
        )
        md = SimpleNamespace(
            kind=2,
            component_names=lambda: ["rho", "lambda", "mu"],
        )
        params = {
            "dt": 0.001, "t0": 0.0, "steps": 2, "chunk_steps": 2,
            "fused_rk": True, "lowmem_fp16": True,
            "boundary": {
                "x_left": {"pml": 1, "ablexp": 0, "free_surf": 0},
                "x_right": {"pml": 0, "ablexp": 0, "free_surf": 0},
                "z_bottom": {"pml": 0, "ablexp": 0, "free_surf": 0},
                "z_top": {"pml": 0, "ablexp": 0, "free_surf": 0},
            },
            "boundary_data": {"pml": pml},
            "stations": [], "lines": [], "snapshots": [],
        }
        F = FakeTensor
        buffers = {
            "wave": F(torch.float16, 4 * core_len),
            "pml_aux": F(torch.float32, 4 * aux_len),
            "scales": F(torch.float32, 20),
            "source_mask": F(torch.uint8, siz_icmp),
            "source_combine_index": F(torch.int32, 0),
            "source_it_begin": F(torch.int32, 0),
            "source_it_end": F(torch.int32, 0),
            "source_ext_num": F(torch.int32, 0),
            "source_ext_indx": F(torch.int32, 0),
            "source_ext_coef": F(torch.float32, 0),
            "sample_index": F(torch.int32, 0),
            "sample_weights": F(torch.float32, 0),
            "sample_accum": F(torch.float32, 0),
            "boundary_pml_0_0_A": F(torch.float32, 4),
            "boundary_pml_0_0_B": F(torch.float32, 4),
            "boundary_pml_0_0_D": F(torch.float32, 4),
            "fd_fdx_indx": F(torch.int32, 80),
            "fd_fdx_shift": F(torch.int64, 80),
            "fd_fdz_indx": F(torch.int32, 320),
            "fd_fdz_shift": F(torch.int64, 320),
            "fd_fdz_len": F(torch.int32, 64),
        }
        for key in ("Fx", "Fz", "Mxx", "Mzz", "Mxz"):
            buffers[f"source_{key}"] = F(torch.float32, 0)
        for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
            buffers[f"metric_{name}"] = F(torch.float16, siz_icmp)
        for name in ("rho", "lambda", "mu"):
            buffers[f"medium_{name}"] = F(torch.float16, siz_icmp)
        return inputs, md, params, buffers

    def test_interface_validates_lowmem_lengths_and_dtypes(self):
        inputs, md, params, buffers = self._lowmem_setup()
        vi, _, ptrs, _ = interface.simulation_setup(
            inputs, md, params, buffers
        )
        self.assertEqual(vi[35], 1)
        self.assertEqual(len(ptrs), 57)

        bad = dict(buffers)
        bad["wave"] = FakeTensor(torch.float32, 4 * 5 * 17 * 15)
        with self.assertRaisesRegex(RuntimeError, "dtype"):
            interface.simulation_setup(inputs, md, params, bad)

        bad = dict(buffers)
        bad["scales"] = FakeTensor(torch.float32, 19)
        with self.assertRaisesRegex(RuntimeError, "scales"):
            interface.simulation_setup(inputs, md, params, bad)

        bad = dict(buffers)
        bad["pml_aux"] = FakeTensor(torch.float32, 4 * 5 * 6 * 15 - 1)
        with self.assertRaisesRegex(RuntimeError, "pml_aux"):
            interface.simulation_setup(inputs, md, params, bad)

        bad = dict(buffers)
        bad["metric_xi_x"] = FakeTensor(torch.float32, 17 * 15)
        with self.assertRaisesRegex(RuntimeError, "dtype"):
            interface.simulation_setup(inputs, md, params, bad)


if __name__ == "__main__":
    unittest.main()
