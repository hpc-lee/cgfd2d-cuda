"""CPU PyTorch medium construction and medium-container operations.

Every medium-preparation step (``code``, ``import``, and ``grid``
``loc``/``har``/``ari``) is implemented in Python + CPU torch here.  The
result is a CPU torch-backed :class:`Medium` whose final components are
uploaded once to the GPU by :mod:`cgfd2d.solver.device`.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from .numeric import f32
from . import medium_grid
from . import medium_layer


def _medium_component_names(kind: int) -> List[str]:
    if kind == 1:
        return ["rho", "kappa"]
    if kind == 2:
        return ["rho", "lambda", "mu"]
    if kind == 3:
        return ["rho", "c11", "c13", "c33", "c55"]
    if kind == 4:
        return ["rho", "c11", "c13", "c15", "c33", "c35", "c55"]
    if kind == 5:
        raise RuntimeError(
            "viscoelastic media are not supported by the CUDA solver: "
            "no viscoelastic kernels are implemented")
    raise RuntimeError("unsupported medium kind")


def _f32(value: float) -> float:
    return f32(value)


class Medium:
    """CPU torch medium container with the former C++ Medium API."""

    def __init__(self, kind: int, ni: int, nk: int, nx: int, nz: int,
                 components: Dict[str, torch.Tensor]):
        self._kind = int(kind)
        self.ni = int(ni)
        self.nk = int(nk)
        self.nx = int(nx)
        self.nz = int(nz)
        self.siz_iz = self.nx
        self.siz_icmp = self.nx * self.nz
        self.components: Dict[str, torch.Tensor] = {}
        for name in _medium_component_names(self._kind):
            if name not in components:
                raise RuntimeError("missing medium component: " + name)
            t = components[name].detach().to(
                device=torch.device("cpu"), dtype=torch.float32
            )
            if t.shape != (self.nz, self.nx):
                t = t.reshape(self.nz, self.nx)
            self.components[name] = t.contiguous()
        self.rho_is_slow = False

    @property
    def kind(self) -> int:
        return self._kind

    def component_names(self) -> List[str]:
        return _medium_component_names(self._kind)

    def has_component(self, name: str) -> bool:
        return name in self.components

    def raw_component(self, name: str) -> torch.Tensor:
        if name not in self.components:
            raise RuntimeError("unknown medium component: " + name)
        return self.components[name]

    def row_component(self, name: str, k: int, i1: int, i2: int) -> torch.Tensor:
        if name not in self.components:
            raise RuntimeError("unknown medium component: " + name)
        if k < 0 or k >= self.nz or i1 < 0 or i2 > self.nx or i2 < i1:
            raise RuntimeError("medium row slice out of range")
        return self.components[name][k, i1:i2].contiguous().clone()

    def export_component(self, name: str) -> torch.Tensor:
        if name not in self.components:
            raise RuntimeError("unknown medium component: " + name)
        # Physical interior [3:nx-3, 3:nz-3], output shape (nk, ni).
        return self.components[name][3:self.nz - 3, 3:self.nx - 3].contiguous()

    def export(self) -> Dict[str, torch.Tensor]:
        return {name: self.export_component(name)
                for name in self.component_names()}

    def export_rho(self) -> torch.Tensor:
        return self.export_component("rho")

    def export_lambda(self) -> torch.Tensor:
        return self.export_component("lambda")

    def export_mu(self) -> torch.Tensor:
        return self.export_component("mu")

    def export_kappa(self) -> torch.Tensor:
        return self.export_component("kappa")

    def rho_to_slow(self) -> None:
        if self.rho_is_slow:
            return
        rho = self.components["rho"]
        # Match C++: 1.0 / rho in double, cast to float32; zero for tiny rho.
        inv = (torch.tensor(1.0, dtype=torch.float64) /
               rho.double()).to(torch.float32)
        self.components["rho"] = torch.where(
            rho > 1e-10, inv, torch.zeros_like(rho)).contiguous()
        self.rho_is_slow = True

    def estimate_dtmax(self, inputs, cfl: float = 1.3) -> Dict[str, Any]:
        return _estimate_dtmax(self, inputs, float(cfl))


def _code_medium(kind: int, ni: int, nk: int, nx: int, nz: int) -> Medium:
    shape = (nz, nx)
    rho_val = 1500.0
    if kind == 1:
        vp = 3000.0
        rho_f = _f32(rho_val)
        kappa_f = _f32(_f32(_f32(vp * vp) * rho_val))
        comps = {
            "rho": torch.full(shape, rho_f, dtype=torch.float32),
            "kappa": torch.full(shape, kappa_f, dtype=torch.float32),
        }
    elif kind == 2:
        vp, vs = 3000.0, 2000.0
        rho_f = _f32(rho_val)
        vp2rho = _f32(_f32(_f32(vp * vp) * rho_val))
        mu_f = _f32(_f32(_f32(vs * vs) * rho_val))
        lam_f = _f32(float(vp2rho) - 2.0 * float(mu_f))
        comps = {
            "rho": torch.full(shape, rho_f, dtype=torch.float32),
            "lambda": torch.full(shape, lam_f, dtype=torch.float32),
            "mu": torch.full(shape, mu_f, dtype=torch.float32),
        }
    elif kind == 3 or kind == 4:
        rho_f = _f32(rho_val)
        c11_f = _f32(25.2 * 1e9)
        c13_f = _f32(10.9620 * 1e9)
        c33_f = _f32(18.0 * 1e9)
        c55_f = _f32(5.12 * 1e9)
        comps = {
            "rho": torch.full(shape, rho_f, dtype=torch.float32),
            "c11": torch.full(shape, c11_f, dtype=torch.float32),
            "c13": torch.full(shape, c13_f, dtype=torch.float32),
            "c33": torch.full(shape, c33_f, dtype=torch.float32),
            "c55": torch.full(shape, c55_f, dtype=torch.float32),
        }
        if kind == 4:
            comps["c15"] = torch.zeros(shape, dtype=torch.float32)
            comps["c35"] = torch.zeros(shape, dtype=torch.float32)
    else:
        _medium_component_names(kind)
        raise RuntimeError("unsupported medium kind")
    return Medium(kind, ni, nk, nx, nz, comps)


def _import_medium(inputs, params: Dict[str, Any], kind: int) -> Medium:
    if "components" not in params:
        raise RuntimeError(
            "medium.input 'import' requires Python-read components")
    raw = params["components"]
    nz, nx = int(inputs.nz), int(inputs.nx)
    comps: Dict[str, torch.Tensor] = {}
    for name in _medium_component_names(kind):
        if name not in raw:
            raise RuntimeError("missing imported medium component: " + name)
        t = raw[name]
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        if t.shape != (nz, nx):
            raise RuntimeError("imported medium component shape mismatch: " + name)
        comps[name] = t.detach().to(
            device=torch.device("cpu"), dtype=torch.float32).contiguous()
    return Medium(kind, int(inputs.ni), int(inputs.nk), nx, nz, comps)


def build_medium(inputs, params: Dict[str, Any]) -> Medium:
    kind = int(params["kind"])
    if kind == 5:
        _medium_component_names(kind)
    way = str(params["input"])
    nx, nz = int(inputs.nx), int(inputs.nz)
    ni, nk = int(inputs.ni), int(inputs.nk)
    if way == "code":
        return _code_medium(kind, ni, nk, nx, nz)
    if way == "import":
        return _import_medium(inputs, params, kind)
    if way == "grid":
        grid_comps = medium_grid.build_grid_components(inputs, params)
        return Medium(kind, ni, nk, nx, nz, grid_comps)
    if way == "layer":
        layer_comps = medium_layer.build_layer_components(inputs, params)
        return Medium(kind, ni, nk, nx, nz, layer_comps)
    raise RuntimeError("Unsupported medium input: " + way)


def _estimate_dtmax(md: Medium, inputs, cfl: float) -> Dict[str, Any]:
    """Vectorized CPU torch dtmax estimate (former C++ Medium behavior)."""
    kind = md.kind
    x2d = inputs.x.detach().to(dtype=torch.float32).contiguous()
    z2d = inputs.z.detach().to(dtype=torch.float32).contiguous()
    ni1, ni2 = int(inputs.ni1), int(inputs.ni2)
    nk1, nk2 = int(inputs.nk1), int(inputs.nk2)
    nx = int(inputs.nx)
    rho = md.components["rho"]
    if kind == 1:
        kappa = md.components["kappa"]
    elif kind == 2:
        lam = md.components["lambda"]
        mu = md.components["mu"]
    elif kind == 3:
        c11 = md.components["c11"]
        c33 = md.components["c33"]
    elif kind == 4:
        c11 = md.components["c11"]
    else:
        raise RuntimeError("unsupported medium kind for dt estimate")

    cfl_t = torch.tensor(float(cfl), dtype=torch.float32)
    dtmax = torch.tensor(1.0e10, dtype=torch.float32)
    best_i = 0
    best_k = 0
    best_vp = 0.0
    best_l = 0.0
    width = ni2 - ni1 + 1
    # Chunk physical rows so diagonal-neighbor arrays stay small.
    nrows = nk2 - nk1 + 1
    chunk_rows = 64
    for k0 in range(nk1, nk2 + 1, chunk_rows):
        k1 = min(nk2, k0 + chunk_rows - 1)
        rs = slice(k0, k1 + 1)
        cs = slice(ni1, ni2 + 1)
        if kind == 1:
            ratio = kappa[rs, cs] / rho[rs, cs]
            vp = torch.sqrt(ratio.double()).float()
        elif kind == 2:
            num = lam[rs, cs].double() + 2.0 * mu[rs, cs].double()
            vp = torch.sqrt(num / rho[rs, cs].double()).float()
        elif kind == 3:
            vpv = torch.sqrt((c33[rs, cs] / rho[rs, cs]).double()).float()
            vph = torch.sqrt((c11[rs, cs] / rho[rs, cs]).double()).float()
            vp = torch.where(vph > vpv, vph, vpv)
        else:
            vp = torch.sqrt((c11[rs, cs] / rho[rs, cs]).double()).float()

        x0 = x2d[rs, cs]
        z0 = z2d[rs, cs]
        dt_le = torch.full(x0.shape, 1.0e20, dtype=torch.float32)
        # Match C++ loop order: kk outer, ii inner; only diagonal pairs.
        for kk in (-1, 1):
            for ii in (-1, 1):
                p1x = x2d[rs, (ni1 - ii):(ni2 - ii + 1)]
                p1z = z2d[rs, (ni1 - ii):(ni2 - ii + 1)]
                p2x = x2d[(k0 - kk):(k1 - kk + 1), cs]
                p2z = z2d[(k0 - kk):(k1 - kk + 1), cs]
                A = p2z - p1z
                B = p1x - p2x
                C = ((-p1z) * B) - (p1x * A)
                num_d = (A * x0 + B * z0) + C
                den2 = A * A + B * B
                L = torch.abs(
                    num_d.double() / torch.sqrt(den2.double())).float()
                dt_le = torch.where(L < dt_le, L, dt_le)
        dt_point = (cfl_t / vp) * dt_le
        flat = dt_point.reshape(-1)
        idx = int(torch.argmin(flat).item())
        min_val = flat[idx]
        if bool(min_val < dtmax):
            dtmax = min_val
            row = idx // width
            col = idx % width
            best_i = ni1 + col
            best_k = k0 + row
            best_vp = float(vp.reshape(-1)[idx].item())
            best_l = float(dt_le.reshape(-1)[idx].item())
    return {
        "dtmax": float(dtmax.item()),
        "Vp": best_vp,
        "L": best_l,
        "i": int(best_i),
        "k": int(best_k),
    }
