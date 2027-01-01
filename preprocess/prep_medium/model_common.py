"""Shared basin geometry and interface helpers for medium generators."""

from __future__ import annotations

import torch

F32 = torch.float32


def x_grid(x0: float = -100.0, dx: float = 10.0, nx: int = 821) -> torch.Tensor:
    """Return the interface x sampling (covers the example grid + ghosts)."""
    return x0 + torch.arange(nx, dtype=F32) * dx


def basin_elevations(x: torch.Tensor) -> list[torch.Tensor]:
    """Return the four basin-model interface elevations (shallow -> deep)."""
    nx = x.numel()
    x0 = float(x[0])
    length = float(x[-1] - x[0])
    center = 0.5 * (float(x[0]) + float(x[-1]))
    basin = torch.exp(-((x - center) / 120.0) ** 2)
    return [
        torch.zeros(nx, dtype=F32),
        -80.0 - 100.0 * basin,
        -280.0 + 20.0 * torch.cos(2.0 * torch.pi * (x - x0) / length),
        torch.full((nx,), -420.0, dtype=F32),
    ]


def make_interface(x: torch.Tensor, elevation: torch.Tensor,
                   fields: dict[str, tuple[float, float, float]]) -> dict:
    """Build one .md2lay interface dict from (base, grad, power) per field."""
    nx = x.numel()
    itf = {"xloc": x.clone(), "elevation": elevation.clone()}
    for name, (base, grad, power) in fields.items():
        itf[name] = torch.full((nx,), float(base), dtype=F32)
        itf[name + "_grad"] = torch.full((nx,), float(grad), dtype=F32)
        itf[name + "_pow"] = torch.full((nx,), float(power), dtype=F32)
    return itf


def build_grid_rows(layer_props: list[dict[str, float]],
                    ngz: list[int] | None = None,
                    x: torch.Tensor | None = None,
                    bottom_dz: float = 100.0):
    """Build C-format layered grid rows for the three-layer basin model.

    ``layer_props`` supplies the scalar property values for each layer; the
    last layer extends below the third interface by ``(ngz[-1]-1)*bottom_dz``.
    Returns ``(ngz, nx, minx, dx, elevation, props)``.
    """
    if x is None:
        x = x_grid()
    if ngz is None:
        ngz = [5, 7, 11]
    if len(layer_props) != len(ngz):
        raise ValueError("layer_props and ngz length mismatch")
    names = list(layer_props[0].keys())
    for layer in layer_props[1:]:
        if list(layer.keys()) != names:
            raise ValueError("all layers must provide the same fields")
    nx = x.numel()
    x0 = float(x[0])
    dx = float(x[1] - x[0])
    elevs = basin_elevations(x)[:3]
    total = sum(ngz)
    elevation = torch.zeros((total, nx), dtype=F32)
    props = {name: torch.zeros((total, nx), dtype=F32) for name in names}
    k0 = 0
    for ilay, npts in enumerate(ngz):
        top = elevs[ilay]
        if ilay < 2:
            bot = elevs[ilay + 1]
        else:
            bot = top - float(npts - 1) * bottom_dz
        for ipt in range(npts):
            j = k0 + ipt
            if ipt == 0:
                elevation[j] = top
            elif ipt == npts - 1:
                elevation[j] = bot
            else:
                frac = float(ipt) / float(npts - 1)
                elevation[j] = top + (bot - top) * frac
            for name in names:
                props[name][j] = float(layer_props[ilay][name])
        k0 += npts
    return list(ngz), nx, x0, dx, elevation, props
