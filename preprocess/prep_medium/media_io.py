"""Write C-compatible 2D medium files.

The ASCII token layout matches the reference C readers/writers for the two
supported input formats:

- ``.md2lay`` layer/interface files:
  ``media_type``, ``NI``, then for each interface ``npoint`` followed by
  ``xloc elevation prop prop_grad prop_pow ...`` rows.
- ``.md2grd`` grid files:
  ``media_type``, ``NL``, ``NGz[0..NL-1]``, ``NX MINX DX``, then
  ``elevation prop ...`` rows in layer/row/column order.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import torch

from cgfd2d.io.media import GRID_FIELDS, MEDIA_FIELDS, MEDIA_TYPE_CODES


def _as_rows(cols: Sequence[torch.Tensor], what: str) -> str:
    tensors = []
    n = None
    for value in cols:
        t = value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if n is None:
            n = t.numel()
        elif t.numel() != n:
            raise ValueError(f"{what}: column length mismatch")
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"{what}: non-finite value")
        tensors.append(t)
    data = torch.stack(tensors, dim=1).tolist()
    return "\n".join(
        " ".join(format(float(v), ".10g") for v in row) for row in data
    ) + "\n"


def write_layer_file(path: str, media_type: str,
                     interfaces: Iterable[Dict[str, Any]]) -> None:
    """Write a C-format 2D layer file (``.md2lay``)."""
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    props = MEDIA_FIELDS[media_type]
    layer_list = list(interfaces)
    if not layer_list:
        raise ValueError("layer media requires at least one interface")
    chunks: List[str] = [f"{media_type}\n", f"{len(layer_list)}\n"]
    for idx, itf in enumerate(layer_list):
        xloc = torch.as_tensor(itf["xloc"], dtype=torch.float32).reshape(-1)
        elev = torch.as_tensor(itf["elevation"], dtype=torch.float32).reshape(-1)
        npoint = xloc.numel()
        if npoint < 2 or elev.numel() != npoint:
            raise ValueError(
                f"interface {idx}: need >=2 points with matching elevation"
            )
        if bool((xloc[1:] <= xloc[:-1]).any()):
            raise ValueError(
                f"interface {idx}: xloc must be strictly increasing"
            )
        cols: List[torch.Tensor] = [xloc, elev]
        for name in props:
            for suffix in ("", "_grad", "_pow"):
                key = name + suffix
                if key not in itf:
                    raise ValueError(f"interface {idx}: missing field {key}")
                cols.append(torch.as_tensor(
                    itf[key], dtype=torch.float32).reshape(-1))
        chunks.append(f"{npoint}\n")
        chunks.append(_as_rows(cols, f"layer interface {idx}"))
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(chunks))


def write_grid_file(path: str, media_type: str,
                    ngz: Sequence[int], nx: int,
                    minx: float, dx: float,
                    elevation: torch.Tensor,
                    props: Dict[str, torch.Tensor]) -> None:
    """Write a C-format 2D layered grid file (``.md2grd``)."""
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"unsupported media_type: {media_type}")
    ngz_list = [int(v) for v in ngz]
    if not ngz_list or any(v < 1 for v in ngz_list):
        raise ValueError("grid media requires positive NGz per layer")
    ni = sum(ngz_list)
    nx = int(nx)
    elev = torch.as_tensor(elevation, dtype=torch.float32)
    if elev.shape != (ni, nx):
        raise ValueError(
            f"elevation shape {tuple(elev.shape)} != expected ({ni}, {nx})"
        )
    cols: List[torch.Tensor] = [elev.reshape(-1)]
    for name in GRID_FIELDS[media_type][1:]:
        if name not in props:
            raise ValueError(f"missing grid media field: {name}")
        value = torch.as_tensor(props[name], dtype=torch.float32)
        if value.shape != (ni, nx):
            raise ValueError(
                f"{name} shape {tuple(value.shape)} != expected ({ni}, {nx})"
            )
        cols.append(value.reshape(-1))
    lines = [
        media_type,
        str(len(ngz_list)),
        " ".join(str(v) for v in ngz_list),
        f"{nx} {format(float(minx), '.10g')} {format(float(dx), '.10g')}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.write(_as_rows(cols, "grid media"))
