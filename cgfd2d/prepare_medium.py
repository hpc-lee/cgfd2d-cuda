"""Prepare regular-grid medium files (``.md2grd``) in advance.

This module is a standalone preparation tool; it is not used while running a
simulation.  It converts either a layered description (``.md2lay``) or a
regular Cartesian-grid medium (for example a raw ``.bin`` property table) into
the regular-grid ``.md2grd`` table read by ``cgfd2d``.

The output file retains the layered grid-table layout used by ``har``/``ari``::

    media_type
    NL
    NGz[0] ... NGz[NL - 1]
    NX MINX DX
    elevation prop_1 ... prop_p     # NI * NX entries, grouped by layer/row

Rows are ordered from top to bottom; values are linearly interpolated between
adjacent columns and adjacent rows during simulation.  Adjacent layers repeat
the boundary elevation row.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .io.media import GRID_FIELDS, MEDIA_FIELDS, MEDIA_TYPE_CODES
from .io.text import iter_media_tokens

_F32 = torch.float32


def _tokens(path: str) -> List[str]:
    return list(iter_media_tokens(path))


def _next(values: Sequence[str], pos: int, count: int, what: str
          ) -> Tuple[List[str], int]:
    end = pos + count
    if end > len(values):
        raise ValueError(f"Error: Insufficient data in {what}")
    return list(values[pos:end]), end


def _to_f32(tokens: Iterable[str]) -> torch.Tensor:
    return torch.tensor([float(tok) for tok in tokens], dtype=_F32)


def _check_media_type(media_type: str, path: str) -> None:
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(
            f"Error: media_type={media_type} is not supported, please check "
            f"{path}"
        )


def read_layer_file(path: str) -> Dict[str, Any]:
    """Read a layered ``.md2lay`` file into torch tensors."""
    toks = _tokens(path)
    if not toks:
        raise ValueError(f"Error: Please give a media_type in {path}")
    media_type = toks[0]
    _check_media_type(media_type, path)
    pos = 1
    if pos >= len(toks):
        raise ValueError(f"Error: please give a number of layers in {path}")
    try:
        NI = int(toks[pos])
    except ValueError:
        raise ValueError(
            f"Error: please give a number of layers in {path}"
        )
    pos += 1
    if NI < 1:
        raise ValueError(
            f"Error: No enough interfaces (minimum is 1), please check file "
            f"{path}"
        )

    base_fields = MEDIA_FIELDS[media_type]
    all_fields: List[str] = []
    for name in base_fields:
        all_fields.extend([name, name + "_grad", name + "_pow"])
    ncol = 2 + len(all_fields)

    interfaces: List[Dict[str, torch.Tensor]] = []
    for ni in range(NI):
        if pos >= len(toks):
            raise ValueError(
                f"Error: please check the given interfaces mesh in {path}"
            )
        try:
            npoint = int(toks[pos])
        except ValueError:
            raise ValueError(
                f"Error: please check the given interfaces mesh in {path}"
            )
        pos += 1
        if npoint < 2:
            raise ValueError(
                f"Error: No enough point (minimum is 2), please check file "
                f"{path}"
            )
        rows_toks, pos = _next(toks, pos, npoint * ncol, path)
        values = _to_f32(rows_toks).reshape(npoint, ncol)
        xloc = values[:, 0]
        if npoint > 1 and bool((xloc[1:] < xloc[:-1]).any()):
            bad = int(torch.nonzero(xloc[1:] < xloc[:-1])[0, 0]) + 1
            raise ValueError(
                "Error: interface point must be sorted in increasing X, "
                f"please check #{bad} point of #{ni} interface in {path}"
            )
        elev = values[:, 1]
        fields: Dict[str, torch.Tensor] = {
            "xloc": xloc,
            "elevation": elev,
        }
        for j, name in enumerate(all_fields):
            fields[name] = values[:, 2 + j]
        interfaces.append(fields)

    return {
        "media_type": media_type,
        "media_type_code": MEDIA_TYPE_CODES[media_type],
        "NI": NI,
        "interfaces": interfaces,
    }


def _uniform_x_grid(interfaces: List[Dict[str, torch.Tensor]]
                    ) -> Optional[Tuple[torch.Tensor, float]]:
    x0 = interfaces[0]["xloc"]
    if x0.numel() < 2:
        return None
    diffs = x0[1:] - x0[:-1]
    dx = float(diffs[0].item())
    if dx <= 0.0:
        return None
    if not bool(torch.allclose(diffs, diffs[0], rtol=1e-5, atol=1e-6)):
        return None
    for itf in interfaces[1:]:
        if itf["xloc"].shape != x0.shape:
            return None
        if not bool(torch.equal(itf["xloc"], x0)):
            return None
    return x0.clone(), dx


def _resample_linear(x_src: torch.Tensor, values: torch.Tensor,
                     x_dst: torch.Tensor) -> torch.Tensor:
    """Linearly resample ``values`` (npoint, ...) at ``x_dst`` with flat ends."""
    n = x_src.numel()
    if n < 2:
        raise ValueError("resampling requires at least two x points")
    if values.ndim == 1:
        values = values.unsqueeze(1)
        squeeze = True
    else:
        squeeze = False
    x_src = x_src.contiguous()
    idx = torch.searchsorted(x_src, x_dst.contiguous(), right=False)
    hi = idx.clamp(min=1, max=n - 1)
    lo = hi - 1
    x0 = x_src[lo]
    x1 = x_src[hi]
    w = (x_dst - x0) / (x1 - x0)
    out = values[lo] + (values[hi] - values[lo]) * w.unsqueeze(1)
    out = torch.where(
        (idx >= n).unsqueeze(1), values[n - 1].unsqueeze(0), out
    )
    out = torch.where((idx <= 0).unsqueeze(1), values[0].unsqueeze(0), out)
    if squeeze:
        return out[:, 0]
    return out


def _resample_interface(itf: Dict[str, torch.Tensor],
                        fields: List[str], x_grid: torch.Tensor
                        ) -> Dict[str, torch.Tensor]:
    x_src = itf["xloc"]
    out: Dict[str, torch.Tensor] = {}
    names = ["elevation"]
    for name in fields:
        names.extend([name, name + "_grad", name + "_pow"])
    for name in names:
        out[name] = _resample_linear(x_src, itf[name], x_grid)
    return out


def _format_grid_lines(rows: torch.Tensor) -> Iterable[str]:
    """Yield one line per (row, column) entry of shape (NI, NX, ncol)."""
    cols = rows.shape[2]
    flat = rows.reshape(-1, cols).tolist()
    for item in flat:
        yield " ".join(format(float(v), ".9g") for v in item)


def write_grid_file(path: str, media_type: str, rows: torch.Tensor,
                    ngz: Sequence[int], minx: float, dx: float) -> None:
    """Write a layered regular-grid media table to ``path``.

    ``rows`` has shape ``(NI, NX, 1 + nprop)`` in row-major order, with
    elevation in the first column and properties following.  ``ngz`` lists
    the number of rows in each layer and must sum to ``NI``.
    """
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"Error: unsupported media_type={media_type}")
    if rows.ndim != 3:
        raise ValueError("Error: grid rows must have shape (NI, NX, ncol)")
    expected = len(GRID_FIELDS[media_type])
    if rows.shape[2] != expected:
        raise ValueError(
            f"Error: grid row column count {rows.shape[2]} does not match "
            f"media_type={media_type} (expected {expected})"
        )
    NI, NX, _ = rows.shape
    if NI < 1 or NX < 2:
        raise ValueError("Error: grid requires NI >= 1 and NX >= 2")
    ngz_list = [int(n) for n in ngz]
    if not ngz_list or any(n < 1 for n in ngz_list):
        raise ValueError("Error: grid requires at least one non-empty layer")
    if sum(ngz_list) != NI:
        raise ValueError(
            "Error: layer row counts do not sum to the number of grid rows"
        )
    lines = [
        media_type,
        str(len(ngz_list)),
        " ".join(str(n) for n in ngz_list),
        f"{NX} {format(float(minx), '.9g')} {format(float(dx), '.9g')}",
    ]
    lines.extend(_format_grid_lines(rows))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _layer_grid_rows(layer_data: Dict[str, Any],
                     fields: List[str],
                     x_grid: torch.Tensor,
                     vertical_spacing: float,
                     samples_per_layer: Optional[int],
                     bottom_elevation: Optional[float]
                     ) -> Tuple[torch.Tensor, List[int]]:
    interfaces = layer_data["interfaces"]
    NI = layer_data["NI"]
    NX = x_grid.numel()
    resampled = [
        _resample_interface(itf, fields, x_grid) for itf in interfaces
    ]
    if bottom_elevation is not None:
        bottom_last = torch.full(
            (NX,), float(bottom_elevation), dtype=_F32
        )
        if bool((bottom_last >= resampled[-1]["elevation"]).any()):
            raise ValueError(
                "Error: --bottom-elevation must be below the last interface "
                "elevation at every x column"
            )
    else:
        if NI >= 2:
            prev_top = resampled[NI - 2]["elevation"]
            last_top = resampled[NI - 1]["elevation"]
            prev_span = float((prev_top - last_top).max().item())
        else:
            prev_span = 0.0
        thickness = max(100.0, prev_span)
        bottom_last = resampled[NI - 1]["elevation"] - thickness

    layer_rows: List[torch.Tensor] = []
    ngz_list: List[int] = []
    for nl in range(NI):
        top = resampled[nl]["elevation"]
        if nl + 1 < NI:
            bottom = resampled[nl + 1]["elevation"]
        else:
            bottom = bottom_last
        span = top - bottom
        if bool((span <= 0.0).any()):
            raise ValueError(
                "Error: layer elevations must decrease from top to bottom; "
                f"check layer #{nl}"
            )
        if samples_per_layer is not None:
            nvert = int(samples_per_layer)
            if nvert < 2:
                raise ValueError(
                    "Error: --samples-per-layer must be >= 2"
                )
        else:
            if vertical_spacing <= 0.0:
                raise ValueError(
                    "Error: --vertical-spacing must be > 0"
                )
            max_span = float(span.max().item())
            nvert = max(2, int(math.ceil(max_span / vertical_spacing)) + 1)
        t = torch.linspace(0.0, 1.0, nvert, dtype=_F32)
        elev = top.unsqueeze(0) * (1.0 - t).unsqueeze(1) + (
            bottom.unsqueeze(0) * t.unsqueeze(1)
        )
        dz = top.unsqueeze(0) - elev
        props = []
        for name in fields:
            base = resampled[nl][name].unsqueeze(0)
            grad = resampled[nl][name + "_grad"].unsqueeze(0)
            pw = resampled[nl][name + "_pow"].unsqueeze(0)
            value = base + torch.pow(dz, pw) * grad
            props.append(value.unsqueeze(2))
        row = torch.cat(
            [elev.unsqueeze(2)] + props, dim=2
        )
        layer_rows.append(row)
        ngz_list.append(nvert)
    return torch.cat(layer_rows, dim=0), ngz_list


def convert_layer_file(input_path: str, output_path: str,
                       vertical_spacing: float = 10.0,
                       samples_per_layer: Optional[int] = None,
                       dx: Optional[float] = None,
                       x_min: Optional[float] = None,
                       x_max: Optional[float] = None,
                       bottom_elevation: Optional[float] = None
                       ) -> Dict[str, Any]:
    """Convert a layered ``.md2lay`` file to a regular-grid ``.md2grd``."""
    layer_data = read_layer_file(input_path)
    media_type = layer_data["media_type"]
    fields = MEDIA_FIELDS[media_type]
    interfaces = layer_data["interfaces"]

    common_x0 = max(float(itf["xloc"][0].item()) for itf in interfaces)
    common_x1 = min(float(itf["xloc"][-1].item()) for itf in interfaces)
    if common_x0 >= common_x1:
        raise ValueError(
            "Error: layer interfaces have no common x range"
        )
    xlo = common_x0 if x_min is None else float(x_min)
    xhi = common_x1 if x_max is None else float(x_max)
    if xlo < common_x0 - 1e-6 or xhi > common_x1 + 1e-6 or xlo >= xhi:
        raise ValueError(
            "Error: requested x range must lie inside the common interface "
            "range and have x_min < x_max"
        )

    uniform = _uniform_x_grid(interfaces)
    use_original_x = False
    if dx is None:
        if uniform is None:
            raise ValueError(
                "Error: interfaces do not share one uniform x grid; pass --dx"
            )
        orig_x, orig_dx = uniform
        if x_min is None and x_max is None:
            x_grid = orig_x.to(_F32)
            dx_value = orig_dx
            use_original_x = True
        else:
            dx_value = orig_dx
    else:
        dx_value = float(dx)
    if dx_value <= 0.0:
        raise ValueError("Error: --dx must be > 0")

    if not use_original_x:
        npts = int(math.floor((xhi - xlo) / dx_value + 1e-4)) + 1
        if npts < 2:
            raise ValueError(
                "Error: x range must contain at least two grid columns"
            )
        x_grid = (
            torch.arange(npts, dtype=_F32) * float(dx_value)
            + float(xlo)
        )

    rows, ngz = _layer_grid_rows(
        layer_data, fields, x_grid, vertical_spacing,
        samples_per_layer, bottom_elevation,
    )
    minx = float(x_grid[0].item())
    write_grid_file(output_path, media_type, rows, ngz, minx, dx_value)
    return {
        "media_type": media_type,
        "NL": len(ngz),
        "NGz": ngz,
        "NI": int(rows.shape[0]),
        "NX": int(rows.shape[1]),
        "MINX": minx,
        "DX": float(dx_value),
        "rows": rows,
    }


def _read_raw_tensor(path: str, dtype_name: str, byte_order: str,
                     shape: Tuple[int, ...]) -> torch.Tensor:
    if dtype_name == "float32":
        dtype = torch.float32
        itemsize = 4
    elif dtype_name == "float64":
        dtype = torch.float64
        itemsize = 8
    else:
        raise ValueError(f"Error: unsupported dtype {dtype_name}")
    expected = 1
    for n in shape:
        expected *= n
    nbytes = expected * itemsize
    with open(path, "rb") as f:
        data = f.read()
    if len(data) != nbytes:
        raise ValueError(
            f"Error: input size {len(data)} bytes does not match shape "
            f"{shape} and dtype {dtype_name} (expected {nbytes} bytes)"
        )
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    if byte_order == "little":
        flat = raw.view(dtype)
    elif byte_order == "big":
        swapped = raw.reshape(-1, itemsize).flip(1).contiguous()
        flat = swapped.reshape(-1).view(dtype)
    else:
        raise ValueError(f"Error: unsupported byte order {byte_order}")
    return flat.reshape(shape)


def convert_regular_grid(input_path: str, output_path: str,
                         media_type: str,
                         nx: int, nz: int,
                         x0: float, dx: float,
                         z0: float, dz: float,
                         z_order: str = "descending",
                         fields: Optional[Sequence[str]] = None,
                         layout: str = "zxf",
                         dtype: str = "float32",
                         byte_order: str = "little") -> Dict[str, Any]:
    """Convert a raw regular Cartesian-grid medium to ``.md2grd``.

    The input is a headerless binary array with axes ``z`` (vertical sample),
    ``x`` (horizontal) and ``f`` (property field), ordered according to
    ``layout`` (for example ``"zxf"`` or ``"fzx"``).  Vertical samples are
    placed at ``z0 + k*dz`` for ascending order or ``z0 - k*dz`` for
    descending order.  Each adjacent pair of vertical sample heights is
    written as one layer with two rows: the upper height and properties, then
    the lower height and properties.  Adjacent layers repeat the boundary
    height row.  Consequently every input sample height acts as an interface
    for har/ari: uniform media are unaffected, while graded media get one
    extra per-cell averaging pass.
    """
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(f"Error: unsupported media_type={media_type}")
    if nx < 2:
        raise ValueError("Error: nx must be >= 2")
    if nz < 2:
        raise ValueError("Error: nz must be >= 2")
    if dx <= 0.0 or dz <= 0.0:
        raise ValueError("Error: dx and dz must be > 0")
    if z_order not in ("ascending", "descending"):
        raise ValueError("Error: z_order must be ascending or descending")
    if sorted(layout) != ["f", "x", "z"] or len(layout) != 3:
        raise ValueError("Error: layout must be a permutation of 'zxf'")
    expected_fields = list(MEDIA_FIELDS[media_type])
    if fields is None:
        fields = expected_fields
    else:
        fields = [name.strip() for name in fields]
    if set(fields) != set(expected_fields) or len(fields) != len(expected_fields):
        raise ValueError(
            f"Error: fields {fields} do not match media_type={media_type}; "
            f"expected {expected_fields}"
        )
    nfields = len(fields)
    shape_map = {"z": nz, "x": nx, "f": nfields}
    shape = tuple(shape_map[c] for c in layout)
    arr = _read_raw_tensor(input_path, dtype, byte_order, shape)
    perm = [layout.index(c) for c in "zxf"]
    arr = arr.permute(perm).contiguous().to(torch.float32)

    z_coords = (
        float(z0) + torch.arange(nz, dtype=_F32) * float(dz)
        if z_order == "ascending"
        else float(z0) - torch.arange(nz, dtype=_F32) * float(dz)
    )
    if z_order == "ascending":
        z_coords = torch.flip(z_coords, dims=[0])
        arr = torch.flip(arr, dims=[0])
    if nz >= 2:
        if not bool((z_coords[1:] < z_coords[:-1]).all()):
            raise ValueError("Error: vertical sample heights must decrease")
    order_idx = [fields.index(name) for name in expected_fields]
    arr = arr[:, :, order_idx]
    top_elev = z_coords[:-1].reshape(nz - 1, 1, 1).expand(nz - 1, nx, 1)
    bot_elev = z_coords[1:].reshape(nz - 1, 1, 1).expand(nz - 1, nx, 1)
    upper = torch.cat([top_elev, arr[:-1]], dim=2)
    lower = torch.cat([bot_elev, arr[1:]], dim=2)
    rows = torch.stack([upper, lower], dim=1).reshape(
        2 * (nz - 1), nx, 1 + nfields
    )
    ngz = [2] * (nz - 1)
    write_grid_file(output_path, media_type, rows, ngz, float(x0), float(dx))
    return {
        "media_type": media_type,
        "NL": nz - 1,
        "NGz": ngz,
        "NI": 2 * (nz - 1),
        "NX": nx,
        "MINX": float(x0),
        "DX": float(dx),
        "rows": rows,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgfd2d-prepare-medium",
        description=(
            "Convert a layered (.md2lay) or regular Cartesian-grid medium "
            "into a simulate-ready .md2grd regular-grid table."
        ),
        epilog=(
            "For regular Cartesian-grid input every adjacent pair of "
            "vertical sample heights is written as an interface (one "
            "two-row layer). The simulation's har/ari methods average cells "
            "crossed by these rows; this has no effect on uniform media but "
            "adds one extra per-cell averaging pass for graded media."
        ),
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    layer = sub.add_parser("layer", help="convert a .md2lay layer file")
    layer.add_argument("input", help="input .md2lay file")
    layer.add_argument("output", help="output .md2grd file")
    layer.add_argument(
        "--vertical-spacing", type=float, default=10.0,
        help=(
            "target vertical sample spacing inside each layer (default: 10)"
        ),
    )
    layer.add_argument(
        "--samples-per-layer", type=int, default=None,
        help=(
            "fixed number of vertical samples per layer (including both "
            "interfaces); overrides --vertical-spacing"
        ),
    )
    layer.add_argument(
        "--dx", type=float, default=None,
        help=(
            "output horizontal spacing; default uses the common uniform "
            "interface x grid when it exists"
        ),
    )
    layer.add_argument("--x-min", type=float, default=None,
                       help="output left x bound (default: common range)")
    layer.add_argument("--x-max", type=float, default=None,
                       help="output right x bound (default: common range)")
    layer.add_argument(
        "--bottom-elevation", type=float, default=None,
        help=(
            "constant bottom elevation for the last layer; default extends "
            "below the last interface by the preceding layer span (or 100)"
        ),
    )

    regular = sub.add_parser(
        "regular",
        help="convert a raw regular Cartesian-grid binary",
        description=(
            "Convert a raw regular Cartesian-grid binary medium to .md2grd. "
            "Each adjacent pair of vertical sample heights becomes one layer "
            "with two rows (upper height/properties and lower height/"
            "properties), so every sample height is treated as an interface "
            "by har/ari. Uniform media are unaffected; graded media receive "
            "an extra per-cell averaging pass."
        ),
    )
    regular.add_argument("input", help="input binary property array")
    regular.add_argument("output", help="output .md2grd file")
    regular.add_argument("--media-type", required=True,
                         choices=sorted(MEDIA_TYPE_CODES))
    regular.add_argument("--nx", type=int, required=True)
    regular.add_argument("--nz", type=int, required=True)
    regular.add_argument("--x0", type=float, required=True,
                         help="x coordinate of the first column")
    regular.add_argument("--dx", type=float, required=True)
    regular.add_argument("--z0", type=float, required=True,
                         help="elevation of the first vertical sample")
    regular.add_argument("--dz", type=float, required=True,
                         help="positive vertical sample spacing")
    regular.add_argument(
        "--z-order", choices=("ascending", "descending"),
        default="descending",
        help=(
            "order of vertical samples in the input: descending starts at "
            "the top (z decreases); ascending starts at the bottom"
        ),
    )
    regular.add_argument(
        "--fields", default=None,
        help=(
            "comma-separated property names in file channel order; default "
            "uses the media-type property order"
        ),
    )
    regular.add_argument(
        "--layout", default="zxf",
        help=(
            "input axis order as a permutation of z, x, f (default: zxf, "
            "i.e. shape (nz, nx, nfields))"
        ),
    )
    regular.add_argument(
        "--dtype", choices=("float32", "float64"), default="float32"
    )
    regular.add_argument(
        "--byte-order", choices=("little", "big"), default="little"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode == "layer":
            info = convert_layer_file(
                args.input, args.output,
                vertical_spacing=args.vertical_spacing,
                samples_per_layer=args.samples_per_layer,
                dx=args.dx,
                x_min=args.x_min,
                x_max=args.x_max,
                bottom_elevation=args.bottom_elevation,
            )
        else:
            fields = (
                args.fields.split(",") if args.fields is not None else None
            )
            info = convert_regular_grid(
                args.input, args.output,
                media_type=args.media_type,
                nx=args.nx, nz=args.nz,
                x0=args.x0, dx=args.dx,
                z0=args.z0, dz=args.dz,
                z_order=args.z_order,
                fields=fields,
                layout=args.layout,
                dtype=args.dtype,
                byte_order=args.byte_order,
            )
    except Exception as exc:
        print(f"cgfd2d-prepare-medium: error: {exc}", file=sys.stderr)
        return 1
    print(
        f"wrote {args.output}: media_type={info['media_type']}, "
        f"rows={info['NI']}, nx={info['NX']}, minx={info['MINX']:g}, "
        f"dx={info['DX']:g}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
