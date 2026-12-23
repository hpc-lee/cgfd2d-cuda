"""Convert depth points and validate a combined station/source point file.

Purpose
-------
This standalone preprocessing tool reads one grid description (``--grid``)
and one grid-point file containing 2D station/source points.  Each non-empty
line of the point file has three fields::

    x z flag

where ``flag`` is ``1`` when the given ``z`` is depth below the
grid top surface or ``0`` when it is an absolute physical z coordinate.

For every point the tool:

1. converts depth points to absolute physical z using the same FP32
   surface-row interpolation as the solver (``grid.depth_to_axis_values``);
   points already marked physical keep their z unchanged;
2. checks the resulting physical ``(x, z)`` coordinate against the grid
   domain (``grid.coord_to_local_index``);
3. writes the converted depth points as ``point_index x z`` lines to the
   ``--converted-out`` file (default ``converted_points.dat``) and also
   prints them to stdout;
4. writes a complete log to ``--log-out`` (default
   ``prepare_physical_coordinates.log``) containing both the converted depth
   points and the out-of-grid diagnostics, and prints out-of-grid messages
   to stderr (no separate bad-points data file is written).

The point file argument defaults to stdin when omitted or set to ``-``.
Input comments start with ``#`` and blank lines are ignored.  This tool only
handles physical point coordinates; grid-index points and source/station
JSON files are not processed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional, Sequence, TextIO, Tuple

from cgfd2d import grid as grid_mod
from cgfd2d.config.sections import parse_grid
from cgfd2d.numeric import f32



def _load_json(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {path} (line {exc.lineno}, column {exc.colno}): "
            f"{exc.msg}"
        ) from exc
    except OSError as exc:
        raise OSError(f"cannot read {path}: {exc}") from exc


def load_grid_config(path: str):
    """Read the grid section used to build the surface and domain geometry."""
    raw = _load_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object")
    section = raw["grid"] if isinstance(raw.get("grid"), dict) else raw
    return parse_grid(section)


def _surface_row(grid: grid_mod.Grid) -> Tuple[Any, Any, float, float]:
    # Top interior row: x coordinates and surface elevations z(x), plus the
    # bounds expected by the existing depth-to-axis interpolation routine.
    xs = grid.x[grid.nk2, grid.ni1:grid.ni2 + 1]
    zs = grid.z[grid.nk2, grid.ni1:grid.ni2 + 1]
    return xs, zs, float(grid.xmin), float(grid.xmax)


def _fmt_f32(value: float) -> str:
    return format(float(f32(value)), ".9g")


def _is_depth_flag(token: str, line_no: int) -> bool:
    if token == "1":
        return True
    if token == "0":
        return False
    raise ValueError(
        f"points line {line_no}: z-type flag must be 1 (depth) or 0 "
        f"(physical), got {token!r}"
    )


def prepare_points(
    grid_path: str, text: str
) -> Tuple[List[str], List[Tuple[int, float, float]]]:
    """Convert depth points and collect out-of-grid physical points.

    Returns ``(converted_lines, outside_points)`` where ``converted_lines``
    are ``point_index x z`` strings for depth-converted input points and
    ``outside_points`` are ``(point_index, line_no, x, z)`` resolved
    physical points that lie outside the grid.
    """
    grid_cfg = load_grid_config(grid_path)
    grid = grid_mod.build_grid(grid_cfg)
    xs, zs, xmin, xmax = _surface_row(grid)
    converted: List[str] = []
    outside: List[Tuple[int, int, float, float]] = []
    point_index = 0
    # Parse one point per line: x z flag.  Empty lines and # comments skip;
    # point_index counts only actual points (1-based).
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        point_index += 1
        tokens = line.replace(",", " ").split()
        if len(tokens) != 3:
            raise ValueError(
                f"points line {line_no}: expected 'x z flag', got "
                f"{raw_line!r}"
            )
        try:
            x = float(tokens[0])
            zin = float(tokens[1])
        except ValueError as exc:
            raise ValueError(
                f"points line {line_no}: expected numeric x and z"
            ) from exc
        is_depth = _is_depth_flag(tokens[2], line_no)
        if is_depth:
            # Convert depth below the top surface to absolute physical z.
            z = grid_mod.depth_to_axis_values(
                xs, zs, xmin, xmax, x, zin
            )
            converted.append(
                f"{point_index} {tokens[0]} {_fmt_f32(z)}"
            )
        else:
            # Already an absolute physical z coordinate.
            z = zin
        # Every point (converted depth or supplied physical) must lie inside
        # the grid domain; collect all failures for one combined report.
        inside, _, _, _, _ = grid_mod.coord_to_local_index(
            grid, x, z, local_claim=False
        )
        if not inside:
            outside.append((point_index, line_no, x, z))
    return converted, outside


def _open_input(path: Optional[str]) -> Tuple[TextIO, bool]:
    if path is None or path == "-":
        return sys.stdin, False
    return open(path, "r", encoding="utf-8"), True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgfd2d-prepare-physical-coordinates",
        description=(
            "Read one station/source point file with 'x z flag' lines. "
            "Convert depth points to absolute physical z, check every "
            "physical point against the grid domain, print converted depth "
            "points to stdout, and save out-of-grid points to a file."
        ),
    )
    parser.add_argument(
        "--grid", required=True,
        help=(
            "JSON file containing the grid description: either a simulation "
            "config with a 'grid' section or a grid-only JSON object"
        ),
    )
    parser.add_argument(
        "points", nargs="?", default="-",
        help=(
            "one grid-point file with 'x z flag' lines (flag 1=depth, "
            "0=physical); omit or use '-' for stdin"
        ),
    )
    parser.add_argument(
        "--converted-out", default="converted_points.dat",
        help=(
            "file for depth-converted physical points as 'point_index x z' "
            "(default: converted_points.dat)"
        ),
    )
    parser.add_argument(
        "--log-out", default="prepare_physical_coordinates.log",
        help=(
            "log file for out-of-grid point messages (default: "
            "prepare_physical_coordinates.log)"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    in_fp = None
    close_in = False
    try:
        # Read one point file (or stdin), convert/check all points, print the
        # depth-converted physical points, and save out-of-grid points.
        in_fp, close_in = _open_input(args.points)
        text = in_fp.read()
        converted, outside = prepare_points(args.grid, text)
        with open(args.converted_out, "w", encoding="utf-8") as conv_fp:
            for line in converted:
                conv_fp.write(line + "\n")
        if converted:
            sys.stdout.write("\n".join(converted) + "\n")
        log_lines = []
        for line in converted:
            log_lines.append(f"converted depth point: {line}")
        outside_log_lines = []
        for point_index, line_no, x, z in outside:
            msg = (
                f"outside grid point {point_index} (line {line_no}): "
                f"({_fmt_f32(x)}, {_fmt_f32(z)})"
            )
            log_lines.append(msg)
            outside_log_lines.append(msg)
        log_lines.append(f"converted depth points: {len(converted)}")
        if outside:
            log_lines.append(f"outside grid points: {len(outside)}")
        with open(args.log_out, "w", encoding="utf-8") as log_fp:
            for line in log_lines:
                log_fp.write(line + "\n")
        # Terminal: converted points go to stdout, outside diagnostics to
        # stderr.
        for line in outside_log_lines:
            print(line, file=sys.stderr)
        if outside:
            print(f"outside grid points: {len(outside)}", file=sys.stderr)
    except Exception as exc:
        print(
            f"cgfd2d-prepare-physical-coordinates: error: {exc}",
            file=sys.stderr,
        )
        return 1
    finally:
        if close_in and in_fp is not None:
            in_fp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
