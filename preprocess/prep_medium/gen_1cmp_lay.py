"""Generate a one-component layered medium file (``.md2lay``)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import write_layer_file
from preprocess.prep_medium.model_common import (
    basin_elevations, make_interface, x_grid)


def build_interfaces() -> list[dict]:
    x = x_grid()
    elevs = basin_elevations(x)
    params = [
        {"var": (1.0, 0.0, 1.0)},
        {"var": (2.0, 0.0, 1.0)},
        {"var": (3.0, 0.0, 1.0)},
        {"var": (4.0, 0.0, 1.0)},
    ]
    return [make_interface(x, dels, deltas)
            for dels, deltas in zip(elevs, params)]


def main() -> None:
    out = Path(__file__).resolve().parent / "basin_1cmp.md2lay"
    write_layer_file(str(out), "one_component", build_interfaces())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
