"""Configuration-driven 2-D curvilinear grid generator.

The grid is built directly by linear interpolation between a horizontal
bottom boundary ``bz1`` and a top boundary ``bz2`` (with optional two-Gaussian
topography).  All parameters are read from ``config.json``; the resulting
``(nz, nx)`` coordinates are written as ``coord_px0_pz0.nc`` in the format
read by ``cgfd2d`` when ``grid.type == "import"``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd2d.io.netcdf import write_coord_file

_DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"
_REQUIRED_FIELDS = (
    "number_of_grid_points_x",
    "number_of_grid_points_z",
    "dx",
    "dz",
    "origin_x",
    "origin_z",
    "flag_topo",
    "grid_export_dir",
)


def _required(data: Dict[str, Any], key: str, path: str) -> Any:
    if key not in data:
        raise ValueError(f"{path}.{key}: required field is missing")
    return data[key]


def _as_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path}: expected an integer, got {value!r}")
    return int(value)


def _as_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path}: must be finite, got {value!r}")
    return result


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Read and validate the grid generator configuration."""
    path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except OSError as exc:
        raise ValueError(f"cannot read grid configuration {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in grid configuration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("grid configuration must be a JSON object")
    for key in _REQUIRED_FIELDS:
        if key not in raw:
            raise ValueError(f"config.{key}: required field is missing")

    nx = _as_int(raw["number_of_grid_points_x"],
                 "config.number_of_grid_points_x")
    nz = _as_int(raw["number_of_grid_points_z"],
                 "config.number_of_grid_points_z")
    if nx < 2:
        raise ValueError(
            f"config.number_of_grid_points_x: must be >= 2, got {nx}"
        )
    if nz < 2:
        raise ValueError(
            f"config.number_of_grid_points_z: must be >= 2, got {nz}"
        )
    dx = _as_float(raw["dx"], "config.dx")
    dz = _as_float(raw["dz"], "config.dz")
    if dx <= 0.0:
        raise ValueError(f"config.dx: must be > 0, got {dx}")
    if dz <= 0.0:
        raise ValueError(f"config.dz: must be > 0, got {dz}")
    origin_x = _as_float(raw["origin_x"], "config.origin_x")
    origin_z = _as_float(raw["origin_z"], "config.origin_z")
    flag_topo = _as_int(raw["flag_topo"], "config.flag_topo")
    if flag_topo not in (0, 1):
        raise ValueError(
            f"config.flag_topo: must be 0 or 1, got {flag_topo}"
        )
    export_dir = raw["grid_export_dir"]
    if not isinstance(export_dir, str) or not export_dir.strip():
        raise ValueError(
            "config.grid_export_dir: expected a non-empty string"
        )

    topo_cfg: Optional[Dict[str, Any]] = None
    if flag_topo == 1:
        topo_raw = _required(raw, "topography", "config")
        if not isinstance(topo_raw, dict):
            raise ValueError("config.topography: expected a JSON object")
        for key in ("type", "x0", "x1", "a", "h"):
            if key not in topo_raw:
                raise ValueError(
                    f"config.topography.{key}: required field is missing"
                )
        topo_type = topo_raw["type"]
        if topo_type != "gaussian_pair":
            raise ValueError(
                "config.topography.type: expected 'gaussian_pair', got "
                f"{topo_type!r}"
            )
        x0 = _as_float(topo_raw["x0"], "config.topography.x0")
        x1 = _as_float(topo_raw["x1"], "config.topography.x1")
        a = _as_float(topo_raw["a"], "config.topography.a")
        h = _as_float(topo_raw["h"], "config.topography.h")
        if a <= 0.0:
            raise ValueError(
                f"config.topography.a: must be > 0, got {a}"
            )
        topo_cfg = {
            "type": topo_type, "x0": x0, "x1": x1, "a": a, "h": h,
        }
    return {
        "number_of_grid_points_x": nx,
        "number_of_grid_points_z": nz,
        "dx": dx,
        "dz": dz,
        "origin_x": origin_x,
        "origin_z": origin_z,
        "flag_topo": flag_topo,
        "topography": topo_cfg,
        "grid_export_dir": export_dir,
    }


def topography_values(xs: Sequence[float], topo: Dict[str, Any]) -> list:
    """Evaluate the two-Gaussian topography at ``xs``."""
    x0 = float(topo["x0"])
    x1 = float(topo["x1"])
    a = float(topo["a"])
    h = float(topo["h"])
    a2 = a * a
    return [
        h * math.exp(-((float(x) - x0) ** 2) / a2)
        - h * math.exp(-((float(x) - x1) ** 2) / a2)
        for x in xs
    ]


def build_boundaries(cfg: Optional[Dict[str, Any]] = None
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create the bottom (``bz1``) and top (``bz2``) boundary arrays."""
    if cfg is None:
        cfg = load_config()
    nx = int(cfg["number_of_grid_points_x"])
    nz = int(cfg["number_of_grid_points_z"])
    dx = float(cfg["dx"])
    dz = float(cfg["dz"])
    origin_x = float(cfg["origin_x"])
    origin_z = float(cfg["origin_z"])
    bz1 = torch.zeros((nx, 2), dtype=torch.float64)
    bz2 = torch.zeros((nx, 2), dtype=torch.float64)
    for i in range(nx):
        bz1[i, 0] = origin_x + i * dx
        bz1[i, 1] = origin_z - (nz - 1) * dz
        bz2[i, 0] = origin_x + i * dx
        bz2[i, 1] = origin_z
    if int(cfg["flag_topo"]) == 1:
        topo = cfg["topography"]
        xs = [float(v) for v in bz2[:, 0].tolist()]
        values = topography_values(xs, topo)
        for i, value in enumerate(values):
            bz2[i, 1] = bz2[i, 1] + value
    return bz1, bz2


def build_grid(cfg: Optional[Dict[str, Any]] = None
               ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the ``(nz, nx)`` grid by linear interpolation."""
    if cfg is None:
        cfg = load_config()
    nx = int(cfg["number_of_grid_points_x"])
    nz = int(cfg["number_of_grid_points_z"])
    bz1, bz2 = build_boundaries(cfg)
    if not torch.equal(bz1[:, 0], bz2[:, 0]):
        raise RuntimeError("bottom boundary x must match top surface x")
    if bool((bz2[:, 1] <= bz1[:, 1]).any()):
        raise ValueError("top surface elevation must be above bottom boundary")
    t = (torch.arange(nz, dtype=torch.float64) / (nz - 1)).unsqueeze(1)
    x64 = bz1[:, 0].unsqueeze(0).expand(nz, nx)
    z64 = bz1[:, 1].unsqueeze(0) + t * (bz2[:, 1] - bz1[:, 1]).unsqueeze(0)
    if nz > 1 and nx > 1:
        x_xi = x64[:, 1:] - x64[:, :-1]
        z_xi = z64[:, 1:] - z64[:, :-1]
        x_zt = x64[1:, :] - x64[:-1, :]
        z_zt = z64[1:, :] - z64[:-1, :]
        jac = x_xi[:-1, :] * z_zt[:, :-1] - z_xi[:-1, :] * x_zt[:, :-1]
        if bool((jac <= 0.0).any()):
            raise ValueError("grid Jacobian must be positive everywhere")
    x = x64.to(torch.float32).contiguous()
    z = z64.to(torch.float32).contiguous()
    z[0] = bz1[:, 1].to(torch.float32)
    z[-1] = bz2[:, 1].to(torch.float32)
    return x, z


def plot_grid(x: torch.Tensor, z: torch.Tensor, path: str,
              flag_topo: int = 1) -> None:
    """Plot selected grid lines and the two boundaries to a PNG figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nx, nz = x.shape[1], x.shape[0]
    stride_i = max(1, nx // 40)
    stride_k = max(1, nz // 20)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(0, nx, stride_i):
        ax.plot(x[:, i], z[:, i], color="0.65", linewidth=0.4)
    for k in range(0, nz, stride_k):
        ax.plot(x[k, :], z[k, :], color="0.65", linewidth=0.4)
    ax.plot(x[0], z[0], color="tab:blue", linewidth=1.2,
            label="horizontal bottom boundary")
    top_label = "top surface (topography)" if flag_topo else "top boundary"
    ax.plot(x[-1], z[-1], color="tab:red", linewidth=1.2,
            label=top_label)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(f"Curvilinear grid ({nx} x {nz})")
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a 2-D curvilinear grid from config.json and write "
            "coord_px0_pz0.nc and grid.png."
        )
    )
    parser.add_argument(
        "--config", default=str(_DEFAULT_CONFIG),
        help="grid configuration JSON (default: config.json beside this script)",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="optional override of grid_export_dir",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    x, z = build_grid(cfg)
    out_dir = Path(args.output_dir) if args.output_dir else Path(
        cfg["grid_export_dir"]
    )
    nx = int(cfg["number_of_grid_points_x"])
    nz = int(cfg["number_of_grid_points_z"])
    write_coord_file(str(out_dir), x, z, nx, nz)
    out = out_dir / "coord_px0_pz0.nc"
    print(f"wrote {out}: nx={nx}, nz={nz}")
    plot_path = out_dir / "grid.png"
    plot_grid(x, z, str(plot_path), int(cfg["flag_topo"]))
    print(f"wrote {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
