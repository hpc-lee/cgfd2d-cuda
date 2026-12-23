"""Simple curvilinear grid generator.

Grid counts, domain size, bottom boundary, and the Gaussian mountain
topography are all defined in this script (not read from simulation JSON).
The grid is built by linear interpolation between the bottom boundary and the
undulating top surface and written as ``coord_px0_pz0.nc`` in the format read
by ``cgfd2d`` when ``grid.type == "import"``.  For more complex grids, the
separate ``2d_grid_generate_python`` project can produce the same format.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd2d.io.netcdf import write_coord_file

# Grid geometry settings (edit here; no JSON configuration is read).
NX = 801
NZ = 401
X_LEFT = 0.0
X_RIGHT = 8000.0
BOTTOM_Z = -4000.0

# Gaussian mountain on the top surface.
HILL_HEIGHT = 1000.0
HILL_CENTER = 4000.0
HILL_WIDTH = 1500.0


def top_surface(x: torch.Tensor) -> torch.Tensor:
    """Top surface with a Gaussian mountain."""
    return HILL_HEIGHT * torch.exp(
        -((x - HILL_CENTER) / HILL_WIDTH) ** 2)


def bottom_boundary(x: torch.Tensor) -> torch.Tensor:
    """Flat bottom boundary."""
    return torch.full_like(x, BOTTOM_Z)


def interpolate_grid(top_x, top_z, bottom_x, bottom_z,
                     nz: int = NZ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Interpolate an ``(nz, nx)`` grid between bottom and top curves.

    Row ``0`` is the bottom boundary and row ``nz - 1`` is the top surface.
    """
    tx = torch.as_tensor(top_x, dtype=torch.float32).reshape(-1)
    tz = torch.as_tensor(top_z, dtype=torch.float32).reshape(-1)
    bx = torch.as_tensor(bottom_x, dtype=torch.float32).reshape(-1)
    bz = torch.as_tensor(bottom_z, dtype=torch.float32).reshape(-1)
    if tx.numel() != tz.numel() or bx.numel() != bz.numel():
        raise ValueError("x/z boundary arrays must have matching lengths")
    nx = tx.numel()
    if nx < 2 or bx.numel() != nx:
        raise ValueError("top and bottom boundaries need the same >= 2 points")
    if nz < 2:
        raise ValueError("nz must be >= 2")
    if bool((tz <= bz).any()):
        raise ValueError("top surface elevation must be above bottom boundary")
    t = torch.linspace(0.0, 1.0, nz, dtype=torch.float32).unsqueeze(1)
    x = bx.unsqueeze(0) + (tx - bx).unsqueeze(0) * t
    z = bz.unsqueeze(0) + (tz - bz).unsqueeze(0) * t
    # Preserve the prescribed boundary rows exactly (float32 rounding of
    # bz + (tz - bz) can otherwise differ by a few ulps).
    x[0] = bx
    z[0] = bz
    x[-1] = tx
    z[-1] = tz
    return x.contiguous(), z.contiguous()


def default_boundaries():
    """Return top and bottom curves sampled at the script's NX columns."""
    x = torch.linspace(X_LEFT, X_RIGHT, NX, dtype=torch.float32)
    return x, top_surface(x), x.clone(), bottom_boundary(x)


def plot_grid(x: torch.Tensor, z: torch.Tensor, path: str) -> None:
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
            label="bottom boundary")
    ax.plot(x[-1], z[-1], color="tab:red", linewidth=1.2,
            label="top surface (Gaussian hill)")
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
            "Interpolate a 2-D curvilinear grid between the script-defined "
            "Gaussian-mountain surface and bottom boundary, and write "
            "coord_px0_pz0.nc.  NX and NZ are set at the top of gen_grid.py."
        )
    )
    parser.add_argument(
        "--output-dir", default=str(Path(__file__).resolve().parent),
        help="directory for coord_px0_pz0.nc (default: this directory)")
    args = parser.parse_args(argv)
    top_x, top_z, bottom_x, bottom_z = default_boundaries()
    x, z = interpolate_grid(top_x, top_z, bottom_x, bottom_z, NZ)
    write_coord_file(args.output_dir, x, z, NX, NZ)
    out = Path(args.output_dir) / "coord_px0_pz0.nc"
    print(f"wrote {out}: nx={NX}, nz={NZ}")
    plot_path = Path(args.output_dir) / "grid.png"
    plot_grid(x, z, str(plot_path))
    print(f"wrote {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
