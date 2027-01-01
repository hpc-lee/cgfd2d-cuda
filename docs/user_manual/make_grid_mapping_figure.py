"""Generate Figure 2.1: physical-domain curvilinear grid and computational-domain grid.

Run from the repository root:
    python3 docs/user_manual/make_grid_mapping_figure.py
Writes docs/user_manual/figure/grid_mapping_2d.pdf.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

X_MIN, X_MAX = 0.0, 10.0
Z_BOTTOM = -3.4
Z_TOP = 0.9
X_LIM = (-1.0, 10.65)
Y_LIM = (-5.0, 1.35)


def top_surface(x: np.ndarray) -> np.ndarray:
    """Smooth topographic free surface."""
    return -0.05 + 1.0 * np.exp(-((x - 5.2) / 1.55) ** 2)


def main() -> None:
    fig, (ax_phys, ax_comp) = plt.subplots(
        1, 2, figsize=(12.0, 4.65), dpi=200
    )

    # ---------------- Physical domain: boundary-fitted curvilinear grid ----
    nx, nz = 17, 12
    xi = np.linspace(X_MIN, X_MAX, nx)
    s = np.linspace(0.0, 1.0, nz)

    def x_bottom(xv):
        return xv - 0.08 * np.sin(np.pi * xv / X_MAX)

    def x_top(xv):
        return xv + 0.18 * np.sin(np.pi * xv / X_MAX)

    # horizontal curvilinear grid lines follow the topographic surface
    for sj in s:
        ax_phys.plot(
            (1.0 - sj) * x_bottom(xi) + sj * x_top(xi),
            (1.0 - sj) * Z_BOTTOM + sj * top_surface(xi),
            color="0.62", lw=0.55, zorder=1,
        )
    # quasi-vertical grid lines
    t = np.linspace(0.0, 1.0, 100)
    for xv in xi:
        ax_phys.plot(
            (1.0 - t) * x_bottom(xv) + t * x_top(xv),
            (1.0 - t) * Z_BOTTOM + t * top_surface(np.array([xv]))[0],
            color="0.62", lw=0.55, zorder=1,
        )

    xf = np.linspace(X_MIN, X_MAX, 400)
    # free surface: bold top boundary
    ax_phys.plot(x_top(xf), top_surface(xf), color="black", lw=2.2, zorder=4)
    # remaining domain boundaries
    ax_phys.plot(x_bottom(xf), np.full_like(xf, Z_BOTTOM),
                 color="black", lw=1.15, zorder=4)
    for xv in (X_MIN, X_MAX):
        ax_phys.plot(
            [x_bottom(xv), x_top(xv)],
            [Z_BOTTOM, top_surface(np.array([xv]))[0]],
            color="black", lw=1.15, zorder=4,
        )

    # axes arrows and labels (x horizontal, z vertical)
    arrow_kw = dict(arrowstyle="-|>", lw=1.0, color="black",
                    mutation_scale=11, shrinkA=0, shrinkB=0)
    ax_phys.annotate("", xy=(9.72, -3.78), xytext=(0.35, -3.78),
                     arrowprops=arrow_kw)
    ax_phys.text(9.80, -3.78, r"$x$", ha="left", va="center", fontsize=16)
    ax_phys.annotate("", xy=(-0.48, 0.55), xytext=(-0.48, -3.2),
                     arrowprops=arrow_kw)
    ax_phys.text(-0.48, 0.68, r"$z$", ha="center", va="bottom", fontsize=16)
    ax_phys.text(5.0, -4.62, "Physical domain",
                 ha="center", va="center", fontsize=14)

    ax_phys.set_xlim(*X_LIM)
    ax_phys.set_ylim(*Y_LIM)
    ax_phys.set_aspect("equal")
    ax_phys.axis("off")

    # ---------------- Computational domain: uniform rectangular grid -------
    nxi, nzeta = 17, 12
    xi_u = np.linspace(X_MIN, X_MAX, nxi)
    zeta_u = np.linspace(0.0, Z_TOP - Z_BOTTOM, nzeta)
    y_u = Z_BOTTOM + zeta_u

    for xv in xi_u:
        ax_comp.plot([xv, xv], [Z_BOTTOM, Z_TOP],
                     color="0.62", lw=0.55, zorder=1)
    for yv in y_u:
        ax_comp.plot([X_MIN, X_MAX], [yv, yv],
                     color="0.62", lw=0.55, zorder=1)

    # bold top boundary corresponding to the free surface
    ax_comp.plot([X_MIN, X_MAX], [Z_TOP, Z_TOP],
                 color="black", lw=2.2, zorder=4)
    ax_comp.plot([X_MIN, X_MAX], [Z_BOTTOM, Z_BOTTOM],
                 color="black", lw=1.15, zorder=4)
    ax_comp.plot([X_MIN, X_MIN], [Z_BOTTOM, Z_TOP],
                 color="black", lw=1.15, zorder=4)
    ax_comp.plot([X_MAX, X_MAX], [Z_BOTTOM, Z_TOP],
                 color="black", lw=1.15, zorder=4)

    # axes arrows and labels (xi horizontal, zeta vertical)
    ax_comp.annotate("", xy=(9.72, -3.78), xytext=(0.35, -3.78),
                     arrowprops=arrow_kw)
    ax_comp.text(9.80, -3.78, r"$\xi$", ha="left", va="center", fontsize=16)
    ax_comp.annotate("", xy=(-0.48, 0.55), xytext=(-0.48, -3.2),
                     arrowprops=arrow_kw)
    ax_comp.text(-0.48, 0.68, r"$\zeta$", ha="center", va="bottom", fontsize=16)
    ax_comp.text(5.0, -4.62, "Computational domain",
                 ha="center", va="center", fontsize=14)

    ax_comp.set_xlim(*X_LIM)
    ax_comp.set_ylim(*Y_LIM)
    ax_comp.set_aspect("equal")
    ax_comp.axis("off")

    fig.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.02,
                        wspace=0.08)
    out = Path(__file__).resolve().parent / "figure" / "grid_mapping_2d.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
