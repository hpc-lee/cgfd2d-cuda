"""Plot receiver-line seismograms stored in SAC files."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from ..config import remove_comment_keys
from ..sac import read_sac


def _load_raw_config(fname: str) -> dict:
    with open(fname, "r", encoding="utf-8") as f:
        return remove_comment_keys(json.load(f))


def _first_non_comment_line(fname: str) -> str:
    with open(fname, "r", encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if not s.strip() or s.startswith("#"):
                continue
            return s
    raise ValueError(f"no event name found in {fname}")


def draw_seismo_line(parfnm: str, output_dir: str, lineid: int = 1,
                     recid: int = 1, varnm: str = "Vx",
                     flag_print: int = 0, out_dir: str = ".",
                     show: bool = False):
    del recid  # reserved for compatibility with the original script
    par = _load_raw_config(parfnm)
    lineprefix = _first_non_comment_line(par["in_source_file"])

    line = par["receiver_line"][lineid - 1]
    linenm = line["name"]
    nrec = int(line["grid_index_count"])

    seismodata = None
    seismot = None
    for irec in range(nrec):
        sacnm = os.path.join(
            output_dir, f"{lineprefix}.{linenm}.no{irec}.{varnm}.sac"
        )
        sac = read_sac(sacnm)
        y = sac.data.astype(float)
        t = sac.t
        ymax = np.max(y)
        if ymax != 0.0:
            data_row = y / ymax
        else:
            data_row = y
        if seismodata is None:
            seismodata = np.zeros((nrec, len(t)), dtype=float)
            seismot = np.zeros((nrec, len(t)), dtype=float)
        seismodata[irec, :] = data_row
        seismot[irec, :] = t

    scl = np.max(np.abs(seismodata))
    ytickincre = 10
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    for irec in range(nrec):
        ax.plot(seismot[irec, :], seismodata[irec, :] + irec * (2 * scl), "b")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Receiver ID")
    ax.set_title(f"{varnm} at No.{lineid} Receiver Line ({linenm})")
    tick_idx = np.arange(0, nrec, ytickincre)
    ax.set_yticks(tick_idx * (2 * scl))
    ax.set_yticklabels([str(i + 1) for i in tick_idx])
    ax.set_ylim(-2 * (2 * scl), (nrec + 1) * (2 * scl))

    if flag_print:
        fig.set_size_inches(400 / 72, 1200 / 72)
        fig.savefig(
            os.path.join(out_dir, f"{varnm}_line_no{lineid}.png"), dpi=100
        )

    from scipy.io import savemat

    savemat(
        os.path.join(out_dir, "seismodata1.mat"),
        {"seismodata1": seismodata},
    )
    savemat(
        os.path.join(out_dir, "seismot1.mat"),
        {"seismot1": seismot},
    )
    if show:
        plt.show()
    return fig, ax, seismodata, seismot
