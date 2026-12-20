"""Plot station seismograms stored in SAC files."""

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


def draw_seismo_recv(parfnm: str, output_dir: str, varnm: str = "Vx",
                     startid: int = 1, endid: int | None = None,
                     flag_print: int = 0, out_dir: str = ".",
                     show: bool = False):
    par = _load_raw_config(parfnm)
    recvprefix = _first_non_comment_line(par["in_source_file"])

    with open(par["in_station_file"], "r", encoding="utf-8") as f:
        rows = []
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append(s)

    n_station = len(rows) - 1
    if endid is None:
        endid = n_station
    if len(rows) < endid + 1:
        raise ValueError(
            f"station file has only {n_station} stations, need {endid}"
        )

    seismodata_list = []
    seismot_list = []
    for irec in range(startid, endid + 1):
        recvinfo = rows[irec].split()
        recvnm = recvinfo[0]
        sacnm = os.path.join(
            output_dir, f"{recvprefix}.{recvnm}.{varnm}.sac"
        )
        sac = read_sac(sacnm)
        y = sac.data.astype(float)
        t = sac.t
        maxabs = np.max(np.abs(y))
        if maxabs > 0.0:
            y = y / maxabs
        seismodata_list.append(y)
        seismot_list.append(t)

    seismodata = np.column_stack(seismodata_list)
    seismot = np.column_stack(seismot_list)

    figs = []
    for iplot, irec in enumerate(range(startid, endid + 1)):
        fig = plt.figure(iplot + 1)
        fig.patch.set_facecolor("white")
        plt.plot(seismot[:, iplot], seismodata[:, iplot], "b", linewidth=1.0)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title(f"{varnm} recv No.{irec}")
        if flag_print:
            fig.set_size_inches(800 / 72, 400 / 72)
            fig.savefig(
                os.path.join(out_dir, f"{varnm}_rec_no{irec}.png"), dpi=100
            )
        figs.append(fig)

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
    return figs, seismodata, seismot
