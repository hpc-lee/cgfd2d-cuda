"""Plot receiver-line seismograms stored in a line NetCDF file."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import torch

from cgfd2d.config import load_config
from ._shared import event_name, to_plot_array
from .netcdf_io import open_netcdf


def draw_seismo_line(parfnm: str, output_dir: str, lineid: int = 1,
                     varnm: str = "Vx", flag_print: int = 0,
                     out_dir: str = ".", include_t0: bool = False,
                     show: bool = False):
    cfg = load_config(parfnm)
    if lineid < 1 or lineid > len(cfg.receiver_lines):
        raise ValueError(
            f"lineid {lineid} out of range 1..{len(cfg.receiver_lines)}"
        )
    lineprefix = event_name(cfg.source_file)
    line = cfg.receiver_lines[lineid - 1]
    fname = os.path.join(output_dir, f"{lineprefix}.{line.name}.nc")
    with open_netcdf(fname, "draw_seismo_line") as ds:
        if varnm not in ds.variables:
            raise ValueError(f"line output has no variable {varnm!r}")
        time = torch.as_tensor(
            ds["time"][:], dtype=torch.float32
        )
        data = torch.as_tensor(
            ds[varnm][:], dtype=torch.float32
        ).T
        seq = torch.as_tensor(ds["seq"][:], dtype=torch.int64)

    if include_t0:
        time = torch.cat((torch.tensor([cfg.time.start],
                                       dtype=time.dtype), time))
        data = torch.hstack((torch.zeros((data.shape[0], 1),
                                         dtype=data.dtype), data))

    seismodata = data.clone()
    for irec in range(seismodata.shape[0]):
        ymax = torch.max(seismodata[irec, :])
        if ymax != 0.0:
            seismodata[irec, :] /= ymax
    nrec = seismodata.shape[0]
    seismot = time.unsqueeze(0).repeat(nrec, 1)

    scl = torch.max(torch.abs(seismodata))
    ytickincre = 10
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    for irec in range(nrec):
        ax.plot(
            to_plot_array(seismot[irec, :]),
            to_plot_array(seismodata[irec, :] + irec * (2 * scl)),
            "b",
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Receiver ID")
    ax.set_title(f"{varnm} at No.{lineid} Receiver Line ({line.name})")
    tick_idx = torch.arange(0, nrec, ytickincre)
    ax.set_yticks(to_plot_array(tick_idx * (2 * scl)))
    ax.set_yticklabels([str(int(seq[i]) + 1) for i in tick_idx])
    ax.set_ylim(-2 * (2 * float(scl)), (nrec + 1) * (2 * float(scl)))

    if flag_print:
        os.makedirs(out_dir, exist_ok=True)
        fig.set_size_inches(400 / 72, 1200 / 72)
        fig.savefig(
            os.path.join(out_dir, f"{varnm}_line_no{lineid}.png"), dpi=100
        )
    if show:
        plt.show()
    return fig, ax, seismodata, seismot
