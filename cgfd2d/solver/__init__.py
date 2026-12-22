"""High-level orchestration of the CUDA 2D elastic solver."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np

import cgfd2d_cuda as cpu

from .. import config as config_mod
from .. import fd as fd_mod
from .. import io_netcdf, media_io, sac, source_io
from . import runner


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, flush=True)


def _next_station_line(f) -> str:
    while True:
        line = f.readline()
        if line == "":
            return ""
        if line[0] == "#" or line[0] == "\n":
            continue
        if line.endswith("\n"):
            line = line[:-1]
        return line


def parse_station_file(path: str) -> List[Dict[str, Any]]:
    stations: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        line = _next_station_line(f)
        if line == "":
            raise ValueError(f"Cannot read station file {path}")
        nr = int(line.split()[0])
        for ir in range(nr):
            line = _next_station_line(f)
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(
                    f"Invalid station line {ir} in {path}: '{line}'"
                )
            stations.append(
                {
                    "name": parts[0],
                    "is_coord": int(parts[1]),
                    "is_depth": int(parts[2]),
                    "x": float(np.float32(parts[3])),
                    "z": float(np.float32(parts[4])),
                }
            )
    return stations


def _keep_three_digits(dt: float) -> np.float32:
    """Keep three significant digits using C %4.3e and str[4]='0'."""
    s = f"{float(np.float32(dt)):.3e}"
    if len(s) > 4:
        s = s[:4] + "0" + s[5:]
    return np.float32(float(s))


def _resolve_time(cfg: Dict[str, Any], gd: cpu.Grid, md: cpu.Medium,
                  verbose: bool):
    dt = np.float32(cfg["size_of_time_step"])
    twl = np.float32(cfg["time_window_length"])
    t0 = np.float32(cfg["time_start"])
    nt_total = int(cfg["number_of_time_steps"]) + 1

    if int(cfg["check_stability"]) == 1:
        _log(verbose, "   estimate time step ...")
        est = md.estimate_dtmax(gd, float(np.float32(1.3)))
        dtmax = np.float32(est["dtmax"])
        _log(
            verbose,
            "-> dtmax=%f, Vp=%f, L=%f, i=%d, k=%d"
            % (
                float(dtmax),
                float(np.float32(est["Vp"])),
                float(np.float32(est["L"])),
                int(est["i"]),
                int(est["k"]),
            ),
        )
        if dtmax <= 0.0:
            raise RuntimeError("ERROR: maximum dt <= 0, stop running")
        if dt < 0.0:
            dt = _keep_three_digits(float(dtmax))
            q = np.float32(twl / dt)
            nt_total = int(float(q) + 0.5)
            _log(
                verbose,
                "-> Set dt       = %f according to maximum allowed value"
                % float(dt),
            )
            _log(verbose, "-> Set nt_total = %d" % nt_total)
        if dtmax < dt:
            raise RuntimeError(
                "Serious Error: dt=%f > dtmax=%f, stop!"
                % (float(dt), float(dtmax))
            )
    else:
        if dt < 0.0:
            raise RuntimeError(
                "size_of_time_step < 0 requires check_stability == 1"
            )
    return dt, t0, nt_total


def _compute_strain_traces(seismo: np.ndarray, lam0: float, mu0: float):
    lam = np.float32(lam0)
    mu = np.float32(mu0)
    num = np.float32(lam + mu)
    den = float(mu) * (3.0 * float(lam) + 2.0 * float(mu))
    E1 = np.float32(float(num) / den)
    E2 = np.float32(
        -float(lam) / (2.0 * float(mu) * (3.0 * float(lam) + 2.0 * float(mu)))
    )
    E3 = np.float32(1.0 / float(mu))

    Txx = np.asarray(seismo[2], dtype=np.float32)
    Tzz = np.asarray(seismo[3], dtype=np.float32)
    Txz = np.asarray(seismo[4], dtype=np.float32)

    E0 = np.asarray(E2 * np.asarray(Txx + Tzz, dtype=np.float32),
                    dtype=np.float32)
    diff = np.float32(E2 - E1)
    Exx = np.asarray(E0 - np.asarray(diff * Txx, dtype=np.float32),
                     dtype=np.float32)
    Ezz = np.asarray(E0 - np.asarray(diff * Tzz, dtype=np.float32),
                     dtype=np.float32)
    Exz = np.asarray(0.5 * float(E3) * Txz.astype(np.float64),
                     dtype=np.float32)
    return Exx, Ezz, Exz


def _assemble_legacy_result(meta, chunks, nt_total):
    """Build the legacy result dictionary consumed by the output writer."""
    ncmp = int(meta["ncmp"])
    receivers = []
    for rec in meta["receivers"]:
        item = dict(rec)
        item["seismo"] = np.zeros((ncmp, nt_total), dtype=np.float32)
        receivers.append(item)
    for chunk in chunks:
        n = int(chunk["nsteps"])
        start = int(chunk["start_step"])
        arr = np.asarray(chunk["receivers"], dtype=np.float32)
        if n <= 0 or arr.size == 0:
            continue
        slots = list(chunk.get("receiver_slots", []))
        for local_slot, global_slot in enumerate(slots):
            if local_slot < arr.shape[0]:
                receivers[int(global_slot)]["seismo"][
                    :, start:start + n
                ] = arr[local_slot, :, :]

    lines = []
    for line_meta in meta["lines"]:
        item = dict(line_meta)
        item["recv_iptr"] = []
        item["seismo"] = np.zeros(
            (int(item["nr"]), ncmp, nt_total), dtype=np.float32
        )
        lines.append(item)
    for chunk in chunks:
        n = int(chunk["nsteps"])
        start = int(chunk["start_step"])
        if n <= 0:
            continue
        chunk_lines = chunk.get("lines", [])
        chunk_slots = chunk.get("line_slots", [])
        for l_idx, line in enumerate(lines):
            if l_idx >= len(chunk_lines):
                continue
            arr = np.asarray(chunk_lines[l_idx], dtype=np.float32)
            if arr.size == 0:
                continue
            slots = (
                chunk_slots[l_idx] if l_idx < len(chunk_slots) else []
            )
            for local_slot, global_slot in enumerate(slots):
                if local_slot < arr.shape[0]:
                    line["seismo"][int(global_slot), :, start:start + n] = (
                        arr[local_slot, :, :]
                    )

    snapshots_meta = list(meta["snapshots"])
    snap_times = [[] for _ in snapshots_meta]
    snap_fields = [
        {key: [] for key in (
            "Vx", "Vz", "Txx", "Tzz", "Txz", "Tii", "Exx", "Ezz", "Exz"
        )}
        for _ in snapshots_meta
    ]
    for chunk in chunks:
        for sc in chunk.get("snapshots", []):
            idx = int(sc["index"])
            times = np.asarray(sc.get("times", []), dtype=np.float32)
            if times.size == 0:
                continue
            snap_times[idx].append(times.reshape(-1))
            for key in snap_fields[idx]:
                if key in sc:
                    snap_fields[idx][key].append(
                        np.asarray(sc[key], dtype=np.float32)
                    )
    snapshots = []
    for idx, info in enumerate(snapshots_meta):
        snap = dict(info)
        if snap_times[idx]:
            snap["times"] = np.concatenate(snap_times[idx])
        else:
            snap["times"] = np.zeros(0, dtype=np.float32)
        for key, parts in snap_fields[idx].items():
            if parts:
                snap[key] = np.concatenate(parts, axis=0)
        snapshots.append(snap)

    return {
        "ncmp": ncmp,
        "nt_total": nt_total,
        "active_snapshots": len(snapshots),
        "medium_type": meta["medium_type"],
        "visco_type": meta["visco_type"],
        "cmp_names": list(meta["cmp_names"]),
        "receivers": receivers,
        "lines": lines,
        "snapshots": snapshots,
    }


def run_config(cfg: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    ni = int(cfg["ni"])
    nk = int(cfg["nk"])

    #------------------------------------------------------------------------
    # Grid generation/import and metric
    #------------------------------------------------------------------------
    _log(verbose, "allocate grid vars ...")
    gd = cpu.Grid(ni, nk)
    grid_cfg = cfg["grid"]
    if grid_cfg["method"] == "cartesian":
        _log(verbose, "generate cartesian grid in code ...")
        dx, dz = grid_cfg["interval"]
        x0, z0 = grid_cfg["origin"]
        gd.generate_cartesian(dx, dz, x0, z0)
    else:
        _log(verbose, "import grid vars ...")
        x, z = io_netcdf.read_coord_file(grid_cfg["import_dir"])
        if x.shape != (nk, ni) or z.shape != (nk, ni):
            raise ValueError(
                f"Imported coord shape {x.shape}/{z.shape} does not match "
                f"grid (nk, ni)=({nk}, {ni})"
            )
        gd.import_coords(x, z)
    gd.set_minmax()

    if int(cfg["is_export_grid"]) == 1:
        _log(verbose, "export coord to file ...")
        io_netcdf.write_coord_file(
            cfg["grid_export_dir"],
            gd.export_coord_x(),
            gd.export_coord_z(),
            ni,
            nk,
        )
    else:
        _log(verbose, "do not export coord")

    metric_cfg = cfg["metric"]
    if metric_cfg["method"] == "calculate":
        _log(verbose, "calculate metrics ...")
        gd.calc_metric()
    else:
        _log(verbose, "import metric file ...")
        metric = io_netcdf.read_metric_file(metric_cfg["import_dir"])
        gd.import_metric(
            metric["jac"],
            metric["xi_x"],
            metric["xi_z"],
            metric["zeta_x"],
            metric["zeta_z"],
        )

    if int(cfg["is_export_metric"]) == 1:
        _log(verbose, "export metric to file ...")
        io_netcdf.write_metric_file(
            cfg["grid_export_dir"],
            {
                "jac": gd.export_metric_jac(),
                "xi_x": gd.export_metric_xi_x(),
                "xi_z": gd.export_metric_xi_z(),
                "zeta_x": gd.export_metric_zeta_x(),
                "zeta_z": gd.export_metric_zeta_z(),
            },
            ni,
            nk,
        )
    else:
        _log(verbose, "do not export metric")

    #------------------------------------------------------------------------
    # Medium
    #------------------------------------------------------------------------
    _log(verbose, "allocate media vars ...")
    med_cfg = cfg["medium"]
    visco_cfg = cfg.get("visco_config", {})
    medium_kind = int(med_cfg["kind"])
    visco_kind = int(med_cfg.get("visco_kind", 0))
    nmaxwell = int(med_cfg.get("nmaxwell", 0))
    md = cpu.Medium(gd, medium_kind, visco_kind, nmaxwell)
    if medium_kind == 5:
        md.set_visco_Qs_freq(float(visco_cfg.get("Qs_freq", 0.0)))
    way = med_cfg["input_way"]
    if way == "code":
        _log(verbose, "generate simple medium in code ...")
        md.set_code()
    elif way == "import":
        _log(verbose, "import discrete medium file ...")
        names = list(md.component_names())
        comps = io_netcdf.read_media_components(
            med_cfg["import_dir"], names
        )
        for name in names:
            arr = comps[name]
            if arr.shape != (nk, ni):
                raise ValueError(
                    f"Imported media component {name} shape {arr.shape} does "
                    f"not match ({nk},{ni})"
                )
            md.set_component_physical(gd, name, arr)
    elif way == "infile_layer":
        _log(verbose, "read and discretize layer medium file ...")
        lm = media_io.parse_layer_file(med_cfg["infile_layer"])
        md.set_layer(
            gd, lm, med_cfg.get("equivalent_medium_method", "loc")
        )
    elif way == "infile_grid":
        _log(verbose, "read and discretize grid medium file ...")
        gm = media_io.parse_grid_file(
            med_cfg["infile_grid"], float(gd.xmin), float(gd.xmax)
        )
        md.set_grid(
            gd, gm, med_cfg.get("equivalent_medium_method", "loc")
        )
    else:
        raise ValueError(f"Unsupported medium input_way: {way}")

    if medium_kind == 5 and visco_kind == 2:
        md.cal_gmb_coeffs(
            float(visco_cfg.get("refer_freq", 0.0)),
            float(visco_cfg.get("min_freq", 0.0)),
            float(visco_cfg.get("max_freq", 0.0)),
        )

    if int(cfg["is_export_media"]) == 1:
        _log(verbose, "export discrete medium to file ...")
        components = {
            name: md.export_component(name)
            for name in md.component_names()
        }
        io_netcdf.write_media_file(
            cfg["media_export_dir"], components, ni, nk
        )
    else:
        _log(verbose, "do not export medium")

    #------------------------------------------------------------------------
    # Time step
    #------------------------------------------------------------------------
    dt, t0, nt_total = _resolve_time(cfg, gd, md, verbose)

    #------------------------------------------------------------------------
    # Source
    #------------------------------------------------------------------------
    src_dict = source_io.parse_source_file(cfg["source_file"])
    src = cpu.build_source(gd, src_dict, float(t0), float(dt))

    #------------------------------------------------------------------------
    # Output setup and simulation
    #------------------------------------------------------------------------
    stations = (
        parse_station_file(cfg["station_file"])
        if cfg["station_file"]
        else []
    )
    params = {
        "dt": float(dt),
        "nt_total": int(nt_total),
        "t0": float(t0),
        "boundary": cfg["boundary"],
        "stations": stations,
        "lines": cfg["receiver_lines"],
        "snapshots": cfg["snapshots"],
    }

    _log(verbose, "start solver ...")
    params["chunk_steps"] = 10
    sim = cpu.Simulation(gd, md, src, params)
    meta = sim.metadata()
    fd_tables = fd_mod.build_fd_tables()
    chunks = runner.run_chunks(
        sim, fd_tables, float(dt), int(nt_total), 10
    )
    result = _assemble_legacy_result(meta, chunks, int(nt_total))
    result["evtnm"] = src.evtnm
    result["dt"] = float(dt)
    result["t0"] = float(t0)

    #------------------------------------------------------------------------
    # Write snapshot and SAC outputs
    #------------------------------------------------------------------------
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    for snap in result["snapshots"]:
        io_netcdf.write_snapshot_file(out_dir, snap)

    evtnm = src_dict["evtnm"]
    cmp_names = list(result.get("cmp_names", ["Vx", "Vz", "Txx", "Tzz", "Txz"]))

    for recv in result["receivers"]:
        seismo = np.asarray(recv["seismo"], dtype=np.float32)
        lx = float(recv["x"])
        lz = float(recv["z"])
        for icmp, cmp_name in enumerate(cmp_names):
            fn = os.path.join(
                out_dir, f"{evtnm}.{recv['name']}.{cmp_name}.sac"
            )
            sac.write_sac(
                fn,
                seismo[icmp],
                delta=float(dt),
                stla=lx,
                stel=lz,
                npts=int(nt_total),
            )
        if int(result.get("medium_type", 2)) == 2:
            # Elastic isotropic strain components Txx,Tzz,Txz -> Exx,Ezz,Exz
            Exx, Ezz, Exz = _compute_strain_traces(
                seismo, float(recv["lam0"]), float(recv["mu0"])
            )
            for name, trace in (("Exx", Exx), ("Ezz", Ezz), ("Exz", Exz)):
                fn = os.path.join(
                    out_dir, f"{evtnm}.{recv['name']}.{name}.sac"
                )
                sac.write_sac(
                    fn,
                    trace,
                    delta=float(dt),
                    stla=lx,
                    stel=lz,
                    npts=int(nt_total),
                )

    for line in result["lines"]:
        seismo = np.asarray(line["seismo"], dtype=np.float32)
        recv_seq = list(line["recv_seq"])
        recv_x = list(line["recv_x"])
        recv_z = list(line["recv_z"])
        for ir in range(int(line["nr"])):
            seq = recv_seq[ir]
            lx = float(recv_x[ir])
            lz = float(recv_z[ir])
            for icmp, cmp_name in enumerate(cmp_names):
                fn = os.path.join(
                    out_dir,
                    f"{evtnm}.{line['name']}.no{seq}.{cmp_name}.sac",
                )
                sac.write_sac(
                    fn,
                    seismo[ir, icmp],
                    delta=float(dt),
                    stla=lx,
                    stel=lz,
                    npts=int(nt_total),
                )

    return result


def run_from_config_file(path: str, verbose: bool = True) -> Dict[str, Any]:
    cfg = config_mod.load_config(path)
    return run_config(cfg, verbose=verbose)
