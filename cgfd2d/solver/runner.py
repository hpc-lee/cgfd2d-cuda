"""High-level orchestration of the 2D elastic solver."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional
import warnings

from .. import _cuda as _core
from .. import fd as fd_mod
from .. import source as source_mod
from ..locate import resolve_stations

from ..config.models import SimulationConfig
from ..numeric import f32
from ..io import source as source_io
from ..io.station import parse_station_file
from ..parallel import ParallelContext, local_boundary_dict
from ..boundary import prepare_boundary
from .contract import validate_metadata
from .allocation import allocate_device_buffers
from .interface import ABI_VERSION
from .distributed import (
    HaloExchange,
    complete_parallel_metadata,
    gather_chunk_outputs,
)
from .inputs import SolverInputs
from .outputs import OutputWriters, estimate_snapshot_bytes
from .state import WaveLevels
from .progress import (
    log_detail,
    log_diagnostic,
    log_info,
    set_log_enabled,
)
from .setup import prepare_grid, prepare_medium, prepare_metric
from .time import resolve_time


STAGE_FIRST = 0
STAGE_MIDDLE = 1
STAGE_FINAL = 2


def _stage_kind(istage: int, nstages: int) -> int:
    if istage == 0:
        return STAGE_FIRST
    if istage == nstages - 1:
        return STAGE_FINAL
    return STAGE_MIDDLE


def run_rk_stage(sim, fd_tables, dt: float, it: int, istage: int,
                 levels: WaveLevels, halo=None) -> None:
    """Run one RK stage in the required operator/halo order.

    This is the reference helper for custom Python orchestration.  The
    sequence (halo receive registration, onestage, RK combine/PML, optional
    final ABLEXP damping, x/z halo send+finish, unpack) is part of the
    interface contract because it controls overlap and corner-ghost
    availability for bilinear station interpolation.  ``halo`` is a
    :class:`HaloExchange` for distributed runs and ``None`` for serial runs.
    """
    nstages = int(fd_tables.num_rk_stages)
    stage_kind = _stage_kind(istage, nstages)
    dt32 = f32(float(dt))
    coef_b = f32(float(dt32) * float(fd_tables.rk_b[istage]))
    if stage_kind in (STAGE_FIRST, STAGE_MIDDLE):
        coef_a = f32(float(dt32) * float(fd_tables.rk_a[istage]))
    else:
        coef_a = 0.0
    fused = bool(sim.fused_rk())
    if halo is not None:
        halo.begin()
    if fused:
        sim.onestage(it, istage, float(coef_a), float(coef_b), stage_kind)
        if stage_kind == STAGE_MIDDLE:
            levels.rk_combine_tmp(coef_a)
        elif stage_kind == STAGE_FINAL:
            levels.apply_ablexp()
    else:
        sim.onestage(it, istage)
        if stage_kind in (STAGE_FIRST, STAGE_MIDDLE):
            levels.rk_combine(coef_a, coef_b, stage_kind)
        else:
            levels.rk_combine(0.0, coef_b, STAGE_FINAL)
            levels.apply_ablexp()
    if halo is not None:
        halo.send(stage_kind)
        halo.finish(stage_kind)


def run_time_step(sim, fd_tables, dt: float, it: int,
                  levels: WaveLevels, halo=None) -> None:
    """Advance one time step using the Python orchestration loop."""
    for istage in range(int(fd_tables.num_rk_stages)):
        run_rk_stage(sim, fd_tables, dt, it, istage, levels, halo=halo)
    sim.sample_step(it)
    levels.rotate_levels()
    sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)


def _load_input_records(cfg: SimulationConfig):
    """Parse source/station files; depth inputs are rejected by the parsers."""
    src_cfg = source_io.parse_source_file(cfg.source_file)
    stations = (
        parse_station_file(cfg.station_file) if cfg.station_file else []
    )
    return src_cfg, stations


def _localize_sources(gd, src_cfg, ni: int, nk: int, parallel,
                      t0: float, dt: float, fd_tables):
    """Localize sources and build injection arrays for this rank."""
    if int(src_cfg.is_coord) == 0:
        src_locs = source_mod.localize_sources_index(src_cfg, (ni, nk))
    else:
        local_claims = source_mod.localize_sources_local(gd, src_cfg)
        parts = (
            parallel.allgather(local_claims)
            if parallel is not None else [local_claims]
        )
        src_locs = source_mod.gather_source_claims(
            parts, len(src_cfg.sources)
        )
    src_data = source_mod.build_local_source_data(
        gd, (ni, nk), src_locs, src_cfg, float(t0), float(dt),
        fd_tables.rk_rhs_time,
    )
    skipped_sources = [
        idx for idx, inside in enumerate(src_locs["inside"])
        if inside != 1
    ]
    located_indices = [
        idx for idx, inside in enumerate(src_locs["inside"])
        if inside == 1
    ]
    return {
        "data": src_data,
        "skipped": skipped_sources,
        "located_indices": located_indices,
        "si": [src_locs["si"][idx] for idx in located_indices],
        "sk": [src_locs["sk"][idx] for idx in located_indices],
        "sx_inc": [src_locs["sx_inc"][idx] for idx in located_indices],
        "sz_inc": [src_locs["sz_inc"][idx] for idx in located_indices],
        "it": [
            source_mod.source_time_range(
                src_cfg.sources[idx], float(t0), float(dt),
                src_data.max_nt,
            )
            for idx in located_indices
        ],
    }


def _log_source_localization(cfg: SimulationConfig, src_cfg,
                             source_info, verbose: int) -> None:
    skipped_sources = source_info["skipped"]
    located_indices = source_info["located_indices"]
    if skipped_sources:
        warnings.warn(
            "source(s) outside calculation area skipped: "
            + ", ".join(str(idx) for idx in skipped_sources),
            RuntimeWarning,
            stacklevel=2,
        )
    log_detail(
        f"source: file={cfg.source_file}, event={src_cfg.evtnm}, "
        f"requested={src_cfg.in_num_source}, located={len(located_indices)}, "
        f"skipped={len(skipped_sources)}, stf_given={src_cfg.stf_given}",
        verbose,
    )
    log_detail("src located results:", verbose)
    for idx in range(len(located_indices)):
        extra = (
            f", it=[{source_info['it'][idx][0]},"
            f"{source_info['it'][idx][1]}]"
        )
        log_detail(
            f"-- {idx}: indx=({source_info['si'][idx]},"
            f"{source_info['sk'][idx]}), "
            f"inc=({source_info['sx_inc'][idx]:.6f},"
            f"{source_info['sz_inc'][idx]:.6f}){extra}",
            verbose,
        )


def _claim_stations(gd, stations, ni: int, nk: int, parallel):
    """Resolve station locations and merge unique claims across ranks."""
    local_st = resolve_stations(
        gd, stations, local_claim=True, global_shape=(ni, nk)
    )
    station_parts = (
        parallel.allgather(local_st["stations"])
        if parallel is not None else [local_st["stations"]]
    )
    claimed = {}
    for part in station_parts:
        for entry in part:
            name = entry["name"]
            if name in claimed:
                raise RuntimeError(
                    f"station {name!r} claimed by multiple processes"
                )
            claimed[name] = entry
    located_stations = [
        claimed[st["name"]] for st in stations if st["name"] in claimed
    ]
    skipped_stations = [
        st["name"] for st in stations if st["name"] not in claimed
    ]
    return {
        "stations": located_stations,
        "skipped": skipped_stations,
    }


def _warn_receiver_lines(cfg: SimulationConfig, ni: int, nk: int) -> None:
    for line in cfg.receiver_lines:
        outside = 0
        for ipt in range(line.count):
            gi = line.start[0] + ipt * line.increment[0]
            gk = line.start[1] + ipt * line.increment[1]
            if gi < 0 or gi >= ni or gk < 0 or gk >= nk:
                outside += 1
        if outside == 0 and line.count > 0:
            continue
        if outside == line.count:
            warnings.warn(
                f"receiver line {line.name!r} has no points inside "
                "calculation area; skipped",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"receiver line {line.name!r}: {outside} of {line.count} "
                "points outside calculation area skipped",
                RuntimeWarning,
                stacklevel=2,
            )


def _receiver_line_params(cfg: SimulationConfig, gd) -> list:
    """Build line parameter dicts with local point coordinates for C++."""
    lines = []
    for line in cfg.receiver_lines:
        d = line.to_dict()
        coords = []
        gi0, gk0 = int(gd.gi0), int(gd.gk0)
        for slot in range(int(d["count"])):
            gi = int(d["start_i"]) + slot * int(d["inc_i"])
            gk = int(d["start_k"]) + slot * int(d["inc_k"])
            if (gi >= gi0 and gi < gi0 + int(gd.ni) and
                    gk >= gk0 and gk < gk0 + int(gd.nk)):
                i = gi - gi0 + int(gd.fdx_nghosts)
                k = gk - gk0 + int(gd.fdz_nghosts)
                coords.append([
                    slot,
                    float(gd.x[k, i]),
                    float(gd.z[k, i]),
                ])
        d["coords"] = coords
        lines.append(d)
    return lines


def _prepare_boundary_data(cfg: SimulationConfig, inputs, md, dt: float,
                           parallel):
    boundary_params = (
        local_boundary_dict(cfg.boundaries, parallel.physical)
        if parallel is not None else cfg.boundaries.to_dict()
    )
    boundary_data = prepare_boundary(
        boundary_params, inputs, md, float(dt), parallel=parallel
    )
    return boundary_params, boundary_data


def _run_solver_chunks(sim, cfg: SimulationConfig, fd_tables, dt: float,
                       steps: int, writers, parallel, meta,
                       levels: WaveLevels) -> None:
    try:
        chunk_steps = int(cfg.output.chunk_steps)
        halo = HaloExchange(sim, parallel)
        if not halo.active:
            halo = None
        for start in range(0, int(steps), chunk_steps):
            n = min(chunk_steps, int(steps) - start)
            for it in range(start, start + n):
                run_time_step(sim, fd_tables, float(dt), it, levels,
                              halo=halo)
            local_chunk = sim.finish_chunk()
            chunk = gather_chunk_outputs(local_chunk, parallel, meta)
            if writers is not None and chunk is not None:
                writers.write(chunk)
    finally:
        if writers is not None:
            writers.close()


def _run_simulation(cfg: SimulationConfig, verbose: int,
                    parallel: Optional[ParallelContext]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    is_root = parallel is None or parallel.rank == 0
    set_log_enabled(is_root)
    log_info(f"running: {cfg.summary()}", verbose)
    if parallel is not None and not is_root:
        warnings.simplefilter("ignore")
    ni, nk = cfg.grid.shape

    # Parse and validate source/station inputs before grid setup.
    src_cfg, stations = _load_input_records(cfg)

    gd = prepare_grid(cfg, verbose=verbose, parallel=parallel)
    fd_tables = fd_mod.build_fd_tables()
    prepare_metric(cfg, gd, fd_tables=fd_tables, verbose=verbose,
                   parallel=parallel)
    inputs = SolverInputs.from_grid_and_fd(gd, fd_tables)
    md = prepare_medium(cfg, inputs, verbose=verbose, parallel=parallel)

    dt, t0, steps = resolve_time(cfg, inputs, md, verbose=verbose,
                                 parallel=parallel)

    source_info = _localize_sources(
        gd, src_cfg, ni, nk, parallel, t0, dt, fd_tables
    )
    station_res = _claim_stations(gd, stations, ni, nk, parallel)
    inputs.source = source_info["data"].to_dict()
    _log_source_localization(cfg, src_cfg, source_info, verbose)

    skipped_stations = list(station_res["skipped"])
    if skipped_stations:
        warnings.warn(
            "station(s) outside calculation area skipped: "
            + ", ".join(skipped_stations),
            RuntimeWarning,
            stacklevel=2,
        )
    _warn_receiver_lines(cfg, ni, nk)

    log_detail(
        f"outputs: station_file={cfg.station_file or '<none>'}, "
        f"stations={len(stations)}, located={len(station_res['stations'])}, "
        f"skipped={len(skipped_stations)}, lines={len(cfg.receiver_lines)}, "
        f"snapshots={len(cfg.snapshots)}",
        verbose,
    )
    boundary_params, boundary_data = _prepare_boundary_data(
        cfg, inputs, md, float(dt), parallel
    )
    params = {
        "dt": float(dt),
        "steps": int(steps),
        "t0": float(t0),
        "fused_rk": os.environ.get("CGFD2D_FUSED_RK", "1") != "0",
        "boundary": boundary_params,
        "boundary_data": boundary_data,
        "stations": station_res["stations"],
        "lines": _receiver_line_params(cfg, gd),
        "snapshots": [snap.to_dict() for snap in cfg.snapshots],
        "chunk_steps": int(cfg.output.chunk_steps),
    }

    snapshot_bytes = estimate_snapshot_bytes(cfg, int(steps))
    log_info(
        f"estimated snapshot storage: "
        f"{snapshot_bytes / (1024.0 * 1024.0):.2f} MiB",
        verbose,
    )
    log_info("start solver ...", verbose)
    md.rho_to_slow()
    device_buffers = allocate_device_buffers(inputs, md, params)
    core_abi = getattr(_core, "ABI_VERSION", None)
    if core_abi != ABI_VERSION:
        raise RuntimeError(
            "cgfd2d._cuda ABI mismatch (extension ABI " +
            repr(core_abi) + ", Python ABI " + str(ABI_VERSION) +
            "); rebuild the extension with "
            "`python3 setup.py build_ext --inplace`"
        )
    sim = _core.Simulation(
        inputs, md, params, device_buffers, ABI_VERSION
    )
    meta = sim.metadata()
    levels = WaveLevels.from_buffers(
        device_buffers, boundary_data, boundary_params,
        meta["ncmp"], int(inputs.nz), int(inputs.nx),
    )
    sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)
    validate_metadata(meta)
    meta = complete_parallel_metadata(meta, parallel)
    result = dict(meta)
    result["active_snapshots"] = len(meta["snapshots"])
    writers = OutputWriters(cfg, meta, src_cfg) if is_root else None
    t_preprocess = time.perf_counter() - t_start
    t_solve = time.perf_counter()
    _run_solver_chunks(
        sim, cfg, fd_tables, dt, steps, writers, parallel, meta, levels
    )
    t_solve = time.perf_counter() - t_solve
    result["timings"] = {
        "preprocess": t_preprocess,
        "solve": t_solve,
        "total": t_preprocess + t_solve,
    }
    if is_root:
        log_info(
            f"timing: preprocess={t_preprocess:.4f}s, solve={t_solve:.4f}s, "
            f"total={t_preprocess + t_solve:.4f}s",
            verbose,
        )
        log_detail(
            f"result: receivers={len(result.get('receivers', []))}, "
            f"lines={len(result.get('lines', []))}, "
            f"snapshots={len(result.get('snapshots', []))}, "
            f"steps={result.get('steps')}, ncmp={result.get('ncmp')}",
            verbose,
        )
        log_diagnostic(
            f"output directory: {cfg.output.directory}, "
            f"medium_type={result.get('medium_type')}, "
            f"visco_type={result.get('visco_type')}, "
            f"active_snapshots={result.get('active_snapshots')}",
            verbose,
        )
    return result


def run_simulation(cfg: SimulationConfig, verbose: int = 1) -> Dict[str, Any]:
    parallel = ParallelContext.create(cfg)
    return _run_simulation(cfg, verbose, parallel)
