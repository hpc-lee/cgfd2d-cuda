"""High-level orchestration of the 2D elastic solver."""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional
import warnings

import torch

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
from .scaling import scale_from_max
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


def _check_core_abi() -> None:
    core_abi = getattr(_core, "ABI_VERSION", None)
    if core_abi != ABI_VERSION:
        raise RuntimeError(
            "cgfd2d._cuda ABI mismatch (extension ABI " +
            repr(core_abi) + ", Python ABI " + str(ABI_VERSION) +
            "); rebuild the extension with "
            "`python3 setup.py build_ext --inplace`"
        )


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
    lowmem = bool(sim.lowmem())
    if halo is not None:
        halo.begin()
    if fused:
        sim.onestage(it, istage, float(coef_a), float(coef_b), stage_kind)
        if lowmem:
            if stage_kind == STAGE_MIDDLE:
                sim.lowmem_rk_combine_tmp(float(coef_a))
            elif stage_kind == STAGE_FINAL:
                levels.apply_ablexp()
        else:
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
    if sim.lowmem():
        sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs, levels.aux_end,
        )
    else:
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


def _all_finite(tensor) -> bool:
    return bool(_core.all_finite(tensor))


def _check_lowmem_finite(levels: WaveLevels, completed_steps: int) -> None:
    active = levels.pre
    if int(active.numel()) > 0 and not _all_finite(active):
        raise RuntimeError(
            "CGFD2D_LOWMEM=fp16: non-finite value in active wavefield layer "
            f"at chunk end (completed steps={completed_steps})"
        )
    aux = getattr(levels, "aux_pre", None)
    if aux is not None and int(aux.numel()) > 0 and not _all_finite(aux):
        raise RuntimeError(
            "CGFD2D_LOWMEM=fp16: non-finite value in active PML auxiliary "
            f"layer at chunk end (completed steps={completed_steps})"
        )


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
            if sim.lowmem():
                _check_lowmem_finite(levels, start + n)
            local_chunk = sim.finish_chunk()
            chunk = gather_chunk_outputs(local_chunk, parallel, meta)
            if writers is not None and chunk is not None:
                writers.write(chunk)
    finally:
        if writers is not None:
            writers.close()


def _source_peak_step(inputs) -> int:
    """Return the global time-step index of the largest source wavelet value."""
    src = getattr(inputs, "source", None) or {}
    it_begin = src.get("it_begin")
    if it_begin is None:
        return 0
    try:
        ib = torch.as_tensor(it_begin).detach().cpu().reshape(-1)
    except Exception:
        return 0
    total_number = int(src.get("total_number", 0) or 0)
    max_nt = int(src.get("max_nt", 0) or 0)
    max_stage = int(src.get("max_stage", 0) or 0)
    peak = 0
    for key in ("Fx", "Fz", "Mxx", "Mzz", "Mxz"):
        arr = src.get(key)
        if arr is None:
            continue
        t = torch.as_tensor(arr).detach().abs().to(torch.float32).cpu()
        if t.numel() == 0:
            continue
        if (t.ndim == 1 and total_number > 0 and max_nt > 0 and
                max_stage > 0 and
                t.numel() == total_number * max_nt * max_stage):
            t = t.reshape(total_number, max_nt, max_stage)
        if t.ndim == 3:
            per_src = t.amax(dim=2)
            for i in range(int(per_src.shape[0])):
                idx = int(per_src[i].argmax().item())
                base = int(ib[i].item()) if i < ib.numel() else 0
                peak = max(peak, base + idx)
        else:
            idx = int(t.reshape(-1).argmax().item())
            base = int(ib.max().item()) if ib.numel() else 0
            peak = max(peak, base + idx)
    return max(0, peak)


_PRESCAN_STORED_LIMIT = float(1 << 12)
_PRESCAN_RESCALE_CHUNK = 1 << 22


def _source_component_max(src, keys) -> float:
    best = 0.0
    for key in keys:
        arr = src.get(key)
        if arr is None:
            continue
        t = torch.as_tensor(arr).detach()
        if int(t.numel()) == 0:
            continue
        t = t.to(device="cpu", dtype=torch.float32).abs()
        best = max(best, float(t.max().item()))
    return best


def _source_initial_scales(inputs, md, parallel=None) -> list[float]:
    """Conservative initial wave scales from source array magnitudes."""
    src = getattr(inputs, "source", None) or {}
    force_max = _source_component_max(src, ("Fx", "Fz"))
    moment_max = _source_component_max(src, ("Mxx", "Mzz", "Mxz"))
    if parallel is not None and getattr(parallel, "size", 1) > 1:
        force_max = parallel.allreduce_max(force_max)
        moment_max = parallel.allreduce_max(moment_max)
    vel_scale = scale_from_max(force_max)
    stress_scale = scale_from_max(moment_max)
    if int(md.kind) == 1:
        return [vel_scale, vel_scale, stress_scale]
    return [vel_scale, vel_scale, stress_scale, stress_scale, stress_scale]


def _wave_peaks_prescan(inputs, md, params, boundary_params,
                        boundary_data, fd_tables, dt: float, steps: int,
                        parallel, verbose: int):
    """Estimate per-component wavefield peaks using low-memory buffers.

    The calibration run stores the wavefield in scaled FP16 (with per-component
    dynamic rescaling while the amplitude grows) so that the pre-scan itself
    never allocates the full FP32 solver buffers.
    """
    ncmp = 3 if int(md.kind) == 1 else 5
    initial_scales = _source_initial_scales(inputs, md, parallel)
    scan_params = dict(params)
    scan_params["stations"] = []
    scan_params["lines"] = []
    scan_params["snapshots"] = []
    scan_params["lowmem_fp16"] = True
    scan_buffers = allocate_device_buffers(
        inputs, md, scan_params, lowmem_fp16=True,
        wave_scales=initial_scales,
    )
    _check_core_abi()
    scan_sim = _core.Simulation(
        inputs, md, scan_params, scan_buffers, ABI_VERSION
    )
    meta = scan_sim.metadata()
    ncmp = int(meta["ncmp"])
    nz = int(inputs.nz)
    nx = int(inputs.nx)
    levels = WaveLevels.from_buffers(
        scan_buffers, boundary_data, boundary_params, ncmp, nz, nx
    )
    scan_sim.set_levels(
        levels.pre, levels.tmp, levels.rhs, levels.end,
        levels.aux_pre, levels.aux_tmp, levels.aux_rhs, levels.aux_end,
    )
    halo = HaloExchange(scan_sim, parallel)
    if not halo.active:
        halo = None
    nscan_pct = max(1, int(steps * 0.01)) if steps > 0 else 0
    source_peak = _source_peak_step(inputs)
    if parallel is not None and getattr(parallel, "size", 1) > 1:
        source_peak = int(max(parallel.allgather(source_peak)))
    log_detail(f"lowmem source peak step={source_peak}", verbose)
    nscan = min(int(steps), max(nscan_pct, source_peak + nscan_pct))
    if steps <= 0:
        nscan = 0
    core_len = ncmp * nz * nx
    peaks = [0.0] * ncmp
    cur_scales = list(initial_scales)
    scales_tensor = scan_buffers["scales"]
    nstages = int(fd_tables.num_rk_stages)
    for it in range(nscan):
        for istage in range(nstages):
            run_rk_stage(
                scan_sim, fd_tables, float(dt), it, istage, levels,
                halo=halo,
            )
        wave = levels.wave
        siz_icmp = int(nz) * int(nx)
        reductions = []
        for row in range(4):
            row_view = wave[row]
            for c in range(ncmp):
                comp_slice = row_view[c * siz_icmp:(c + 1) * siz_icmp]
                reductions.append(comp_slice.max())
                reductions.append(comp_slice.min())
        vals = torch.stack(reductions).to("cpu").tolist()
        if any(not math.isfinite(float(v)) for v in vals):
            raise RuntimeError(
                "CGFD2D_LOWMEM=fp16: non-finite value during prescan "
                f"(step={it})"
            )
        local_max = [0.0] * ncmp
        for row in range(4):
            for c in range(ncmp):
                k = (row * ncmp + c) * 2
                v = max(abs(float(vals[k])), abs(float(vals[k + 1])))
                if v > local_max[c]:
                    local_max[c] = v
        if parallel is not None and getattr(parallel, "size", 1) > 1:
            global_max = [
                parallel.allreduce_max(local_max[c]) for c in range(ncmp)
            ]
        else:
            global_max = local_max
        for c in range(ncmp):
            true_peak = global_max[c] * cur_scales[c]
            if true_peak > peaks[c]:
                peaks[c] = true_peak
            if global_max[c] > _PRESCAN_STORED_LIMIT:
                ratio = global_max[c] / _PRESCAN_STORED_LIMIT
                shift = int(math.ceil(math.log2(ratio)))
                if shift < 1:
                    shift = 1
                factor = 2.0 ** (-shift)
                base = c * siz_icmp
                for row in range(4):
                    row_view = wave[row]
                    for off in range(0, siz_icmp, _PRESCAN_RESCALE_CHUNK):
                        end = min(siz_icmp, off + _PRESCAN_RESCALE_CHUNK)
                        row_view[base + off:base + end].mul_(factor)
                cur_scales[c] *= float(1 << shift)
                scales_tensor[c].fill_(float(cur_scales[c]))
        levels.rotate_levels()
        scan_sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs, levels.aux_end,
        )
    if parallel is not None and getattr(parallel, "size", 1) > 1:
        parts = parallel.allgather(peaks)
        peaks = [max(float(p[c]) for p in parts) for c in range(ncmp)]
    wave = None
    reductions = None
    vals = None
    row_view = None
    comp_slice = None
    local_max = None
    global_max = None
    del halo, levels, scan_sim, scan_buffers
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    scales = [scale_from_max(p) for p in peaks]
    log_detail(
        f"lowmem fp16 prescan: steps={nscan}, peaks={peaks}, scales={scales}",
        verbose,
    )
    return scales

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
    lowmem_fp16 = (
        os.environ.get("CGFD2D_LOWMEM", "").strip().lower() == "fp16"
    )
    params = {
        "dt": float(dt),
        "steps": int(steps),
        "t0": float(t0),
        "fused_rk": os.environ.get("CGFD2D_FUSED_RK", "1") != "0",
        "lowmem_fp16": lowmem_fp16,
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
    if lowmem_fp16:
        wave_scales = _wave_peaks_prescan(
            inputs, md, params, boundary_params, boundary_data,
            fd_tables, float(dt), int(steps), parallel, verbose,
        )
        device_buffers = allocate_device_buffers(
            inputs, md, params, lowmem_fp16=True, wave_scales=wave_scales
        )
    else:
        device_buffers = allocate_device_buffers(inputs, md, params)
    _check_core_abi()
    sim = _core.Simulation(
        inputs, md, params, device_buffers, ABI_VERSION
    )
    meta = sim.metadata()
    levels = WaveLevels.from_buffers(
        device_buffers, boundary_data, boundary_params,
        meta["ncmp"], int(inputs.nz), int(inputs.nx),
    )
    if lowmem_fp16:
        sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs, levels.aux_end,
        )
    else:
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
