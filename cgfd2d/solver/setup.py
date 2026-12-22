"""Grid, metric, and medium setup helpers."""

from __future__ import annotations

import torch

from .. import _cuda as _core
from .. import grid as grid_mod
from ..io import media as media_io
from ..gmb import apply_gmb_coefficients

from ..config.models import SimulationConfig
from .inputs import SolverInputs
from ..io import netcdf as io_netcdf
from .progress import log_detail, log_diagnostic, log_info


def _gather_blocks(parallel, tensors):
    """Gather local physical blocks to rank 0 and assemble global arrays."""
    if parallel is None:
        return tensors
    local = dict(tensors)
    gathered = parallel.gather_to_root(local)
    if parallel.rank != 0:
        return None
    out = {}
    for name in local:
        arr = torch.zeros((parallel.partition.global_nk,
                           parallel.partition.global_ni),
                          dtype=torch.float32)
        for rank, item in enumerate(gathered):
            if item is None:
                continue
            ix, iz = parallel.partition.coords(rank)
            gi0, gk0, ni, nk = parallel.partition.block(ix, iz)
            arr[gk0:gk0 + nk, gi0:gi0 + ni] = torch.as_tensor(
                item[name], dtype=torch.float32
            )
        out[name] = arr
    return out


def _prepare_grid_local(cfg: SimulationConfig, parallel, verbose: int = 1):
    ni, nk = cfg.grid.shape
    grid_cfg = cfg.grid
    log_info("allocate grid vars ...", verbose)
    if grid_cfg.type == "cartesian":
        log_info("generate cartesian grid in code ...", verbose)
    else:
        log_info("import grid vars ...", verbose)
    gd, padded = grid_mod.generate_local_grid(
        grid_cfg, parallel.gi0, parallel.ni, parallel.gk0, parallel.nk,
        parallel.physical, (ni, nk),
    )
    parallel.attach_grid(gd)
    gd.global_xmin = parallel.allreduce_min(gd.xmin)
    gd.global_xmax = parallel.allreduce_max(gd.xmax)
    gd.global_zmin = parallel.allreduce_min(gd.zmin)
    gd.global_zmax = parallel.allreduce_max(gd.zmax)
    if cfg.metric.type == "calculate":
        gd._padded_coords = padded
    else:
        del padded
    log_detail(
        f"grid: type={grid_cfg.type}, local_shape=({parallel.ni},{parallel.nk}), "
        f"global_shape=({ni},{nk}), local_bounds="
        f"x[{float(gd.xmin):g},{float(gd.xmax):g}] "
        f"z[{float(gd.zmin):g},{float(gd.zmax):g}]",
        verbose,
    )
    log_diagnostic(
        f"grid export: enabled={cfg.output.export_grid}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if cfg.output.export_grid:
        log_info("export coord to file ...", verbose)
        glob = _gather_blocks(parallel, {
            "x": grid_mod.export_coord_x(gd),
            "z": grid_mod.export_coord_z(gd),
        })
        if parallel.rank == 0:
            io_netcdf.write_coord_file(
                cfg.output.grid_directory, glob["x"], glob["z"], ni, nk
            )
    else:
        log_info("do not export coord", verbose)
    return gd


def prepare_grid(cfg: SimulationConfig, verbose: int = 1,
                 parallel=None) -> grid_mod.Grid:
    if parallel is not None:
        return _prepare_grid_local(cfg, parallel, verbose)
    ni, nk = cfg.grid.shape
    log_info("allocate grid vars ...", verbose)
    grid_cfg = cfg.grid
    if grid_cfg.type == "cartesian":
        log_info("generate cartesian grid in code ...", verbose)
    else:
        log_info("import grid vars ...", verbose)
    gd = grid_mod.build_grid(grid_cfg)
    log_detail(
        f"grid: type={grid_cfg.type}, shape=({ni},{nk}), "
        f"total_shape=({gd.nx},{gd.nz}), bounds="
        f"x[{float(gd.xmin):g},{float(gd.xmax):g}] "
        f"z[{float(gd.zmin):g},{float(gd.zmax):g}]",
        verbose,
    )
    log_diagnostic(
        f"grid export: enabled={cfg.output.export_grid}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )

    if cfg.output.export_grid:
        log_info("export coord to file ...", verbose)
        io_netcdf.write_coord_file(
            cfg.output.grid_directory,
            grid_mod.export_coord_x(gd),
            grid_mod.export_coord_z(gd),
            ni,
            nk,
        )
    else:
        log_info("do not export coord", verbose)
    return gd


def _prepare_metric_local(cfg: SimulationConfig, gd: grid_mod.Grid,
                          parallel, fd_tables=None, verbose: int = 1):
    ni, nk = cfg.grid.shape
    metric_cfg = cfg.metric
    log_info("prepare metric ...", verbose)
    log_detail(
        f"metric: type={metric_cfg.type}, "
        f"directory={metric_cfg.directory or '<none>'}",
        verbose,
    )
    log_diagnostic(
        f"metric export: enabled={cfg.output.export_metric}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if metric_cfg.type == "calculate":
        log_info("calculate metrics ...", verbose)
        padded = getattr(gd, "_padded_coords", None)
        if padded is None:
            raise RuntimeError("local metric preparation requires padded coords")
        x_pad, z_pad = padded
        try:
            if fd_tables is not None:
                grid_mod.calc_metric_local(
                    gd, x_pad, z_pad,
                    coef=fd_tables.fdc_coef, indx=fd_tables.fdc_indx,
                )
            else:
                grid_mod.calc_metric_local(gd, x_pad, z_pad)
        finally:
            if hasattr(gd, "_padded_coords"):
                delattr(gd, "_padded_coords")
    else:
        log_info("import metric file ...", verbose)
        grid_mod.import_metric_local(gd, metric_cfg.directory)
    if cfg.output.export_metric:
        log_info("export metric to file ...", verbose)
        glob = _gather_blocks(parallel, grid_mod.export_metric(gd))
        if parallel.rank == 0:
            io_netcdf.write_metric_file(
                cfg.output.grid_directory, glob, ni, nk
            )
    else:
        log_info("do not export metric", verbose)


def prepare_metric(cfg: SimulationConfig, gd: grid_mod.Grid,
                   fd_tables=None, verbose: int = 1,
                   parallel=None) -> None:
    if parallel is not None:
        _prepare_metric_local(cfg, gd, parallel, fd_tables, verbose)
        return
    ni, nk = cfg.grid.shape
    metric_cfg = cfg.metric
    log_info("prepare metric ...", verbose)
    log_detail(
        f"metric: type={metric_cfg.type}, "
        f"directory={metric_cfg.directory or '<none>'}",
        verbose,
    )
    log_diagnostic(
        f"metric export: enabled={cfg.output.export_metric}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if metric_cfg.type == "calculate":
        log_info("calculate metrics ...", verbose)
        if fd_tables is not None:
            grid_mod.calc_metric(
                gd, fd_tables.fdc_coef, fd_tables.fdc_indx
            )
        else:
            grid_mod.calc_metric(gd)
    else:
        log_info("import metric file ...", verbose)
        metric = io_netcdf.read_metric_file(metric_cfg.directory)
        grid_mod.import_metric(gd, metric)

    if cfg.output.export_metric:
        log_info("export metric to file ...", verbose)
        io_netcdf.write_metric_file(
            cfg.output.grid_directory,
            grid_mod.export_metric(gd),
            ni,
            nk,
        )
    else:
        log_info("do not export metric", verbose)


def prepare_medium(cfg: SimulationConfig, inputs: SolverInputs,
                   verbose: int = 1, parallel=None) -> _core.Medium:
    ni, nk = cfg.grid.shape
    log_info("allocate media vars ...", verbose)
    med_cfg = cfg.medium
    visco_cfg = med_cfg.viscoelastic
    medium_kind = int(med_cfg.kind)
    if visco_cfg is not None:
        visco_kind = int(visco_cfg.kind)
        nmaxwell = int(visco_cfg.number_of_maxwell)
        qs_freq = float(visco_cfg.Qs_freq)
        refer_freq = float(visco_cfg.reference_frequency)
        min_freq = float(visco_cfg.min_frequency)
        max_freq = float(visco_cfg.max_frequency)
    else:
        visco_kind = 0
        nmaxwell = 0
        qs_freq = 0.0
        refer_freq = 0.0
        min_freq = 0.0
        max_freq = 0.0
    way = med_cfg.input
    log_detail(
        f"medium: type={med_cfg.type}, kind={medium_kind}, input={way}, "
        f"equivalent_method={med_cfg.equivalent_method}",
        verbose,
    )
    if visco_cfg is not None:
        log_detail(
            f"viscoelastic: type={visco_cfg.type}, "
            f"Qs_freq={qs_freq:g}, nmaxwell={nmaxwell}",
            verbose,
        )
    params = {
        "kind": medium_kind,
        "visco_kind": visco_kind,
        "nmaxwell": nmaxwell,
        "Qs_freq": qs_freq,
        "refer_freq": refer_freq,
        "min_freq": min_freq,
        "max_freq": max_freq,
        "input": way,
        "equivalent_method": med_cfg.equivalent_method,
    }
    if way == "code":
        log_info("generate simple medium in code ...", verbose)
    elif way == "import":
        log_info("import discrete medium file ...", verbose)
        params["directory"] = med_cfg.directory
        io_netcdf.attach_imported_medium_components(inputs, params)
    elif way == "grid":
        log_info("read and discretize grid medium file ...", verbose)
        params["grid_file"] = med_cfg.grid_file
        if parallel is not None:
            global_xmin = float(inputs.global_xmin)
            global_xmax = float(inputs.global_xmax)
            params["global_xmin"] = global_xmin
            params["global_xmax"] = global_xmax
        else:
            global_xmin = float(inputs.xmin)
            global_xmax = float(inputs.xmax)
        params["grid_model"] = media_io.read_grid_media_file(
            med_cfg.grid_file, float(inputs.xmin), float(inputs.xmax),
            global_xmin, global_xmax,
        )
    elif way == "layer":
        raise ValueError(
            "medium.input 'layer' is no longer supported by the simulation; "
            "convert the .md2lay file with 'cgfd2d-prepare-medium layer'"
        )
    else:
        raise ValueError(f"Unsupported medium input: {way}")

    md = _core.build_medium(inputs, params)
    if (medium_kind == 5 and visco_cfg is not None
            and int(visco_cfg.kind) == 2):
        # GMB relaxation coefficients are one-time setup; computed in Python.
        apply_gmb_coefficients(md, refer_freq, min_freq, max_freq)
    if cfg.output.export_medium:
        log_info("export discrete medium to file ...", verbose)
        components = md.export()
        log_diagnostic(
            f"medium components: {', '.join(components)} -> "
            f"{cfg.output.medium_directory}",
            verbose,
        )
        # Serial blocks are already global; MPI gathers them on rank 0 for
        # output only.
        glob = _gather_blocks(parallel, components)
        if parallel is None or parallel.rank == 0:
            io_netcdf.write_media_file(
                cfg.output.medium_directory, glob, ni, nk
            )
    else:
        log_info("do not export medium", verbose)
    return md
