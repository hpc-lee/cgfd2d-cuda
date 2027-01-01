"""Simulation ABI version and flat pointer-table setup."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..constants import (
    ACOUSTIC_WAVE_CMP,
    BASE_WAVE_CMP,
    MEDIUM_ACOUSTIC_ISO,
    MEDIUM_ELASTIC_ANISO,
    MEDIUM_ELASTIC_ISO,
    MEDIUM_ELASTIC_VTI,
    MEDIUM_VISCOELASTIC_ISO,
    is_gmb,
    is_graves,
    is_viscoelastic_kind,
)
from .contract import solver_ncmp
from .scaling import SCALE_VECTOR_LEN

ABI_VERSION = 5


def _scalar_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def _buffer_ptr(
    buffers: Dict[str, torch.Tensor],
    key: str,
    *,
    required: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[int, int]:
    tensor = buffers.get(key)
    if tensor is None:
        if required:
            raise RuntimeError(f"missing device buffer: {key}")
        return 0, 0
    if not tensor.is_cuda:
        raise RuntimeError(f"device buffer is not on CUDA: {key}")
    if not tensor.is_contiguous():
        raise RuntimeError(f"device buffer is not contiguous: {key}")
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"device buffer {key} has dtype {tensor.dtype}, expected {dtype}"
        )
    numel = int(tensor.numel())
    if numel == 0:
        return 0, 0
    return int(tensor.data_ptr()), numel


def simulation_setup(
    inputs, md, params: Dict[str, Any], buffers: Dict[str, torch.Tensor]
) -> tuple[list[int], list[float], list[int], list[str]]:
    """Flatten primitive setup metadata and device pointers for the extension.

    The extension receives only integer/double vectors, tensor addresses and
    plain names; no Python dictionaries or torch-specific conversion lives in
    C++.
    """
    ncmp = solver_ncmp(md)
    medium_kind = _scalar_int(md.kind)
    nbase = (ACOUSTIC_WAVE_CMP if medium_kind == MEDIUM_ACOUSTIC_ISO
             else BASE_WAVE_CMP)
    visco_kind = int(getattr(md, "visco_kind", 0))
    nmaxwell = int(getattr(md, "nmaxwell", 0))
    qs_freq = float(getattr(
        md, "visco_Qs_freq", params.get("Qs_freq", 0.0)
    ))
    ni = int(inputs.ni)
    nk = int(inputs.nk)
    nx = int(inputs.nx)
    nz = int(inputs.nz)
    siz_icmp = nx * nz
    source = getattr(inputs, "source", None) or {}
    boundary = params["boundary"]
    bdata = params["boundary_data"]
    pml_rows = bdata["pml"]
    top_free = int(boundary["z_top"]["free_surf"]) == 1
    steps = int(params["steps"])
    chunk_steps = int(params.get("chunk_steps", 10))
    dt = float(params["dt"])
    t0 = float(params.get("t0", 0.0))
    lowmem = bool(params.get("lowmem_fp16", False))
    wave_tensor = buffers.get("wave")
    if wave_tensor is not None and wave_tensor.dtype == torch.float16:
        lowmem = True

    src_total = _scalar_int(source.get("total_number", 0))
    src_max_nt = _scalar_int(source.get("max_nt", 0))
    src_max_stage = _scalar_int(source.get("max_stage", 0))
    src_max_ext = _scalar_int(source.get("max_ext", 0))
    src_force = _scalar_int(source.get("force_actived", 0))
    src_moment = _scalar_int(source.get("moment_actived", 0))
    chunk_accum = buffers["sample_accum"]
    if int(chunk_accum.numel()) > 0 and int(chunk_accum.numel()) % chunk_steps == 0:
        accum_stride = int(chunk_accum.numel()) // chunk_steps
    else:
        accum_stride = 0
    combine_tensor = buffers.get("source_combine_index")
    combine_count = (
        int(combine_tensor.numel())
        if combine_tensor is not None and src_total > 0
        else 0
    )

    vi: list[int] = [
        ni, nk, nx, nz,
        int(inputs.ni1), int(inputs.ni2), int(inputs.nk1), int(inputs.nk2),
        int(inputs.fdx_nghosts), int(inputs.fdz_nghosts),
        int(getattr(inputs, "global_ni", ni)),
        int(getattr(inputs, "global_nk", nk)),
        int(getattr(inputs, "gi0", 0)),
        int(getattr(inputs, "gk0", 0)),
        int(getattr(inputs, "mpi_rank", 0)),
        int(getattr(inputs, "mpi_size", 1)),
        1 if bool(getattr(inputs, "mpi_launched", False)) else 0,
        int(getattr(inputs, "neigh_x_low", -1)),
        int(getattr(inputs, "neigh_x_high", -1)),
        int(getattr(inputs, "neigh_z_low", -1)),
        int(getattr(inputs, "neigh_z_high", -1)),
        medium_kind, visco_kind, nmaxwell, steps, chunk_steps,
        src_total, src_max_nt, src_max_stage, src_max_ext,
        src_force, src_moment, combine_count,
        1 if top_free else 0,
        int(buffers["sample_index"].numel()),
        accum_stride,
        1 if lowmem else 0,
    ]
    vf: list[float] = [dt, t0, qs_freq]
    names: list[str] = []

    # Finite-difference operator metadata.
    fd = inputs.fd
    fdx_len = fd.pair_fdx_len.to(torch.int64).cpu()
    fdz_len = fd.pair_fdz_len.to(torch.int64).cpu()
    fdx_indx = fd.pair_fdx_indx.to(torch.int64).cpu()
    fdz_indx = fd.pair_fdz_indx.to(torch.int64).cpu()
    num_pairs = int(fd.num_of_pairs)
    num_stages = int(fd.num_rk_stages)
    num_fdz_op = int(fd.num_of_fdz_op)
    if (tuple(fdx_len.shape) != (num_pairs, num_stages, 1) or
            tuple(fdz_len.shape) != (num_pairs, num_stages, num_fdz_op) or
            tuple(fdx_indx.shape) != (num_pairs, num_stages, 1, 5) or
            tuple(fdz_indx.shape) != (num_pairs, num_stages, num_fdz_op, 5)):
        raise RuntimeError("fd table shape mismatch")
    vi.extend([num_pairs, num_fdz_op])
    vi.extend(int(x) for x in fdx_len.reshape(-1).tolist())

    def _dir(first: int) -> int:
        if first == -1:
            return 0
        if first == -3:
            return 1
        raise RuntimeError("unexpected DRP stencil orientation")

    fdx_dirs = []
    for ip in range(num_pairs):
        for ist in range(num_stages):
            fdx_dirs.append(_dir(int(fdx_indx[ip, ist, 0, 0])))
    vi.extend(fdx_dirs)
    vi.extend(int(x) for x in fdz_len.reshape(-1).tolist())
    fdz_dirs = []
    fdz_last = []
    for ip in range(num_pairs):
        for ist in range(num_stages):
            kdir = _dir(int(fdz_indx[ip, ist, num_fdz_op - 1, 0]))
            fdz_dirs.append(kdir)
            for ilay in range(num_fdz_op):
                ln = int(fdz_len[ip, ist, ilay])
                fdz_last.append(int(fdz_indx[ip, ist, ilay, ln - 1]))
    vi.extend(fdz_dirs)
    vi.extend(fdz_last)

    # PML face geometry and wavefield auxiliary block offsets.  The
    # viscoelastic decoupled formulation applies PML only to the base
    # elastic wavefield, so PML auxiliary blocks store nbase components.
    aux_base_len = nbase * siz_icmp
    aux_layer_off = aux_base_len
    for idim in range(2):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            is_pml = int(pd["is_pml"])
            num_layers = int(pd["num_layers"])
            pni1, pni2 = int(pd["ni1"]), int(pd["ni2"])
            pnk1, pnk2 = int(pd["nk1"]), int(pd["nk2"])
            aux_siz = (pni2 - pni1 + 1) * (pnk2 - pnk1 + 1)
            positions = [icmp * aux_siz if is_pml == 1 else 0 for icmp in range(5)]
            layer_offset = aux_layer_off if is_pml == 1 else 0
            vi.extend([
                is_pml, num_layers, pni1, pni2, pnk1, pnk2,
                positions[0], positions[1], positions[2], positions[3],
                positions[4], layer_offset,
            ])
            if is_pml == 1:
                aux_layer_off += nbase * aux_siz

    core_layer_len = ncmp * siz_icmp
    pml_aux_layer_len = aux_layer_off - aux_base_len

    # Stations: names, integer (i,k) and float (x,z,di,dk).
    stations = params.get("stations", [])
    vi.append(len(stations))
    for st in stations:
        names.append(str(st["name"]))
        vi.extend([int(st["i"]), int(st["k"])])
        vf.extend([
            float(st["x"]), float(st["z"]),
            float(st["di"]), float(st["dk"]),
        ])

    # Receiver lines: six header integers, then coordinate slots.
    lines = params.get("lines", [])
    vi.append(len(lines))
    for line in lines:
        names.append(str(line["name"]))
        coords = line.get("coords", [])
        vi.extend([
            int(line["start_i"]), int(line["start_k"]),
            int(line["inc_i"]), int(line["inc_k"]),
            int(line["count"]), len(coords),
        ])
        for coord in coords:
            vi.append(int(coord[0]))
            vf.extend([float(coord[1]), float(coord[2])])

    # Snapshots: name and 12 integers including GPU staging buffer numel.
    snapshots = params.get("snapshots", [])
    vi.append(len(snapshots))
    snap_ptr_keys = []
    for sn, snap in enumerate(snapshots):
        names.append(str(snap["name"]))
        key = f"snapshot_{sn}_frames"
        snap_ptr_keys.append(key)
        numel = int(buffers[key].numel()) if key in buffers else 0
        vi.extend([
            int(snap["start_i"]), int(snap["start_k"]),
            int(snap["count_i"]), int(snap["count_k"]),
            int(snap["inc_i"]), int(snap["inc_k"]),
            int(snap["time_start"]), int(snap["time_incre"]),
            int(snap["save_velocity"]), int(snap["save_stress"]),
            int(snap["save_strain"]), numel,
        ])

    # Device tensor address table in fixed order.
    nsta_count = len(params.get("stations", []))
    nline_count = sum(
        int(line.get("count", 0)) for line in params.get("lines", [])
    )
    max_points = nsta_count + nline_count
    raw_cap = (nsta_count * 4 + nline_count) * ncmp
    ptrs: list[int] = []

    def add(key: str, *, required: bool = True,
            dtype: torch.dtype = torch.float32,
            expected: int | None = None) -> int:
        addr, numel = _buffer_ptr(
            buffers, key, required=required, dtype=dtype
        )
        if expected is not None and numel != expected:
            if required or numel != 0:
                raise RuntimeError(
                    f"device buffer {key} has {numel} elements, "
                    f"expected {expected}"
                )
        ptrs.append(addr)
        return numel

    wave_dtype = torch.float16 if lowmem else torch.float32
    coef_dtype = torch.float16 if lowmem else torch.float32
    wave_expected = 4 * core_layer_len
    add("wave", dtype=wave_dtype, expected=wave_expected)
    for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
        add(f"metric_{name}", dtype=coef_dtype, expected=siz_icmp)
    component_names = list(md.component_names())
    medium_keys = [
        "rho", "kappa", "lambda", "mu",
        "c11", "c13", "c15", "c33", "c35", "c55",
    ]
    if medium_kind == MEDIUM_ACOUSTIC_ISO:
        active_medium = {"rho", "kappa"}
    elif medium_kind == MEDIUM_ELASTIC_ISO:
        active_medium = {"rho", "lambda", "mu"}
    elif medium_kind == MEDIUM_ELASTIC_VTI:
        active_medium = {"rho", "c11", "c13", "c33", "c55"}
    elif medium_kind == MEDIUM_ELASTIC_ANISO:
        active_medium = {"rho", "c11", "c13", "c15", "c33", "c35", "c55"}
    elif medium_kind == MEDIUM_VISCOELASTIC_ISO:
        active_medium = {"rho", "lambda", "mu"}
        if is_graves(visco_kind):
            active_medium.add("Qs")
        elif is_gmb(visco_kind):
            active_medium.update(("Qp", "Qs"))
            for m in range(nmaxwell):
                active_medium.add(f"Ylam{m + 1}")
                active_medium.add(f"Ymu{m + 1}")
        else:
            raise RuntimeError(
                "viscoelastic medium requires viscoelastic kind 1 or 2")
    else:
        raise RuntimeError(f"unsupported medium kind: {medium_kind}")
    if set(component_names) != active_medium:
        raise RuntimeError("medium component names do not match medium kind")
    for name in medium_keys:
        if name in active_medium:
            add(f"medium_{name}", dtype=coef_dtype, expected=siz_icmp)
        else:
            ptrs.append(0)
    src_next = src_total * src_max_ext
    src_ntime = src_total * src_max_nt * src_max_stage
    add("source_mask", dtype=torch.uint8, expected=siz_icmp)
    add("source_combine_index", required=False, dtype=torch.int32)
    add("source_it_begin", dtype=torch.int32, expected=src_total)
    add("source_it_end", dtype=torch.int32, expected=src_total)
    add("source_ext_num", dtype=torch.int32, expected=src_total)
    add("source_ext_indx", dtype=torch.int32, expected=src_next)
    add("source_ext_coef", expected=src_next)
    add("source_Fx", expected=src_ntime)
    add("source_Fz", expected=src_ntime)
    add("source_Mxx", expected=src_ntime)
    add("source_Mzz", expected=src_ntime)
    add("source_Mxz", expected=src_ntime)
    if top_free:
        add("boundary_vecVx2Vz", expected=nx * 4)
    else:
        add("boundary_vecVx2Vz", required=False)
    add("boundary_ablexp_Ex", required=False, expected=nx)
    add("boundary_ablexp_Ez", required=False, expected=nz)
    for idim in range(2):
        for iside in range(2):
            prefix = f"boundary_pml_{idim}_{iside}"
            pd = pml_rows[idim][iside]
            active = int(pd["is_pml"]) == 1
            expected = int(pd["num_layers"]) + 1 if active else None
            for key in ("A", "B", "D"):
                add(f"{prefix}_{key}", required=active,
                    expected=expected)
    fdx_n = num_pairs * num_stages * 5
    fdz_n = fdx_n * num_fdz_op
    fd_sizes = {
        "fd_fdx_indx": fdx_n,
        "fd_fdx_shift": fdx_n,
        "fd_fdz_indx": fdz_n,
        "fd_fdz_shift": fdz_n,
        "fd_fdz_len": num_pairs * num_stages * num_fdz_op,
    }
    for key, expected in fd_sizes.items():
        add(key, dtype=torch.int64 if "shift" in key else torch.int32,
            expected=expected)
    mpi_size = int(getattr(inputs, "mpi_size", 1))
    xcount = ncmp * nz * 3
    zcount = ncmp * 3 * nx
    halo_sizes = {
        "halo_send_x": 2 * xcount,
        "halo_recv_x": 2 * xcount,
        "halo_send_z": 2 * zcount,
        "halo_recv_z": 2 * zcount,
    }
    for key, expected in halo_sizes.items():
        add(key, required=mpi_size > 1, expected=expected)
    add("sample_index", dtype=torch.int32, expected=raw_cap)
    add("sample_weights", required=False,
        expected=max_points * ncmp * 4)
    add("sample_accum", expected=chunk_steps * max_points * ncmp)
    add("pml_aux", required=True, dtype=torch.float32,
        expected=4 * pml_aux_layer_len)
    add("scales", required=False, dtype=torch.float32,
        expected=(SCALE_VECTOR_LEN if lowmem else None))
    for key in snap_ptr_keys:
        add(key, required=False)
    extra_keys: list[str] = []
    if is_viscoelastic_kind(medium_kind) and is_gmb(visco_kind):
        extra_keys = ["Qp", "Qs", "wl"]
        for m in range(nmaxwell):
            extra_keys.extend([f"Ylam{m + 1}", f"Ymu{m + 1}"])
    elif is_viscoelastic_kind(medium_kind) and is_graves(visco_kind):
        extra_keys = ["Qs"]
    def _medium_dtype(name: str) -> torch.dtype:
        if not lowmem:
            return torch.float32
        if name == "wl" or name.startswith("Ylam") or name.startswith("Ymu"):
            return torch.float32
        return torch.float16
    for name in extra_keys:
        expected = nmaxwell if name == "wl" else siz_icmp
        add(f"medium_{name}", dtype=_medium_dtype(name), expected=expected)
    return vi, vf, ptrs, names
