"""PyTorch-managed CUDA buffers for the extension operators.

The CUDA kernels compute in place on raw device pointers; this module owns
all device allocations through torch.Tensor objects and hands their pointers
to the extension once when a Simulation is created.
"""

from __future__ import annotations

from typing import Any, Dict

import torch


def _to_gpu(value: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=dtype, copy=True).contiguous()
    return torch.as_tensor(value, dtype=dtype).to(device=device).contiguous()


def _select_device(inputs) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for the cgfd2d solver")
    if bool(getattr(inputs, "mpi_launched", False)) or int(
        getattr(inputs, "mpi_size", 1)
    ) > 1:
        rank = int(getattr(inputs, "mpi_rank", 0))
        count = torch.cuda.device_count()
        if rank < 0 or rank >= count:
            raise RuntimeError(
                f"MPI rank {rank} has no visible CUDA device (visible={count})"
            )
        torch.cuda.set_device(rank)
    return torch.device("cuda", torch.cuda.current_device())


def allocate_device_buffers(inputs, md, params: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Allocate all persistent GPU arrays as torch tensors.

    The returned dictionary is kept alive by the caller/input object while
    the extension Simulation uses pointers into these tensors.
    """
    device = _select_device(inputs)
    nx = int(inputs.nx)
    nz = int(inputs.nz)
    siz_icmp = nx * nz
    ncmp = 3 if int(md.kind) == 1 else 5

    buffers: Dict[str, torch.Tensor] = {}
    bdata = params["boundary_data"]
    pml_rows = bdata["pml"]

    # Unified four-layer state: each layer is a contiguous row containing the
    # wavefield component blocks followed by each active PML face's auxiliary
    # component blocks.
    layer_len = ncmp * siz_icmp
    for idim in range(2):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            ax = int(pd["ni2"]) - int(pd["ni1"]) + 1
            az = int(pd["nk2"]) - int(pd["nk1"]) + 1
            layer_len += ncmp * ax * az
    buffers["wave"] = torch.zeros(
        (4, layer_len), dtype=torch.float32, device=device
    )

    # Metric arrays (full grid including ghosts).
    for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
        buffers[f"metric_{name}"] = _to_gpu(
            getattr(inputs, name), torch.float32, device
        )

    # Cartesian 1-D metric derivative tables prepared by prepare_metric.
    for name in ("x_xi", "x_zt", "z_xi", "z_zt"):
        val = getattr(inputs, f"metric_cart_{name}", None)
        if val is None:
            val = torch.empty(0, dtype=torch.float32)
        buffers[f"metric_cart_{name}"] = _to_gpu(val, torch.float32, device)

    # Medium components are already prepared by the solver setup stage.
    for name in md.component_names():
        buffers[f"medium_{name}"] = _to_gpu(
            md.raw_component(name), torch.float32, device
        )

    # Source arrays/metadata (arrays may be empty when inactive).
    int_source_keys = {
        "it_begin", "it_end", "ext_num", "ext_indx",
    }
    source = getattr(inputs, "source", None) or {}
    for key in (
        "it_begin", "it_end", "ext_num", "ext_indx",
        "ext_coef", "Fx", "Fz", "Mxx", "Mzz", "Mxz",
    ):
        if key not in source:
            continue
        value = source[key]
        if isinstance(value, torch.Tensor):
            dtype = value.dtype
            if dtype not in (torch.int32, torch.float32):
                raise TypeError(
                    f"unsupported source tensor dtype for {key}: {dtype}"
                )
        else:
            dtype = torch.int32 if key in int_source_keys else torch.float32
        if isinstance(value, torch.Tensor) and value.numel() == 0:
            buffers[f"source_{key}"] = torch.empty(
                (0,), dtype=dtype, device=device
            )
        else:
            buffers[f"source_{key}"] = _to_gpu(value, dtype, device)

    # Boundary coefficient/mask arrays.
    buffers["boundary_vecVx2Vz"] = _to_gpu(
        bdata["vecVx2Vz"], torch.float32, device
    )
    buffers["boundary_ablexp_Ex"] = _to_gpu(
        bdata["ablexp_Ex"], torch.float32, device
    )
    buffers["boundary_ablexp_Ez"] = _to_gpu(
        bdata["ablexp_Ez"], torch.float32, device
    )
    for idim in range(2):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            prefix = f"boundary_pml_{idim}_{iside}"
            for key in ("A", "B", "D"):
                buffers[f"{prefix}_{key}"] = _to_gpu(
                    pd[key], torch.float32, device
                )

    # Finite-difference operator tables, preloaded once for all
    # (pair, stage, layer) combinations.
    fd = inputs.fd
    fdx_indx = fd.pair_fdx_indx[:, :, 0, :].contiguous()
    fdz_indx = fd.pair_fdz_indx.contiguous()
    buffers["fd_fdx_indx"] = _to_gpu(fdx_indx, torch.int32, device)
    buffers["fd_fdx_shift"] = _to_gpu(
        fdx_indx.to(torch.int64), torch.int64, device
    )
    buffers["fd_fdz_indx"] = _to_gpu(fdz_indx, torch.int32, device)
    buffers["fd_fdz_shift"] = _to_gpu(
        fdz_indx.to(torch.int64) * int(inputs.nx), torch.int64, device
    )
    buffers["fd_fdz_len"] = _to_gpu(
        fd.pair_fdz_len.contiguous(), torch.int32, device
    )

    # MPI halo send/receive buffers (only active for multiple ranks).
    if int(getattr(inputs, "mpi_size", 1)) > 1:
        xcount = ncmp * nz * 3
        zcount = ncmp * 3 * nx
        buffers["halo_send_x"] = torch.empty(
            (2, xcount), dtype=torch.float32, device=device
        )
        buffers["halo_recv_x"] = torch.empty(
            (2, xcount), dtype=torch.float32, device=device
        )
        buffers["halo_send_z"] = torch.empty(
            (2, zcount), dtype=torch.float32, device=device
        )
        buffers["halo_recv_z"] = torch.empty(
            (2, zcount), dtype=torch.float32, device=device
        )
    else:
        for key in ("halo_send_x", "halo_recv_x", "halo_send_z", "halo_recv_z"):
            buffers[key] = torch.empty((0,), dtype=torch.float32, device=device)

    # Sampling buffers: accumulate per chunk as [chunk_steps, points, ncmp];
    # bilinear weights are [points, ncmp, 4].
    nsta = len(params.get("stations", []))
    nline = sum(int(line.get("count", 0)) for line in params.get("lines", []))
    chunk_steps = int(params.get("chunk_steps", 10))
    max_points = nsta + nline
    raw_cap = (nsta * 4 + nline) * ncmp
    buffers["sample_index"] = torch.empty(
        (raw_cap,), dtype=torch.int32, device=device
    )
    buffers["sample_weights"] = torch.empty(
        (max_points, ncmp, 4), dtype=torch.float32, device=device
    )
    buffers["sample_accum"] = torch.empty(
        (chunk_steps, max_points, ncmp), dtype=torch.float32, device=device
    )

    # Point mask used by fused RK: bit 0 = source, bit 1 = PML.
    mask_cpu = torch.zeros(nz * nx, dtype=torch.uint8)
    mask_view = mask_cpu.view(nz, nx)
    for idim in range(2):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            mask_view[
                int(pd["nk1"]):int(pd["nk2"]) + 1,
                int(pd["ni1"]):int(pd["ni2"]) + 1,
            ] |= 2
    ext_indx = source.get("ext_indx")
    ext_num = source.get("ext_num")
    max_ext = int(source.get("max_ext", 0))
    unique_idx = torch.empty(0, dtype=torch.int64)
    if ext_indx is not None and ext_num is not None and max_ext > 0:
        ei = torch.as_tensor(ext_indx).reshape(-1).to(dtype=torch.int64)
        en = torch.as_tensor(ext_num).reshape(-1).to(dtype=torch.int64)
        total_ext = int(en.numel()) * max_ext
        if en.numel() > 0 and ei.numel() > 0:
            valid = torch.zeros(total_ext, dtype=torch.bool)
            for i, num in enumerate(en.tolist()):
                if num > 0:
                    valid[i * max_ext:i * max_ext + int(num)] = True
            idx = ei[:total_ext][valid]
            if idx.numel() > 0:
                mask_cpu[idx.long()] |= 1
                unique_idx = torch.unique(idx, sorted=True)
    buffers["source_mask"] = _to_gpu(mask_cpu, torch.uint8, device)
    buffers["source_combine_index"] = _to_gpu(
        unique_idx.to(torch.int32), torch.int32, device
    )

    # Snapshot frame staging tensors, shape [max_frames, ncomp, frame_elems].
    steps = int(params.get("steps", 0))
    ni_l = int(inputs.ni)
    nk_l = int(inputs.nk)
    gi0_l = int(getattr(inputs, "gi0", 0))
    gk0_l = int(getattr(inputs, "gk0", 0))
    global_ni = int(getattr(inputs, "global_ni", ni_l))
    global_nk = int(getattr(inputs, "global_nk", nk_l))
    is_acoustic = int(md.kind) == 1
    for si, snap in enumerate(params.get("snapshots", [])):
        start_i = int(snap["start_i"])
        start_k = int(snap["start_k"])
        count_i = int(snap["count_i"])
        count_k = int(snap["count_k"])
        inc_i = int(snap["inc_i"])
        inc_k = int(snap["inc_k"])
        gi_list = []
        for n1 in range(count_i):
            gi = start_i + n1 * inc_i
            if 0 <= gi < global_ni:
                gi_list.append(gi)
            if gi > global_ni - 1:
                break
        gk_list = []
        for n3 in range(count_k):
            gk = start_k + n3 * inc_k
            if 0 <= gk < global_nk:
                gk_list.append(gk)
            if gk > global_nk - 1:
                break
        local_ni = sum(1 for gi in gi_list if gi0_l <= gi < gi0_l + ni_l)
        local_nk = sum(1 for gk in gk_list if gk0_l <= gk < gk0_l + nk_l)
        ncomp = 0
        if int(snap.get("save_velocity", 0)) == 1:
            ncomp += 2
        if int(snap.get("save_stress", 0)) == 1:
            ncomp += 1 if is_acoustic else 3
        if int(snap.get("save_strain", 0)) == 1 and not is_acoustic:
            ncomp += 3
        it1 = int(snap.get("time_start", 0))
        dit = int(snap.get("time_incre", 1))
        max_frames = 0
        if dit > 0 and steps > 0:
            for cs in range(0, steps, chunk_steps):
                ce = min(steps, cs + chunk_steps)
                cnt = 0
                for it in range(cs, ce):
                    if it < it1:
                        continue
                    if (it - it1) % dit == 0 and (it - it1) // dit <= (
                        steps - it1
                    ) // dit:
                        cnt += 1
                max_frames = max(max_frames, cnt)
        frame_elems = local_ni * local_nk
        if ncomp > 0 and max_frames > 0 and frame_elems > 0:
            buffers[f"snapshot_{si}_frames"] = torch.empty(
                (max_frames, ncomp, frame_elems),
                dtype=torch.float32,
                device=device,
            )
        else:
            buffers[f"snapshot_{si}_frames"] = torch.empty(
                (0,), dtype=torch.float32, device=device
            )

    return buffers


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
    ncmp = 3 if int(md.kind) == 1 else 5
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
    medium_kind = _scalar_int(md.kind)
    steps = int(params["steps"])
    chunk_steps = int(params.get("chunk_steps", 10))
    dt = float(params["dt"])
    t0 = float(params.get("t0", 0.0))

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
        int(getattr(inputs, "metric_cart", 0)),
        medium_kind, steps, chunk_steps,
        1 if bool(params.get("fused_rk", True)) else 0,
        src_total, src_max_nt, src_max_stage, src_max_ext,
        src_force, src_moment, combine_count,
        1 if top_free else 0,
        int(buffers["sample_index"].numel()),
        accum_stride,
    ]
    vf: list[float] = [dt, t0]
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

    # PML face geometry and wavefield auxiliary block offsets.
    aux_layer_off = ncmp * siz_icmp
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
                aux_layer_off += ncmp * aux_siz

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

    add("wave", expected=4 * aux_layer_off)
    for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
        add(f"metric_{name}", expected=siz_icmp)
    for name in ("x_xi", "x_zt", "z_xi", "z_zt"):
        expected = None
        if int(getattr(inputs, "metric_cart", 0)) == 1:
            expected = ni if name in ("x_xi", "x_zt") else nk
        add(f"metric_cart_{name}", required=False, expected=expected)
    component_names = list(md.component_names())
    medium_keys = [
        "rho", "kappa", "lambda", "mu",
        "c11", "c13", "c15", "c33", "c35", "c55",
    ]
    if medium_kind == 1:
        active_medium = {"rho", "kappa"}
    elif medium_kind == 2:
        active_medium = {"rho", "lambda", "mu"}
    elif medium_kind == 3:
        active_medium = {"rho", "c11", "c13", "c33", "c55"}
    else:
        active_medium = {"rho", "c11", "c13", "c15", "c33", "c35", "c55"}
    if set(component_names) != active_medium:
        raise RuntimeError("medium component names do not match medium kind")
    for name in medium_keys:
        if name in active_medium:
            add(f"medium_{name}", expected=siz_icmp)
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
    for key in snap_ptr_keys:
        add(key, required=False)
    return vi, vf, ptrs, names
