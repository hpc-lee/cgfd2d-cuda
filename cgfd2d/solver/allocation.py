"""PyTorch-managed CUDA buffer allocation for the extension operators."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence

import torch

from ..parallel import local_rank_from_env, mpi_local_rank
from ..constants import (
    ACOUSTIC_WAVE_CMP,
    BASE_WAVE_CMP,
    MEDIUM_ACOUSTIC_ISO,
    is_gmb,
    is_viscoelastic_kind,
)
from .contract import solver_ncmp
from .scaling import (
    MAX_WAVE_CMP,
    MEDIUM_SCALE_BASE,
    MEDIUM_SCALE_INDEX,
    METRIC_SCALE_INDEX,
    SCALE_VECTOR_LEN,
    _to_gpu,
    quantize_half_cpu,
    tensor_scale,
)


def _select_device(inputs) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for the cgfd2d solver")
    env_rank = local_rank_from_env()
    if (bool(getattr(inputs, "mpi_launched", False))
            or int(getattr(inputs, "mpi_size", 1)) > 1
            or env_rank is not None):
        rank = int(getattr(inputs, "mpi_rank", 0))
        local = mpi_local_rank(rank)
        count = torch.cuda.device_count()
        if local < 0 or local >= count:
            raise RuntimeError(
                f"MPI local rank {local} has no visible CUDA device "
                f"(visible={count})"
            )
        torch.cuda.set_device(local)
    return torch.device("cuda", torch.cuda.current_device())


def allocate_device_buffers(inputs, md, params: Dict[str, Any],
                            lowmem_fp16: Optional[bool] = None,
                            wave_scales: Optional[Sequence[float]] = None
                            ) -> Dict[str, torch.Tensor]:
    """Allocate all persistent GPU arrays as torch tensors.

    The returned dictionary is kept alive by the caller/input object while
    the extension Simulation uses pointers into these tensors.
    """
    device = _select_device(inputs)
    if lowmem_fp16 is None:
        if "lowmem_fp16" in params:
            lowmem_fp16 = bool(params["lowmem_fp16"])
        else:
            lowmem_fp16 = (
                os.environ.get("CGFD2D_LOWMEM", "").strip().lower() == "fp16"
            )
    nx = int(inputs.nx)
    nz = int(inputs.nz)
    siz_icmp = nx * nz
    ncmp = solver_ncmp(md)
    nbase = (ACOUSTIC_WAVE_CMP if int(md.kind) == MEDIUM_ACOUSTIC_ISO
             else BASE_WAVE_CMP)

    buffers: Dict[str, torch.Tensor] = {}
    bdata = params["boundary_data"]
    pml_rows = bdata["pml"]

    # Four-layer state: wavefield rows and PML auxiliary rows are stored
    # separately for both storage precisions.
    core_layer_len = ncmp * siz_icmp
    aux_layer_len = 0
    for idim in range(2):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            ax = int(pd["ni2"]) - int(pd["ni1"]) + 1
            az = int(pd["nk2"]) - int(pd["nk1"]) + 1
            aux_layer_len += nbase * ax * az
    buffers["wave"] = torch.zeros(
        (4, core_layer_len),
        dtype=torch.float16 if lowmem_fp16 else torch.float32,
        device=device,
    )
    buffers["pml_aux"] = torch.zeros(
        (4, aux_layer_len), dtype=torch.float32, device=device
    )
    if lowmem_fp16:
        if wave_scales is None:
            raise RuntimeError("wave_scales are required for lowmem fp16")
        if len(wave_scales) != ncmp:
            raise RuntimeError("wave_scales length does not match components")
        scales_cpu = torch.ones(SCALE_VECTOR_LEN, dtype=torch.float32)
        for i in range(ncmp):
            scales_cpu[i] = float(wave_scales[i])
        for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
            src = getattr(inputs, name)
            sc = tensor_scale(src)
            scales_cpu[MAX_WAVE_CMP + METRIC_SCALE_INDEX[name]] = sc
            buffers[f"metric_{name}"] = quantize_half_cpu(src, sc).to(
                device=device
            )
        for name in md.component_names():
            src = md.raw_component(name)
            if name in MEDIUM_SCALE_INDEX:
                sc = tensor_scale(src)
                slot = MEDIUM_SCALE_INDEX[name]
                scales_cpu[MEDIUM_SCALE_BASE + slot] = sc
                buffers[f"medium_{name}"] = quantize_half_cpu(src, sc).to(
                    device=device
                )
            else:
                buffers[f"medium_{name}"] = _to_gpu(
                    src, torch.float32, device
                )
        if (is_viscoelastic_kind(md.kind)
                and is_gmb(getattr(md, "visco_kind", 0))):
            buffers["medium_wl"] = _to_gpu(md.wl, torch.float32, device)
        buffers["scales"] = scales_cpu.to(device=device).contiguous()
    else:
        # Metric arrays (full grid including ghosts).
        for name in ("jac", "xi_x", "xi_z", "zeta_x", "zeta_z"):
            buffers[f"metric_{name}"] = _to_gpu(
                getattr(inputs, name), torch.float32, device
            )
        # Medium components are already prepared by the solver setup stage.
        for name in md.component_names():
            buffers[f"medium_{name}"] = _to_gpu(
                md.raw_component(name), torch.float32, device
            )
        if (is_viscoelastic_kind(md.kind)
                and is_gmb(getattr(md, "visco_kind", 0))):
            buffers["medium_wl"] = _to_gpu(md.wl, torch.float32, device)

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
