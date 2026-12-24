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

    # Medium components: convert rho to slowness once in the shared host
    # container, then upload the full local grid including ghosts.
    md.rho_to_slow()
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

    # Compact sampling buffers (upper bound; actual owned count is smaller).
    nsta = len(params.get("stations", []))
    nline = sum(int(line.get("count", 0)) for line in params.get("lines", []))
    cap = (nsta * 4 + nline) * ncmp
    buffers["sample_index"] = torch.empty(
        (cap,), dtype=torch.int32, device=device
    )
    buffers["sample_raw"] = torch.empty(
        (cap,), dtype=torch.float32, device=device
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
    total_ext = 0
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
                mask_cpu[idx] |= 1
    buffers["source_mask"] = _to_gpu(mask_cpu, torch.uint8, device)
    buffers["source_combine_index"] = torch.empty(
        (total_ext,), dtype=torch.int32, device=device
    )

    return buffers
