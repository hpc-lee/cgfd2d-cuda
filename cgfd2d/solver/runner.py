"""High-level orchestration of the CUDA 2D elastic solver."""

from __future__ import annotations

from ..numeric import f32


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
                 halo=None) -> None:
    """Run one RK stage in the required operator/halo order."""
    nstages = int(fd_tables.num_rk_stages)
    stage_kind = _stage_kind(istage, nstages)
    dt32 = f32(float(dt))
    coef_b = f32(float(dt32) * float(fd_tables.rk_b[istage]))
    if halo is not None:
        halo.begin()
    sim.onestage(it, istage)
    if stage_kind in (STAGE_FIRST, STAGE_MIDDLE):
        coef_a = f32(float(dt32) * float(fd_tables.rk_a[istage]))
        sim.rk_combine(coef_a, coef_b, stage_kind)
    else:
        sim.rk_combine(0.0, coef_b, STAGE_FINAL)
        sim.apply_ablexp()
    if halo is not None:
        halo.send(stage_kind)
        halo.finish(stage_kind)


def run_time_step(sim, fd_tables, dt: float, it: int, halo=None) -> None:
    """Advance one time step using the Python orchestration loop."""
    for istage in range(int(fd_tables.num_rk_stages)):
        run_rk_stage(sim, fd_tables, dt, it, istage, halo=halo)
    sim.sample_step(it)
    sim.zero_edge()
    sim.rotate_levels()


def run_chunks(sim, fd_tables, dt: float, steps: int, chunk_steps: int,
               on_chunk=None, halo=None):
    """Run the time loop in output chunks and return the chunk list."""
    chunks = []
    for start in range(0, int(steps), int(chunk_steps)):
        n = min(int(chunk_steps), int(steps) - start)
        for it in range(start, start + n):
            run_time_step(sim, fd_tables, float(dt), it, halo=halo)
        chunk = sim.finish_chunk()
        chunks.append(chunk)
        if on_chunk is not None:
            on_chunk(chunk)
    return chunks
