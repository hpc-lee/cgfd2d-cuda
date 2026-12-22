"""Interface contract between the Python runner and the C++ extension.

The pybind11 boundary exchanges plain dictionaries (metadata, halo plans and
output chunks).  This module keeps the expected key sets in one place so
Python-side consumers and tests can detect drift from the C++ bindings.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

METADATA_KEYS = frozenset({
    "steps", "ncmp", "medium_type", "visco_type", "is_acoustic",
    "cmp_names", "receivers", "lines", "snapshots",
})
RECEIVER_META_KEYS = frozenset({
    "name", "x", "z", "di", "dk", "i", "k", "owned", "lam0", "mu0",
})
LINE_META_KEYS = frozenset({
    "name", "seq", "nr", "recv_seq", "recv_x", "recv_z", "local_slots",
})
SNAPSHOT_META_KEYS = frozenset({
    "name", "i1", "k1", "ni", "nk", "di", "dk", "it1", "dit",
    "i1_to_glob", "k1_to_glob", "out_vel", "out_stress", "out_strain",
    "is_acoustic",
})
HALO_PLAN_KEYS = frozenset({
    "active", "ncmp", "neighbors", "nx", "nz", "xcount", "zcount",
})
CHUNK_KEYS = frozenset({
    "start_step", "nsteps", "times", "receivers", "receiver_slots",
    "lines", "line_slots", "snapshots",
})
SNAPSHOT_CHUNK_BASE_KEYS = frozenset({
    "index", "name", "local_active", "local_i0", "local_k0",
    "local_ni", "local_nk", "times",
})
SNAPSHOT_FIELD_KEYS = frozenset({
    "Vx", "Vz", "Txx", "Tzz", "Txz", "Tii", "Exx", "Ezz", "Exz",
})
SNAPSHOT_META_FIELD_KEYS = frozenset({
    "index", "name", "times", "local_active", "local_i0", "local_k0",
    "local_ni", "local_nk",
})


def snapshot_fields(info: Dict[str, Any]) -> tuple:
    """Return the snapshot data keys implied by a metadata snapshot entry."""
    fields = []
    if int(info.get("out_vel", 0)) == 1:
        fields.extend(("Vx", "Vz"))
    if int(info.get("out_stress", 0)) == 1:
        if int(info.get("is_acoustic", 0)) == 1:
            fields.append("Tii")
        else:
            fields.extend(("Txx", "Tzz", "Txz"))
    if (int(info.get("out_strain", 0)) == 1 and
            int(info.get("is_acoustic", 0)) == 0):
        fields.extend(("Exx", "Ezz", "Exz"))
    return tuple(fields)


def _check_keys(obj: Any, expected: Iterable[str], where: str) -> None:
    if not isinstance(obj, dict):
        raise RuntimeError(f"{where}: expected a dict, got {type(obj)}")
    got = set(obj)
    expected = set(expected)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise RuntimeError(
            f"{where}: interface keys mismatch; missing={missing}, "
            f"extra={extra}"
        )


def validate_metadata(meta: Any) -> None:
    _check_keys(meta, METADATA_KEYS, "metadata")
    for i, rec in enumerate(meta["receivers"]):
        _check_keys(rec, RECEIVER_META_KEYS, f"metadata.receivers[{i}]")
    for i, line in enumerate(meta["lines"]):
        _check_keys(line, LINE_META_KEYS, f"metadata.lines[{i}]")
    for i, snap in enumerate(meta["snapshots"]):
        _check_keys(snap, SNAPSHOT_META_KEYS, f"metadata.snapshots[{i}]")


def validate_halo_plan(plan: Any) -> None:
    _check_keys(plan, HALO_PLAN_KEYS, "halo_plan")
    if len(plan["neighbors"]) != 4:
        raise RuntimeError("halo_plan.neighbors must have 4 entries")


def validate_chunk(chunk: Any, meta: Dict[str, Any]) -> None:
    _check_keys(chunk, CHUNK_KEYS, "chunk")
    for i, snap in enumerate(chunk["snapshots"]):
        info = meta["snapshots"][int(snap["index"])]
        expected = set(SNAPSHOT_CHUNK_BASE_KEYS) | set(snapshot_fields(info))
        _check_keys(snap, expected, f"chunk.snapshots[{i}]")
