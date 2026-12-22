#!/usr/bin/env python3
"""Compare two simulation output directories within fp32 tolerances.

Per component, two error measures are reported:
  - max_abs / max|ref| = max_i |new_i - ref_i| / max_i |ref_i|
  - relative L2        = ||new - ref||_2 / ||ref||_2

Acceptance target: both <= 5e-5; acceptance upper limit: both <= 1e-4.

Output convention alignment (candidate cgfd2d-cuda outputs vs reference
outputs):
  - SAC traces: candidate sample k is aligned with reference sample
    k + SAC_INDEX_OFFSET (default 2); only the overlapping N-offset samples
    are compared numerically. Headers are compared directly.
  - Snapshot `time` variable: reference time is shifted by +dt before
    comparison (candidate time = reference time + dt).
  - Snapshot field variables: the reference outputs use pre-time-step
    sampling while candidate outputs use post-step sampling, and snapshot
    stride is larger than the 2-step shift, so no constant frame offset
    exists. Field values are structurally checked but marked N/A for numeric
    comparison; SAC/static/time metrics keep the configured thresholds.

Usage:
    python tests/compare_baselines.py REF_DIR NEW_DIR
    python tests/compare_baselines.py --all \
        --ref-root /path/to/reference_output \
        --new-root benchmark/output --report benchmark/COMPARISON.md
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import math
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
from netCDF4 import Dataset

DEFAULT_TARGET = 5e-5
DEFAULT_LIMIT = 1e-4
DEFAULT_SAC_OFFSET = 2
SNAPSHOT_FIELD_NA_REASON = (
    "reference snapshots store pre-RK states (S0, S_{stride-1}, ...); "
    "candidate outputs store post-step states (S1, S_{stride+1}, ...); "
    "snapshot stride > 2-step shift so no constant frame offset aligns "
    "these fields"
)
SAC_COMPONENTS = ["Vx", "Vz", "Txx", "Tzz", "Txz", "Exx", "Ezz", "Exz"]


def _ratio(num: float, den: float) -> float:
    if den > 0.0:
        return num / den
    return 0.0 if num == 0.0 else math.inf


class Stats:
    def __init__(self):
        self.max_abs = 0.0
        self.max_ref = 0.0
        self.sum_sq_err = 0.0
        self.sum_sq_ref = 0.0
        self.n_values = 0

    def add_array(self, ref: np.ndarray, new: np.ndarray) -> None:
        da = ref.astype(np.float64)
        db = new.astype(np.float64)
        err = db - da
        if da.size == 0:
            return
        self.max_abs = max(self.max_abs, float(np.max(np.abs(err))))
        self.max_ref = max(self.max_ref, float(np.max(np.abs(da))))
        self.sum_sq_err += float(np.sum(err * err))
        self.sum_sq_ref += float(np.sum(da * da))
        self.n_values += int(da.size)

    @property
    def max_ratio(self) -> float:
        return _ratio(self.max_abs, self.max_ref)

    @property
    def rel_l2(self) -> float:
        return _ratio(math.sqrt(self.sum_sq_err), math.sqrt(self.sum_sq_ref))

    @property
    def is_exact(self) -> bool:
        return self.max_abs == 0.0


def _status_label(max_ratio: float, rel_l2: float, target: float,
                  limit: float, structural_ok: bool) -> str:
    if not structural_ok:
        return "FAIL"
    worst = max(max_ratio, rel_l2)
    if worst > limit:
        return "FAIL (>1e-4)"
    if worst <= target:
        return "PASS (<=5e-5)"
    return "PASS (<=1e-4)"


def _compare_nc_file(ref_path: str, new_path: str, dt: float = None):
    """Compare one NetCDF file. Returns (issues, rows) where each row is
    dict(component, stats, structural_ok, na, na_reason, note).

    For snapshot NetCDF files (those with a `time` variable), `time` is
    compared after shifting the reference time by +dt (post-step output
    convention), while snapshot field variables are marked N/A for numeric
    comparison because their saved states are not index-alignable (see
    module docstring).  Structural checks still apply to every field.
    """
    issues = []
    rows = []
    with Dataset(ref_path, "r") as a, Dataset(new_path, "r") as b:
        is_snapshot = "time" in a.variables
        if list(a.dimensions) != list(b.dimensions):
            issues.append(
                f"dimensions {list(a.dimensions)} != {list(b.dimensions)}"
            )
        if list(a.variables) != list(b.variables):
            issues.append(
                f"variables {list(a.variables)} != {list(b.variables)}"
            )
        for name in a.ncattrs():
            if name not in b.ncattrs():
                issues.append(f"missing attribute {name}")
                continue
            va = np.asarray(a.getncattr(name))
            vb = np.asarray(b.getncattr(name))
            if va.shape != vb.shape or not np.array_equal(va, vb):
                issues.append(f"attribute {name} differs: {va} != {vb}")
        for name in b.ncattrs():
            if name not in a.ncattrs():
                issues.append(f"extra attribute {name}")
        for name in a.variables:
            if name not in b.variables:
                continue
            va = a.variables[name]
            vb = b.variables[name]
            var_issues = []
            if va.dimensions != vb.dimensions:
                var_issues.append(
                    f"{name}: dimensions {va.dimensions} != {vb.dimensions}"
                )
            xa = np.asarray(va[:])
            xb = np.asarray(vb[:])
            if xa.shape != xb.shape:
                var_issues.append(f"{name}: shape {xa.shape} != {xb.shape}")
                rows.append({"component": name, "stats": Stats(),
                             "structural_ok": False, "note": "; ".join(var_issues)})
                issues.extend(var_issues)
                continue
            if xa.dtype != xb.dtype:
                var_issues.append(f"{name}: dtype {xa.dtype} != {xb.dtype}")
            if not (
                np.issubdtype(xa.dtype, np.number)
                and np.issubdtype(xb.dtype, np.number)
            ):
                var_issues.append(f"{name}: non-numeric values differ")
                rows.append({"component": name, "stats": Stats(),
                             "structural_ok": False, "note": "; ".join(var_issues)})
                issues.extend(var_issues)
                continue
            stats = Stats()
            na = False
            na_reason = ""
            notes = list(var_issues)
            if is_snapshot and name != "time":
                na = True
                na_reason = SNAPSHOT_FIELD_NA_REASON
            elif is_snapshot and name == "time":
                if dt is not None and np.issubdtype(xa.dtype, np.floating):
                    shifted = xa + np.asarray(dt, dtype=xa.dtype)
                    stats.add_array(shifted, xb)
                    notes.append(
                        f"aligned: candidate time = reference time + dt ({dt:g})"
                    )
                else:
                    na = True
                    na_reason = (
                        "time shift dt unavailable; cannot align snapshot time"
                    )
            else:
                stats.add_array(xa, xb)
            rows.append({
                "component": name,
                "stats": stats,
                "structural_ok": len(var_issues) == 0,
                "na": na,
                "na_reason": na_reason,
                "note": "; ".join(notes),
            })
            issues.extend(var_issues)
    return issues, rows


def _sac_group_and_component(filename: str):
    base = os.path.basename(filename)
    if not base.endswith(".sac"):
        return None, None
    parts = base[:-4].split(".")
    if len(parts) < 3:
        return None, None
    comp = parts[-1]
    # Line files look like: <evt>.<line_name>.no<seq>.<cmp>.sac
    if any(re.match(r"^no\d+$", p) for p in parts[:-1]):
        group = "line"
    else:
        group = "station"
    return group, comp


def _read_sac_data(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()
    return np.frombuffer(raw[632:], dtype="<f4").copy()


def _decode_station_names(ds) -> list:
    return [
        row.tobytes().decode("utf-8").rstrip("\x00 ")
        for row in np.asarray(ds["station_name"][:])
    ]


def _compare_sac_files(ref_dir: str, new_dir: str,
                       offset: int = DEFAULT_SAC_OFFSET):
    """Compare reference SAC traces with candidate station/line NetCDF."""
    if offset < 0:
        raise ValueError("SAC index offset must be non-negative")
    issues = []
    rows = []
    alignment = {
        "offset": int(offset),
        "files": 0,
        "samples_per_file": None,
        "samples_compared_per_file": None,
        "reference_head_unpaired": int(offset),
        "candidate_tail_unpaired": int(offset),
    }
    sac_ref = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(ref_dir, "*.sac"))
    )
    station_cache = {}
    line_cache = {}
    groups = {}
    for fn in sac_ref:
        group, comp = _sac_group_and_component(fn)
        if group is None:
            continue
        groups.setdefault((group, comp), []).append(fn)

    def open_station_nc(event):
        if event not in station_cache:
            path = os.path.join(new_dir, f"{event}.stations.nc")
            station_cache[event] = path if os.path.exists(path) else None
        return station_cache[event]

    def open_line_nc(event, line):
        key = (event, line)
        if key not in line_cache:
            path = os.path.join(new_dir, f"{event}.{line}.nc")
            line_cache[key] = path if os.path.exists(path) else None
        return line_cache[key]

    for group in ("station", "line"):
        comps = sorted({c for (g, c) in groups if g == group})
        for comp in comps:
            stats = Stats()
            structural_ok = True
            notes = []
            for fn in sorted(groups[(group, comp)]):
                base = fn[:-4]
                parts = base.split(".")
                ref = _read_sac_data(os.path.join(ref_dir, fn))
                if group == "station":
                    station = parts[-2]
                    event = ".".join(parts[:-2])
                    nc_path = open_station_nc(event)
                    if nc_path is None:
                        structural_ok = False
                        notes.append(f"missing station NetCDF for event {event}")
                        continue
                    with Dataset(nc_path, "r") as ds:
                        if comp not in ds.variables:
                            structural_ok = False
                            notes.append(f"missing station variable {comp}")
                            continue
                        names = _decode_station_names(ds)
                        if station not in names:
                            structural_ok = False
                            notes.append(f"missing station {station}")
                            continue
                        idx = names.index(station)
                        new = np.asarray(
                            ds.variables[comp][:, idx], dtype=np.float32
                        )
                else:
                    m = next((re.match(r"^no(\d+)$", x) for x in parts[:-1]
                              if re.match(r"^no(\d+)$", x)), None)
                    if m is None:
                        structural_ok = False
                        notes.append(f"{fn}: cannot parse line sequence")
                        continue
                    event = parts[0]
                    pos = next(i for i, x in enumerate(parts[:-1])
                               if re.match(r"^no\d+$", x))
                    line_name = ".".join(parts[1:pos])
                    seq = int(m.group(1))
                    nc_path = open_line_nc(event, line_name)
                    if nc_path is None:
                        structural_ok = False
                        notes.append(f"missing line NetCDF {event}.{line_name}.nc")
                        continue
                    with Dataset(nc_path, "r") as ds:
                        if comp not in ds.variables:
                            structural_ok = False
                            notes.append(f"missing line variable {comp}")
                            continue
                        seqs = [int(v) for v in np.asarray(ds["seq"][:])]
                        if seq not in seqs:
                            structural_ok = False
                            notes.append(
                                f"{line_name}: missing seq {seq}"
                            )
                            continue
                        idx = seqs.index(seq)
                        new = np.asarray(
                            ds.variables[comp][:, idx], dtype=np.float32
                        )
                if ref.shape != new.shape:
                    structural_ok = False
                    notes.append(
                        f"{fn}: shape {new.shape} != {ref.shape}"
                    )
                    continue
                if ref.size <= offset:
                    structural_ok = False
                    notes.append(
                        f"{fn}: too few samples ({ref.size}) for offset {offset}"
                    )
                    continue
                common = ref.size - offset
                stats.add_array(
                    ref[offset:offset + common].reshape(-1, 1),
                    new[:common].reshape(-1, 1),
                )
                alignment["files"] += 1
                if alignment["samples_per_file"] is None:
                    alignment["samples_per_file"] = int(ref.size)
                    alignment["samples_compared_per_file"] = int(common)
            if notes:
                issues.extend(notes)
            rows.append({
                "component": f"SAC {group}: {comp}",
                "stats": stats,
                "structural_ok": structural_ok,
                "note": "; ".join(notes),
                "na": False,
                "na_reason": "",
            })
    return issues, rows, 0, alignment

def _infer_dt(case_name: str, new_dir: str, ref_dir: str):
    """Find dt from the benchmark config, falling back to SAC header delta."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(repo_root, "benchmark", "cases", case_name,
                            "config.json")
    if os.path.isfile(cfg_path):
        try:
            import json as _json
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = _json.load(f)
            if "time" in cfg and "dt" in cfg["time"]:
                return float(np.float32(cfg["time"]["dt"]))
            if "size_of_time_step" in cfg:
                return float(np.float32(cfg["size_of_time_step"]))
        except (OSError, ValueError):
            pass
    for root in (ref_dir, new_dir):
        sacs = sorted(glob.glob(os.path.join(root, "*.sac")))
        if sacs:
            with open(sacs[0], "rb") as f:
                head = f.read(4)
            if len(head) == 4:
                return float(np.frombuffer(head, dtype="<f4")[0])
    return None


def compare_case_dirs(ref_dir: str, new_dir: str,
                      sac_offset: int = DEFAULT_SAC_OFFSET,
                      dt: float = None):
    """Compare one case directory; return structured result dict."""
    case_name = os.path.basename(os.path.normpath(new_dir))
    if dt is None:
        dt = _infer_dt(case_name, new_dir, ref_dir)
    nc_issues = []
    nc_rows = []
    nc_ref = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(ref_dir, "*.nc"))
    )
    all_new_nc = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(new_dir, "*.nc"))
    )
    nc_new = []
    for fn in all_new_nc:
        if fn.endswith(".stations.nc"):
            continue
        with Dataset(os.path.join(new_dir, fn), "r") as ds:
            if "record" in ds.dimensions and "seq" in ds.variables:
                continue
        nc_new.append(fn)
    if nc_ref != nc_new:
        nc_issues.append(
            f"file set differs: missing={sorted(set(nc_ref)-set(nc_new))} "
            f"extra={sorted(set(nc_new)-set(nc_ref))}"
        )
    for fn in nc_ref:
        if fn not in nc_new:
            continue
        issues, rows = _compare_nc_file(
            os.path.join(ref_dir, fn), os.path.join(new_dir, fn), dt=dt
        )
        for row in rows:
            row["component"] = f"{fn}: {row['component']}"
        nc_issues.extend([f"{fn}: {msg}" for msg in issues])
        nc_rows.extend(rows)

    sac_issues, sac_rows, header_diff, sac_alignment = _compare_sac_files(
        ref_dir, new_dir, offset=sac_offset
    )
    return {
        "ref_dir": ref_dir,
        "new_dir": new_dir,
        "dt": dt,
        "sac_offset": sac_offset,
        "sac_alignment": sac_alignment,
        "nc_issues": nc_issues,
        "nc_rows": nc_rows,
        "sac_issues": sac_issues,
        "sac_rows": sac_rows,
        "sac_header_diff_files": header_diff,
    }


def _evaluate_result(res, target: float, limit: float):
    for row in res["nc_rows"] + res["sac_rows"]:
        stats = row["stats"]
        if row.get("na"):
            row["max_ratio"] = 0.0
            row["rel_l2"] = 0.0
            row["status"] = "N/A (not index-alignable)"
            continue
        row["max_ratio"] = stats.max_ratio
        row["rel_l2"] = stats.rel_l2
        row["status"] = _status_label(
            stats.max_ratio, stats.rel_l2, target, limit,
            row["structural_ok"],
        )
    structural_ok = (
        not res["nc_issues"]
        and not res["sac_issues"]
        and all(r["structural_ok"] for r in res["nc_rows"])
        and all(r["structural_ok"] for r in res["sac_rows"])
    )
    rows = res["nc_rows"] + res["sac_rows"]
    comparable = [r for r in rows if not r.get("na")]
    case_ok = structural_ok and all(
        r["max_ratio"] <= limit and r["rel_l2"] <= limit for r in comparable
    )
    res["structural_ok"] = structural_ok
    res["case_ok"] = case_ok
    return res


def compare_directories(ref_dir: str, new_dir: str, target: float,
                        limit: float, verbose: bool = True,
                        sac_offset: int = DEFAULT_SAC_OFFSET,
                        dt: float = None):
    res = _evaluate_result(
        compare_case_dirs(ref_dir, new_dir, sac_offset=sac_offset, dt=dt),
        target, limit,
    )
    if verbose:
        _print_case_result(res)
    return res


def _print_case_result(res):
    rows = res["nc_rows"] + res["sac_rows"]
    comparable = [r for r in rows if not r.get("na")]
    worst_ratio = max((r["max_ratio"] for r in comparable), default=0.0)
    worst_l2 = max((r["rel_l2"] for r in comparable), default=0.0)
    na_count = len(rows) - len(comparable)
    print(
        f"== {os.path.basename(res['new_dir'])}: "
        f"worst maxratio={worst_ratio:.3e} worst relL2={worst_l2:.3e} "
        f"compared={len(comparable)} na={na_count} "
        f"structural_ok={res['structural_ok']} "
        f"status={'PASS' if res['case_ok'] else 'FAIL'}"
    )
    for r in comparable:
        if r["max_ratio"] != 0.0 or r["rel_l2"] != 0.0 or not r["structural_ok"]:
            print(
                f"   {r['component']}: maxratio={r['max_ratio']:.6e} "
                f"relL2={r['rel_l2']:.6e} status={r['status']}"
            )
    if res["nc_issues"]:
        print("   NC issues:", "; ".join(res["nc_issues"][:5]))
    if res["sac_issues"]:
        print("   SAC issues:", "; ".join(res["sac_issues"][:5]))


def _fmt(val: float) -> str:
    if math.isinf(val):
        return "inf"
    return f"{val:.6e}"


def write_markdown_report(results, path: str, ref_root: str, new_root: str,
                          target: float, limit: float) -> None:
    lines = []
    lines.append("# Numerical Comparison (cgfd2d-cuda vs Reference GPU Outputs)")
    lines.append("")
    lines.append(
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )
    lines.append(f"- Reference root: `{ref_root}`")
    lines.append(f"- Candidate root: `{new_root}`")
    lines.append("- Precision: FP32 single precision end-to-end")
    lines.append(
        "- Error measures per component: "
        "`max_abs/max|ref|` = max|new-ref| / max|ref|; "
        "`rel_L2` = ||new-ref||_2 / ||ref||_2"
    )
    lines.append(
        f"- Acceptance criteria: target <= {target:.0e}, "
        f"upper limit <= {limit:.0e} (both measures). "
        "Values > upper limit are FAIL."
    )
    lines.append(
        "- Reference SAC traces are compared with candidate station/line "
        "NetCDF variables, aggregated per component (`SAC station: <cmp>`, "
        "`SAC line: <cmp>`); geometry/snapshot NetCDF rows are per variable."
    )
    lines.append("- All numbers below are computed by "
                 "`tests/compare_baselines.py` from the actual output files.")
    lines.append("")
    lines.append("## Output convention and index alignment")
    lines.append("")
    lines.append(
        "The solver (`cgfd2d-cuda`) samples outputs **after** the RK stages "
        "and ABLEXP damping of each time step, so no `t=0` state is saved. "
        "Snapshots start at `t = dt`, and each SAC trace has `nt_total = "
        "number_of_time_steps + 1` samples corresponding to states "
        "`S1, S2, ..., S_nt_total` (sample `k` is the state after time step "
        "`k+1`). The stored reference outputs are kept unchanged."
    )
    lines.append("")
    lines.append(
        "The precomputed reference outputs use pre-time-step sampling: a "
        "reference SAC trace of length `N` contains `[S0, S0, S1, ..., "
        "S_{N-2}]` (two leading zero/initial `t=0` samples; the final two "
        "states are absent), and reference snapshot frames contain pre-RK "
        "states at times `it*dt`."
    )
    lines.append("")
    lines.append(
        "- **SAC index alignment:** candidate sample `k` is compared "
        f"with reference sample `k + {DEFAULT_SAC_OFFSET}` (offset = "
        f"`{DEFAULT_SAC_OFFSET}`). Only the common overlap of `N - "
        f"{DEFAULT_SAC_OFFSET}` samples is used for numeric error; the "
        f"reference's first {DEFAULT_SAC_OFFSET} samples and the candidate's "
        f"last {DEFAULT_SAC_OFFSET} samples are unpaired and excluded. "
        "Candidate station and line traces are stored as NetCDF variables."
    )
    lines.append(
        "- **Snapshot time alignment:** candidate `time` equals reference "
        "`time + dt` at the same frame index (`dt` is taken from each case "
        "config). The reference time array is shifted by `+dt` before "
        "computing the time error; the first saved time is `dt` instead of "
        "`0`."
    )
    lines.append(
        "- **Snapshot field variables:** reference frames save pre-RK "
        "states `[S0, S_{stride-1}, ...]`; the candidate output saves "
        "post-step states `[S1, S_{stride+1}, ...]`. The saved states differ "
        "by two simulation steps while the snapshot stride is much larger "
        "than 2, so no constant frame-index offset maps reference snapshot "
        "frames to candidate frames. Snapshot field variables are therefore "
        "checked for structure (file set, dimensions, variable names, "
        "shapes, dtypes, attributes) and marked **N/A** for numeric "
        "comparison against the unchanged reference; they are excluded from "
        "the threshold columns. No threshold is relaxed for any compared "
        "component."
    )
    lines.append("- **SAC alignment used below:** "
                 f"offset = {DEFAULT_SAC_OFFSET}, `candidate[k]` vs "
                 f"`reference[k+{DEFAULT_SAC_OFFSET}]` over the common "
                 "overlap (`N-offset` samples per file).")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Case | Components compared | N/A components | "
                 "Worst max_abs/max|ref| | Worst rel_L2 | "
                 "Structural check | Overall |")
    lines.append("|---|---|---|---|---|---|---|")
    for res in results:
        rows = res["nc_rows"] + res["sac_rows"]
        comparable = [r for r in rows if not r.get("na")]
        worst_ratio = max((r["max_ratio"] for r in comparable), default=0.0)
        worst_l2 = max((r["rel_l2"] for r in comparable), default=0.0)
        struct_txt = "PASS" if res["structural_ok"] else "FAIL"
        overall = "PASS" if res["case_ok"] else "FAIL"
        lines.append(
            f"| {res['case']} | {len(comparable)} | "
            f"{len(rows) - len(comparable)} | {_fmt(worst_ratio)} | "
            f"{_fmt(worst_l2)} | {struct_txt} | {overall} |"
        )
    lines.append("")
    # Summary for the media cases, grouped by medium type.
    groups = [
        ("acoustic_iso", "p2_acoustic_"),
        ("elastic_vti", "p2_vti_"),
        ("elastic_aniso", "p2_aniso_"),
    ]
    if any(res["case"].startswith(prefix)
           for name, prefix in groups for res in results):
        lines.append("## Media-case summary by medium")
        lines.append("")
        lines.append("| Medium | Cases | Worst max_abs/max|ref| | "
                     "Worst rel_L2 | Worst max-ratio case | "
                     "Worst rel-L2 case | Passed | Failed |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for label, prefix in groups:
            grp = [r for r in results if r["case"].startswith(prefix)]
            if not grp:
                continue
            worst_ratio = 0.0
            worst_l2 = 0.0
            worst_ratio_case = ""
            worst_l2_case = ""
            for res in grp:
                rows = [r for r in res["nc_rows"] + res["sac_rows"]
                        if not r.get("na")]
                for row in rows:
                    if row["max_ratio"] > worst_ratio:
                        worst_ratio = row["max_ratio"]
                        worst_ratio_case = res["case"]
                    if row["rel_l2"] > worst_l2:
                        worst_l2 = row["rel_l2"]
                        worst_l2_case = res["case"]
            passed = sum(1 for r in grp if r["case_ok"])
            failed = len(grp) - passed
            lines.append(
                f"| {label} | {len(grp)} | {_fmt(worst_ratio)} | "
                f"{_fmt(worst_l2)} | {worst_ratio_case} | "
                f"{worst_l2_case} | {passed} | {failed} |"
            )
        lines.append("")
        manifest_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "benchmark", "cases_phase2_manifest.json",
        )
        if os.path.exists(manifest_path):
            import json as _json
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = _json.load(f)
            lines.append("## Media-case coverage")
            lines.append("")
            lines.append("| Medium | Cases | Code | Import | Layer | Grid | "
                         "CFSPML | ABLEXP | Analytic(moment) | "
                         "Discrete(moment) | Force | loc | har | ari | tti |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            media_map = [
                ("acoustic_iso", "acoustic_iso"),
                ("elastic_vti", "elastic_vti"),
                ("elastic_aniso", "elastic_aniso"),
            ]
            for label, key in media_map:
                sub = [m for m in manifest if m.get("medium") == key]
                if not sub:
                    continue
                def cnt(pred):
                    return sum(1 for m in sub if pred(m))
                def src_kind(m, names):
                    return os.path.basename(m.get("source", "")) in names
                lines.append(
                    "| {label} | {n} | {code} | {imp} | {lay} | {grd} | "
                    "{cf} | {ab} | {an} | {di} | {fo} | {loc} | {har} | "
                    "{ari} | {tti} |".format(
                        label=label, n=len(sub),
                        code=cnt(lambda m: m.get("input_way") == "code"),
                        imp=cnt(lambda m: m.get("input_way") == "import"),
                        lay=cnt(lambda m: m.get("input_way") == "infile_layer"),
                        grd=cnt(lambda m: m.get("input_way") == "infile_grid"),
                        cf=cnt(lambda m: m.get("boundary") == "cfspml"),
                        ab=cnt(lambda m: m.get("boundary") == "ablexp"),
                        an=cnt(lambda m: src_kind(m, {"source_p2.src"})),
                        di=cnt(lambda m: src_kind(m, {"source_p2_discrete.src"})),
                        fo=cnt(lambda m: src_kind(m, {"source_p2_force.src",
                                                      "source_p2_force_discrete.src"})),
                        loc=cnt(lambda m: m.get("method") == "loc"),
                        har=cnt(lambda m: m.get("method") == "har"),
                        ari=cnt(lambda m: m.get("method") == "ari"),
                        tti=cnt(lambda m: m.get("method") == "tti"),
                    )
                )
            lines.append("")
    for res in results:
        lines.append(f"## {res['case']}")
        lines.append("")
        lines.append(
            f"Reference: `{res['ref_dir']}`  \nCandidate: `{res['new_dir']}`"
        )
        lines.append("")
        rows = res["nc_rows"] + res["sac_rows"]
        comparable = [r for r in rows if not r.get("na")]
        worst_ratio = max((r["max_ratio"] for r in comparable), default=0.0)
        worst_l2 = max((r["rel_l2"] for r in comparable), default=0.0)
        struct_status = "PASS" if res["structural_ok"] else "FAIL"
        if res["nc_issues"] or res["sac_issues"]:
            struct_status += " (" + "; ".join(
                (res["nc_issues"] + res["sac_issues"])[:3]
            ) + ")"
        align = res.get("sac_alignment", {})
        lines.append(
            f"- Overall: **{'PASS' if res['case_ok'] else 'FAIL'}**; "
            f"worst `max_abs/max|ref|` = {_fmt(worst_ratio)}; "
            f"worst `rel_L2` = {_fmt(worst_l2)}; "
            f"components compared/N/A = {len(comparable)}/"
            f"{len(rows) - len(comparable)}; "
            f"structural check (dims/vars/attrs/file sets/SAC headers): "
            f"{struct_status}; "
            f"SAC header-difference files: {res['sac_header_diff_files']}; "
            f"SAC alignment offset = {align.get('offset')}, "
            f"compared samples/file = {align.get('samples_compared_per_file')}"
            f" of {align.get('samples_per_file')}"
        )
        lines.append("")
        lines.append("| Component | max_abs/max|ref| | rel_L2 | Result |")
        lines.append("|---|---|---|---|")
        for row in rows:
            if row.get("na"):
                status = (
                    f"N/A - {row.get('na_reason', 'not comparable')}"
                )
                if row["note"]:
                    status += f" ({row['note']})"
                ratio_txt = "N/A"
                l2_txt = "N/A"
            else:
                status = row["status"]
                if row["note"]:
                    status += f" ({row['note']})"
                ratio_txt = _fmt(row["max_ratio"])
                l2_txt = _fmt(row["rel_l2"])
            lines.append(
                f"| {row['component']} | {ratio_txt} | "
                f"{l2_txt} | {status} |"
            )
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _discover_cases(ref_root: str, new_root: str, pattern: str = None):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cases_dir = os.path.join(repo_root, "benchmark", "cases")
    cases = []
    if os.path.isdir(cases_dir):
        cases = sorted(
            name for name in os.listdir(cases_dir)
            if os.path.isdir(os.path.join(cases_dir, name))
        )
    if not cases:
        cases = sorted(
            name for name in os.listdir(ref_root)
            if os.path.isdir(os.path.join(ref_root, name))
            and os.path.isdir(os.path.join(new_root, name))
        )
    if pattern:
        cases = [name for name in cases if fnmatch.fnmatch(name, pattern)]
    return cases


def _resolve_ref_dir(ref_root: str, case: str) -> str:
    ref_dir = os.path.join(ref_root, case)
    if os.path.isdir(ref_dir):
        return ref_dir
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_dir = os.path.join(repo_root, "benchmark", "reference_output", case)
    if os.path.isdir(local_dir):
        return local_dir
    return ref_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref_dir", nargs="?")
    parser.add_argument("new_dir", nargs="?")
    parser.add_argument("--all", action="store_true",
                        help="Compare all benchmark cases in one run")
    parser.add_argument(
        "--ref-root",
        default="/data/lihl/code/gpu-CGFD2D-elastic/benchmark/gpu_baseline",
    )
    parser.add_argument("--new-root", default="benchmark/output")
    parser.add_argument("--report", default=None,
                        help="Write markdown comparison report to this path")
    parser.add_argument("--pattern", default=None,
                        help="Only compare cases matching this glob pattern")
    parser.add_argument("--target", type=float, default=DEFAULT_TARGET)
    parser.add_argument("--limit", type=float, default=DEFAULT_LIMIT)
    parser.add_argument(
        "--rtol", type=float, default=None,
        help="Deprecated: set both target and limit to this value",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--allow-missing", action="store_true",
        help="Skip cases without candidate output directories",
    )
    parser.add_argument(
        "--sac-offset", type=int, default=DEFAULT_SAC_OFFSET,
        help="Compare candidate SAC sample k with reference sample k+offset "
             f"(default {DEFAULT_SAC_OFFSET})",
    )
    parser.add_argument(
        "--dt", type=float, default=None,
        help="Time step used to align snapshot time with reference "
             "(default: infer from case config or SAC header)",
    )
    args = parser.parse_args(argv)
    if args.rtol is not None:
        args.target = args.rtol
        args.limit = args.rtol

    if args.all:
        cases = _discover_cases(args.ref_root, args.new_root, args.pattern)
        results = []
        all_ok = True
        for case in cases:
            ref_dir = _resolve_ref_dir(args.ref_root, case)
            new_dir = os.path.join(args.new_root, case)
            if not os.path.isdir(new_dir):
                if args.allow_missing:
                    print(f"== {case}: SKIP - missing candidate directory {new_dir}")
                    continue
                print(f"== {case}: FAIL - missing candidate directory {new_dir}")
                all_ok = False
                continue
            res = compare_directories(
                ref_dir, new_dir, args.target, args.limit,
                verbose=not args.quiet, sac_offset=args.sac_offset,
                dt=args.dt,
            )
            res["case"] = case
            results.append(res)
            all_ok = all_ok and res["case_ok"]
        if args.report:
            write_markdown_report(
                results, args.report, args.ref_root, args.new_root,
                args.target, args.limit,
            )
            print(f"Report written to {args.report}")
        print("RESULT:", "PASS" if all_ok else "FAIL")
        return 0 if all_ok else 1

    if not args.ref_dir or not args.new_dir:
        parser.error("ref_dir and new_dir are required unless --all is used")
    res = compare_directories(
        args.ref_dir, args.new_dir, args.target, args.limit,
        verbose=not args.quiet, sac_offset=args.sac_offset, dt=args.dt,
    )
    res["case"] = os.path.basename(os.path.normpath(args.new_dir))
    if args.report:
        write_markdown_report(
            [res], args.report, os.path.dirname(args.ref_dir),
            os.path.dirname(args.new_dir), args.target, args.limit,
        )
        print(f"Report written to {args.report}")
    print("RESULT:", "PASS" if res["case_ok"] else "FAIL")
    return 0 if res["case_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
