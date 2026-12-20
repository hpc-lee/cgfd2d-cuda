"""Configuration loading and validation for cgfd2d."""

from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np


def remove_comment_keys(obj: Any) -> Any:
    """Recursively drop JSON object keys starting with '#'."""
    if isinstance(obj, dict):
        return {
            k: remove_comment_keys(v)
            for k, v in obj.items()
            if not str(k).startswith("#")
        }
    if isinstance(obj, list):
        return [remove_comment_keys(v) for v in obj]
    return obj


def _f32(value: Any) -> np.float32:
    return np.float32(value)


def _parse_boundary(raw: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    side_keys = {
        "x_left": "boundary_x_left",
        "x_right": "boundary_x_right",
        "z_bottom": "boundary_z_bottom",
        "z_top": "boundary_z_top",
    }
    result: Dict[str, Dict[str, Any]] = {}
    for name, key in side_keys.items():
        side = {
            "pml": 0,
            "ablexp": 0,
            "free_surf": 0,
            "num_layers": 0,
            "alpha_max": 0.0,
            "beta_max": 0.0,
            "ref_vel": 0.0,
        }
        block = raw.get(key)
        if isinstance(block, dict):
            if "cfspml" in block and isinstance(block["cfspml"], dict):
                sub = block["cfspml"]
                side["pml"] = 1
                side["num_layers"] = int(sub.get("number_of_layers", 0))
                side["alpha_max"] = float(_f32(sub.get("alpha_max", 0.0)))
                side["beta_max"] = float(_f32(sub.get("beta_max", 0.0)))
                side["ref_vel"] = float(_f32(sub.get("ref_vel", 0.0)))
            if "ablexp" in block and isinstance(block["ablexp"], dict):
                sub = block["ablexp"]
                side["ablexp"] = 1
                side["num_layers"] = int(sub.get("number_of_layers", 0))
                side["ref_vel"] = float(_f32(sub.get("ref_vel", 0.0)))
            if "free" in block:
                if name != "z_top":
                    raise NotImplementedError(
                        "free boundary is only supported on boundary_z_top"
                    )
                side["free_surf"] = 1
        result[name] = side
    return result


def parse_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a raw JSON config dictionary into the solver format."""
    raw = remove_comment_keys(raw)

    if "number_of_total_grid_points_x" not in raw or (
        "number_of_total_grid_points_z" not in raw
    ):
        raise ValueError(
            "number_of_total_grid_points_x/z must be specified in config"
        )
    ni = int(raw["number_of_total_grid_points_x"])
    nk = int(raw["number_of_total_grid_points_z"])

    # Time parameters, following the original par_t defaults and validation.
    size_of_time_step = _f32(raw.get("size_of_time_step", -1.0))
    number_of_time_steps = int(raw.get("number_of_time_steps", -1))
    time_window_length = _f32(raw.get("time_window_length", -1.0))
    time_start = _f32(raw.get("time_start", 0.0))
    check_stability = int(raw.get("check_stability", 1))

    if size_of_time_step < 0.0 and time_window_length < 0.0:
        raise ValueError(
            "Error: at least one of size_of_time_step and time_window_length "
            "should be > 0"
        )
    if size_of_time_step > 0.0:
        if number_of_time_steps < 0 and time_window_length < 0.0:
            raise ValueError(
                "Error: both size_of_time_step and time_window_length less 0"
            )
        if number_of_time_steps < 0:
            q = _f32(time_window_length / size_of_time_step)
            number_of_time_steps = int(float(q) + 0.5)
        time_window_length = _f32(
            size_of_time_step * _f32(number_of_time_steps)
        )

    boundary = _parse_boundary(raw)

    # Grid
    ggm = raw.get("grid_generation_method", {})
    if not isinstance(ggm, dict):
        ggm = {}
    if "cartesian" in ggm and isinstance(ggm["cartesian"], dict):
        cart = ggm["cartesian"]
        origin = cart.get("origin", [0.0, 0.0])
        interval = cart.get("inteval", cart.get("interval", [0.0, 0.0]))
        grid_cfg = {
            "method": "cartesian",
            "origin": [
                float(_f32(origin[0])),
                float(_f32(origin[1])),
            ],
            "interval": [
                float(_f32(interval[0])),
                float(_f32(interval[1])),
            ],
            "import_dir": "",
        }
    elif "import" in ggm:
        grid_cfg = {
            "method": "import",
            "origin": [0.0, 0.0],
            "interval": [0.0, 0.0],
            "import_dir": str(ggm["import"]),
        }
    else:
        raise ValueError(
            "grid_generation_method must contain 'cartesian' or 'import'"
        )

    is_export_grid = int(raw.get("is_export_grid", 1))
    grid_export_dir = str(raw.get("grid_export_dir", ""))

    # Metric
    mcm = raw.get("metric_calculation_method", {"calculate": 1})
    metric_cfg = {"method": "calculate", "import_dir": ""}
    if isinstance(mcm, dict):
        if "import" in mcm:
            metric_cfg["method"] = "import"
            metric_cfg["import_dir"] = str(mcm["import"])
        elif "calculate" in mcm:
            metric_cfg["method"] = "calculate"
    is_export_metric = int(raw.get("is_export_metric", 1))

    # Medium
    med_raw = raw.get("medium", {})
    if not isinstance(med_raw, dict):
        med_raw = {}
    media_type = str(med_raw.get("type", ""))
    medium_kinds = {
        "acoustic_iso": 1,
        "elastic_iso": 2,
        "elastic_vti": 3,
        "elastic_aniso": 4,
        "elastic_viscoelastic_iso": 5,
        "viscoelastic_iso": 5,
    }
    if media_type not in medium_kinds:
        raise ValueError(f"Unknown medium type: {media_type}")
    medium_kind = medium_kinds[media_type]
    input_way = str(med_raw.get("input_way", ""))
    if input_way not in ("code", "import", "infile_layer", "infile_grid"):
        raise ValueError(f"Unknown medium input_way: {input_way}")
    medium_cfg = {
        "type": media_type,
        "kind": medium_kind,
        "input_way": input_way,
        "code": str(med_raw.get("code", "")),
        "import_dir": str(med_raw.get("import", "")),
        "infile_layer": str(med_raw.get("infile_layer", "")),
        "infile_grid": str(med_raw.get("infile_grid", "")),
        "equivalent_medium_method": str(
            med_raw.get("equivalent_medium_method", "loc")
        ),
    }
    if input_way in ("infile_layer", "infile_grid"):
        if medium_cfg["equivalent_medium_method"] not in (
            "loc",
            "har",
            "ari",
            "tti",
        ):
            raise ValueError(
                "equivalent_medium_method must be one of loc/har/ari/tti"
            )
    if input_way == "import" and not medium_cfg["import_dir"]:
        raise ValueError("medium.import directory must be specified")
    if input_way == "infile_layer" and not medium_cfg["infile_layer"]:
        raise ValueError("medium.infile_layer path must be specified")
    if input_way == "infile_grid" and not medium_cfg["infile_grid"]:
        raise ValueError("medium.infile_grid path must be specified")
    if medium_kind == 4 and size_of_time_step < 0.0:
        raise ValueError(
            "ERROR: have not implemented dt estimation for anisotropic media"
        )

    visco_kind = 0
    visco_cfg_raw = raw.get("visco_config", {})
    if not isinstance(visco_cfg_raw, dict):
        visco_cfg_raw = {}
    visco_type = str(
        visco_cfg_raw.get("visco_type", visco_cfg_raw.get("type", ""))
    )
    if visco_type:
        if visco_type == "graves_Qs":
            visco_kind = 1
        elif visco_type == "gmb":
            visco_kind = 2
        else:
            raise ValueError(f"Unknown visco_type: {visco_type}")
    if medium_kind == 5 and visco_kind == 0:
        raise ValueError(
            "visco_config.visco_type must be specified for viscoelastic medium"
        )
    visco_cfg = {
        "type": visco_type,
        "kind": visco_kind,
        "Qs_freq": float(_f32(visco_cfg_raw.get("Qs_freq", 0.0))),
        "number_of_maxwell": int(
            visco_cfg_raw.get("number_of_maxwell", 0)
        ),
        "refer_freq": float(_f32(visco_cfg_raw.get("refer_freq", 0.0))),
        "min_freq": float(_f32(visco_cfg_raw.get("min_freq", 0.0))),
        "max_freq": float(_f32(visco_cfg_raw.get("max_freq", 0.0))),
    }
    medium_cfg["visco_kind"] = visco_kind
    medium_cfg["nmaxwell"] = visco_cfg["number_of_maxwell"]
    medium_cfg["visco"] = visco_cfg

    is_export_media = int(raw.get("is_export_media", 1))
    media_export_dir = str(raw.get("media_export_dir", ""))

    # Source
    source_file = str(raw.get("in_source_file", ""))
    if not source_file:
        raise ValueError("in_source_file must be specified")

    # Output
    output_dir = str(raw.get("output_dir", ""))
    station_file = str(raw.get("in_station_file", ""))

    # The original CUDA par_t.cu treats receiver-line and snapshot
    # grid_index_start values as 1-based and subtracts 1 internally.
    receiver_lines = []
    for item in raw.get("receiver_line", []) or []:
        start = item.get("grid_index_start", [0, 0])
        incre = item.get("grid_index_incre", [0, 0])
        receiver_lines.append(
            {
                "name": str(item.get("name", "")),
                "start_i": int(start[0]) - 1,
                "start_k": int(start[1]) - 1,
                "inc_i": int(incre[0]),
                "inc_k": int(incre[1]),
                "count": int(item.get("grid_index_count", 0)),
            }
        )

    snapshots = []
    for item in raw.get("snapshot", []) or []:
        start = item.get("grid_index_start", [0, 0])
        count = item.get("grid_index_count", [0, 0])
        incre = item.get("grid_index_incre", [1, 1])
        snapshots.append(
            {
                "name": str(item.get("name", "")),
                "start_i": int(start[0]) - 1,
                "start_k": int(start[1]) - 1,
                "count_i": int(count[0]),
                "count_k": int(count[1]),
                "inc_i": int(incre[0]),
                "inc_k": int(incre[1]),
                "time_start": int(item.get("time_index_start", 0)),
                "time_incre": int(item.get("time_index_incre", 1)),
                "save_velocity": int(item.get("save_velocity", 0)),
                "save_stress": int(item.get("save_stress", 0)),
                "save_strain": int(item.get("save_strain", 0)),
            }
        )

    return {
        "raw": raw,
        "ni": ni,
        "nk": nk,
        "size_of_time_step": float(size_of_time_step),
        "number_of_time_steps": number_of_time_steps,
        "time_window_length": float(time_window_length),
        "time_start": float(time_start),
        "check_stability": check_stability,
        "boundary": boundary,
        "grid": grid_cfg,
        "is_export_grid": is_export_grid,
        "grid_export_dir": grid_export_dir,
        "metric": metric_cfg,
        "is_export_metric": is_export_metric,
        "medium": medium_cfg,
        "visco_config": visco_cfg,
        "is_export_media": is_export_media,
        "media_export_dir": media_export_dir,
        "source_file": source_file,
        "is_export_source": int(raw.get("is_export_source", 1)),
        "source_export_dir": str(raw.get("source_export_dir", "")),
        "output_dir": output_dir,
        "station_file": station_file,
        "receiver_lines": receiver_lines,
        "snapshots": snapshots,
        "check_nan_every_nummber_of_steps": int(
            raw.get("check_nan_every_nummber_of_steps", 0)
        ),
        "output_all": int(raw.get("output_all", 0)),
    }


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return parse_config(raw)
