"""Parser for the 2D JSON station input file."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from ..numeric import f32

_STATION_FILE_KEYS = ("coordinate_type", "stations")
_STATION_KEYS = ("name", "x", "z")


def _expect_dict(value: Any, path: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(
            f"{path}: expected an object, got {type(value).__name__}"
        )
    return value


def _required(mapping: Dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{path}.{key}: required field is missing")
    return mapping[key]


def _check_keys(mapping: Dict[str, Any], path: str, allowed) -> None:
    for key in mapping:
        if key not in allowed:
            raise ValueError(
                f"{path}.{key}: unsupported field; allowed fields: "
                + ", ".join(allowed)
            )


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected a number, got {value!r}")
    return float(f32(value))


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}: expected a string, got {value!r}")
    if not value:
        raise ValueError(f"{path}: must be a non-empty string")
    return value


def parse_station_file(path: str) -> List[Dict[str, Any]]:
    """Read and validate a JSON station input file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"station file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in station file {path} "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc
    except OSError as exc:
        raise OSError(f"cannot read station file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"station file {path} must contain a JSON object")
    _check_keys(raw, "station_file", _STATION_FILE_KEYS)

    coordinate_type = _string(
        _required(raw, "coordinate_type", "station_file"),
        "station_file.coordinate_type",
    )
    if coordinate_type not in ("physical", "index"):
        raise ValueError(
            "station_file.coordinate_type: invalid value "
            f"{coordinate_type!r}; expected 'physical' or 'index'"
        )
    raw_stations = raw.get("stations")
    if not isinstance(raw_stations, list) or not raw_stations:
        raise ValueError("station_file.stations: expected a non-empty list")
    stations: List[Dict[str, Any]] = []
    seen_names = set()
    for idx, item in enumerate(raw_stations):
        path_i = f"station_file.stations[{idx}]"
        data = _expect_dict(item, path_i)
        _check_keys(data, path_i, _STATION_KEYS)
        name = _string(_required(data, "name", path_i), f"{path_i}.name")
        if name in seen_names:
            raise ValueError(
                f"{path_i}.name: duplicate station name {name!r}"
            )
        seen_names.add(name)
        x = _number(_required(data, "x", path_i), f"{path_i}.x")
        z = _number(_required(data, "z", path_i), f"{path_i}.z")
        stations.append({
            "name": name,
            "is_coord": 1 if coordinate_type == "physical" else 0,
            "x": x,
            "z": z,
        })
    return stations
