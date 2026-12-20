"""Parser for the source input file (.src)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def _f32(token: str) -> np.float32:
    return np.float32(token)


class _LineReader:
    """Mimic io_get_nextline: skip lines starting with '#' or empty lines."""

    def __init__(self, path: str):
        self._f = open(path, "r", encoding="utf-8")
        self._closed = False

    def next_line(self) -> str:
        while True:
            line = self._f.readline()
            if line == "":
                raise ValueError("ERROR: unexpected end of source file")
            if line[0] == "#" or line[0] == "\n":
                continue
            if line.endswith("\n"):
                line = line[:-1]
            return line

    def close(self) -> None:
        if not self._closed:
            self._f.close()
            self._closed = True


def parse_source_file(path: str) -> Dict[str, Any]:
    reader = _LineReader(path)
    try:
        evtnm = reader.next_line()
        parts = reader.next_line().split()
        if not parts:
            raise ValueError("ERROR: invalid number of sources")
        in_num_source = int(parts[0])
        if in_num_source <= 0:
            raise ValueError(f"ERROR: in_num_source={in_num_source} <=0")

        parts = reader.next_line().split()
        stf_given = int(parts[0])
        stf_length = np.float32(0.0)
        stf_dt = np.float32(0.0)
        stf_nt = 1
        if stf_given == 0:
            if len(parts) < 2:
                raise ValueError("ERROR: missing stf length for analytic source")
            stf_length = _f32(parts[1])
        elif stf_given == 1:
            if len(parts) < 3:
                raise ValueError("ERROR: missing stf dt/nt for discrete source")
            stf_dt = _f32(parts[1])
            stf_nt = int(parts[2])
        else:
            raise ValueError(
                f"ERROR: in_stf_given={stf_given} invalid (either 0 or 1)"
            )

        parts = reader.next_line().split()
        cmp_type = int(parts[0])
        mechanism_type = int(parts[1]) if len(parts) > 1 else 0

        parts = reader.next_line().split()
        is_coord = int(parts[0])
        is_depth = int(parts[1]) if len(parts) > 1 else 0

        sources = []
        for _is in range(in_num_source):
            parts = reader.next_line().split()
            rec: Dict[str, Any] = {
                "x": float(_f32(parts[0])),
                "z": float(_f32(parts[1])),
                "tstart": 0.0,
                "wavelet_name": "",
                "coefs": [0.0] * 10,
                "fx": 0.0,
                "fz": 0.0,
                "mxx": 0.0,
                "mzz": 0.0,
                "mxz": 0.0,
                "f1": np.zeros(stf_nt if stf_given == 1 else 0, dtype=np.float32),
                "f3": np.zeros(stf_nt if stf_given == 1 else 0, dtype=np.float32),
                "m11": np.zeros(stf_nt if stf_given == 1 else 0, dtype=np.float32),
                "m33": np.zeros(stf_nt if stf_given == 1 else 0, dtype=np.float32),
                "m13": np.zeros(stf_nt if stf_given == 1 else 0, dtype=np.float32),
            }
            if stf_given == 0:
                parts = reader.next_line().split()
                rec["tstart"] = float(_f32(parts[0]))
                rec["wavelet_name"] = parts[1]
                coefs = [0.0] * 10
                for j, val in enumerate(parts[2:12]):
                    coefs[j] = float(_f32(val))
                rec["coefs"] = coefs

                parts = reader.next_line().split()
                if cmp_type == 1:
                    rec["fx"] = float(_f32(parts[0]))
                    rec["fz"] = float(_f32(parts[1]))
                elif cmp_type == 2:
                    rec["mxx"] = float(_f32(parts[0]))
                    rec["mzz"] = float(_f32(parts[1]))
                    rec["mxz"] = float(_f32(parts[2]))
                else:
                    rec["fx"] = float(_f32(parts[0]))
                    rec["fz"] = float(_f32(parts[1]))
                    rec["mxx"] = float(_f32(parts[2]))
                    rec["mzz"] = float(_f32(parts[3]))
                    rec["mxz"] = float(_f32(parts[4]))
            else:
                parts = reader.next_line().split()
                rec["tstart"] = float(_f32(parts[0]))
                for it in range(stf_nt):
                    parts = reader.next_line().split()
                    if cmp_type == 1:
                        rec["f1"][it] = _f32(parts[0])
                        rec["f3"][it] = _f32(parts[1])
                    elif cmp_type == 2:
                        rec["m11"][it] = _f32(parts[0])
                        rec["m33"][it] = _f32(parts[1])
                        rec["m13"][it] = _f32(parts[2])
                    else:
                        rec["f1"][it] = _f32(parts[0])
                        rec["f3"][it] = _f32(parts[1])
                        rec["m11"][it] = _f32(parts[2])
                        rec["m33"][it] = _f32(parts[3])
                        rec["m13"][it] = _f32(parts[4])
            sources.append(rec)

        return {
            "evtnm": evtnm,
            "in_num_source": in_num_source,
            "stf_given": stf_given,
            "stf_length": float(stf_length),
            "stf_dt": float(stf_dt),
            "stf_nt": stf_nt,
            "cmp_type": cmp_type,
            "mechanism_type": mechanism_type,
            "is_coord": is_coord,
            "is_depth": is_depth,
            "sources": sources,
        }
    finally:
        reader.close()
