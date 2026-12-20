"""SAC writer reproducing the layout of src/lib/sacLib.c."""

from __future__ import annotations

import struct
from typing import Dict

import numpy as np

_SAC_HEADER_BYTES = 632
_FLOAT_COUNT = 70
_INT_COUNT = 40
_CHAR_COUNT = 192


def _init_header_bytes() -> bytearray:
    buf = bytearray(_SAC_HEADER_BYTES)
    # 70 floats initialized to -12345.0
    floats = np.full(_FLOAT_COUNT, -12345.0, dtype="<f4")
    buf[0:280] = floats.tobytes()
    # 40 ints initialized to -12345
    ints = np.full(_INT_COUNT, -12345, dtype="<i4")
    buf[280:440] = ints.tobytes()
    # 24 8-byte chunks initialized by strncpy from "-12345  ":
    # all 8-byte fields are "-12345  ", kevnm (16 bytes) is
    # "-12345  " + 8 NUL bytes.
    chunks = [b"-12345  "] * 24
    chunks[1] = b"-12345  "
    chunks[2] = b"\x00" * 8
    buf[440:632] = b"".join(chunks)
    # kstnm and kcmpnm are overwritten by strncpy(..., "-12345", 8)
    buf[440:448] = b"-12345\x00\x00"
    # kcmpnm is the 21st 8-byte chunk (offset 440 + 20*8 = 600)
    buf[600:608] = b"-12345\x00\x00"
    return buf


_BASE_HEADER = bytes(_init_header_bytes())


def write_sac(path: str, trace: np.ndarray, delta: float, stla: float,
              stel: float, npts: int | None = None) -> None:
    """Write a SAC file with the same header fields as sacExport1C1R.

    The C routine is always called with evt_x=evt_y=evt_z=evt_d=0,
    stlo=0, stdp=delta, cmpaz=cmpinc=0, nvhdr=6, iftype=1, leven=1.
    """
    data = np.asarray(trace, dtype="<f4")
    if npts is None:
        npts = int(data.size)
    else:
        data = data[:npts]

    delta32 = np.float32(delta)
    e32 = np.float32(delta32 * np.float32(npts - 1))

    header = bytearray(_BASE_HEADER)
    floats = np.frombuffer(header, dtype="<f4", count=_FLOAT_COUNT,
                           offset=0).copy()
    ints = np.frombuffer(header, dtype="<i4", count=_INT_COUNT,
                         offset=280).copy()

    floats[0] = delta32          # delta
    floats[5] = np.float32(0.0)  # b
    floats[6] = e32              # e
    floats[31] = np.float32(stla)  # stla
    floats[32] = np.float32(0.0)   # stlo
    floats[33] = np.float32(stel)  # stel
    floats[34] = delta32           # stdp (original passes dt here)
    floats[35] = np.float32(0.0)   # evla
    floats[36] = np.float32(0.0)   # evlo
    floats[37] = np.float32(0.0)   # evel
    floats[38] = np.float32(0.0)   # evdp
    floats[57] = np.float32(0.0)   # cmpaz
    floats[58] = np.float32(0.0)   # cmpinc

    ints[6] = 6    # nvhdr
    ints[9] = npts  # npts
    ints[15] = 1   # iftype = ITIME
    ints[35] = 1   # leven

    header[0:280] = floats.tobytes()
    header[280:440] = ints.tobytes()

    with open(path, "wb") as f:
        f.write(header)
        f.write(data.tobytes())


# ---------------------------------------------------------------------------
# Minimal SAC reader for post-processing (little-endian, same layout as above)
# ---------------------------------------------------------------------------
_FLOAT_FIELDS = {
    1: "DELTA", 2: "DEPMIN", 3: "DEPMAX", 4: "SCALE", 5: "ODELTA",
    6: "B", 7: "E", 8: "O", 9: "A",
    11: "T0", 12: "T1", 13: "T2", 14: "T3", 15: "T4",
    16: "T5", 17: "T6", 18: "T7", 19: "T8", 20: "T9", 21: "F",
    22: "RESP0", 23: "RESP1", 24: "RESP2", 25: "RESP3", 26: "RESP4",
    27: "RESP5", 28: "RESP6", 29: "RESP7", 30: "RESP8", 31: "RESP9",
    32: "STLA", 33: "STLO", 34: "STEL", 35: "STDP",
    36: "EVLA", 37: "EVLO", 38: "EVEL", 39: "EVDP", 40: "MAG",
    41: "USER0", 42: "USER1", 43: "USER2", 44: "USER3", 45: "USER4",
    46: "USER5", 47: "USER6", 48: "USER7", 49: "USER8", 50: "USER9",
    51: "DIST", 52: "AZ", 53: "BAZ", 54: "GCARC",
    57: "DEPMEN", 58: "CMPAZ", 59: "CMPINC",
    60: "XMINIMUM", 61: "XMAXIMUM", 62: "YMINIMUM", 63: "YMAXIMUM",
}
_INT_FIELDS = {
    71: "NZYEAR", 72: "NZJDAY", 73: "NZHOUR", 74: "NZMIN",
    75: "NZSEC", 76: "NZMSEC", 77: "NVHDR", 78: "NORID", 79: "NEVID",
    80: "NPTS", 82: "NWFID", 83: "NXSIZE", 84: "NYSIZE",
    86: "IFTYPE", 87: "IDEP", 88: "IZTYPE",
    90: "IINST", 91: "ISTREG", 92: "IEVREG", 93: "IEVTYP", 94: "IQUAL",
    95: "ISYNTH", 96: "IMAGTYP", 97: "IMAGSRC",
    106: "LEVEN", 107: "LPSPOL", 108: "LOVROK", 109: "LCALDA",
}
_CHAR_FIELDS = {
    "KSTNM": (0, 8), "KEVNM": (8, 16), "KHOLE": (24, 8), "KO": (32, 8),
    "KA": (40, 8), "KT0": (48, 8), "KT1": (56, 8), "KT2": (64, 8),
    "KT3": (72, 8), "KT4": (80, 8), "KT5": (88, 8), "KT6": (96, 8),
    "KT7": (104, 8), "KT8": (112, 8), "KT9": (120, 8), "KF": (128, 8),
    "KUSER0": (136, 8), "KUSER1": (144, 8), "KUSER2": (152, 8),
    "KCMPNM": (160, 8), "KNETWK": (168, 8), "KDATRD": (176, 8),
    "KINST": (184, 8),
}
_FLOAT_INDEX = {v: k - 1 for k, v in _FLOAT_FIELDS.items()}
_INT_INDEX = {v: k - 71 for k, v in _INT_FIELDS.items()}


class SacTrace:
    """In-memory SAC file (header + float32 data)."""

    def __init__(self, floats, ints, chars, data):
        self.floats = floats
        self.ints = ints
        self.chars = chars
        self.data = data

    @property
    def t(self):
        if int(self.ints[_INT_INDEX["LEVEN"]]) == 0:
            raise ValueError("LEVEN must = 1; SAC file not evenly spaced")
        npts = int(self.ints[_INT_INDEX["NPTS"]])
        b = float(self.floats[_FLOAT_INDEX["B"]])
        e = float(self.floats[_FLOAT_INDEX["E"]])
        return np.linspace(b, e, npts)

    @property
    def delta(self) -> float:
        return float(self.floats[_FLOAT_INDEX["DELTA"]])

    def get(self, name: str):
        key = name.upper().strip()
        if key in _FLOAT_INDEX:
            return float(self.floats[_FLOAT_INDEX[key]])
        if key in _INT_INDEX:
            return int(self.ints[_INT_INDEX[key]])
        if key in _CHAR_FIELDS:
            off, length = _CHAR_FIELDS[key]
            return self.chars[off:off + length].tobytes().decode(
                "latin-1").rstrip("\x00")
        raise KeyError(f"unknown SAC header field: {name}")


def read_sac(path: str) -> SacTrace:
    """Read a little-endian SAC file written by sacLib-compatible writer."""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < _SAC_HEADER_BYTES:
        raise ValueError(f"read_sac: file {path} is too short for a SAC header")
    floats = np.frombuffer(raw[:280], dtype="<f4").copy()
    ints = np.frombuffer(raw[280:440], dtype="<i4").copy()
    chars = np.frombuffer(raw[440:632], dtype=np.uint8).copy()
    data = np.frombuffer(raw[632:], dtype="<f4").copy()
    trace = SacTrace(floats, ints, chars, data)
    nvhdr = trace.get("NVHDR")
    if nvhdr != 6:
        raise ValueError(
            f"read_sac: NVHDR={nvhdr}, expected 6 (little-endian v6) for {path}"
        )
    if trace.get("LEVEN") == 0:
        raise ValueError("LEVEN must = 1; SAC file not evenly spaced")
    return trace
