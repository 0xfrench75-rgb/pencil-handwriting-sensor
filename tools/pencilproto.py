"""PencilCap packet format, sequence tracking and axis remapping.

Pure Python plus numpy-free math, so it can be tested without Bluetooth hardware and
imported by `record.py` and by your own analysis scripts.

Packet (16 bytes, little-endian), sent at 100 Hz:

    [0]     0xA5 sync
    [1]     sequence number, wraps at 256
    [2..13] int16 ax, ay, az, gx, gy, gz (raw sensor counts)
    [14]    flags: bit0 pen on paper, bit1 pencil still, bit2 button held
    [15]    microphone scratch level above the noise floor, 0.5 dB per step
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

SYNC = 0xA5
PACKET_LEN = 16
SAMPLE_PERIOD_S = 0.01  # 100 Hz

ACC_LSB_G = 0.122e-3      # +-4 g range
GYR_LSB_DPS = 17.5e-3     # +-500 dps range
G = 9.80665
ACC_TO_MS2 = ACC_LSB_G * G
GYR_TO_RADS = GYR_LSB_DPS * math.pi / 180

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@dataclass
class Sample:
    seq: int
    acc: tuple[float, float, float]   # m/s^2, specific force (gravity included)
    gyr: tuple[float, float, float]   # rad/s
    pen: int
    still: int
    button: int
    mic_db: float


def encode_packet(seq, raw_acc, raw_gyr, pen=False, still=False, button=False, mic_steps=0) -> bytes:
    """Build a packet exactly as the firmware does. Used by the tests and for replays."""
    flags = (1 if pen else 0) | (2 if still else 0) | (4 if button else 0)
    return struct.pack("<BB6hBB", SYNC, seq & 0xFF, *raw_acc, *raw_gyr, flags, mic_steps)


def decode_packet(pkt: bytes | bytearray) -> Sample:
    if len(pkt) < PACKET_LEN or pkt[0] != SYNC:
        raise ValueError("not a PencilCap packet")
    raw = struct.unpack_from("<6h", pkt, 2)
    flags, mic = pkt[14], pkt[15]
    return Sample(
        seq=pkt[1],
        acc=tuple(v * ACC_TO_MS2 for v in raw[:3]),
        gyr=tuple(v * GYR_TO_RADS for v in raw[3:]),
        pen=flags & 1,
        still=(flags >> 1) & 1,
        button=(flags >> 2) & 1,
        mic_db=mic / 2,
    )


def take_packets(buf: bytearray) -> list[Sample]:
    """Pull every complete packet out of `buf` (modified in place), skipping junk bytes."""
    out = []
    while len(buf) >= PACKET_LEN:
        if buf[0] != SYNC:
            del buf[0]
            continue
        out.append(decode_packet(bytes(buf[:PACKET_LEN])))
        del buf[:PACKET_LEN]
    return out


class SeqTracker:
    """Unwraps the 8-bit sequence number into a running sample index.

    The device takes one sample every 10 ms, so `index * 0.01` is the sample time on the
    device clock. That is steadier than the time a notification reaches the computer,
    because Bluetooth delivers samples in bursts.
    """

    def __init__(self):
        self.index = None
        self.last_seq = None
        self.lost = 0

    def update(self, seq: int) -> tuple[int, int]:
        """Return (running index of this sample, number of samples missing just before it)."""
        if self.index is None:
            self.index, self.last_seq = 0, seq
            return 0, 0
        missing = (seq - self.last_seq - 1) % 256
        self.index += missing + 1
        self.last_seq = seq
        self.lost += missing
        return self.index, missing


# ---------------------------------------------------------------- axis remapping
#
# The simulation and the model use a body frame where z runs along the pencil, from the
# tip towards the top. On the real board the chip's z axis is perpendicular to the board,
# so with the board mounted lengthwise the pencil runs along one of the chip's in-plane
# axes. One still test finds which: hold the pencil upright, tip down. The accelerometer
# then reads about +9.8 m/s^2 along "tip to top", so the axis with the largest reading
# (and its sign) is the pencil axis. Rotation of the cap around the pencil doesn't need
# measuring: the roll correction in the model removes it.


def axis_map_from_still(mean_acc) -> tuple[tuple[int, int, int], ...]:
    """3x3 signed permutation M so that M @ raw puts the pencil axis (tip to top) on z.

    `mean_acc` is the average accelerometer reading (any unit) with the pencil held
    upright, tip down. The result is a proper rotation (determinant +1).
    """
    mags = [abs(v) for v in mean_acc]
    k = max(range(3), key=lambda i: mags[i])
    total = math.sqrt(sum(v * v for v in mean_acc))
    if total == 0 or mags[k] < 0.9 * total:
        raise ValueError(
            "the pencil doesn't look upright: no single axis carries the gravity reading "
            f"(reading {tuple(round(v, 2) for v in mean_acc)})"
        )
    s = 1 if mean_acc[k] > 0 else -1
    z = [0, 0, 0]
    z[k] = s
    i, j = [a for a in range(3) if a != k]
    x = [0, 0, 0]
    x[i] = 1
    y = cross(z, x)
    return tuple(tuple(r) for r in (x, y, z))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def det3(m) -> int:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def apply_axis_map(m, v):
    return tuple(sum(m[r][c] * v[c] for c in range(3)) for r in range(3))


def save_axis_map(path, m, mean_acc=None):
    data = {"matrix": [list(r) for r in m], "note": "rows map raw chip axes to the pencil frame; z = tip to top"}
    if mean_acc is not None:
        data["still_reading_ms2"] = [round(v, 3) for v in mean_acc]
    Path(path).write_text(json.dumps(data, indent=1) + "\n")


def load_axis_map(path):
    m = json.loads(Path(path).read_text())["matrix"]
    if len(m) != 3 or any(len(r) != 3 for r in m) or det3(m) != 1:
        raise ValueError(f"{path} doesn't hold a 3x3 rotation matrix")
    return tuple(tuple(int(v) for v in r) for r in m)


# --- Accelerometer offset calibration -----------------------------------------------
# The LSM6DS3TR-C ships with a zero-g offset of typically +-40 mg per axis. Held still,
# the accelerometer reads gravity plus that offset, so readings from several different
# poses lie on a sphere of radius g around the offset. Fitting that sphere gives the
# offset. In the simulation this cuts the median shape error of a rebuilt letter from
# about 0.19 to 0.14 of the letter height.

def _solve(a, b):
    """Solve a small linear system by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [list(map(float, row)) + [float(v)] for row, v in zip(a, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            raise ValueError("poses don't span enough directions to fit the offset")
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[r][n] / m[r][r] for r in range(n)]


def fit_acc_offset(pose_means):
    """Offset (m/s², raw chip axes) from the mean still reading of 4 or more different poses.

    Least-squares sphere fit: |a|² = 2 a·o + (r² - |o|²), linear in o and the constant.
    Returns (offset, radius); the radius should come out close to g.
    """
    if len(pose_means) < 4:
        raise ValueError("need at least 4 poses")
    rows = [[2 * a[0], 2 * a[1], 2 * a[2], 1.0] for a in pose_means]
    rhs = [sum(v * v for v in a) for a in pose_means]
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(4)] for i in range(4)]
    atb = [sum(r[i] * y for r, y in zip(rows, rhs)) for i in range(4)]
    ox, oy, oz, k = _solve(ata, atb)
    radius = math.sqrt(k + ox * ox + oy * oy + oz * oz)
    return (ox, oy, oz), radius


def apply_acc_offset(offset, v):
    return tuple(a - o for a, o in zip(v, offset))


def save_acc_offset(path, offset, radius):
    data = {"acc_offset_ms2": [round(v, 4) for v in offset], "fitted_g_ms2": round(radius, 4),
            "note": "subtracted from raw chip-axis accelerometer readings before the axis map"}
    Path(path).write_text(json.dumps(data, indent=1) + "\n")


def load_acc_offset(path):
    off = json.loads(Path(path).read_text())["acc_offset_ms2"]
    if len(off) != 3 or any(abs(v) > 2.0 for v in off):  # 2 m/s² is ~5x the datasheet's typical offset
        raise ValueError(f"{path} doesn't hold a plausible accelerometer offset")
    return tuple(float(v) for v in off)
