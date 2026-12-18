"""Physics simulation of an IMU mounted on the top (eraser end) of a pencil.

A virtual writer draws a letter with the pencil tip. The hand/grip model decides how
the pencil tilts while writing, which gives the motion of the top. The IMU at the top
then measures specific force (accelerometer) and angular rate (gyroscope) in its own
rotating frame, with realistic MEMS noise and bias. A pen-down channel models a contact
microphone hearing graphite scratch on paper.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

G = 9.81
FS_SIM = 1000
FS_IMU = 100
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def arc(cx, cy, rx, ry, a0, a1, n=24):
    t = np.radians(np.linspace(a0, a1, n))
    return [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in t]


def _templates():
    O = arc(0.5, 0.5, 0.5, 0.5, 90, 450, 40)
    P_bowl = [(0, 0), (0, 1), (0.6, 1)] + arc(0.6, 0.75, 0.3, 0.25, 90, -90) + [(0, 0.5)]
    T = {
        "A": [[(0, 0), (0.5, 1), (1, 0)], [(0.2, 0.4), (0.8, 0.4)]],
        "B": [[(0, 0), (0, 1), (0.6, 1)] + arc(0.6, 0.77, 0.22, 0.23, 90, -90)
              + [(0.1, 0.54), (0.6, 0.54)] + arc(0.6, 0.27, 0.27, 0.27, 90, -90) + [(0, 0)]],
        "C": [arc(0.55, 0.5, 0.45, 0.5, 45, 315, 32)],
        "D": [[(0, 0), (0, 1), (0.4, 1)] + arc(0.4, 0.5, 0.5, 0.5, 90, -90) + [(0, 0)]],
        "E": [[(0.9, 1), (0, 1), (0, 0), (0.9, 0)], [(0, 0.5), (0.7, 0.5)]],
        "F": [[(0.9, 1), (0, 1), (0, 0)], [(0, 0.5), (0.7, 0.5)]],
        "G": [arc(0.55, 0.5, 0.45, 0.5, 45, 330, 32) + [(0.94, 0.45), (0.6, 0.45)]],
        "H": [[(0, 1), (0, 0)], [(1, 1), (1, 0)], [(0, 0.5), (1, 0.5)]],
        "I": [[(0.5, 1), (0.5, 0)], [(0.2, 1), (0.8, 1)], [(0.2, 0), (0.8, 0)]],
        "J": [[(0.8, 1), (0.8, 0.3)] + arc(0.45, 0.3, 0.35, 0.3, 0, -180)],
        "K": [[(0, 1), (0, 0)], [(0.9, 1), (0, 0.45), (0.9, 0)]],
        "L": [[(0, 1), (0, 0), (0.8, 0)]],
        "M": [[(0, 0), (0, 1), (0.5, 0.4), (1, 1), (1, 0)]],
        "N": [[(0, 0), (0, 1), (1, 0), (1, 1)]],
        "O": [O],
        "P": [P_bowl],
        "Q": [O, [(0.6, 0.3), (1, -0.05)]],
        "R": [P_bowl + [(0.4, 0.5), (0.9, 0)]],
        "S": [arc(0.5, 0.75, 0.4, 0.25, 20, 270) + arc(0.5, 0.25, 0.4, 0.25, 90, -160)],
        "T": [[(0, 1), (1, 1)], [(0.5, 1), (0.5, 0)]],
        "U": [[(0, 1), (0, 0.35)] + arc(0.5, 0.35, 0.5, 0.35, 180, 360) + [(1, 1)]],
        "V": [[(0, 1), (0.5, 0), (1, 1)]],
        "W": [[(0, 1), (0.25, 0), (0.5, 0.7), (0.75, 0), (1, 1)]],
        "X": [[(0, 1), (1, 0)], [(1, 1), (0, 0)]],
        "Y": [[(0, 1), (0.5, 0.5), (1, 1)], [(0.5, 0.5), (0.5, 0)]],
        "Z": [[(0, 1), (1, 1), (0, 0), (1, 0)]],
    }
    return {k: [np.array(s, float) for s in v] for k, v in T.items()}


TEMPLATES = _templates()


def sample_writer(rng):
    """One simulated person: handwriting style and how they hold the pencil."""
    return dict(
        height=rng.uniform(0.006, 0.012),          # letter height, m
        aspect=rng.uniform(0.7, 1.0),
        slant=rng.uniform(-0.15, 0.35),
        speed=rng.uniform(0.7, 1.4),
        elev=np.radians(rng.uniform(45, 65)),      # pencil angle above paper
        azim=np.radians(rng.uniform(-70, -20)),    # top points toward the writer's right shoulder
        grip_d=rng.uniform(0.025, 0.04),           # tip-to-fingers distance, m
        alpha=rng.uniform(0.2, 0.6),               # how much of the tip motion the hand carries
        lift=rng.uniform(0.002, 0.006),            # pen-up height, m
        pencil_len=rng.uniform(0.10, 0.19),        # tip-to-sensor distance, m
        roll=rng.uniform(0, 2 * np.pi),
        mount=rng.normal(0, np.radians(3), 3),     # sensor mounting misalignment
    )


def _min_jerk(n):
    tau = np.linspace(0, 1, n)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def _arc_interp(poly, s):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    target = s * cum[-1]
    return np.stack([np.interp(target, cum, poly[:, 0]), np.interp(target, cum, poly[:, 1])], 1)


def _split_corners(poly, deg=50):
    cut = [0]
    for i in range(1, len(poly) - 1):
        a, b = poly[i] - poly[i - 1], poly[i + 1] - poly[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            continue
        if np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))) > deg:
            cut.append(i)
    cut.append(len(poly) - 1)
    return [poly[cut[k]:cut[k + 1] + 1] for k in range(len(cut) - 1)]


def _duration(length, speed):
    return (0.06 + 3.0 * length ** (2 / 3)) / speed


def tip_trajectory(letter, w, rng):
    """Tip path (x, y, z) at FS_SIM and the true pen-down mask."""
    s = w["height"] * rng.uniform(0.9, 1.1)
    slant = w["slant"] + rng.normal(0, 0.05)
    rot = rng.normal(0, np.radians(5))
    aspect = w["aspect"] * rng.uniform(0.92, 1.08)
    speed = w["speed"] * rng.uniform(0.85, 1.15)
    c, sn = np.cos(rot), np.sin(rot)

    strokes = []
    for st in TEMPLATES[letter]:
        p = st.copy()
        wob = gaussian_filter1d(rng.normal(size=p.shape), sigma=max(len(p) / 6, 0.5), axis=0)
        p = p + 0.04 * wob + rng.normal(0, 0.015, p.shape)
        x = (p[:, 0] * aspect + slant * p[:, 1]) * s
        y = p[:, 1] * s
        strokes.append(np.stack([c * x - sn * y, sn * x + c * y], 1))

    xyz, pen = [], []

    def hold(pt, secs):
        n = int(secs * FS_SIM)
        xyz.append(np.tile([pt[0], pt[1], 0.0], (n, 1)))
        pen.append(np.zeros(n, bool))

    hold(strokes[0][0], 0.3)
    for i, st in enumerate(strokes):
        if i > 0:
            a, b = strokes[i - 1][-1], st[0]
            d = np.linalg.norm(b - a)
            n = max(int((_duration(d, speed) + 0.05) * FS_SIM), 2)
            m = _min_jerk(n)
            xy = a + np.outer(m, b - a)
            z = w["lift"] * np.sin(np.pi * m)
            xyz.append(np.column_stack([xy, z]))
            pen.append(np.zeros(n, bool))
        for piece in _split_corners(st):
            L = np.sum(np.linalg.norm(np.diff(piece, axis=0), axis=1))
            n = max(int(_duration(L, speed) * FS_SIM), 2)
            xy = _arc_interp(piece, _min_jerk(n))
            xyz.append(np.column_stack([xy, np.zeros(n)]))
            pen.append(np.ones(n, bool))
    hold(strokes[-1][-1], 0.3)

    xyz = np.concatenate(xyz)
    pen = np.concatenate(pen)
    xyz[:, :2] = gaussian_filter1d(xyz[:, :2], sigma=15, axis=0, mode="nearest")
    xyz[:, 2] = gaussian_filter1d(xyz[:, 2], sigma=10, mode="nearest")
    xyz[:, :2] += gaussian_filter1d(rng.normal(0, 1, (len(xyz), 2)), 8, axis=0) * 2e-5  # tremor
    return xyz, pen


def _skew_vee(W):
    return np.stack([W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]], 1) / 2


def _rotvec_to_mat(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def pencil_kinematics(tip, w, rng):
    """Grip/hand model -> pencil axis u(t), sensor orientation R(t) (body->world)."""
    n = len(tip)
    slow = gaussian_filter1d(tip[:, :2], sigma=400, axis=0, mode="nearest")
    off = w["grip_d"] * np.cos(w["elev"]) * np.array([np.cos(w["azim"]), np.sin(w["azim"])])
    # The hand is held still for 0.2 s before and after the letter (needed for the
    # zero-velocity reset in reconstruct_tip), then blends into normal writing motion.
    k0, ramp = int(0.2 * FS_SIM), int(0.3 * FS_SIM)
    env = np.ones(n)
    env[:k0], env[-k0:] = 0, 0
    env[k0:k0 + ramp] = _min_jerk(ramp)
    env[n - k0 - ramp:n - k0] = _min_jerk(ramp)[::-1]
    g = np.zeros((n, 3))
    g[:, :2] = tip[:, :2] + env[:, None] * (1 - w["alpha"]) * (slow - tip[:, :2]) + off
    g[:, 2] = w["grip_d"] * np.sin(w["elev"]) + 0.8 * tip[:, 2]
    g += env[:, None] * gaussian_filter1d(rng.normal(0, 1, (n, 3)), 120, axis=0) * 1.5e-3 * np.sqrt(120)
    u = g - tip
    u /= np.linalg.norm(u, axis=1, keepdims=True)

    x0 = np.cross(u, [0, 0, 1.0])
    x0 /= np.linalg.norm(x0, axis=1, keepdims=True)
    y0 = np.cross(u, x0)
    roll = w["roll"] + env * gaussian_filter1d(rng.normal(0, 1, n), 150) * np.radians(3) * np.sqrt(150)
    xb = np.cos(roll)[:, None] * x0 + np.sin(roll)[:, None] * y0
    yb = -np.sin(roll)[:, None] * x0 + np.cos(roll)[:, None] * y0
    R = np.stack([xb, yb, u], axis=2) @ _rotvec_to_mat(w["mount"])
    return u, R


def imu_from_motion(pos, R):
    """Ideal accelerometer + gyro readings at FS_SIM for a sensor at `pos` with orientation R."""
    dt = 1 / FS_SIM
    acc = np.gradient(np.gradient(pos, dt, axis=0), dt, axis=0)
    f = np.einsum("nji,nj->ni", R, acc + [0, 0, G])
    dR = np.gradient(R, dt, axis=0)
    omega = _skew_vee(np.einsum("nji,njk->nik", R, dR))
    return np.hstack([f, omega])


def _decimate(x, k=FS_SIM // FS_IMU):
    n = len(x) // k
    return x[: n * k].reshape(n, k, *x.shape[1:]).mean(1)


def simulate(letter, w, rng):
    """Clean 100 Hz signals for one written letter, for a sensor at the top and at the tip."""
    tip, pen = tip_trajectory(letter, w, rng)
    u, R = pencil_kinematics(tip, w, rng)
    top = tip + w["pencil_len"] * u
    return dict(
        letter=letter,
        imu_top=_decimate(imu_from_motion(top, R)),
        imu_tip=_decimate(imu_from_motion(tip, R)),
        pen=_decimate(pen.astype(float)) > 0.5,
        tip_xy=_decimate(tip[:, :2]),
        top_xyz=_decimate(top),
        tip_xyz=_decimate(tip),
    )


# LSM6DS3TR-C (the IMU on the XIAO nRF52840 Sense), from ST's LSM6DS3 datasheet, table 3:
# zero-g offset typ. +-40 mg, zero-rate level typ. +-10 dps, noise density 90 ug/sqrt(Hz)
# (accelerometer, +-4 g) and 7 mdps/sqrt(Hz) (gyro). At 208 Hz ODR the noise bandwidth is
# about 104 Hz, which gives the per-sample noise below. Offsets are drawn so that the
# typical value is about 2 sigma.
ACC_OFFSET_SD = 0.2              # m/s^2, ~20 mg, as it leaves the factory
ACC_OFFSET_CAL_SD = 0.05         # m/s^2, ~5 mg left after tools/record.py --calibrate-acc
ACC_NOISE_SD = 90e-6 * G * 104 ** 0.5   # ~0.009 m/s^2
GYR_OFFSET_SD = np.radians(5.0)  # rad/s
GYR_NOISE_SD = np.radians(7e-3 * 104 ** 0.5)  # ~0.0012 rad/s


def add_sensor_noise(imu, pen, rng, mult=1.0, acc_calibrated=True):
    """LSM6DS3TR-C-like IMU + contact-mic pen detector.

    The offsets are drawn once per call, so each letter gets its own; `mult` scales every
    error term for the noise experiments. acc_calibrated=True models a board whose
    accelerometer offset was measured once with the six-pose calibration; False models the
    chip as it ships. The gyro offset is always the uncalibrated one (remove_gyro_bias or
    reconstruct_tip take it out per letter).
    """
    n = len(imu)
    acc = imu[:, :3] * (1 + rng.normal(0, 0.01 * mult, 3))
    acc_off = ACC_OFFSET_CAL_SD if acc_calibrated else ACC_OFFSET_SD
    acc = acc + rng.normal(0, acc_off * mult, 3) + rng.normal(0, ACC_NOISE_SD * mult, (n, 3))
    gyr = imu[:, 3:] + rng.normal(0, GYR_OFFSET_SD * mult, 3) + rng.normal(0, GYR_NOISE_SD * mult, (n, 3))
    delay = rng.integers(1, 4)
    p = np.concatenate([np.zeros(delay, bool), pen[:-delay]])
    flips = rng.random(n) < 0.01 * mult
    p = np.where(flips, ~p, p)
    return np.hstack([acc, gyr]), p


def remove_gyro_bias(imu, n_still=20):
    """Subtract the gyro reading of the still moment before the letter (its zero-rate offset).

    The pencil is held still for a moment before writing; the firmware's still flag marks it
    in real recordings.
    """
    out = imu.copy()
    out[:, 3:] -= imu[:n_still, 3:].mean(0)
    return out


def align_roll(imu, n_rest=20):
    """Rotate x/y around the pencil axis (z) so gravity, seen while the pencil is still, always points the same way.

    Removes how the cap happens to be rotated around the pencil, which differs per user.
    """
    g = imu[:n_rest, :3].mean(0)
    phi = np.arctan2(g[1], g[0])
    c, s = np.cos(-phi), np.sin(-phi)
    out = imu.copy()
    for k in (0, 3):
        x, y = imu[:, k], imu[:, k + 1]
        out[:, k], out[:, k + 1] = c * x - s * y, s * x + c * y
    return out


def reconstruct_tip(imu, pencil_len, azim):
    """Dead-reckon the tip path from top-mounted IMU data.

    Uses the still moments before and after the letter: they give the gyro bias, gravity
    gives the initial tilt,
    the known pencil length maps top motion to tip motion, and the velocity is forced to
    zero at both ends (zero-velocity update), which cancels constant accelerometer bias.
    """
    dt = 1 / FS_IMU
    n0 = int(0.2 * FS_IMU)
    acc = imu[:, :3]
    gyr = imu[:, 3:] - np.vstack([imu[:n0, 3:], imu[-n0:, 3:]]).mean(0)  # gyro bias from still moments
    up = acc[:n0].mean(0)
    up /= np.linalg.norm(up)
    h = np.array([0, 0, 1.0]) - up[2] * up
    h /= np.linalg.norm(h)
    q = np.cross(up, h)
    ex = np.cos(azim) * h - np.sin(azim) * q
    ey = np.sin(azim) * h + np.cos(azim) * q
    R = np.zeros((len(acc), 3, 3))
    R[0] = np.stack([ex, ey, up])
    for k in range(1, len(acc)):
        R[k] = R[k - 1] @ _rotvec_to_mat(0.5 * (gyr[k - 1] + gyr[k]) * dt)
    a = np.einsum("nij,nj->ni", R, acc) - [0, 0, G]
    v = np.cumsum(a, 0) * dt
    v0, v1 = v[:n0].mean(0), v[-n0:].mean(0)
    t = np.linspace(0, 1, len(v))[:, None]
    v = v - (v0 + t * (v1 - v0))
    top = np.cumsum(v, 0) * dt
    u = R[:, :, 2]
    tip = top - pencil_len * (u - u[0])
    return tip[:, :2]
