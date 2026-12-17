"""Blind "AI reads the shape" test, like lip reading from video.

Two new writers each write A-Z. Only the noisy top-of-pencil IMU + mic data is used to
rebuild the tip path, the panels are shuffled, and the answer key is written to a
separate file so a vision model (or a person) can guess the letters without seeing it.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sim

INK = "#257de0"
rng = np.random.default_rng(123)
items = []
for wi in range(2):
    w = sim.sample_writer(rng)
    azim_cal = w["azim"] + rng.normal(0, np.radians(5))     # one-time calibration, ±5°
    len_meas = w["pencil_len"] + rng.normal(0, 0.005)        # pencil length measured ±5 mm
    for L in sim.LETTERS:
        s = sim.simulate(L, w, rng)
        imu, pen = sim.add_sensor_noise(s["imu_top"], s["pen"], rng)
        rec = sim.reconstruct_tip(imu, pen, len_meas, azim_cal)
        true = s["tip_xy"] - s["tip_xy"][0]
        m = s["pen"]
        err = float(np.sqrt(((rec - true)[m] ** 2).sum(1)).mean() / w["height"])
        items.append(dict(letter=L, writer=wi, rec=rec, pen=pen, true=true, true_pen=s["pen"], err=err))

order = rng.permutation(len(items))
with open("vision_key.gen.json", "w") as f:
    json.dump([dict(panel=i + 1, letter=items[j]["letter"], writer=items[j]["writer"],
                    err=round(items[j]["err"], 3)) for i, j in enumerate(order)], f, indent=1)


def draw(ax, xy, pen, color):
    idx = np.flatnonzero(pen)
    for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if len(seg) > 1:
            ax.plot(xy[seg, 0] * 1000, xy[seg, 1] * 1000, color=color, lw=2, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#dddddd")


fig, axes = plt.subplots(6, 9, figsize=(13.5, 9.5))
for k, ax in enumerate(axes.flat):
    if k >= len(order):
        ax.axis("off")
        continue
    it = items[order[k]]
    draw(ax, it["rec"], it["pen"], INK)
    ax.set_title(f"#{k + 1}", fontsize=10, color="#666666")
fig.suptitle("Tip paths rebuilt from the pencil-top sensor only (shuffled, unlabeled)", fontsize=13)
fig.tight_layout()
fig.savefig("vision_blind.png", dpi=110)
