"""Figures for the report (static PNGs)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import sim

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "text.color": TXT, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})


def physics_figure():
    rng = np.random.default_rng(7)
    w = sim.sample_writer(rng)
    s = sim.simulate("S", w, rng)
    imu, pen = sim.add_sensor_noise(s["imu_top"], s["pen"], rng)
    tip = (s["tip_xyz"] - s["tip_xyz"][0]) * 1000
    top = (s["top_xyz"] - s["top_xyz"][0]) * 1000
    t = np.arange(len(imu)) / sim.FS_IMU

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 2.2]))
    ax[0].plot(tip[:, 0], tip[:, 1], color=BLUE, lw=2)
    ax[0].set_title("Pencil tip writes \"S\"", fontsize=12)
    ax[1].plot(top[:, 0], top[:, 1], color=ORANGE, lw=2)
    ax[1].set_title("What the top (sensor) does", fontsize=12)
    lim = max(np.ptp(tip[:, :2]), np.ptp(top[:, :2])) / 2 + 1
    for a, p in ((ax[0], tip), (ax[1], top)):
        c = (p[:, :2].max(0) + p[:, :2].min(0)) / 2
        a.set_xlim(c[0] - lim, c[0] + lim)
        a.set_ylim(c[1] - lim, c[1] + lim)
        a.set_aspect("equal")
        a.set_xlabel("mm")
        a.grid(color=GRID, lw=0.8)
    for k, (lab, col) in enumerate((("accel x", BLUE), ("accel y", ORANGE), ("accel z", AQUA))):
        ax[2].plot(t, imu[:, k] - imu[:20, k].mean(), color=col, lw=1.5, label=lab)
    ax[2].fill_between(t, -4, 4, where=pen, color="#eef4fc", step="mid", label="pen on paper (mic)")
    ax[2].set_ylim(-4, 4)
    ax[2].set_xlabel("seconds")
    ax[2].set_ylabel("m/s² (gravity removed)")
    ax[2].set_title("Raw accelerometer signal the AI actually gets", fontsize=12)
    ax[2].legend(loc="upper right", frameon=False, ncol=4, fontsize=9)
    ax[2].grid(color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig("fig_physics.png", dpi=120)


def results_figures():
    r = json.load(open("results.gen.json"))
    rows = [
        ("main", "Main setup: sensor on top, 15 training writers"),
        ("sensor_at_tip", "Sensor at the tip instead (ideal)"),
        ("no_pen_channel", "No pen-on-paper microphone"),
        ("no_roll_alignment", "No cap-rotation correction"),
        ("no_roll_alignment_users_5", "No cap-rotation correction, 5 writers"),
        ("noise_x3", "3× noisier sensor"),
        ("noise_x10", "10× noisier sensor"),
        ("train_users_10", "Only 10 training writers"),
        ("train_users_5", "Only 5 training writers"),
        ("train_users_2", "Only 2 training writers"),
    ]
    acc = [r[k]["acc"] * 100 for k, _ in rows]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, acc, height=0.62, color=[BLUE] + [BLUE + "99"] * (len(rows) - 1))
    for yi, a in zip(y, acc):
        ax.text(a + 0.8, yi, f"{a:.1f}%", va="center", fontsize=10, color=TXT)
    ax.axvline(100 / 26, color=TXT2, lw=1, ls=":")
    ax.text(100 / 26 + 0.8, y[-1] - 0.55, "random guess 3.8%", fontsize=9, color=TXT2)
    ax.set_yticks(y, [lab for _, lab in rows])
    ax.set_xlim(0, 108)
    ax.set_xlabel("Letters recognized correctly, writers the AI never saw (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("fig_accuracy.png", dpi=120)

    conf = np.array(r["main"]["confusion"], float)
    conf = conf / conf.sum(1, keepdims=True) * 100
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(conf, cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(26), list(sim.LETTERS), fontsize=9)
    ax.set_yticks(range(26), list(sim.LETTERS), fontsize=9)
    ax.set_xlabel("AI's answer")
    ax.set_ylabel("Letter actually written")
    for i in range(26):
        for j in range(26):
            if i != j and conf[i, j] >= 5:
                ax.text(j, i, f"{conf[i, j]:.0f}", ha="center", va="center", fontsize=7, color=TXT)
    fig.colorbar(im, ax=ax, fraction=0.04, label="% of that letter")
    ax.set_title("Which letters get mixed up (main setup, one run)", fontsize=12)
    fig.tight_layout()
    fig.savefig("fig_confusion.png", dpi=120)


if __name__ == "__main__":
    physics_figure()
    results_figures()
