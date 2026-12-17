"""Train a small 1D-CNN to recognize letters from raw IMU data and run the experiments.

Every test uses writers the model never saw during training.
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn

import sim

N_USERS, REPS, SEQ = 20, 15, 96
TEST_USERS = list(range(15, 20))
torch.set_num_threads(8)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def build_dataset(seed=0):
    rng = np.random.default_rng(seed)
    writers = [sim.sample_writer(rng) for _ in range(N_USERS)]
    data = []
    for u, w in enumerate(writers):
        for _ in range(REPS):
            for li, L in enumerate(sim.LETTERS):
                s = sim.simulate(L, w, rng)
                s["user"], s["label"] = u, li
                data.append(s)
    return writers, data


def align_roll(imu, n_rest=20):
    """Rotate x/y so gravity, seen while the pencil is still, always points the same way.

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


def features(s, rng, placement="top", noise=1.0, use_pen=True, align=True):
    imu, pen = sim.add_sensor_noise(s["imu_" + placement], s["pen"], rng, noise)
    if align:
        imu = align_roll(imu)
    x = np.hstack([imu, pen[:, None].astype(float) if use_pen else np.zeros((len(pen), 1))])
    t_old = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, SEQ)
    return np.stack([np.interp(t_new, t_old, x[:, c]) for c in range(x.shape[1])])


class Net(nn.Module):
    def __init__(self, n_in=7, n_out=26):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())
        self.f = nn.Sequential(block(n_in, 48, 7), block(48, 64, 5), nn.MaxPool1d(2),
                               block(64, 96, 5), nn.MaxPool1d(2), block(96, 96, 3),
                               nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(96, n_out))

    def forward(self, x):
        return self.f(x)


def run(data, train_users, test_users=TEST_USERS, seed=0, **feat):
    rng = np.random.default_rng(seed + 1)
    torch.manual_seed(seed)
    tr = [s for s in data if s["user"] in train_users]
    te = [s for s in data if s["user"] in test_users]
    Xtr = np.stack([features(s, rng, **feat) for s in tr]).astype(np.float32)
    Xte = np.stack([features(s, rng, **feat) for s in te]).astype(np.float32)
    ytr = np.array([s["label"] for s in tr])
    yte = np.array([s["label"] for s in te])
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr_t, ytr_t = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, device=DEV)

    epochs = 30 * 15 // len(train_users)  # same number of training steps for every experiment
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(Xtr) // 128 + 1))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]
            xb = Xtr_t[idx]
            xb = xb * (1 + 0.05 * torch.randn(len(idx), xb.shape[1], 1, device=DEV))  # gain jitter
            loss = nn.functional.cross_entropy(net(xb), ytr_t[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(Xte, device=DEV)).argmax(1).cpu().numpy()
    return float((pred == yte).mean()), yte, pred


if __name__ == "__main__":
    t0 = time.time()
    writers, data = build_dataset()
    print(f"dataset: {len(data)} samples in {time.time() - t0:.0f}s", flush=True)

    train15 = list(range(15))
    exps = [
        ("main", dict(train_users=train15)),
        ("sensor_at_tip", dict(train_users=train15, placement="tip")),
        ("no_pen_channel", dict(train_users=train15, use_pen=False)),
        ("no_roll_alignment", dict(train_users=train15, align=False)),
        ("no_roll_alignment_users_5", dict(train_users=list(range(5)), align=False)),
        ("noise_x3", dict(train_users=train15, noise=3.0)),
        ("noise_x10", dict(train_users=train15, noise=10.0)),
        ("train_users_2", dict(train_users=list(range(2)))),
        ("train_users_5", dict(train_users=list(range(5)))),
        ("train_users_10", dict(train_users=list(range(10)))),
    ]
    results = {}
    for name, kw in exps:
        t1 = time.time()
        accs, conf = [], None
        for seed in (0, 1, 2):
            acc, yte, pred = run(data, seed=seed, **kw)
            accs.append(acc)
            if name == "main" and seed == 0:
                conf = np.zeros((26, 26), int)
                np.add.at(conf, (yte, pred), 1)
        results[name] = dict(acc=float(np.mean(accs)), accs=accs)
        if conf is not None:
            results[name]["confusion"] = conf.tolist()
        print(f"{name:16s} acc {np.mean(accs):.3f} {accs} ({time.time() - t1:.0f}s)", flush=True)
    with open("results.gen.json", "w") as f:
        json.dump(results, f)
