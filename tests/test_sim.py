"""Physics checks on the simulation (numpy + scipy, no torch)."""
import numpy as np
import pytest

pytest.importorskip("scipy")
import sim  # noqa: E402


def test_upright_still_pencil_reads_plus_g_on_z():
    # The body frame the recorder's axis map targets: z runs from the tip to the top.
    R = np.repeat(np.eye(3)[None], 50, axis=0)
    pos = np.zeros((50, 3))
    imu = sim.imu_from_motion(pos, R)
    assert np.allclose(imu[:, :3], [0, 0, sim.G])
    assert np.allclose(imu[:, 3:], 0)


def test_align_roll_removes_cap_rotation():
    rng = np.random.default_rng(1)
    w = sim.sample_writer(rng)
    s = sim.simulate("R", w, rng)
    imu = s["imu_top"]
    feats = []
    for roll in (0.0, 1.1, -2.3):
        c, sn = np.cos(roll), np.sin(roll)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        turned = np.hstack([imu[:, :3] @ Rz.T, imu[:, 3:] @ Rz.T])
        feats.append(sim.align_roll(turned))
    assert np.allclose(feats[0], feats[1], atol=1e-9)
    assert np.allclose(feats[0], feats[2], atol=1e-9)


def test_reconstruction_on_clean_data_is_close():
    rng = np.random.default_rng(7)
    w = sim.sample_writer(rng)
    errs = []
    for letter in "ACELOSZ":
        s = sim.simulate(letter, w, rng)
        rec = sim.reconstruct_tip(s["imu_top"], s["pen"], w["pencil_len"], w["azim"])
        true = s["tip_xy"] - s["tip_xy"][0]
        m = s["pen"]
        errs.append(np.sqrt(((rec - true)[m] ** 2).sum(1)).mean() / w["height"])
    assert np.median(errs) < 0.1, errs
