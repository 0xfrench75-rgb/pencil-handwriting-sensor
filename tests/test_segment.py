"""Letter segmentation on a simulated stream of several letters."""
import numpy as np
import pytest

pytest.importorskip("scipy")
import sim  # noqa: E402
import segment  # noqa: E402


def _stream(word, seed):
    rng = np.random.default_rng(seed)
    w = sim.sample_writer(rng)
    imus, pens, spans, n = [], [], [], 0
    for letter in word:
        s = sim.simulate(letter, w, rng)
        idx = np.flatnonzero(s["pen"])
        spans.append((n + idx[0], n + idx[-1] + 1))
        imus.append(s["imu_top"])
        pens.append(s["pen"])
        n += len(s["pen"])
    # One device for the whole stream, so the offsets stay the same across letters.
    imu, pen = sim.add_sensor_noise(np.vstack(imus), np.concatenate(pens), rng)
    return sim.remove_gyro_bias(imu), pen, spans


@pytest.mark.parametrize("word,seed", [("HELLO", 1), ("FAXTEK", 2), ("BIRD", 3)])
def test_segments_match_the_letters(word, seed):
    imu, pen, spans = _stream(word, seed)
    still = segment.still_from_gyro(imu[:, 3:])
    found = segment.segment_letters(pen, still)
    assert len(found) == len(word), (found, spans)
    for (a, b), (ta, tb) in zip(found, spans):
        assert abs(a - ta) <= 5 and abs(b - tb) <= 5, ((a, b), (ta, tb))


def test_multi_stroke_letter_stays_one_segment():
    pen = np.zeros(300, bool)
    pen[50:80] = pen[100:130] = True        # two strokes, pencil moving between them
    pen[200:230] = True                     # next letter after a still pause
    still = np.ones(300, bool)
    still[80:100] = False
    pen[160] = True                         # one-sample flicker of the contact detector
    assert segment.segment_letters(pen, still) == [(50, 130), (200, 230)]


def test_no_pen_means_no_letters():
    assert segment.segment_letters(np.zeros(50, bool), np.ones(50, bool)) == []


def test_gyro_bias_removal_zeroes_the_still_start():
    rng = np.random.default_rng(4)
    w = sim.sample_writer(rng)
    s = sim.simulate("Q", w, rng)
    imu, _ = sim.add_sensor_noise(s["imu_top"], s["pen"], rng)
    assert np.abs(imu[:20, 3:].mean(0)).max() > 0.01   # several dps of offset before
    fixed = sim.remove_gyro_bias(imu)
    assert np.abs(fixed[:20, 3:].mean(0)).max() < 1e-12
    assert np.abs(fixed[:, 3:] - s["imu_top"][:, 3:]).mean() < 0.005  # only noise left
