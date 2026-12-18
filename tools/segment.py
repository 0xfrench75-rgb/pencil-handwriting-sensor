"""Split a continuous recording into letters.

A letter is one or more pen-down strokes. Between strokes of the same letter the pencil
moves through the air to the next stroke; between letters the writer pauses and the
pencil is still. So a pen-up gap that contains a still stretch of at least `min_still_s`
ends a letter, and any other pen-up gap is inside one.

Works on the CSV columns from tools/record.py (pen, still) or on simulated arrays.
numpy only.
"""
import numpy as np

FS = 100


def still_from_gyro(gyr, fs=FS, thresh_rad_s=0.05, window_s=0.1):
    """Still flag from gyro rows (rad/s, offset already removed): smoothed rotation speed below thresh.

    Recordings already carry the firmware's still flag; this is for data that doesn't.
    """
    speed = np.linalg.norm(np.asarray(gyr, float), axis=1)
    k = max(int(window_s * fs), 1)
    smooth = np.convolve(speed, np.ones(k) / k, mode="same")
    return smooth < thresh_rad_s


def _runs(mask):
    """(start, end) of each run of True, end exclusive."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def segment_letters(pen, still, fs=FS, min_still_s=0.15, min_stroke_s=0.03):
    """Return (start, end) sample ranges, end exclusive, from each letter's first to last pen-down sample.

    Pen-down blips shorter than `min_stroke_s` (a 1% flicker of the contact detector) are
    ignored when they start a letter on their own.
    """
    pen = np.asarray(pen, bool)
    still = np.asarray(still, bool)
    strokes = [(a, b) for a, b in _runs(pen) if b - a >= max(int(min_stroke_s * fs), 1)]
    if not strokes:
        return []
    need = max(int(min_still_s * fs), 1)
    letters = [list(strokes[0])]
    for a, b in strokes[1:]:
        gap_still = still[letters[-1][1]:a]
        longest = max((e - s for s, e in _runs(gap_still)), default=0)
        if longest >= need:
            letters.append([a, b])
        else:
            letters[-1][1] = b
    return [tuple(map(int, x)) for x in letters]
