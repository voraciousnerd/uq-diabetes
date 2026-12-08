"""Hypoglycaemia episodes on the 5-min CGM grid (decisions D40-D42 in DECISIONS.md)."""
from __future__ import annotations
import numpy as np

K = 3                  # consecutive samples that start / end an episode (>= 15 min), D40
MAX_NAN = 5            # a longer run of missing samples (> 30 min, D7) closes an ongoing episode, D40


def episodes(cgm, thr=70.0):
    """Return (onsets, ongoing).
    onsets  : grid indices of the FIRST of K consecutive samples < thr that open an episode.
    ongoing : bool array; ongoing[t] is True if, using samples up to t only, an episode is open at t (causal, D41)."""
    onsets, ongoing = [], np.zeros(len(cgm), bool)
    on = False; low = high = nan = 0
    for t, g in enumerate(cgm):
        if np.isnan(g):
            nan += 1; low = high = 0
            if nan > MAX_NAN:
                on = False
        else:
            nan = 0
            if g < thr:
                low += 1; high = 0
                if not on and low == K:
                    on = True; onsets.append(t - K + 1)
            else:
                high += 1; low = 0
                if on and high == K:
                    on = False
        ongoing[t] = on
    return np.array(onsets, int), ongoing


def eligible(cgm, ongoing, origins, thr=70.0):
    """Origins at which an alarm may be raised (D41): current CGM >= thr and no open episode."""
    return origins[(cgm[origins] >= thr) & ~ongoing[origins]]


def scorable(onsets, elig, h):
    """For each onset T: is there an eligible origin in [T-h, T)? (D42; h in grid steps)."""
    e = np.sort(elig)
    return np.searchsorted(e, onsets, "left") > np.searchsorted(e, onsets - h, "left")


def _selftest():
    n = np.nan
    on, og = episodes(np.array([100, 60, 60, 100, 60, 60, 60, 80, 80, 60, 80, 80, 80, 100], float))
    assert on.tolist() == [4] and og[6] and og[11] and not og[12] and not og[5]
    assert episodes(np.array([60, 60, n, 60, 60], float))[0].size == 0                 # missing sample resets the count
    on, og = episodes(np.array([60, 60, 60] + [n] * 6 + [60, 60, 60], float))
    assert on.tolist() == [0, 9] and not og[8]                                          # long gap closes the episode
    on, og = episodes(np.array([60, 60, 60] + [n] * 5 + [60, 60, 60], float))
    assert on.tolist() == [0] and og[7]                                                 # short gap does not
    assert scorable(np.array([10]), np.array([4]), 6).tolist() == [True]
    assert scorable(np.array([10]), np.array([3, 10]), 6).tolist() == [False]

