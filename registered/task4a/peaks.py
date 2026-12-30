"""Strongest region of a probability map. Kept free of torch so that helper processes stay small."""
from itertools import combinations

import numpy as np
from scipy.ndimage import label

MIN_PIX = 100
SUBS = {m: np.array(list(combinations(range(10), m))) for m in (2, 3, 5)}


def peak(prob, tol=1e-5):
    """Scene score and the strongest region.

    Score: largest threshold that leaves an 8-connected region of at least 100 pixels (rule of MARS-S2L).
    Region: that region at the last threshold where it still exists. Only regions that passed the last threshold are searched again.
    """
    lo, hi = 0.0, float(np.partition(prob, -MIN_PIX, axis=None)[-MIN_PIX])  # no more than the 100th strongest pixel can hold
    a, r0, c0, best = prob, 0, 0, None
    while hi - lo > tol:
        t = (lo + hi) / 2
        lab, _ = label(a > t, structure=np.ones((3, 3)))
        n = np.bincount(lab.ravel())
        n[0] = 0
        if n.max() >= MIN_PIX:
            lo, best = t, (r0, c0, lab == n.argmax())
            large = (n >= MIN_PIX)[lab]
            r, c = np.flatnonzero(large.any(1)), np.flatnonzero(large.any(0))
            a, r0, c0 = np.where(large, a, 0)[r[0]:r[-1] + 1, c[0]:c[-1] + 1], r0 + r[0], c0 + c[0]
        else:
            hi = t
    region = np.full(prob.shape, best is None)
    if best is not None:
        i, j, x = best
        region[i:i + x.shape[0], j:j + x.shape[1]] = x
    return (lo + hi) / 2, region


def where(prob, masks, tol=1e-5):
    """Score, then the share of the strongest region inside each mask."""
    s, r = peak(prob, tol)
    n = r.sum()
    return [s, *((r & m).sum() / n for m in masks)]


def singles(maps, masks):
    return np.array([where(p, masks) for p in maps])


def means(maps, m, masks):
    """The same for the mean map of every m of the ten maps."""
    return np.array([where(maps[list(s)].mean(0), masks, 1e-4) for s in SUBS[m]])
