"""Score of a map and place of its strongest region (article, Section "Images and Detector").

The score is the highest threshold at which a connected region of at least 100 pixels remains. The
place is judged by the share of that region that lies inside a mask, for example the mask of the
plume. The module does not import torch, so that helper processes stay small.
"""
from itertools import combinations

import numpy as np
from scipy.ndimage import label

MIN_PIXELS = 100
NEIGHBORS = np.ones((3, 3))  # pixels that touch at a corner belong to one region
REFERENCE_SUBSETS = {size: np.array(list(combinations(range(10), size))) for size in (2, 3, 5)}


def strongest_region(probabilities, tolerance=1e-5):
    """Score of the map and a mask of the region that is the last one to fall below 100 pixels.

    The threshold is found by bisection. A region that is too small at one threshold is too small at
    every higher one, so only the regions that passed the last threshold are searched again.
    """
    hundredth_strongest = np.partition(probabilities, -MIN_PIXELS, axis=None)[-MIN_PIXELS]
    low, high = 0.0, float(hundredth_strongest)
    window, first_row, first_col = probabilities, 0, 0
    best = None
    while high - low > tolerance:
        threshold = (low + high) / 2
        labels, _ = label(window > threshold, structure=NEIGHBORS)
        pixels = np.bincount(labels.ravel())
        pixels[0] = 0  # label 0 is everything below the threshold
        if pixels.max() < MIN_PIXELS:
            high = threshold
            continue
        low = threshold
        best = (first_row, first_col, labels == pixels.argmax())
        large = (pixels >= MIN_PIXELS)[labels]
        rows, cols = np.flatnonzero(large.any(1)), np.flatnonzero(large.any(0))
        window = np.where(large, window, 0)[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        first_row, first_col = first_row + rows[0], first_col + cols[0]

    if best is None:
        # No threshold above zero holds a region: the whole map counts as the region.
        return (low + high) / 2, np.ones(probabilities.shape, bool)
    row, col, region_in_window = best
    height, width = region_in_window.shape
    region = np.zeros(probabilities.shape, bool)
    region[row : row + height, col : col + width] = region_in_window
    return (low + high) / 2, region


def score_and_place(probabilities, masks, tolerance=1e-5):
    """Score, then the share of the strongest region inside each mask."""
    score, region = strongest_region(probabilities, tolerance)
    pixels = region.sum()
    return [score, *((region & mask).sum() / pixels for mask in masks)]


def scores_of_single_maps(maps, masks):
    return np.array([score_and_place(one_map, masks) for one_map in maps])


def scores_of_mean_maps(maps, size, masks):
    """The same for the mean map of every choice of `size` maps out of ten."""
    means = (maps[list(subset)].mean(0) for subset in REFERENCE_SUBSETS[size])
    return np.array([score_and_place(mean, masks, 1e-4) for mean in means])
