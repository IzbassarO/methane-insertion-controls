"""The multiband multipass (MBMP) detector (SI, Section "MBMP detector").

The retrieval follows equations 3-5 of Varon et al. (2021).

The retrieval compares B12 with B11 in the target and in a reference image and converts the
difference to a methane enhancement in ppb. The detector then smooths and scales the map and applies
the same rule of connected regions as for the network. `geometry` is always (satellite, sun zenith,
view zenith) in degrees.
"""
import json
from functools import lru_cache
from importlib.resources import files

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import label, uniform_filter

B11, B12 = 4, 5
MIN_PIXELS = 100
BACKGROUND_PPB = 1800
ENHANCEMENT_STEP_PPB = 10.0
LARGEST_ENHANCEMENT_PPB = 16000


def _load_transmittances():
    table = files("marss2l") / "mars_sentinel2/integrated_transmittances.json"
    return json.loads(table.read_text())


TRANSMITTANCES = _load_transmittances()
AIR_MASSES = TRANSMITTANCES["amf_arr"]


def _over_air_mass(values):
    return CubicSpline(AIR_MASSES, np.asarray(values).squeeze(), axis=0)


methane_of_table = _over_air_mass(TRANSMITTANCES["mr_ch4_arr"])  # ppb, at a given air mass
_transmittance_curves = {
    satellite: {
        name: _over_air_mass(values)
        for name, values in TRANSMITTANCES[satellite].items()
        if name.startswith("transmittance_b")
    }
    for satellite in ("S2A", "S2B", "S2C")
}


@lru_cache(maxsize=4096)
def enhancement_curve(satellite, sun_zenith, view_zenith):
    """Relative deviation of B12 from B11 caused by an enhancement, and these enhancements in ppb.

    The table of the package ends near an enhancement of 6480 ppb; the spline continues beyond it.
    """
    zenith_angles = np.deg2rad([sun_zenith, view_zenith])
    air_mass = np.clip(np.sum(1 / np.cos(zenith_angles)), 2, AIR_MASSES[-1])
    table_ppb = methane_of_table(air_mass)
    enhancement = np.arange(0.0, LARGEST_ENHANCEMENT_PPB + 1, ENHANCEMENT_STEP_PPB)

    def transmittance(band):
        curves = _transmittance_curves[satellite]
        with_methane = CubicSpline(table_ppb, curves[f"transmittance_{band}"](air_mass))
        background = curves[f"transmittance_{band}_bg"](air_mass)
        return with_methane(enhancement + BACKGROUND_PPB) / background

    deviation = transmittance("b11") - transmittance("b12")
    deviation -= deviation[0]
    if not np.all(np.diff(deviation) > 0):
        raise ValueError("the deviation must rise with the enhancement")
    return deviation, enhancement


def deviation_to_ppb(deviation, geometry):
    """Methane enhancement in ppb; a straight line below zero and above the last value."""
    curve, enhancement = enhancement_curve(*geometry)
    first_slope = ENHANCEMENT_STEP_PPB / curve[1]
    last_slope = ENHANCEMENT_STEP_PPB / (curve[-1] - curve[-2])
    inside = np.interp(deviation, curve, enhancement)
    below = np.minimum(deviation, 0) * first_slope
    above = np.maximum(0, deviation - curve[-1]) * last_slope
    return inside + below + above


def single_date_retrieval(image, valid, geometry):
    """Enhancement in ppb from one date.

    B12 is scaled to B11 by least squares over the valid pixels.
    """
    b11, b12 = image[B11].astype(float), image[B12].astype(float)
    scale = np.sum(b11[valid] * b12[valid]) / np.sum(b12[valid] ** 2)
    deviation = np.zeros_like(b11)
    deviation[valid] = 1 - scale * b12[valid] / b11[valid]
    return deviation_to_ppb(deviation, geometry)


def valid_pixels(target, reference, cloud_mask):
    def has_values(image):
        swir = image[B11 : B12 + 1]
        return np.isfinite(swir) & (swir > 0)

    valid = (cloud_mask == 0) & np.all(has_values(target) & has_values(reference), 0)
    if valid.sum() < MIN_PIXELS:
        raise ValueError("insufficient valid pixels")
    return valid


def scale_by_scene_noise(enhancement, valid):
    """3 x 3 mean of a map minus the scene median, in units of the robust standard deviation."""
    weight = uniform_filter(valid.astype(float), 3, mode="constant")
    smooth = uniform_filter(enhancement, 3, mode="constant") / np.maximum(weight, 1 / 9)
    supported = valid & (weight > 0.5)
    if supported.sum() < MIN_PIXELS:
        raise ValueError("insufficient smoothed support")
    center = np.median(smooth[supported])
    noise = max(1.0, 1.4826 * np.median(abs(smooth[supported] - center)))
    return np.where(supported, (smooth - center) / noise, 0.0).astype("f")


def retrieval_map(target, reference, cloud_mask, target_geometry, reference_geometry):
    valid = valid_pixels(target, reference, cloud_mask)
    in_target = single_date_retrieval(target, valid, target_geometry)
    in_reference = single_date_retrieval(reference, valid, reference_geometry)
    return scale_by_scene_noise(in_target - in_reference, valid)


def retrieval_maps(target, references, cloud_mask, geometries):
    """One map per reference. geometries: that of the target first, then those of the references."""
    return np.stack(
        [
            retrieval_map(target, reference, cloud_mask, geometries[0], geometry)
            for reference, geometry in zip(references, geometries[1:], strict=True)
        ]
    )


def score_map(values, masks, tolerance=0.001):
    """Score of a map and the share of its strongest region inside each mask.

    The same rule as detectors.regions.score_and_place, but a map without a region of 100 pixels
    above zero gets the score 0 and the shares 0.
    """
    low, high = 0.0, max(0.0, float(np.partition(values.ravel(), -MIN_PIXELS)[-MIN_PIXELS]))
    window, first_row, first_col = values, 0, 0
    best = None
    while high - low > tolerance:
        threshold = (high + low) * 0.5
        labels, _ = label(window > threshold, structure=np.ones((3, 3), dtype=bool))
        pixels = np.bincount(labels.ravel())
        pixels[0] = 0  # label 0 is everything below the threshold
        if pixels.max() < MIN_PIXELS:
            high = threshold
            continue
        low = threshold
        best = first_row, first_col, labels == np.argmax(pixels)
        large = (pixels >= MIN_PIXELS)[labels]
        rows, cols = np.flatnonzero(large.any(1)), np.flatnonzero(large.any(0))
        window = np.where(large, window, 0)[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        first_row += rows[0]
        first_col += cols[0]

    if best is None:
        return [0.0] + [0.0] * len(masks)
    row, col, region = best
    height, width = region.shape
    box = np.s_[row : row + height, col : col + width]
    shares = [np.sum(region & mask[box]) / region.sum() for mask in masks]
    return [(low + high) / 2, *shares]


def collect_scores(maps, masks, subsets, tolerance=0.001):
    """score_map for the mean map of every subset of references."""
    results = []
    for subset in subsets:
        mean_map = maps[subset[0]] if len(subset) == 1 else maps[list(subset)].mean(0)
        results.append(score_map(mean_map, masks, tolerance))
    return np.array(results)
