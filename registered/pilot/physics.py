"""Physical retrievals and the two physics-only baselines.

Methane absorbs in B12 (about 2.2 um) much more than in B11 (about 1.6 um), so a plume lowers
B12/B11. A low ratio is NOT proof of methane: bright soils, water, smoke, flares, roads and
moving objects change it too. Hence the comparison with a reference scene, and human reading.
"""
import numpy as np
from scipy.ndimage import uniform_filter

from marss2l.mars_sentinel2.plume_detection import threshold_cutoff_connected_components
from marss2l.mars_sentinel2.transmittance_to_ch4 import TransmittanceCH4InterpolationFromDict

B11, B12 = 4, 5
MIN_PIXELS = 100  # smallest connected plume, as in MARS-S2L: 100 pixels = 1 ha
_lut = None


def norm_ratio(image, valid):
    """Single-pass spectral ratio B12/B11 divided by its median over clear pixels (1 = scene typical)."""
    a = image.astype(np.float64)
    ok = valid & (a[B11] > 0) & (a[B12] > 0)
    out = np.ones(a.shape[1:])
    if ok.any():
        r = a[B12][ok] / a[B11][ok]
        out[ok] = r / np.median(r)
    return out, ok


def mbmp(target, background, valid):
    """Multi-band multi-pass ratio (Irakulis-Loitxate et al., 2022): target ratio over reference ratio.

    Below 1 where B12 lost light between the two dates and B11 did not.
    """
    r, ok = norm_ratio(target, valid)
    b, ok_b = norm_ratio(background, valid)
    ok = ok & ok_b
    out = np.ones_like(r)
    out[ok] = r[ok] / b[ok]
    return np.clip(out, 0, 10), ok


def delta_xch4(ratio, ok, satellite, sza, vza):
    """Column enhancement in ppb from the ratio, by the lookup table shipped with marss2l."""
    global _lut
    _lut = _lut or TransmittanceCH4InterpolationFromDict()
    out = np.asarray(_lut.deltach4_from_ratio_transmittance(satellite=satellite, sza=sza, vza=vza, ratio_il=ratio), float)
    out[~ok] = np.nan
    return out


def scene_score(ratio, ok):
    """Largest s such that at least 100 connected clear pixels have ratio < 1 - s. Higher = more plume-like."""
    v = np.where(ok, 1 - ratio, -1.0)
    return float(threshold_cutoff_connected_components(v, threshold_pixels=MIN_PIXELS, tol=1e-4))


def scene_snr(ratio, ok):
    """scene_score of a 3x3-averaged ratio anomaly in units of its robust scene noise.

    A fixed drop of the ratio means little over a mottled surface and much over a quiet desert.
    """
    if ok.sum() < MIN_PIXELS:
        return 0.0
    w = uniform_filter(ok.astype(float), 3)
    a = np.where(w > 0, uniform_filter(np.where(ok, 1 - ratio, 0.0), 3) / np.maximum(w, 1e-9), 0.0)
    m = np.median(a[ok])
    noise = 1.4826 * np.median(np.abs(a[ok] - m))
    v = np.where(ok, (a - m) / max(noise, 1e-6), -10.0)
    return float(threshold_cutoff_connected_components(v, threshold_pixels=MIN_PIXELS, tol=1e-3))


def threshold_at_fpr(neg_scores, fpr=.10):
    """Smallest threshold with at most `fpr` of the calibration negatives above it."""
    s = np.sort(np.asarray(neg_scores))[::-1]
    return float(s[int(np.floor(fpr * len(s)))])
