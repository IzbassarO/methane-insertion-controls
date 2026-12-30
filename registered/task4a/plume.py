"""Methane inserted at the native 20 m sampling of B11 and B12.

The archive chips hold B11 and B12 as an exact bilinear interpolation of a 20 m grid (residual = rounding), so the 20 m pixels can be
solved for. The plume is built on a 2.5 m grid, turned into transmittance there (absorption is not linear), averaged with the measured
response of a 20 m pixel, multiplied into the recovered 20 m pixels and interpolated to 10 m exactly as the archive does.
"""
import numpy as np
from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator
from scipy.ndimage import gaussian_filter, map_coordinates

from pilot.physics import B11, B12
from robust.plumes import kg_per_ppb_pixel

SIZE, FINE, PAD = 200, 4, 8  # chip size, fine cells per 10 m pixel (2.5 m), margin in pixels
# Width of the measured response of B11 and B12, pixel integration included: Gaussian fitted to the ESA PSF files, mean of both bands and axes.
# https://sentiwiki.copernicus.eu/web/s2-mission ; it reproduces the MTF at Nyquist of 0.17-0.23 in the 2024 L1C Data Quality Report.
PSF_SIGMA_M = {"S2A": 11.7, "S2B": 11.5, "S2C": 10.6}
SIM = PlumeSimulator()
_c = (np.arange((SIZE + 2 * PAD) * FINE) + .5) / FINE - .5 - PAD  # fine cell centres in chip pixel coordinates


def _matrix(phase):
    x = np.arange(SIZE) / 2 + phase
    k = np.floor(x).astype(int)
    m = np.zeros((SIZE, k.max() + 2))
    m[np.arange(SIZE), k] = 1 - (x - k)
    m[np.arange(SIZE), k + 1] += x - k
    keep = m.sum(0) > 0
    return m[:, keep], 2 * (np.flatnonzero(keep) - phase)  # interpolation, positions of the 20 m centres in chip pixels


GRIDS = {p: _matrix(p) for p in (.25, .75)}
_inv = {p: np.linalg.pinv(m) for p, (m, _) in GRIDS.items()}


def native(band):
    """20 m pixels behind a 10 m band: (rms residual in counts, grid of rows, grid of columns, values)."""
    a, best = band.astype(float), None
    for r in GRIDS:
        for c in GRIDS:
            n = _inv[r] @ a @ _inv[c].T
            e = float(np.sqrt(((GRIDS[r][0] @ n @ GRIDS[c][0].T - a) ** 2).mean()))
            if best is None or e < best[0]:
                best = (e, r, c, n)
    return best


def gaussian_fine(q_kgh, u, v, source, a=104.0):
    """Steady Gaussian plume in ppb on the 2.5 m grid; same law as robust.plumes.gaussian_ppb. Row 0 is north."""
    U = np.hypot(u, v)
    east, north = (_c - source[1])[None, :] * 10, -(_c - source[0])[:, None] * 10
    x, y = (east * u + north * v) / U, (-east * v + north * u) / U
    s = np.sqrt(10.0 ** 2 + (a * (np.maximum(x, 0) / 1000) ** .894) ** 2)
    kg_m2 = q_kgh / 3600 / U * np.exp(-y ** 2 / 2 / s ** 2) / s / np.sqrt(2 * np.pi) * np.clip(x / (10 / FINE) + .5, 0, 1)
    return kg_m2 / (kg_per_ppb_pixel() / 100)


def from_10m(ppb):
    """A field given on the 10 m chip grid, copied to the 2.5 m grid; nothing outside the chip."""
    return np.kron(np.pad(ppb, PAD), np.ones((FINE, FINE)))


def respond(field, satellite):
    """What one 20 m pixel sees, on the fine grid."""
    return gaussian_filter(field, PSF_SIGMA_M[satellite] / (10 / FINE), mode="nearest")


def insert(image, fine_ppb, p, blur=True):
    """Six-band chip with the plume absorbed in B11 and B12. A zero field returns the same numbers.

    blur=False for fields retrieved by Sentinel-2 itself: the instrument has blurred them already.
    """
    t12, t11 = SIM.transmittance_simulator.transmittance_B12_B11(p.satellite, p.vza, p.sza, deltach4=np.clip(fine_ppb, 0, SIM.max_val_ch4_ppb))
    out = image.copy()
    for b, t in ((B11, t11), (B12, t12)):
        _, r, c, n = native(image[b])
        loss = 1 - np.asarray(t, float)
        loss = respond(loss, p.satellite) if blur else loss
        at = [(GRIDS[k][1] + PAD + .5) * FINE - .5 for k in (r, c)]
        loss = map_coordinates(loss, np.meshgrid(*at, indexing="ij"), order=1, mode="nearest")
        out[b] = np.round(image[b] - GRIDS[r][0] @ (n * loss) @ GRIDS[c][0].T).clip(0).astype(image.dtype)
    return out
