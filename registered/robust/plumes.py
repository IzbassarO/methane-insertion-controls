"""Controlled plumes: steady Gaussian column field, injected by the official marss2l simulator."""
import numpy as np
from scipy.special import erf

from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator
from marss2l.mars_sentinel2.quantification import obtain_flux_rate_s2l89
from pilot.physics import B11, B12

SIZE, RES_M = 200, 10.0
_sim = None


def kg_per_ppb_pixel():
    """Methane mass of 1 ppb over one 10 m pixel in the official convention (8 km layer)."""
    one = np.ones((10, 10))
    r = obtain_flux_rate_s2l89(one * 100.0, one > 0, 3.0, resolution=(RES_M, RES_M), n_samp=10)
    return r["IME"] / 100 / 100


def gaussian_ppb(q_kgh, u, v, source=(100, 100), a=104.0, size=SIZE):
    """Column enhancement in ppb of a steady plume of q_kgh in wind (u, v) m/s; row 0 is north.

    sigma_y = a * x_km^0.894 (Pasquill class C for a = 104) plus a 10 m source. The column does not depend
    on vertical mixing. Real plumes are patchy; this is their time average.
    """
    U = np.hypot(u, v)
    east = (np.arange(size) - source[1])[None, :] * RES_M
    north = -(np.arange(size) - source[0])[:, None] * RES_M
    x, y = (east * u + north * v) / U, (-east * v + north * u) / U
    s = np.sqrt(10.0 ** 2 + (a * (np.maximum(x, 0) / 1000) ** .894) ** 2)
    across = (erf((y + RES_M / 2) / s / 2 ** .5) - erf((y - RES_M / 2) / s / 2 ** .5)) / 2 / RES_M  # 1/m, averaged over a pixel
    along = np.clip(x / RES_M + .5, 0, 1)  # the source pixel is half filled
    return q_kgh / 3600 / U * across * along * RES_M ** 2 / kg_per_ppb_pixel()


def core(ppb, level=50.0, n=100):
    """Pixels that count as 'the plume' when a detection is matched: above `level`, at least the n strongest."""
    return ppb >= min(level, np.sort(ppb, axis=None)[-n])


def inject(image, ppb, satellite, sza, vza):
    """Six-band image (B02..B12, reflectance x 10,000) with the plume absorbed in B11 and B12."""
    global _sim
    _sim = _sim or PlumeSimulator()
    r = _sim.simulate_plume(ch4=ppb.astype(float), plume_mask=ppb > 0, wind_vector_ch4=(1.0, 0.0), wind_vector_image=(1.0, 0.0),
                            image=image, b11_index=B11, b12_index=B12, satellite=satellite, vza=vza, sza=sza, loc_injection=(0, 0),
                            plume_source=(0, 0), smooth_ch4=False)
    return r["image"]


def transport_flux(ppb, u, v, at_m=300.0, source=(100, 100)):
    """Flux in kg/h through a cross-section: mass per metre of plume length times wind. Independent of IME."""
    U = np.hypot(u, v)
    east = (np.arange(SIZE) - source[1])[None, :] * RES_M
    north = -(np.arange(SIZE) - source[0])[:, None] * RES_M
    x = (east * u + north * v) / U
    band = np.abs(x - at_m) < 100
    return float(ppb[band].sum() * kg_per_ppb_pixel() / 200 * U * 3600)
