"""Steady Gaussian plumes, inserted with the lookup table and simulator of the package marss2l.

These are the plumes of the cataloged overpasses (Section "Real Plumes") and of the experiments on
reference images (Section S8.5) and earlier experiments (Section S8.9). The injection experiment
uses the forward model in instrument.py instead. Columns are in ppb, in the convention of the
package: 1 ppb is spread over a layer of 8 km.

Both codes solve for the 20 m pixels, by different methods. Each keeps its own solver, so that its
stored results can be reproduced to the last digit.
"""
import numpy as np
from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator
from marss2l.mars_sentinel2.quantification import obtain_flux_rate_s2l89
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from scipy.special import erf

from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.projection.grid import BILINEAR_MATRICES, IMAGE_SIZE, SWIR_BANDS

PIXEL_M = 10.0
CELLS_PER_10M = 4
CELLS_PER_20M = 8
CELL_M = PIXEL_M / CELLS_PER_10M
MARGIN = 8  # 10 m pixels around the image

# Width of the plume: sigma = 104 m x (distance in km) ^ 0.894, Pasquill stability class C.
SPREAD_M = 104.0
SPREAD_EXPONENT = 0.894
SOURCE_SIZE_M = 10.0

# Standard deviation of the instrument response in metres: Gaussian fitted to the response files of
# ESA, mean of B11, B12 and both directions. Integration over the 20 m pixel is included.
RESPONSE_WIDTH_M = {"S2A": 11.7, "S2B": 11.5, "S2C": 10.6}

PLUME_SIMULATOR = PlumeSimulator()

# Centres of the fine cells, in 10 m pixels from the centre of the first image pixel.
_FINE_CENTRES = (
    (np.arange((IMAGE_SIZE + 2 * MARGIN) * CELLS_PER_10M) + 0.5) / CELLS_PER_10M - 0.5 - MARGIN)


def _grid_matrix(phase):
    matrix, _ = BILINEAR_MATRICES[phase]
    return matrix, 2 * (np.arange(matrix.shape[1]) - phase)


# phase -> (interpolation matrix, centres of the 20 m pixels in 10 m pixels)
GRID_MATRICES = {phase: _grid_matrix(phase) for phase in BILINEAR_MATRICES}
_INVERSE_MATRICES = {
    phase: np.linalg.pinv(matrix) for phase, (matrix, _) in GRID_MATRICES.items()}


# ---------------------------------------------------------------- the plume
def methane_mass_per_ppb_pixel():
    """Mass in kg of 1 ppb of methane over one 10 m pixel, in the convention of the package."""
    ones = np.ones((10, 10))
    flux = obtain_flux_rate_s2l89(
        ones * 100.0, ones > 0, 3.0, resolution=(PIXEL_M, PIXEL_M), n_samp=10)
    return flux["IME"] / 100 / 100


def _wind_coordinates(rows, columns, source, wind_u, wind_v):
    """Distance in metres along the wind and across it (positive to the left). Row 0 is north."""
    speed = np.hypot(wind_u, wind_v)
    east = (columns - source[1])[None, :] * PIXEL_M
    north = -(rows - source[0])[:, None] * PIXEL_M
    along = (east * wind_u + north * wind_v) / speed
    across = (-east * wind_v + north * wind_u) / speed
    return along, across


def _plume_width(along):
    spread = SPREAD_M * (np.maximum(along, 0) / 1000) ** SPREAD_EXPONENT
    return np.sqrt(SOURCE_SIZE_M ** 2 + spread ** 2)


def gaussian_ppb(rate_kg_h, wind_u, wind_v, source=(100, 100)):
    """Column of the plume in ppb on the 10 m pixels of the image, averaged across each pixel."""
    pixels = np.arange(IMAGE_SIZE)
    along, across = _wind_coordinates(pixels, pixels, source, wind_u, wind_v)
    width = _plume_width(along)
    right_edge = erf((across + PIXEL_M / 2) / width / 2 ** 0.5)
    left_edge = erf((across - PIXEL_M / 2) / width / 2 ** 0.5)
    crosswind_per_m = (right_edge - left_edge) / 2 / PIXEL_M
    downwind_share = np.clip(along / PIXEL_M + 0.5, 0, 1)  # the source pixel is half filled
    kg_per_m = rate_kg_h / 3600 / np.hypot(wind_u, wind_v)
    kg_per_pixel = kg_per_m * crosswind_per_m * downwind_share * PIXEL_M ** 2
    return kg_per_pixel / methane_mass_per_ppb_pixel()


def gaussian_column(rate_kg_h, wind_u, wind_v, source):
    """Column of the same plume in ppb on a grid of 2.5 m cells with a margin around the image."""
    along, across = _wind_coordinates(_FINE_CENTRES, _FINE_CENTRES, source, wind_u, wind_v)
    width = _plume_width(along)
    kg_per_m = rate_kg_h / 3600 / np.hypot(wind_u, wind_v)
    kg_per_m2 = kg_per_m * np.exp(-across ** 2 / 2 / width ** 2) / width / np.sqrt(2 * np.pi)
    kg_per_m2 = kg_per_m2 * np.clip(along / CELL_M + 0.5, 0, 1)
    return kg_per_m2 / (methane_mass_per_ppb_pixel() / 100)


def plume_core(column_ppb, limit_ppb=50.0, smallest_area=100):
    """Pixels of the plume: column of at least `limit_ppb`, and never fewer than `smallest_area`."""
    column_of_last_pixel = np.sort(column_ppb, axis=None)[-smallest_area]
    return column_ppb >= min(limit_ppb, column_of_last_pixel)


# ---------------------------------------------------------------- insertion
def recover_20m(band):
    """20 m pixels behind a 10 m band: (rms residual, row phase, column phase, pixels)."""
    values, best = band.astype(float), None
    for row_phase in GRID_MATRICES:
        for column_phase in GRID_MATRICES:
            pixels = _INVERSE_MATRICES[row_phase] @ values @ _INVERSE_MATRICES[column_phase].T
            difference = _interpolate_to_10m(pixels, row_phase, column_phase) - values
            residual = float(np.sqrt((difference ** 2).mean()))
            if best is None or residual < best[0]:
                best = (residual, row_phase, column_phase, pixels)
    return best


def _interpolate_to_10m(pixels_20m, row_phase, column_phase):
    return GRID_MATRICES[row_phase][0] @ pixels_20m @ GRID_MATRICES[column_phase][0].T


def _transmittance(column_ppb, scene):
    """Transmittance of the plume in B11 and B12, from the lookup table of the package."""
    transmittance_b12, transmittance_b11 = (
        PLUME_SIMULATOR.transmittance_simulator.transmittance_B12_B11(
            scene.satellite, scene.view_zenith_deg, scene.sun_zenith_deg,
            deltach4=np.clip(column_ppb, 0, PLUME_SIMULATOR.max_val_ch4_ppb)))
    return {"B11": np.asarray(transmittance_b11, float),
            "B12": np.asarray(transmittance_b12, float)}


def _instrument_response(field, satellite):
    return gaussian_filter(field, RESPONSE_WIDTH_M[satellite] / CELL_M, mode="nearest")


def _sample(field, rows, columns, shift=0.0):
    """Values of a fine field at positions given in 10 m pixels, by linear interpolation.

    shift: moves the positions down and right, in fine cells.
    """
    fine_rows = (rows + MARGIN + 0.5) * CELLS_PER_10M - 0.5 + shift
    fine_columns = (columns + MARGIN + 0.5) * CELLS_PER_10M - 0.5 + shift
    positions = np.meshgrid(fine_rows, fine_columns, indexing="ij")
    return map_coordinates(field, positions, order=1, mode="nearest")


def _absorb_in_20m_pixels(band, seen, shift=0.0):
    """Band after `seen`, the absorbed share on the fine grid, is applied to its 20 m pixels."""
    _, row_phase, column_phase, pixels = recover_20m(band)
    centres = GRID_MATRICES[row_phase][1], GRID_MATRICES[column_phase][1]
    absorbed_20m = _sample(seen, *centres, shift)
    return band - _interpolate_to_10m(pixels * absorbed_20m, row_phase, column_phase)


def _to_integers(band, dtype):
    return np.round(band).clip(0).astype(dtype)


def insert_gaussian(image, column_ppb, scene, blur=True):
    """Six-band image with a plume inserted by the sensor-consistent pathway.

    column_ppb: field on the 2.5 m grid, as from gaussian_column().
    blur: False for fields retrieved from Sentinel-2, which the instrument has blurred already.
    """
    changed_image = image.copy()
    for band_name, transmittance in _transmittance(column_ppb, scene).items():
        absorbed = 1 - transmittance
        seen = _instrument_response(absorbed, scene.satellite) if blur else absorbed
        index = SWIR_BANDS[band_name]
        changed_image[index] = _to_integers(
            _absorb_in_20m_pixels(image[index], seen), image.dtype)
    return changed_image


def insert_gaussian_step(image, rate_kg_h, wind, source, scene, step):
    """Six-band image with a Gaussian plume, inserted by one of the four pathways of the article.

    The steps between 10 m injection and the sensor-consistent pathway were compared in an earlier
    experiment (Table S13, "Which step matters?"). wind: (east, north) in m/s.
    """
    if step == INJECTION_10M:
        column_ppb = gaussian_ppb(rate_kg_h, *wind, source=source)
        return _multiply_at_10m(image, column_ppb, scene)
    column_ppb = gaussian_column(rate_kg_h, *wind, source)
    if step == SENSOR_CONSISTENT:
        return insert_gaussian(image, column_ppb, scene)

    changed_image = image.copy()
    for band_name, transmittance in _transmittance(column_ppb, scene).items():
        absorbed = 1 - transmittance
        index = SWIR_BANDS[band_name]
        if step == RESPONSE_10M:
            pixels = np.arange(IMAGE_SIZE)
            seen = _instrument_response(absorbed, scene.satellite)
            changed = image[index] * (1 - _sample(seen, pixels, pixels))
        elif step == AVERAGING_20M:
            # A box of 8 cells has its centre between two cells; the filter puts the mean half a
            # cell up and left of it.
            mean_over_20m = uniform_filter(absorbed, CELLS_PER_20M, mode="nearest")
            changed = _absorb_in_20m_pixels(image[index], mean_over_20m, shift=0.5)
        else:
            raise ValueError(f"unknown pathway: {step}")
        changed_image[index] = _to_integers(changed, image.dtype)
    return changed_image


def _multiply_at_10m(image, column_ppb, scene):
    """Column given on 10 m pixels, multiplied onto the interpolated 10 m bands."""
    changed_image = image.copy()
    for band_name, transmittance in _transmittance(column_ppb, scene).items():
        index = SWIR_BANDS[band_name]
        changed_image[index] = np.round(image[index] * transmittance)
    return changed_image
