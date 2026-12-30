"""How a methane plume enters a Sentinel-2 image: the four insertion pathways, equations 1-4.

A plume is a column field in mol/m2 on a grid of 5 m cells. The field is first turned into the
absorbed share of the radiance, 1 - tau, and only then averaged by the pixels or by the instrument
response, because absorption is not linear in the column.

    10 m injection      I = U(n) <tau>_10
    10 m response       I = U(n) (h * tau)_10
    20 m averaging      I = U(n <tau>_20)
    sensor-consistent   I = U(n (h * tau)_20)

n: recovered 20 m pixels, U: bilinear interpolation to 10 m, h: instrument response.
Absorption is described in Section S3, the placement of the plume in Section S4 and the instrument
response in Section S5.
"""
import csv
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results, work
from insertion_controls.projection.grid import (  # noqa: F401  (SWIR_INDEX is used by other modules)
    BILINEAR_MATRICES,
    IMAGE_SIZE,
    SWIR_BANDS,
    SWIR_INDEX,
    recover_20m_pixels,
)

MARGIN = 8  # 10 m pixels around the image
FINE_CELL_M = 5.0
CELLS_PER_10M = 2
CELLS_PER_20M = 4
FINE_SIZE = (IMAGE_SIZE + 2 * MARGIN) * CELLS_PER_10M  # cells per side of the fine grid

METHANE_KG_PER_MOL = 0.01604246
PARCELS_PER_SIDE = 8  # each field cell is moved as 8 x 8 parcels of mass

RESPONSE_WIDTHS = results("01_injection_pathways") / "instrument_response_widths.csv"
ABSORPTION_SCENARIOS = {"lowest 500 m": "low", "whole column": "column"}  # keys in the table

ALL_PIXELS = (np.arange(IMAGE_SIZE), np.arange(IMAGE_SIZE))


# ---------------------------------------------------------------- the four pathways
def insert_plume(image, column, scene, pathway, scenario="lowest 500 m", width_factor=1.0,
                 extra_averaging=0.0):
    """Six-band image with the plume in B11 and B12, rounded to integers like the archive.

    column: added methane in mol/m2 on the fine grid.
    scene: needs satellite, sun_zenith_deg and view_zenith_deg.
    width_factor, extra_averaging: change the instrument response, for the checks in Section S5.
    """
    changed_image = image.copy()
    for band_name, index in SWIR_BANDS.items():
        band = image[index]
        absorbed = absorption(column, scene.satellite, band_name,
                              scene.sun_zenith_deg, scene.view_zenith_deg, scenario)
        if pathway in (RESPONSE_10M, SENSOR_CONSISTENT):
            width = [width_factor * sigma for sigma in response_width(scene.satellite, band_name)]
            blurred = blur(absorbed, width, extra_averaging)

        if pathway == INJECTION_10M:
            changed = _inject_at_10m(band, absorbed)
        elif pathway == RESPONSE_10M:
            changed = _respond_at_10m(band, blurred)
        elif pathway == AVERAGING_20M:
            changed = _average_over_20m(band, absorbed)
        elif pathway == SENSOR_CONSISTENT:
            changed = _respond_at_20m(band, blurred)
        else:
            raise ValueError(f"unknown pathway: {pathway}")
        changed_image[index] = np.clip(np.round(changed), 0, None).astype(image.dtype)
    return changed_image


def _inject_at_10m(band, absorbed):
    """Equation 1: I = U(n) <tau>_10. The archive band is U(n)."""
    return band * (1 - mean_over_pixels(absorbed, ALL_PIXELS, CELLS_PER_10M))


def _respond_at_10m(band, blurred):
    """Equation 2: I = U(n) (h * tau)_10."""
    return band * (1 - pixel_corner(blurred, ALL_PIXELS, CELLS_PER_10M))


def _average_over_20m(band, absorbed):
    """Equation 3: I = U(n <tau>_20)."""
    _, row_phase, column_phase, pixels_20m = recover_20m_pixels(band)
    first_pixels = BILINEAR_MATRICES[row_phase][1], BILINEAR_MATRICES[column_phase][1]
    absorbed_20m = mean_over_pixels(absorbed, first_pixels, CELLS_PER_20M)
    return band - _interpolate_to_10m(pixels_20m * absorbed_20m, row_phase, column_phase)


def _respond_at_20m(band, blurred):
    """Equation 4: I = U(n (h * tau)_20)."""
    _, row_phase, column_phase, pixels_20m = recover_20m_pixels(band)
    first_pixels = BILINEAR_MATRICES[row_phase][1], BILINEAR_MATRICES[column_phase][1]
    absorbed_20m = pixel_corner(blurred, first_pixels, CELLS_PER_20M)
    return band - _interpolate_to_10m(pixels_20m * absorbed_20m, row_phase, column_phase)


def _interpolate_to_10m(pixels_20m, row_phase, column_phase):
    """U(n). Equations 3 and 4 subtract U(n (1 - tau)) from the band instead of computing U(n tau),
    which is the same but keeps the rounding of the archive where there is no plume."""
    row_matrix = BILINEAR_MATRICES[row_phase][0]
    column_matrix = BILINEAR_MATRICES[column_phase][0]
    return row_matrix @ pixels_20m @ column_matrix.T


# ---------------------------------------------------------------- values seen by the pixels
def mean_over_pixels(fine, first, size):
    """Mean of a fine field over pixels of size x size cells.

    first: (rows, columns) of the image pixels of 10 m at which these pixels start.
    """
    total = np.pad(fine.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    top, left = [(pixels + MARGIN) * CELLS_PER_10M for pixels in first]
    bottom, right = top + size, left + size
    inside = (total[np.ix_(bottom, right)] - total[np.ix_(top, right)]
              - total[np.ix_(bottom, left)] + total[np.ix_(top, left)])
    return inside / size ** 2


def pixel_corner(blurred, first, size):
    """Values of a blurred field at the centres of pixels of size x size cells.

    The centre of such a pixel is a corner of cells, which is where blur() gives its values.
    first: as in mean_over_pixels.
    """
    rows, columns = [(pixels + MARGIN) * CELLS_PER_10M + size // 2 - 1 for pixels in first]
    return blurred[np.ix_(rows, columns)]


# ---------------------------------------------------------------- instrument response
@lru_cache(None)
def response_width(satellite, band):
    """Standard deviation in metres (along track = rows, across track = columns) of the response.

    Read from a stored table, so the files of ESA are not needed. The table is written by
    experiments/01_injection_pathways/measure_instrument_response.py.
    """
    with open(RESPONSE_WIDTHS, newline="") as file:
        for row in csv.DictReader(file):
            if (row["satellite"], row["band"]) == (satellite, band):
                return float(row["along_track_m"]), float(row["across_track_m"])
    raise ValueError(f"no instrument response for {satellite} {band} in {RESPONSE_WIDTHS.name}")


def measure_response_width(satellite, band):
    """The same two widths, calculated from the table published by ESA.

    ESA gives the response in steps of 4 m. The width is that of the Gaussian with the same
    transfer function at a wavelength of 40 m, the shortest that 20 m pixels resolve.
    """
    folder = work("01_injection_pathways") / "instrument_response" / satellite
    file = next(folder.rglob(f"*{band}.csv"), None)
    if file is None:
        raise FileNotFoundError(
            f"The instrument response of ESA for {satellite} {band} is not in {folder}. "
            "Run: python scripts/download/instrument_and_spectroscopy.py")
    table = np.loadtxt(file, delimiter=",")
    table = table / table.sum()
    distance_m = (np.arange(33) - 16) * 4
    wave = np.cos(2 * np.pi * distance_m / 40)
    transfer_along = (table.sum(1) * wave).sum()
    transfer_across = (table.sum(0) * wave).sum()
    return _gaussian_width(transfer_along), _gaussian_width(transfer_across)


def _gaussian_width(transfer_at_40m):
    return float(np.sqrt(-np.log(transfer_at_40m) / 2) / np.pi * 40)


def blur(field, width, extra_averaging=0.0):
    """Fine field seen through a Gaussian response of the given width (along, across track) in m.

    Entry [i, j] of the result is the value at the corner shared by cells i, i+1 and j, j+1.
    The published response already contains the integration over the 20 m pixel. extra_averaging
    is the side in metres of an additional square average, used only to test averaging twice.
    """
    def transfer(frequency, sigma):
        response = np.exp(-2 * (np.pi * sigma * frequency) ** 2)
        half_cell_shift = np.exp(1j * np.pi * frequency * FINE_CELL_M)
        return response * half_cell_shift * np.sinc(extra_averaging * frequency)

    along = transfer(np.fft.fftfreq(FINE_SIZE, FINE_CELL_M), width[0])
    across = transfer(np.fft.rfftfreq(FINE_SIZE, FINE_CELL_M), width[1])
    return np.fft.irfft2(np.fft.rfft2(field) * along[:, None] * across[None], field.shape)


# ---------------------------------------------------------------- absorption
@lru_cache(None)
def load_absorption_table():
    """Absorbed share of the band radiance, written by build_absorption_table.py.

    Keys: "amf" (air mass factor), "extra" (added column, mol/m2) and, for each satellite, band
    and scenario, an array such as "S2A_B12_low" (air mass factor x added column).
    """
    return dict(np.load(results("01_injection_pathways") / "absorption_table.npz"))


@lru_cache(512)
def _absorption_curve(satellite, band, air_mass, scenario):
    """Added column and absorbed share at one air mass factor."""
    table = load_absorption_table()
    tabulated = table[f"{satellite}_{band}_{ABSORPTION_SCENARIOS[scenario]}"]
    at_air_mass = CubicSpline(table["amf"], tabulated, axis=0)(air_mass)
    # Quadratic spacing gives finer steps at small columns.
    column = np.linspace(0, table["extra"][-1] ** 0.5, 4000) ** 2
    return column, CubicSpline(table["extra"], at_air_mass)(column)


def absorption(column, satellite, band, sun_zenith, view_zenith, scenario="lowest 500 m"):
    """Absorbed share 1 - tau of the band radiance for an added column in mol/m2."""
    air_mass = 1 / np.cos(np.radians(sun_zenith)) + 1 / np.cos(np.radians(view_zenith))
    columns, absorbed = _absorption_curve(satellite, band, round(float(air_mass), 4), scenario)
    assert column.max() <= columns[-1], "column outside the absorption table"
    return np.interp(column, columns, absorbed)


# ---------------------------------------------------------------- position of the plume
def source_position(image, pixel, offset):
    """Source in image metres (row, column).

    offset: metres from the upper left corner of the 20 m pixel that contains the 10 m pixel
    `pixel`. The 20 m grid is that of B12.
    """
    _, row_phase, column_phase, _ = recover_20m_pixels(image[SWIR_BANDS["B12"]])
    start_row = _start_of_20m_pixel(row_phase, pixel[0])
    start_column = _start_of_20m_pixel(column_phase, pixel[1])
    return start_row * 10 + offset[0], start_column * 10 + offset[1]


def _start_of_20m_pixel(phase, pixel):
    first_pixels = BILINEAR_MATRICES[phase][1]
    return max(first for first in first_pixels if first <= pixel)


def place_field(field, cell_m, source, wind, position):
    """Plume field moved to its place in the image: mol/m2 on the fine grid.

    field: mol/m2 in square cells of cell_m metres, wind towards increasing columns.
    source: (row, column) of the emitting point, in cells of the field.
    wind: unit vector (east, north) of the wind in the image.
    position: (row, column) of the source in image metres.

    Every cell is split into parcels that carry their mass to where the rotation puts them, so the
    field is not interpolated and mass is lost only over the edge of the fine grid.
    """
    rows, columns = np.nonzero(field)
    parcel = (np.arange(PARCELS_PER_SIDE) + 0.5) / PARCELS_PER_SIDE
    right_of_wind = ((rows[:, None, None] + parcel[None, :, None]) - source[0]) * cell_m
    downwind = ((columns[:, None, None] + parcel[None, None, :]) - source[1]) * cell_m

    # Image rows run to the south and image columns to the east.
    east, north = wind
    image_row_m = position[0] - north * downwind + east * right_of_wind
    image_column_m = position[1] + east * downwind + north * right_of_wind
    fine_row = np.floor(image_row_m / FINE_CELL_M).astype(int) + MARGIN * CELLS_PER_10M
    fine_column = np.floor(image_column_m / FINE_CELL_M).astype(int) + MARGIN * CELLS_PER_10M

    inside = ((fine_row >= 0) & (fine_row < FINE_SIZE)
              & (fine_column >= 0) & (fine_column < FINE_SIZE))
    mol_per_parcel = field[rows, columns] * cell_m ** 2 / PARCELS_PER_SIDE ** 2
    mol_per_parcel = np.broadcast_to(mol_per_parcel[:, None, None], inside.shape)
    fine_cell = fine_row[inside] * FINE_SIZE + fine_column[inside]
    mol_per_cell = np.bincount(fine_cell, mol_per_parcel[inside], FINE_SIZE * FINE_SIZE)
    return mol_per_cell.reshape(FINE_SIZE, FINE_SIZE) / FINE_CELL_M ** 2
