"""Inserted changes before rounding, and the part of a change that lies outside the 20 m grid.

A change is an array of 2 x 200 x 200 digital numbers (B11, B12) that is subtracted from an image.
"""
import numpy as np

from insertion_controls.forward.instrument import (
    ALL_PIXELS,
    BILINEAR_MATRICES,
    CELLS_PER_10M,
    CELLS_PER_20M,
    SWIR_BANDS,
    absorption,
    blur,
    mean_over_pixels,
    pixel_corner,
    recover_20m_pixels,
    response_width,
)
from insertion_controls.names import AVERAGING_20M, INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT
from insertion_controls.projection.grid import compatible_part


def unrounded_change(target, column, scene, pathway):
    """Change made by one of the four pathways (equations 1-4) before rounding to integers.

    forward.instrument.insert_plume gives the rounded image. The unrounded change is needed where
    a plume is made stronger or weaker by a constant factor.
    """
    change = []
    for band_name, index in SWIR_BANDS.items():
        band = target[index]
        absorbed = absorption(
            column, scene.satellite, band_name, scene.sun_zenith_deg, scene.view_zenith_deg
        )
        blurred = blur(absorbed, response_width(scene.satellite, band_name))
        if pathway == INJECTION_10M:
            change.append(band * mean_over_pixels(absorbed, ALL_PIXELS, CELLS_PER_10M))
        elif pathway == RESPONSE_10M:
            change.append(band * pixel_corner(blurred, ALL_PIXELS, CELLS_PER_10M))
        elif pathway in (AVERAGING_20M, SENSOR_CONSISTENT):
            _, row_phase, column_phase, pixels_20m = recover_20m_pixels(band)
            row_matrix, first_rows = BILINEAR_MATRICES[row_phase]
            column_matrix, first_columns = BILINEAR_MATRICES[column_phase]
            first_pixels = first_rows, first_columns
            if pathway == AVERAGING_20M:
                absorbed_20m = mean_over_pixels(absorbed, first_pixels, CELLS_PER_20M)
            else:
                absorbed_20m = pixel_corner(blurred, first_pixels, CELLS_PER_20M)
            change.append(row_matrix @ (pixels_20m * absorbed_20m) @ column_matrix.T)
        else:
            raise ValueError(f"unknown pathway: {pathway}")
    return np.array(change)


def share_outside_grid(change, image):
    """Root sum of squares of X - P(X) divided by that of X, over both bands (Section S8.3)."""
    outside = change - compatible_part(change, image)
    return float(np.sqrt((outside ** 2).sum() / max((change ** 2).sum(), 1e-9)))
