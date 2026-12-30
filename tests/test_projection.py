"""Recovery of 20 m pixels and the split of a change into two parts (Section S2, equation 5)."""
import numpy as np
import pytest

from insertion_controls.projection.grid import (
    BILINEAR_MATRICES,
    IMAGE_SIZE,
    PHASES,
    SWIR_INDEX,
    apply_on_20m_grid,
    compatible_part,
    outside_both_grids,
    recover_20m_pixels,
)


def interpolated_band(random, row_phase, column_phase):
    rows, columns = BILINEAR_MATRICES[row_phase][0], BILINEAR_MATRICES[column_phase][0]
    pixels = random.uniform(2000, 3000, (rows.shape[1], columns.shape[1]))
    return rows @ pixels @ columns.T, pixels


@pytest.fixture
def image():
    random = np.random.default_rng(1)
    six_bands = np.zeros((6, IMAGE_SIZE, IMAGE_SIZE))
    for index in SWIR_INDEX:
        six_bands[index] = interpolated_band(random, 0.25, 0.75)[0]
    return six_bands


@pytest.mark.parametrize("row_phase", PHASES)
@pytest.mark.parametrize("column_phase", PHASES)
def test_20m_pixels_and_phases_are_recovered(row_phase, column_phase):
    band, pixels = interpolated_band(np.random.default_rng(0), row_phase, column_phase)
    residual, found_row, found_column, recovered = recover_20m_pixels(band)
    assert (found_row, found_column) == (row_phase, column_phase)
    assert residual < 1e-9
    assert np.allclose(recovered, pixels)


def test_projection_changes_nothing_the_second_time(image):
    change = np.random.default_rng(2).normal(size=(2, IMAGE_SIZE, IMAGE_SIZE))
    once = compatible_part(change, image)
    assert np.allclose(compatible_part(once, image), once)
    incompatible = change - once
    assert abs((incompatible * once).sum()) < 1e-6


def test_change_of_20m_pixels_is_fully_compatible(image):
    change = image[SWIR_INDEX] * 0.05
    assert np.allclose(compatible_part(change, image), change)
    assert np.abs(outside_both_grids(change, image)).max() < 1e-6


def test_20m_grid_insertion_stays_on_the_grid(image):
    band = image[SWIR_INDEX[0]].round()
    transmittance = np.random.default_rng(3).uniform(0.9, 1, band.shape)
    changed = apply_on_20m_grid(band, transmittance)
    # One rounding leaves a residual of 0.25; the band was rounded before and after the insertion.
    assert recover_20m_pixels(changed)[0] < 0.25 * 2 ** 0.5 + 0.01

    not_interpolated = np.random.default_rng(4).normal(3000, 60, band.shape)
    assert apply_on_20m_grid(not_interpolated, transmittance) is None
