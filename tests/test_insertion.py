"""The insertion pathways on a made-up image (equations 1-4) and the textures."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from insertion_controls.controls import control_images
from insertion_controls.forward.instrument import (
    FINE_CELL_M,
    METHANE_KG_PER_MOL,
    absorption,
    insert_plume,
)
from insertion_controls.names import (
    AVERAGING_20M,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    PATHWAYS,
    SENSOR_CONSISTENT,
)
from insertion_controls.projection.grid import SWIR_INDEX, compatible_part
from insertion_controls.projection.textures import (
    AMPLIFIED_SHIFTED_TEXTURE,
    amplify_pair,
    make_textures,
    rms,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import minimal_control as example  # noqa: E402

SCENE = SimpleNamespace(satellite="S2A", sun_zenith_deg=30.0, view_zenith_deg=5.0)


@pytest.fixture(scope="module")
def image():
    return example.made_up_image(np.random.default_rng(0))


@pytest.fixture(scope="module")
def column():
    return example.made_up_plume()


def change_made_by(image, column, pathway):
    inserted = insert_plume(image, column, SCENE, pathway)
    return image[SWIR_INDEX].astype(float) - inserted[SWIR_INDEX]


def test_mass_is_kept_when_the_plume_is_placed(column):
    length_m = 80 * example.FIELD_CELL_M
    expected_kg = example.RATE_KG_H / 3600 / example.WIND_SPEED_M_S * length_m
    placed_kg = column.sum() * FINE_CELL_M ** 2 * METHANE_KG_PER_MOL
    assert placed_kg == pytest.approx(expected_kg)


def test_no_methane_leaves_the_image_unchanged(image, column):
    for pathway in PATHWAYS:
        assert np.array_equal(insert_plume(image, 0 * column, SCENE, pathway), image)


def test_only_10m_injection_leaves_the_20m_grid(image, column):
    share = {}
    for pathway in (INJECTION_10M, AVERAGING_20M):
        change = change_made_by(image, column, pathway)
        incompatible = change - compatible_part(change, image)
        share[pathway] = float((rms(incompatible) / rms(change))[1].item())
    # What remains in 20 m averaging comes from rounding to integers.
    assert share[INJECTION_10M] > 2 * share[AVERAGING_20M]


def test_absorption_is_stronger_in_b12_and_saturates():
    small, large = np.array([0.1]), np.array([1.0])
    b12 = absorption(large, "S2A", "B12", 30, 5)
    assert b12 > absorption(large, "S2A", "B11", 30, 5)
    assert b12 < 10 * absorption(small, "S2A", "B12", 30, 5)


def test_textures_have_equal_amplitude_and_the_intended_grid(image, column):
    injected = change_made_by(image, column, INJECTION_10M)
    mask = injected[1] > 0.01 * image[SWIR_INDEX[1]]
    textures = make_textures(image, mask, injected, np.random.default_rng(1))
    compatible, incompatible = textures[COMPATIBLE_TEXTURE], textures[INCOMPATIBLE_TEXTURE]
    assert np.allclose(rms(compatible), rms(incompatible))
    assert np.allclose(compatible_part(compatible, image), compatible)
    assert np.abs(compatible_part(incompatible, image)).max() < 1e-6

    amplified, _ = amplify_pair(textures, image)
    shifted = amplified[AMPLIFIED_SHIFTED_TEXTURE]
    assert np.allclose(rms(shifted - compatible_part(shifted, image)), rms(incompatible))


def test_sensor_consistent_plume_stays_on_the_grid_and_is_weaker(image, column):
    injected = change_made_by(image, column, INJECTION_10M)
    consistent = change_made_by(image, column, SENSOR_CONSISTENT)
    outside = consistent - compatible_part(consistent, image)
    assert rms(outside).max() < 0.5  # digital numbers; only rounding
    assert consistent[1].max() < injected[1].max()
    assert consistent[1].sum() == pytest.approx(injected[1].sum(), rel=0.02)


def test_control_images(image, column):
    images, mask = control_images(image, column, SCENE)
    assert len(images) == 5 and mask.any()
    for controlled in images.values():
        assert controlled.dtype == image.dtype
        assert np.array_equal(controlled[:4], image[:4])


def test_control_images_refuse_a_band_without_the_20m_grid(image, column):
    wrong = image.copy()
    wrong[5] = np.random.default_rng(0).normal(3000, 60, wrong[5].shape).round()
    with pytest.raises(ValueError, match="B12 is not a bilinear interpolation"):
        control_images(wrong, column, SCENE)
