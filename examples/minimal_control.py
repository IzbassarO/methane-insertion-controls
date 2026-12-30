"""Smallest working example of the control. It uses a made-up image and needs no downloads.

It inserts one plume in two ways, splits each change into the part that interpolation from 20 m
pixels can produce and the part that it cannot (equation 5), and builds the two textures without
methane. examples/test_your_detector.py applies the same images to a detector.
The shares depend on the plume. This made-up plume is wide, so less of its change lies outside the
grid than in the article.
Reads data/results/01_injection_pathways/absorption_table.npz, writes nothing.
"""
from types import SimpleNamespace

import numpy as np

from insertion_controls.forward.instrument import (
    METHANE_KG_PER_MOL,
    insert_plume,
    place_field,
)
from insertion_controls.names import (
    AVERAGING_20M,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
)
from insertion_controls.projection.grid import (
    BILINEAR_MATRICES,
    SWIR_INDEX,
    compatible_part,
)
from insertion_controls.projection.textures import apply_change, make_textures, rms

IMAGE_SIZE = 200
RATE_KG_H = 1500
WIND_SPEED_M_S = 3.0
FIELD_CELL_M = 10.0


def made_up_image(random):
    """Six bands like those of the archive: B11 and B12 are interpolated from 20 m pixels."""
    image = random.normal(3000, 60, (6, IMAGE_SIZE, IMAGE_SIZE))
    to_10m = BILINEAR_MATRICES[0.25][0]
    for index in SWIR_INDEX:
        pixels_20m = random.normal(3000, 60, (to_10m.shape[1], to_10m.shape[1])).round()
        image[index] = to_10m @ pixels_20m @ to_10m.T
    return image.round().astype(np.uint16)


def made_up_plume():
    """Column of a steady Gaussian plume in mol/m2, placed with its source in the image centre."""
    downwind_m = (np.arange(80) + 0.5) * FIELD_CELL_M
    crosswind_m = (np.arange(60) - 29.5) * FIELD_CELL_M
    width_m = 10 + 0.12 * downwind_m
    profile = np.exp(-crosswind_m[:, None] ** 2 / (2 * width_m ** 2))
    profile = profile / (profile.sum(0) * FIELD_CELL_M)
    kg_per_metre = RATE_KG_H / 3600 / WIND_SPEED_M_S
    field = profile * kg_per_metre / METHANE_KG_PER_MOL
    centre_m = (IMAGE_SIZE * 10 / 2, IMAGE_SIZE * 10 / 2)
    return place_field(field, FIELD_CELL_M, source=(30, 0), wind=(0.8, 0.6), position=centre_m)


def main():
    random = np.random.default_rng(0)
    image = made_up_image(random)
    scene = SimpleNamespace(satellite="S2A", sun_zenith_deg=30.0, view_zenith_deg=5.0)
    column = made_up_plume()

    original = image[SWIR_INDEX].astype(float)
    changes = {}
    print("Share of the inserted change that the 20 m grid cannot contain (B12):")
    for pathway in (INJECTION_10M, AVERAGING_20M):
        change = original - insert_plume(image, column, scene, pathway)[SWIR_INDEX]
        incompatible = change - compatible_part(change, image)
        share = float((rms(incompatible) / rms(change))[1].item())
        changes[pathway] = change
        print(f"  {pathway:15s} {100 * share:5.1f} %")

    plume_mask = changes[INJECTION_10M][1] > 0.01 * original[1]
    textures = make_textures(image, plume_mask, changes[INJECTION_10M], random)
    print("Largest change of B12 in the images without methane:")
    for name in (COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE):
        changed = apply_change(image, textures[name])
        relative = np.abs(changed[5].astype(float) - original[1]) / original[1]
        print(f"  {name:21s} {100 * relative.max():5.2f} %")


if __name__ == "__main__":
    main()
