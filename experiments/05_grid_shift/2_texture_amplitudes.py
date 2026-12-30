"""Strength of the compatible, shifted and incompatible textures inside and outside the 20 m grid.

Reads the prepared images of the injection experiment (work/01_injection_pathways/). Writes
data/results/05_grid_shift/texture_amplitudes.csv. Supports the text of Section S9.2: the share of
the shifted texture outside the grid, the factor of the amplified pair, and their equal strength
outside the grid. No network is run.
"""

import numpy as np
import pandas as pd

from insertion_controls.detectors.scoring_jobs import texture_images
from insertion_controls.names import COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE, SHIFTED_TEXTURE
from insertion_controls.paths import results
from insertion_controls.projection.grid import (
    IMAGE_SIZE,
    SWIR_BANDS,
    SWIR_INDEX,
    compatible_part,
    outside_both_grids,
)
from insertion_controls.projection.textures import amplify_pair, apply_change


def amplitude(values):
    """Root-mean-square amplitude over the whole image."""
    return float(np.sqrt((values**2).mean()))


def frequencies_finer_than_4_pixels():
    frequency = np.fft.fftfreq(IMAGE_SIZE)  # cycles per 10 m pixel
    return np.hypot(*np.meshgrid(frequency, frequency)) > 0.25


FINE = frequencies_finer_than_4_pixels()


def share_of_fine_power(values):
    """Share of the spectral power at wavelengths below four pixels.

    Undefined where there is no signal.
    """
    if not np.abs(values).max() > 1e-6:
        return np.nan
    power = np.abs(np.fft.fft2(values)) ** 2
    return float(power[FINE].sum() / power.sum())


def describe_texture(image, texture):
    """One dict per band."""
    original = image.target[SWIR_INDEX].astype(float)
    after_rounding = original - apply_change(image.target, texture)[SWIR_INDEX]
    outside = texture - compatible_part(texture, image.target)
    outside_after_rounding = after_rounding - compatible_part(after_rounding, image.target)
    outside_both = outside_both_grids(texture, image.target)
    rows = []
    for number, band in enumerate(SWIR_BANDS):
        change = texture[number]
        power = change**2
        rows.append(
            {
                "band": band,
                "rms_dn": amplitude(change),
                "rms_outside_grid_dn": amplitude(outside[number]),
                "rms_outside_grid_after_rounding_dn": amplitude(outside_after_rounding[number]),
                "rms_on_grid_dn": amplitude(change - outside[number]),
                "rms_outside_grid_in_mask_dn": amplitude(outside[number] * image.mask_with_margin),
                "power_finer_than_4_pixels": share_of_fine_power(change),
                "power_finer_than_4_pixels_outside_grid": share_of_fine_power(outside[number]),
                "rms_outside_both_grids_dn": amplitude(outside_both[number]),
                "largest_relative_change": float(
                    np.abs(change / np.maximum(original[number], 1)).max()
                ),
                "share_of_energy_in_mask": float(
                    (power * image.mask_with_margin).sum() / power.sum()
                ),
            }
        )
    return rows


def main():
    rows = []
    for image in texture_images():
        amplified, factor = amplify_pair(image.textures, image.target)
        names = (COMPATIBLE_TEXTURE, SHIFTED_TEXTURE, INCOMPATIBLE_TEXTURE)
        textures = {name: image.textures[name] for name in names} | amplified
        for name, texture in textures.items():
            for number, row in enumerate(describe_texture(image, texture)):
                amplification = float(factor[number, 0, 0]) if name in amplified else 1.0
                head = {"site": image.site.site, "condition": name, "band": row.pop("band")}
                rows.append(head | {"amplification": amplification} | row)
    file = results("05_grid_shift") / "texture_amplitudes.csv"
    pd.DataFrame(rows).round(6).to_csv(file, index=False)


if __name__ == "__main__":
    main()
