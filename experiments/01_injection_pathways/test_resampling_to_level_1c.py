"""How much does the resampling from Level-1B to Level-1C weaken a plume?

The study samples the instrument response directly at the 20 m pixels of the image. Here the plume
is first sampled on a raw 20 m grid with a random offset and then resampled with a cubic spline.
Reads   data/image_lists/plume_fields.csv, work/01_injection_pathways/plume_fields.npz
Writes  data/results/01_injection_pathways/resampling_to_level_1c.csv
Gives   the resampling test of Section S5, also quoted in the Limitations of the article
"""
import numpy as np
import pandas as pd
from check_injected_mass import SCENE, place_in_scene
from scipy.ndimage import map_coordinates

from insertion_controls.forward.instrument import (
    CELLS_PER_20M,
    FINE_SIZE,
    absorption,
    blur,
    response_width,
)
from insertion_controls.forward.plume_fields import load_field_table
from insertion_controls.paths import results

SEED = 3
RANDOM_OFFSETS = 4  # per field
RATE_KG_H = 1500
WIDTH_FACTOR = 1.15  # a wider response, for comparison with the effect of resampling

RAW_PIXELS = np.arange(FINE_SIZE // CELLS_PER_20M)
# Positions on the fine grid, in cells. Five pixels at each edge are left out.
PIXEL_CENTRES = np.arange(5, 103) * CELLS_PER_20M + 1.0


def at_pixel_centres(field):
    cells = PIXEL_CENTRES.astype(int)
    return field[np.ix_(cells, cells)]


def spline(field, rows, columns):
    positions = np.meshgrid(rows, columns, indexing="ij")
    return map_coordinates(field, positions, order=3, mode="nearest")


def resample(blurred, offset):
    """Values at the pixel centres after a detour over a raw grid moved by `offset` cells."""
    raw = spline(blurred, RAW_PIXELS * CELLS_PER_20M + offset[0] - 2,
                 RAW_PIXELS * CELLS_PER_20M + offset[1] - 2)
    return spline(raw, (PIXEL_CENTRES - offset[0] + 2) / CELLS_PER_20M,
                  (PIXEL_CENTRES - offset[1] + 2) / CELLS_PER_20M)


def main():
    random = np.random.default_rng(SEED)
    width = response_width(SCENE.satellite, "B12")
    wider = tuple(WIDTH_FACTOR * sigma for sigma in width)
    fields = load_field_table()

    rows = []
    # WRF-LES is left out: its 20 m cells hold no structure finer than a pixel.
    for field in fields[fields.plume_source != "WRF-LES"].itertuples():
        absorbed = absorption(place_in_scene(field) * RATE_KG_H, SCENE.satellite, "B12",
                              SCENE.sun_zenith_deg, SCENE.view_zenith_deg)
        blurred = blur(absorbed, width)
        direct = at_pixel_centres(blurred)
        peak_with_wider_response = at_pixel_centres(blur(absorbed, wider)).max()
        for _ in range(RANDOM_OFFSETS):
            resampled = resample(blurred, random.uniform(0, CELLS_PER_20M, 2))
            rows.append({
                "plume_source": field.plume_source,
                "field": field.Index,
                "peak_direct": direct.max(),
                "peak_resampled": resampled.max(),
                "peak_width_x1p15": peak_with_wider_response,
                "peak_ratio": resampled.max() / direct.max(),
                "peak_ratio_width_x1p15": peak_with_wider_response / direct.max(),
                "mass_ratio": resampled.sum() / direct.sum(),
            })
    pd.DataFrame(rows).round(6).to_csv(
        results("01_injection_pathways") / "resampling_to_level_1c.csv", index=False)


if __name__ == "__main__":
    main()
