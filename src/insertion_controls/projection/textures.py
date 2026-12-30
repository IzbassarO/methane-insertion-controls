"""Changes of B11 and B12 that are put into the images: textures without methane, and plumes.

Texture controls: main article, Section "Controls without Methane", and Sections S8.3, S9.2
and S9.3.
Every change is an array of 2 x 200 x 200 digital numbers (B11, B12) that is subtracted from the
image.
"""
import numpy as np

from insertion_controls.forward.instrument import insert_plume
from insertion_controls.injection.plumes_in_scenes import column_of_plume
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
    SHIFTED_TEXTURE,
)
from insertion_controls.projection.grid import (
    IMAGE_SIZE,
    SWIR_INDEX,
    compatible_part,
    outside_both_grids,
)

TEXTURE_OUTSIDE_BOTH_GRIDS = "texture outside both grids"
PLUME_ON_SHIFTED_GRID = f"{SENSOR_CONSISTENT}, shifted 20 m grid"
AMPLIFIED_COMPATIBLE_TEXTURE = f"{COMPATIBLE_TEXTURE}, amplified"
AMPLIFIED_SHIFTED_TEXTURE = f"{SHIFTED_TEXTURE}, amplified"

SHIFT = 1  # in 10 m pixels, along rows and along columns
PIXEL_M = 10


def rms(change):
    """Root-mean-square amplitude of each band."""
    return np.sqrt((change ** 2).mean((-2, -1), keepdims=True))


def make_textures(image, mask_with_margin, injected_change, random):
    """Textures without methane for one image, as {name: change}.

    All come from one random pattern inside the plume mask and are scaled to the amplitude of the
    incompatible part of `injected_change`, the change made by 10 m injection in the same image.
    """
    incompatible_change = injected_change - compatible_part(injected_change, image)

    def scaled(texture):
        return texture / rms(texture) * rms(incompatible_change)

    # The mask is applied before the projection, so the textures leak slightly beyond it.
    noise = random.standard_normal((2, IMAGE_SIZE, IMAGE_SIZE)) * mask_with_margin
    compatible_noise = compatible_part(noise, image)
    compatible_texture = scaled(compatible_noise)
    return {
        NOTHING_ADDED: 0 * incompatible_change,
        COMPATIBLE_TEXTURE: compatible_texture,
        SHIFTED_TEXTURE: np.roll(compatible_texture, (SHIFT, SHIFT), (1, 2)),
        INCOMPATIBLE_TEXTURE: scaled(noise - compatible_noise),
        TEXTURE_OUTSIDE_BOTH_GRIDS: scaled(outside_both_grids(noise, image)),
    }


def insert_registered_plumes(image, wind_regime_row, scene, rate_kg_h=1500):
    """Plume of one wind regime, inserted in the three ways of the registered experiments.

    `wind_regime_row` is a row of the design table (field, offset_row, offset_col). Returns
    {name: change}, the transport speed of the plume, and its column at 1 kg/h.
    """
    original = image[SWIR_INDEX].astype(float)
    offset = (wind_regime_row.offset_row, wind_regime_row.offset_col)
    column, transport_speed = column_of_plume(wind_regime_row.field, scene, offset, image)

    def change_made_by(plume_column, pathway):
        return original - insert_plume(image, plume_column * rate_kg_h, scene, pathway)[SWIR_INDEX]

    # The plume is inserted one 10 m pixel further down and right, and the change is moved back.
    # The plume stays in place and only the 20 m grid on which it was sampled is shifted.
    offset_moved = (offset[0] + PIXEL_M * SHIFT, offset[1] + PIXEL_M * SHIFT)
    column_moved, _ = column_of_plume(wind_regime_row.field, scene, offset_moved, image)
    change_moved = change_made_by(column_moved, SENSOR_CONSISTENT)

    changes = {
        INJECTION_10M: change_made_by(column, INJECTION_10M),
        SENSOR_CONSISTENT: change_made_by(column, SENSOR_CONSISTENT),
        PLUME_ON_SHIFTED_GRID: np.roll(change_moved, (-SHIFT, -SHIFT), (1, 2)),
    }
    return changes, transport_speed, column


def apply_change(image, change):
    """Image with `change` subtracted from B11 and B12, rounded to integers like the archive."""
    changed = image.copy()
    changed[SWIR_INDEX] = np.clip(np.round(image[SWIR_INDEX].astype(float) - change), 0, None)
    return changed


def amplify_pair(textures, image):
    """Shifted and compatible texture, both amplified by the same factor in each band.

    The factor gives the incompatible part of the shifted texture the amplitude of the
    incompatible texture. Returns {name: change} and the factors (2 x 1 x 1).
    """
    shifted = textures[SHIFTED_TEXTURE]
    incompatible = textures[INCOMPATIBLE_TEXTURE]
    factor = (rms(incompatible - compatible_part(incompatible, image))
              / rms(shifted - compatible_part(shifted, image)))
    amplified = {
        AMPLIFIED_SHIFTED_TEXTURE: factor * shifted,
        AMPLIFIED_COMPATIBLE_TEXTURE: factor * textures[COMPATIBLE_TEXTURE],
    }
    return amplified, factor
