"""Simulated plumes in the 374 scenes of the injection experiment, and how a network run is judged.

Holds the step from a plume field to the column over one scene, the plume mask (Section S4), and
the rule for alerts and localized detections (Sections "Images and Detector" and S6.1, "Network").

A `scene` is a row of data/image_lists/injection_sites.csv, as given by DataFrame.itertuples().
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from insertion_controls.detectors.regions import score_and_place, scores_of_single_maps
from insertion_controls.forward.instrument import (
    ALL_PIXELS,
    CELLS_PER_10M,
    mean_over_pixels,
    place_field,
    source_position,
)
from insertion_controls.paths import IMAGE_LISTS, work

PREPARED_IMAGES = work("01_injection_pathways") / "prepared_images"
PLUME_FIELDS = work("01_injection_pathways") / "plume_fields.npz"

MAIN_RATE_KG_H = 1500
MASK_LIMIT_MOL_M2 = 50e-9 * 3.567e5  # 50 ppb over a standard column of air
SMALLEST_PLUME_PIXELS = 100
SMALLEST_CLEAR_SHARE = 0.5

SCORE_THRESHOLD = 0.5
SMALLEST_SHARE_IN_MASK = 0.5
REFERENCES_PER_SCENE = 5


# ---------------------------------------------------------------- scenes
def load_sites():
    return pd.read_csv(IMAGE_LISTS / "injection_sites.csv")


def load_scene(scene):
    """Prepared arrays of a scene, its five reference images, and the index of the best reference.

    The best reference is the one most similar to the target before any plume is added.
    """
    with np.load(PREPARED_IMAGES / f"{scene.site}.npz") as stored:
        prepared = {name: stored[name] for name in stored.files}
    numbers = [int(number) for number in scene.reference_numbers.split()]
    references = prepared["refs"][numbers]
    differences = [float(difference) for difference in scene.reference_differences.split()]
    return prepared, references, int(np.argmin(differences))


# ---------------------------------------------------------------- plumes
@lru_cache(None)
def _load_plume_fields():
    properties = pd.read_csv(IMAGE_LISTS / "plume_fields.csv").set_index("field")
    return np.load(PLUME_FIELDS), properties


def column_of_plume(field, scene, offset, target):
    """Column of a plume of 1 kg/h over the scene and the transport speed of the plume in m/s.

    offset: metres (down, right) from the corner of the 20 m pixel that contains the source.
    The column is in mol/m2 on the fine grid. It is proportional to the emission rate.
    """
    arrays, properties = _load_plume_fields()
    plume = properties.loc[field]
    # Some fields drift away from the axis of their own frame; the frame is turned back by that.
    direction = np.arctan2(scene.wind_v_m_s, scene.wind_u_m_s) - np.radians(plume.rotation_deg)
    source_pixel = (int(scene.source_row), int(scene.source_col))
    column = place_field(
        arrays[str(field)].astype(float),
        plume.cell_m,
        (plume.source_row, plume.source_col),
        (np.cos(direction), np.sin(direction)),
        source_position(target, source_pixel, offset),
    )
    return column, float(plume.transport_speed_m_s)


def wind_of_plume(scene, transport_speed):
    """Wind vector given to the network: direction of the scene, speed of the plume."""
    return np.array([scene.wind_u_m_s, scene.wind_v_m_s]) * transport_speed


def plume_mask(column_at_main_rate, clear):
    """Pixels of the plume that are clear on all dates, and all pixels of the plume.

    A pixel belongs to the plume if the mean column of any 20 m square that contains it reaches
    the limit. The mask is made at 1.5 t/h and used for all pathways and rates.
    """
    column = mean_over_pixels(column_at_main_rate, ALL_PIXELS, CELLS_PER_10M)
    one_down = np.roll(column, 1, 0)
    one_right = np.roll(column, 1, 1)
    square_mean = (column + one_down + one_right + np.roll(column, (1, 1), (0, 1))) / 4
    largest_mean = np.maximum.reduce([
        square_mean,
        np.roll(square_mean, -1, 0),
        np.roll(square_mean, -1, 1),
        np.roll(square_mean, (-1, -1), (0, 1)),
    ])
    whole_plume = largest_mean >= MASK_LIMIT_MOL_M2
    return whole_plume & clear, whole_plume


def enough_of_plume_is_clear(mask, whole_plume):
    """False for images that are left out because clouds hide too much of the plume."""
    return mask.sum() >= max(SMALLEST_PLUME_PIXELS, SMALLEST_CLEAR_SHARE * whole_plume.sum())


def with_margin(mask):
    """Mask extended by 20 m, as used by the rule for localized detections."""
    return binary_dilation(mask, np.ones((5, 5)))


# ---------------------------------------------------------------- network output
def start_mars_s2l():
    """Loads the published network. Returns probability_maps(target, references, cloud, wind)."""
    # Imported here because helper processes use this module without the network.
    from insertion_controls.detectors.marss2l import probability_maps, start_network

    start_network()
    return probability_maps


def measure_maps(maps, mask, best):
    """Seven numbers for the output maps of one image, one map per reference.

    [0:5]  score of each map
    [5]    share of the strongest region of the mean map that lies in the mask
    [6]    the same share for the map of the best reference
    """
    mask = np.asarray(mask, bool)[None]
    single_maps = scores_of_single_maps(maps, mask)
    share_in_mean_map = score_and_place(maps.mean(0), mask)[1]
    return [*single_maps[:, 0], share_in_mean_map, single_maps[best, 1]]


def decide(measured, best):
    """(alert, localized) from the numbers of measure_maps, by the rule of the article."""
    alert = measured[best] > SCORE_THRESHOLD
    in_mask = measured[REFERENCES_PER_SCENE] >= SMALLEST_SHARE_IN_MASK
    return bool(alert), bool(alert and in_mask)
