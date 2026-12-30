"""Overpasses near cataloged plumes: wind, search areas around the source and responses (Sections
S1.4 and S8.8 of the SI).

The rows of the Carbon Mapper catalog behind these overpasses may not be redistributed. Functions
that need them read a private list in work/ (archive/reference_scenes.py).
"""
import numpy as np

from insertion_controls.archive.reference_scenes import (
    CATALOG_DAY,
    EARLIER_DAY,
    OVERPASSES,
    cataloged_key,
    score_file,
)
from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.stats.reference_sets import BEST_REFERENCE, MEAN_OF_SCORES, THRESHOLDS

WITH_SENSOR_CONSISTENT = cataloged_key(SENSOR_CONSISTENT)
WITH_HALF_THE_RATE = cataloged_key(SENSOR_CONSISTENT, 0.5)
WITH_10M_INJECTION = cataloged_key(INJECTION_10M)
IMAGES = (
    CATALOG_DAY,
    EARLIER_DAY,
    WITH_SENSOR_CONSISTENT,
    WITH_HALF_THE_RATE,
    cataloged_key(SENSOR_CONSISTENT, 2),
    WITH_10M_INJECTION,
)

IMAGE_SIZE = 200
PIXEL_M = 10
RADIUS_M = 300
WIDE_RADIUS_M = 500
SECTOR_LENGTH_M = 1000
SHIFT_M = 700

# Rows of the 31 subsets of five references (one, two, ... five members) in the score files.
SINGLE_REFERENCES = slice(0, 5)
ALL_FIVE = 30

LOCALIZED = "localized"
MEASURES = (
    "alert",
    LOCALIZED,
    "localized, wide circle",
    "localized, downwind",
    "response upwind",
    "response 700 m upwind",
    "response 700 m across the wind",
)


def wind_vector(overpass):
    """Transport vector (east, north) in m/s from the wind given with the plume; wind_from is in
    degrees.

    The speed is at least 1 m/s, because the column of a Gaussian plume grows without limit as the
    wind vanishes.
    """
    speed, direction = max(overpass.wind, 1.0), np.radians(overpass.wind_from)
    return np.array([-speed * np.sin(direction), -speed * np.cos(direction)])


def search_areas(source, wind):
    """Masks (area x row x column) in which the strongest region is looked for. source: (row,
    column) in pixels.

    0 circle at the source; 1 wide circle; 2-5 circles shifted upwind, to both sides across the
    wind, and downwind; 6 circle and a sector of 45 degrees to either side of the wind, downwind,
    because real plumes are patchy; 7 the same upwind.
    """
    rows, columns = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    row, column = source
    east, north = wind / np.hypot(*wind)

    def circle(center_row, center_column, radius_m):
        return np.hypot(rows - center_row, columns - center_column) * PIXEL_M <= radius_m

    shift = SHIFT_M / PIXEL_M
    directions = [(-east, -north), (-north, east), (north, -east), (east, north)]
    # Rows are counted southward, so a step to the north lowers the row.
    shifted = [circle(row - shift * n, column + shift * e, RADIUS_M) for e, n in directions]

    distance = np.maximum(np.hypot(rows - row, columns - column), 1e-9)
    cosine_to_wind = ((columns - column) * east - (rows - row) * north) / distance
    near, within_sector = circle(row, column, RADIUS_M), circle(row, column, SECTOR_LENGTH_M)
    downwind = near | (within_sector & (cosine_to_wind >= np.sqrt(.5)))
    upwind = near | (within_sector & (-cosine_to_wind >= np.sqrt(.5)))
    return np.stack([near, circle(row, column, WIDE_RADIUS_M), *shifted, downwind, upwind])


def responses(scores, differences):
    """{(measure, rule): value at every threshold} for one image.

    scores: 31 subsets x (score, share of the strongest region in each search area). The region is
    that of the mean map of all five references for both rules.
    """
    single_scores = scores[SINGLE_REFERENCES, 0]
    share = scores[ALL_FIVE, 1:]
    scene_scores = {
        BEST_REFERENCE: single_scores[differences.argmin()],
        MEAN_OF_SCORES: single_scores.mean(),
    }
    values = {}
    for rule, score in scene_scores.items():
        alert = score > THRESHOLDS
        values["alert", rule] = alert
        values[LOCALIZED, rule] = alert & (share[0] > 0)
        values["localized, wide circle", rule] = alert & (share[1] >= .5)
        values["localized, downwind", rule] = alert & (share[6] > 0)
        values["response upwind", rule] = alert & (share[7] > 0)
        values["response 700 m upwind", rule] = alert & (share[2] > 0)
        values["response 700 m across the wind", rule] = alert * (share[3:5] > 0).mean()
    return {name: np.asarray(value, float) for name, value in values.items()}


def load_responses(overpasses, images=IMAGES):
    """{image: {(measure, rule): overpasses x thresholds}} from the stored scores."""
    collected = {image: [] for image in images}
    for overpass in overpasses.image:
        stored = np.load(score_file(OVERPASSES, overpass))
        for image in images:
            similarity = "difference" if image == CATALOG_DAY else "earlier_difference"
            collected[image].append(responses(stored[image], stored[similarity]))
    return {
        image: {name: np.array([r[name] for r in rows]) for name in rows[0]}
        for image, rows in collected.items()
    }
