"""Image lists, prepared images and score files of the experiments with replaced references
(Sections S1.2, S1.4 and S8.5 of the SI).

Nothing that these functions read is in the repository. The lists and images of the 94 calibration
sites, the 209 sites and the 133 sites are made by the scripts in
experiments/09_reference_replacement from the MARS-S2L archive. The list of cataloged overpasses
holds rows of the Carbon Mapper catalog, which may not be redistributed;
experiments/03_cataloged_overpasses makes it from the public catalog.
"""
import numpy as np
import pandas as pd

from insertion_controls.names import SENSOR_CONSISTENT
from insertion_controls.paths import work

CALIBRATION = "94 calibration sites"
SITES_209 = "209 sites"
SITES_133 = "133 sites"
OVERPASSES = "173 cataloged overpasses"
OVERPASSES_WITH_TEN = "148 cataloged overpasses with ten references"

ANY_DATE = "references of any date"
EARLIER = "earlier references only"

# Emission rates in kg/h. The four weak rates have equal weight in every mean over rates.
RATES = (0, 1000, 1500, 2000, 3000, 5000)
WEAK_RATES = (1000, 1500, 2000, 3000)
WIND_SPEED = 4.0

CATALOG_DAY = "catalog day"
EARLIER_DAY = "earlier day"

_REPLACEMENT = work("09_reference_replacement")
_CATALOGED = work("03_cataloged_overpasses")
_LISTS = {
    CALIBRATION: _REPLACEMENT / "209_sites/sites_calibration.csv",
    SITES_209: _REPLACEMENT / "209_sites/sites_test.csv",
    SITES_133: _REPLACEMENT / "133_sites/sites.csv",
    OVERPASSES: _CATALOGED / "overpasses.csv",
}
_REFERENCES = {
    CALIBRATION: _REPLACEMENT / "209_sites/references_calibration.csv",
    SITES_209: _REPLACEMENT / "209_sites/references_test.csv",
    SITES_133: _REPLACEMENT / "133_sites/references.csv",
}
_PREPARED = {
    CALIBRATION: _REPLACEMENT / "209_sites/prepared",
    SITES_209: _REPLACEMENT / "209_sites/prepared",
    SITES_133: _REPLACEMENT / "133_sites/prepared",
    OVERPASSES: _CATALOGED / "prepared",
}
_SCORES = {
    CALIBRATION: _REPLACEMENT / "209_sites/scores_calibration",
    SITES_209: _REPLACEMENT / "209_sites/scores_test",
    SITES_133: _REPLACEMENT / "133_sites/scores",
    OVERPASSES: _CATALOGED / "scores",
}
_MBMP_SCORES = _REPLACEMENT / "mbmp_scores"
TEN_REFERENCES = _REPLACEMENT / "ten_references_cataloged"

# "earlier_" marks the earlier image into which plumes are inserted.
_OVERPASS_COLUMNS = {
    "code": "image", "place": "site", "kgh": "rate_kg_h", "dt_min": "minutes_to_catalog",
    "sza": "sun_zenith_deg", "vza": "view_zenith_deg",
    "src_row": "source_row", "src_col": "source_col",
    "blank_day": "earlier_day", "blank_satellite": "earlier_satellite",
    "blank_sza": "earlier_sun_zenith_deg", "blank_vza": "earlier_view_zenith_deg",
    "ref_days": "reference_days", "mgrs": "tile", "plume_days": "days_with_plume",
    "others_in_chip": "other_plumes_in_image", "wind_filled": "wind_not_in_catalog",
    "wind_off": "degrees_between_wind_and_outline",
}


def load_scenes(sample):
    """Images that passed all checks. `image` names an image, `site` its site; a site can have
    several images.
    """
    scenes = pd.read_csv(_LISTS[sample])
    scenes = scenes[scenes.excluded.isna()].reset_index(drop=True)
    if sample == OVERPASSES:
        return scenes.rename(columns=_OVERPASS_COLUMNS)
    return scenes.rename(columns={"site": "image", "archive_site_id": "site"})


def load_references(sample):
    """Reference images of every target: {image: rows ordered by reference number}."""
    references = pd.read_csv(_REFERENCES[sample]).sort_values(["site", "reference_number"])
    return dict(list(references.groupby("site")))


def load_prepared(sample, image):
    """Arrays of one target and its aligned references."""
    return np.load(_PREPARED[sample] / f"{image}.npz")


def score_file(sample, image):
    return _SCORES[sample] / f"{image}.npz"


def mbmp_score_file(sample, image):
    return _MBMP_SCORES / sample.replace(" ", "_") / f"{image}.npz"


def score_key(rate_kg_h, references, insertion=SENSOR_CONSISTENT):
    """Name of an array in the score files of the 209 sites and of the calibration sites.

    Rows 0-9 belong to the ten single references, rows 10-261 to the mean maps of the 252 sets of
    five.
    """
    return f"{insertion}, {rate_kg_h} kg/h, {references}"


def plume_key(rate_kg_h, insertion=SENSOR_CONSISTENT):
    """Name of an array in the score files of the 133 sites: one row per subset of the five
    references.
    """
    return f"{insertion}, {rate_kg_h} kg/h"


def cataloged_key(insertion=None, share_of_rate=1):
    """Name of the earlier day, with or without a plume of the cataloged rate, in the files of the
    overpasses.
    """
    if insertion is None:
        return EARLIER_DAY
    if share_of_rate == 1:
        return f"{EARLIER_DAY} + {insertion}"
    return f"{EARLIER_DAY} + {insertion}, rate x{share_of_rate:g}"


def save_arrays(file, arrays):
    """Write to a temporary name first, so that an interrupted run leaves no half-written file."""
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".part.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.rename(file)
