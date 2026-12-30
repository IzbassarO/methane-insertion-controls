"""Images and scores of the 302 other sites (Section S9.3 of the Supporting Information).

They come from two sources: one earlier image at each of 153 places of cataloged plumes, and one
image at each of 149 sites of the test part of the archive MARS-S2L. The spatial groups of these
sites were formed together with the places of the Carbon Mapper catalog, which may not be
redistributed. The lists with groups and coordinates and the scores are therefore not in the
repository (see WITHHELD.md). The programs read them from work/06_other_sites/: archive.csv,
archive_refs.csv and field.csv, with the columns of the registration, and scores.csv from
experiments/06_other_sites/2_prepare_and_score.py.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from insertion_controls.archive.cataloged import wind_vector
from insertion_controls.archive.reference_scenes import OVERPASSES, load_prepared, load_scenes
from insertion_controls.paths import work
from insertion_controls.stats import registered_rules as rules
from insertion_controls.stats.finite import finite

FOLDER = work("06_other_sites")
PREPARED = FOLDER / "prepared"
CATALOGED = "cataloged places"
ARCHIVE_SITES = "archive sites"

LIST_COLUMNS = {
    "scene_code": "site",
    "code": "site",
    "id_location": "archive_site_id",
    "group": "spatial_group",
    "strictly_new": "new_to_network",
    "cluster": "wind_regime",
    "off_row": "offset_row",
    "off_col": "offset_col",
    "sza": "sun_zenith_deg",
    "vza": "view_zenith_deg",
    "wind_u": "archive_wind_u_m_s",
    "wind_v": "archive_wind_v_m_s",
    "turn": "random_direction_rad",
    "s2path": "image_path",
    "cloudmaskpath": "cloud_mask_path",
    "ref": "reference_number",
    "lag": "days_from_target",
}


def read_list(name):
    """name: "archive", "archive_refs" or "field"."""
    return pd.read_csv(FOLDER / f"{name}.csv").rename(columns=LIST_COLUMNS)


def read_cataloged_places():
    return load_scenes(OVERPASSES).set_index("image")


def load_cataloged_image(overpass_name, overpass):
    """Image of an earlier day at a cataloged place. `overpass`: row of read_cataloged_places()."""
    stored = load_prepared(OVERPASSES, overpass_name)
    target, references = stored["blank"], stored["blank_refs"]
    cloud_mask = stored["blank_cloudmask"]
    # The prepared file holds no cloud masks of the references, only their pixel values.
    clear = (cloud_mask == 0) & (target > 0).all(0) & (references > 0).all((0, 1))
    wind = wind_vector(overpass)
    wind_u, wind_v = wind / np.hypot(*wind)
    scene = SimpleNamespace(
        site=overpass_name,
        satellite=overpass.earlier_satellite,
        sun_zenith_deg=float(overpass.earlier_sun_zenith_deg),
        view_zenith_deg=float(overpass.earlier_view_zenith_deg),
        wind_u_m_s=float(wind_u),
        wind_v_m_s=float(wind_v),
        source_row=int(np.floor(overpass.source_row + 0.5)),
        source_col=int(np.floor(overpass.source_col + 0.5)),
    )
    best = int(np.argmin(stored["blank_difference"]))
    return SimpleNamespace(
        scene=scene,
        target=target,
        reference=references[best],
        cloud_mask=cloud_mask,
        clear=clear,
    )


def load_archive_image(scene, differences):
    """Prepared image of an archive site. `scene`: row of prepared_archive_images.csv."""
    with np.load(PREPARED / f"{scene.site}.npz") as stored:
        return SimpleNamespace(
            scene=scene,
            target=stored["target"],
            reference=stored["refs"][int(np.argmin(differences))],
            cloud_mask=stored["cloudmask"],
            clear=stored["common"],
        )


def with_decisions(scores):
    return rules.add_decisions(finite(scores, "scores"))


def shares_by_places(decisions_of_places):
    """Shares of alerts and localized detections. decisions_of_places:

    {name of the part: its rows}.
    """
    tables = []
    for places, decisions in decisions_of_places.items():
        table = rules.table_of_shares(decisions)
        table.insert(0, "places", places)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
