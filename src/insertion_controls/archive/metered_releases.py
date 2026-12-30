"""Sentinel-2 overpasses at the sites of metered releases (Section S1.3 of the SI).

2024-2025: Casa Grande and Evanston. Rates, times and winds come from the open data of Stanford
University, images from public Level-1C files. 2021-2022: Ehrenberg and Casa Grande, images and
winds from the MARS-S2L archive.

Both functions return a table with one row per site and day, and a function that loads the image of
a row.
"""

import numpy as np
import pandas as pd

from insertion_controls.archive.download import (
    BANDS,
    fetch_archive_file,
    read_archive_image,
)
from insertion_controls.archive.image_index import METERED_SITES, load_image_index
from insertion_controls.paths import IMAGE_LISTS, results, work

FOLDER = work("02_metered_releases")
RELEASE = "release"
OTHER_RELEASE = "other release"
NO_RELEASE = "no release"

REFERENCE_WINDOW_DAYS = 120
NEAR_RELEASE_M = 500  # a response this close to the release point counts as localized
MIN_REFERENCE_CLEAR_SHARE = 0.95

# A day counts as "no release" only if nothing was released from 3 h before to 1 h after it.
HOURS_WITHOUT_RELEASE_BEFORE = 3
HOURS_WITHOUT_RELEASE_AFTER = 1
# The product name gives the start of the data take. The site is passed minutes later.
TIME_TOLERANCE_H = 0.2
SAME_OVERPASS_H = 0.5
PASS_AFTER_START = pd.Timedelta("10min")

MIN_ARCHIVE_RATE_KG_H = 50  # a metered rate below this counts as no release
LAST_ARCHIVE_REFERENCE_DAY = "2024-08"
ARCHIVE_SITE_NAMES = {
    "Standford_controlled_releases_2021": "Ehrenberg",
    "Standford_controlled_releases": "Casa Grande (2022)",
}


# 2024-2025


def _wind_files_by_day():
    files = {}
    for file in (FOLDER / "stanford").glob("*_wind+meteorological_data.csv"):
        year, month, day = (int(part) for part in file.name.split("_")[0].split("-"))
        files[f"{year:04d}-{month:02d}-{day:02d}"] = file
    return files


def _mean_wind(file, overpass_time):
    """Mean transport vector (east, north) at 10 m height in the ten minutes before the overpass, or
    None.
    """
    table = pd.read_csv(file, low_memory=False)

    def column(start):  # the names end with units that differ between the files
        return table[next(name for name in table.columns if name.startswith(start))]

    time = pd.to_datetime(column("TIMESTAMP"), errors="coerce", utc=True).dt.tz_localize(None)
    recent = (time > overpass_time - pd.Timedelta("10min")) & (time <= overpass_time)
    speed = pd.to_numeric(column("MeanWndSpd_10meter")[recent], errors="coerce")
    comes_from = np.radians(pd.to_numeric(column("WndDir_10meter")[recent], errors="coerce"))
    if speed.notna().sum() < 10:
        return None
    return -float((speed * np.sin(comes_from)).mean()), -float((speed * np.cos(comes_from)).mean())


def _describe_stanford_overpass(overpass, releases, wind_files):
    """Status, rate and wind of one overpass; `releases` are all metered releases of all satellites.
    """
    at_site = releases[releases.location == overpass.site]
    start = pd.to_datetime(overpass.sensing)
    hours_after_release = (start - at_site.time).dt.total_seconds() / 3600
    own = at_site[
        (at_site.satellite == overpass.satellite) & (hours_after_release.abs() < SAME_OVERPASS_H)
    ]

    flight_that_day = (
        (at_site.satellite == "AVIRIS") & (at_site.time.dt.date == start.date())
    ).any()
    close_in_time = (
        (hours_after_release > -HOURS_WITHOUT_RELEASE_AFTER - TIME_TOLERANCE_H)
        & (hours_after_release < HOURS_WITHOUT_RELEASE_BEFORE + TIME_TOLERANCE_H)
    ).any()

    overpass_time = start + PASS_AFTER_START
    if len(own):
        status, rate = RELEASE, float(own.ch4_kgh_mean.iloc[0])
        overpass_time = own.time.iloc[0]
    elif flight_that_day or close_in_time:
        status, rate = OTHER_RELEASE, np.nan
    else:
        status, rate = NO_RELEASE, 0.0

    wind_file = wind_files.get(overpass.date)
    wind = _mean_wind(wind_file, overpass_time) if wind_file else None
    wind_u, wind_v = wind or (np.nan, np.nan)
    return {"status": status, "rate_kg_h": rate, "wind_u_m_s": wind_u, "wind_v_m_s": wind_v}


def stanford_overpasses():
    """Overpasses of 2024-2025 and the function that loads (image, clear pixels) of one of them."""
    from georeader.geotensor import GeoTensor
    from rasterio.transform import Affine

    releases = pd.read_csv(FOLDER / "metered_releases.csv")
    releases["time"] = pd.to_datetime(releases.time)
    images = pd.read_csv(IMAGE_LISTS / "release_overpasses.csv").dropna(subset=["file"])
    wind_files = _wind_files_by_day()
    rows = []
    for image in images.itertuples(index=False):
        description = _describe_stanford_overpass(image, releases, wind_files)
        rows.append(image._asdict() | {"overpass": image.file.removesuffix(".npz")} | description)
    table = pd.DataFrame(rows)

    # A day with any release must not become a day without one through a second overpass.
    table["order"] = table.status.map({RELEASE: 0, OTHER_RELEASE: 1, NO_RELEASE: 2})
    table = table.sort_values(
        ["site", "date", "order", "clear_share"], ascending=[True, True, True, False]
    )
    table = table.drop_duplicates(["site", "date"]).drop(columns="order")

    def load(overpass):
        stored = np.load(FOLDER / "images" / overpass.file)
        transform = Affine(10, 0, overpass.window_x_m, 0, -10, overpass.window_y_m)
        clear = (stored["cloudmask"] == 0) & ~stored["nodata"]
        return (
            GeoTensor(stored["image"], transform, overpass.crs, fill_value_default=0),
            GeoTensor(clear, transform, overpass.crs, fill_value_default=False),
        )

    return table, load


# 2021-2022


def _names_of_archive_releases():
    """{(site, date): name such as "C012"} of the metered overpasses, as used in all tables."""
    scores = pd.read_csv(
        results("02_metered_releases") / "scores_metered_overpasses.csv", low_memory=False
    )
    named = scores[scores.data_source == "2021-2022"].drop_duplicates("overpass")
    return {(row.site, row.date): row.overpass for row in named.itertuples()}


def archive_overpasses():
    """Overpasses of 2021-2022 and the function that loads (image, clear pixels) of one of them."""
    index = load_image_index()
    index = index[index.s2 & index.location_name.isin(METERED_SITES)].copy()
    metered = pd.read_csv(fetch_archive_file("data/control_releases/releases_cleaned_up_data.csv"))
    index["metered_kg_h"] = index.tile.map(metered.set_index("tile").ch4_kgh_mean)

    starts = index.location_name.map(
        {name: campaign[0] for name, campaign in METERED_SITES.items()}
    )
    ends = index.location_name.map({name: campaign[1] for name, campaign in METERED_SITES.items()})
    is_metered = index.metered_kg_h.notna()
    is_reference = (
        ~index.isplume
        & (index.observability == "clear")
        & (index.percentage_clear >= 100 * MIN_REFERENCE_CLEAR_SHARE)
        & ~((index.day >= starts) & (index.day <= ends))
        & (index.day < LAST_ARCHIVE_REFERENCE_DAY)
    )
    index = index[is_metered | is_reference]

    table = pd.DataFrame(
        {
            "overpass": index.id_loc_image.astype(str),
            "site": index.location_name.map(ARCHIVE_SITE_NAMES),
            "date": index.day,
            "satellite": index.satellite,
            "status": np.where(index.metered_kg_h.notna(), RELEASE, NO_RELEASE),
            "rate_kg_h": index.metered_kg_h,
            "clear_share": index.percentage_clear / 100,
            "wind_u_m_s": index.wind_u,
            "wind_v_m_s": index.wind_v,
            "source_row": 99.5,  # the archive centers its images on the release point
            "source_col": 99.5,
            "sun_zenith_deg": index.sza,
            "view_zenith_deg": index.vza,
            "image_path": index.s2path,
            "cloud_mask_path": index.cloudmaskpath,
        }
    )
    table = table.sort_values(["site", "date", "rate_kg_h"]).drop_duplicates(["site", "date"])
    names = _names_of_archive_releases()
    metered_rows = table.rate_kg_h.notna()
    table.loc[metered_rows, "overpass"] = [
        names[row.site, row.date] for row in table[metered_rows].itertuples()
    ]
    table.loc[table.rate_kg_h < MIN_ARCHIVE_RATE_KG_H, "status"] = NO_RELEASE

    def load(overpass):
        fetch_archive_file(overpass.image_path)
        fetch_archive_file(overpass.cloud_mask_path)
        image = read_archive_image(overpass.image_path)[: len(BANDS)]
        return image, read_archive_image(overpass.cloud_mask_path, is_mask=True)

    return table, load


def near_release_point(overpass, image_size=200):
    """Pixels within 500 m of the release point."""
    rows, columns = np.mgrid[:image_size, :image_size]
    distance_m = np.hypot(rows - overpass.source_row, columns - overpass.source_col) * 10
    return distance_m <= NEAR_RELEASE_M
