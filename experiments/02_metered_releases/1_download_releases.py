"""Downloads the metered releases of 2024-2025 and the winds measured beside them.

Source  Stanford Digital Repository, https://doi.org/10.25740/qh001qt3946 (CC BY 4.0)
Writes  work/02_metered_releases: stanford/ (the files of the deposit) and metered_releases.csv
        (one row per release seen by any satellite or aircraft)
First step towards Figure 3 and Section S1.3; step 2 reads the Sentinel-2 images of these sites.
"""
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from insertion_controls.archive.download import fetch_url, write_file
from insertion_controls.paths import work

FOLDER = work("02_metered_releases")
DEPOSIT = FOLDER / "stanford"
CONTENTS_URL = "https://purl.stanford.edu/qh001qt3946.json"
FILES_URL = "https://stacks.stanford.edu/file/qh001qt3946/"
DOWNLOADS_AT_ONCE = 4

RELEASE_COLUMNS = [
    "release_ID", "satellite", "time", "location", "lat", "lon",
    "ch4_kgh_mean", "ch4_kgh_sigma", "ci95_lower", "ci95_upper", "PI_within_10pct_of_mean",
]  # fmt: skip


def download(url, name):
    file = DEPOSIT / name
    if not file.exists():
        write_file(file, fetch_url(url))
    return file


def list_deposit():
    """Paths of all files in the deposit."""
    contents = json.loads(download(CONTENTS_URL, "purl.json").read_text())
    return [
        file["filename"]
        for group in contents["structural"]["contains"]
        for file in group["structural"]["contains"]
    ]


def download_from_deposit(path):
    return download(FILES_URL + urllib.parse.quote(path), path.split("/")[-1])


def read_summary(path):
    """Releases of one day and one satellite. The satellite is part of the name of the folder."""
    folder = path.split("/")[-2]
    releases = pd.read_csv(download_from_deposit(path))
    return releases.assign(satellite=folder.split("_")[1])


def main():
    paths = list_deposit()
    summaries = [path for path in paths if path.endswith("_summary.csv")]
    # The wind file of a day is stored once for every satellite of that day; one copy is enough.
    wind_paths = [path for path in paths if path.endswith("_wind+meteorological_data.csv")]
    wind_files = {path.split("/")[-1]: path for path in wind_paths}
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as threads:
        releases = pd.concat(list(threads.map(read_summary, summaries)))
        list(threads.map(download_from_deposit, wind_files.values()))

    releases = releases.drop_duplicates(["release_ID", "date", "time_UTC"])
    releases["time"] = pd.to_datetime(
        releases.date.astype(str) + " " + releases.time_UTC.astype(str)
    )
    releases = releases.sort_values("time")[RELEASE_COLUMNS]
    releases.to_csv(FOLDER / "metered_releases.csv", index=False)
    print(f"{len(releases)} releases, {len(wind_files)} days with wind")


if __name__ == "__main__":
    main()
