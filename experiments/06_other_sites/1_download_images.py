"""Downloads the images and cloud masks of the archive sites in the experiment at other sites (0.5
GB).

Reads work/06_other_sites/archive_files.csv, a list of files that is not published (see
registered/WITHHELD.md), so this script shows the step but cannot be run from the repository. Writes
the files to work/mars_s2l/ under their archive paths and checks their content. First step towards
Figure 5b and Table S16.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio

from insertion_controls.archive.download import fetch_archive_file
from insertion_controls.paths import work

DOWNLOADS_AT_ONCE = 4


def fetch_and_check(path):
    local = fetch_archive_file(path)
    with rasterio.open(local) as image:
        if not np.isfinite(image.read().astype(float)).all():
            raise ValueError(f"{path} contains values that are not finite")


def main():
    files = pd.read_csv(work("06_other_sites") / "archive_files.csv").file
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as threads:
        for number, _ in enumerate(threads.map(fetch_and_check, files), 1):
            if number % 100 == 0 or number == len(files):
                print(number, "of", len(files), "files", flush=True)


if __name__ == "__main__":
    main()
