"""Downloads files of the MARS-S2L archive (UNEP-IMEO, Hugging Face, CC BY-NC-SA 4.0).

Usage   python scripts/download/mars_s2l.py [index] [weights] [training]
        index        the two tables of images and plumes
        weights      the four released networks
        training     images, masks and methane maps of the training experiment, 15.5 GB
        Without an argument: index and weights. Files that are there already are skipped.
Writes  work/mars_s2l/. Every file comes from revision c26b1d7e31a0 and is compared with its digest.
The images of the other experiments are downloaded by their own scripts when they are needed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from insertion_controls.archive.download import (
    INDEX_SHA256,
    WEIGHTS,
    fetch_archive_file,
    fetch_weights,
    find_archive_file,
)
from insertion_controls.paths import IMAGE_LISTS

IMAGE_TABLES = {"training": "training_files.csv.gz"}
DOWNLOADS_AT_ONCE = 4


def download_images(table):
    paths = pd.read_csv(IMAGE_LISTS / table).file
    missing = [path for path in paths if find_archive_file(path) is None]
    print(f"{table}: {len(missing)} of {len(paths)} files to download", flush=True)
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as threads:
        for number, _ in enumerate(threads.map(fetch_archive_file, missing), 1):
            if number % 100 == 0 or number == len(missing):
                print(f"{number} of {len(missing)} files", flush=True)


def main():
    parts = ["index", "weights", *IMAGE_TABLES]
    parser = argparse.ArgumentParser(description="Downloads files of the MARS-S2L archive.")
    parser.add_argument("parts", nargs="*", metavar="part", help=", ".join(parts))
    chosen = parser.parse_args().parts or ["index", "weights"]
    unknown = set(chosen) - set(parts)
    if unknown:
        parser.error(f"unknown part {', '.join(sorted(unknown))}; choose from {', '.join(parts)}")

    if "index" in chosen:
        for table in INDEX_SHA256:
            print(fetch_archive_file(table), flush=True)
    if "weights" in chosen:
        for name in WEIGHTS:
            print(fetch_weights(name), flush=True)
    for part, table in IMAGE_TABLES.items():
        if part in chosen:
            download_images(table)


if __name__ == "__main__":
    main()
