"""Download the images, cloud masks and methane maps of the training experiment (about 15.5 GB).

Reads data/image_lists/training_files.csv.gz: all files of the registered lists of training,
validation and test images, and the methane maps of the plumes that may be inserted during
training. Every file is compared with its digest. Writes to work/mars_s2l/, together with the two
tables of the archive and the weights of the published network and of the starting network. Files
that are there already are skipped. Supports the Supporting Information, Section "Training
experiment".
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from insertion_controls.archive.download import fetch_archive_file, fetch_weights, find_archive_file
from insertion_controls.archive.training_images import TRAINING_FILES
from insertion_controls.detectors.trained_networks import PUBLISHED_WEIGHTS, STARTING_WEIGHTS

ARCHIVE_TABLES = ("validated_images_all.csv", "validated_images_plumes.csv")


def main():
    for table in ARCHIVE_TABLES:
        fetch_archive_file(table)
    for weights in (STARTING_WEIGHTS, PUBLISHED_WEIGHTS):
        fetch_weights(weights.name)

    listed = pd.read_csv(TRAINING_FILES)
    missing = listed[[find_archive_file(path) is None for path in listed.file]]
    print(f"{len(missing)} of {len(listed)} files to download, {missing.bytes.sum() / 1e9:.1f} GB")
    with ThreadPoolExecutor(8) as threads:
        for number, _ in enumerate(threads.map(fetch_archive_file, missing.file), 1):
            if number % 1000 == 0 or number == len(missing):
                print(f"{number} of {len(missing)} files", flush=True)


if __name__ == "__main__":
    main()
