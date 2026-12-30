"""Draw 300 training images and 300 methane maps for the checks of the archive.

The two samples are in the repository, so this script is only needed to see how they were drawn. The
draw of the images preferred files that had been downloaded before. On another computer it gives
other images.
Reads   the index of the MARS-S2L archive and its table of plumes (downloaded)
Writes  work/00_archive_checks: sample_300_training_images.csv and sample_300_methane_maps.csv
Supports the text of SI Section "Recovery of 20 m pixels".
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.download import fetch_archive_file, find_archive_file
from insertion_controls.archive.image_index import load_image_index
from insertion_controls.paths import work

SEED = 20261226
SAMPLE_SIZE = 300
INSERTED_RATES_KG_H = (3500, 70000)  # plumes that the training code of the detector may insert
NAMES = {
    "id_loc_image": "archive_image_id",
    "id_location": "archive_site_id",
    "id_plume": "archive_plume_id",
    "ch4_fluxrate": "rate_kg_h",
    "s2path": "image_path",
    "ch4path": "methane_map_path",
}


def draw_images(index, random, is_downloaded):
    """One Sentinel-2 image from each of 300 sites of the training split."""
    images = index[(index.split_name == "train_2023") & index.s2].sort_values("s2path")
    sites = random.permutation(np.sort(images.id_location.unique()))[:SAMPLE_SIZE]
    drawn = []
    for site in sites:
        of_site = images[images.id_location == site]
        downloaded = of_site[[is_downloaded(path) for path in of_site.s2path]]
        choice = downloaded if len(downloaded) else of_site
        drawn.append(choice.iloc[int(random.integers(len(choice)))])
    columns = [
        "id_loc_image", "id_location", "country", "tile_date", "satellite", "observability",
        "percentage_clear", "isplume", "s2path",
    ]  # fmt: skip
    return pd.DataFrame(drawn)[columns]


def draw_methane_maps(index, plumes, random):
    """300 different maps of Sentinel-2 training images, with a rate in the inserted range."""
    of_image = index[["id_loc_image", "split_name", "ch4path", "s2", "id_location"]]
    plumes = plumes.merge(of_image, on="id_loc_image")
    lowest, highest = INSERTED_RATES_KG_H
    in_range = (plumes.ch4_fluxrate > lowest) & (plumes.ch4_fluxrate < highest)
    usable = plumes[(plumes.split_name == "train_2023") & plumes.s2 & in_range]
    usable = usable.sort_values("id_plume").drop_duplicates("ch4path")
    drawn = usable.iloc[np.sort(random.permutation(len(usable))[:SAMPLE_SIZE])]
    return drawn[["id_plume", "id_loc_image", "id_location", "ch4_fluxrate", "ch4path"]]


def main(is_downloaded=lambda path: find_archive_file(path) is not None):
    random = np.random.default_rng(SEED)
    index = load_image_index()
    plumes = pd.read_csv(fetch_archive_file("validated_images_plumes.csv"), low_memory=False)
    folder = work("00_archive_checks")
    folder.mkdir(parents=True, exist_ok=True)
    images = draw_images(index, random, is_downloaded).rename(columns=NAMES)
    images.to_csv(folder / "sample_300_training_images.csv", index=False)
    maps = draw_methane_maps(index, plumes, random).rename(columns=NAMES)
    maps.to_csv(folder / "sample_300_methane_maps.csv", index=False)


if __name__ == "__main__":
    main()
