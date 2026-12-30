"""Prepares the images of the 302 other sites and scores them with the four released networks.

Reads the withheld lists named in src/insertion_controls/archive/other_sites.py, the images of
1_download_images.py and the prepared images of experiments/03_cataloged_overpasses. Writes prepared
images, lists and scores.csv to work/06_other_sites/ (withheld, because the scores stand next to the
spatial groups) and the counts in data/image_lists/selection_other_sites.csv. 3_analyse.py makes
Table S16 and Figure 5b from the scores.
"""

import numpy as np
import pandas as pd

from insertion_controls.archive import other_sites
from insertion_controls.archive.other_sites import ARCHIVE_SITES, CATALOGED, FOLDER
from insertion_controls.archive.prepare_images import prepare_candidates
from insertion_controls.detectors.released_versions import NETWORKS, load_released_networks
from insertion_controls.detectors.scoring_jobs import HELPER_PROCESSES, score_other_site
from insertion_controls.forward.instrument import IMAGE_SIZE
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    column_of_plume,
    enough_of_plume_is_clear,
    plume_mask,
)
from insertion_controls.paths import IMAGE_LISTS
from insertion_controls.stats.finite import finite, limit_threads, worker_pool

SEED = 20261230
MIN_ARCHIVE_SITES = 30  # with fewer usable sites the plan leaves out this sample; 149 are usable
USED = "used"
DESIGN = ["site", "spatial_group", "wind_regime", "field", "offset_row", "offset_col"]


def prepare_archive_images():
    """One usable image per site: a later choice is prepared only if the one before is not usable.
    """
    candidates = other_sites.read_list("archive")
    references = other_sites.read_list("archive_refs")
    with limit_threads(8) as threads:
        prepared, references = prepare_candidates(
            candidates, references, other_sites.PREPARED, threads, images_per_site=1
        )
    if (prepared.excluded == "").sum() < MIN_ARCHIVE_SITES:
        raise ValueError(f"fewer than {MIN_ARCHIVE_SITES} archive sites are usable")
    prepared.to_csv(FOLDER / "prepared_archive_images.csv", index=False)
    references.to_csv(FOLDER / "prepared_archive_references.csv", index=False)


def image_loader():
    """A function (sample, site) -> prepared image of that site."""
    overpasses = other_sites.read_cataloged_places()
    archive = pd.read_csv(FOLDER / "prepared_archive_images.csv").set_index("site", drop=False)
    references = pd.read_csv(FOLDER / "prepared_archive_references.csv")
    references = references.sort_values(["site", "reference_number"])
    differences = dict(list(references.groupby("site").difference))

    def load(sample, site):
        if sample == CATALOGED:
            return other_sites.load_cataloged_image(site, overpasses.loc[site])
        return other_sites.load_archive_image(archive.loc[site], differences[site])

    return load


def plume_is_clear(image, row):
    offset = (row.offset_row, row.offset_col)
    column, _ = column_of_plume(row.field, image.scene, offset, image.target)
    return enough_of_plume_is_clear(*plume_mask(column * MAIN_RATE_KG_H, image.clear))


def list_images(load):
    """Rows of both lists with the state of each image, in the order of the random patterns."""
    cataloged = other_sites.read_list("field")[DESIGN]
    cataloged = cataloged.assign(sample=CATALOGED, new_to_network=False)
    archive = other_sites.read_list("archive")[[*DESIGN, "new_to_network"]]
    archive = archive.assign(sample=ARCHIVE_SITES)
    images = pd.concat([cataloged, archive], ignore_index=True)
    prepared = pd.read_csv(FOLDER / "prepared_archive_images.csv", keep_default_na=False)
    reasons = dict(zip(prepared.site, prepared.excluded))

    def state(row):
        if row.sample == ARCHIVE_SITES and row.site not in reasons:
            return "not needed: an earlier date of the site is used"
        if row.sample == ARCHIVE_SITES and reasons[row.site]:
            return reasons[row.site]
        if not plume_is_clear(load(row.sample, row.site), row):
            return "less than half of the plume mask or fewer than 100 pixels are clear"
        return USED

    return images.assign(state=[state(row) for row in images.itertuples()])


def score(images, load):
    random = np.random.default_rng(SEED)
    run_network = load_released_networks()
    rows = []
    with worker_pool(HELPER_PROCESSES) as pool:
        for row in images.itertuples():
            if row.state != USED:
                # Draw the pattern anyway, so that every image keeps its own pattern.
                random.standard_normal((2, IMAGE_SIZE, IMAGE_SIZE))
                continue
            image = load(row.sample, row.site)
            rows += score_other_site(run_network, NETWORKS, pool, row, image, random)
    return finite(pd.DataFrame(rows), "scores")


def main():
    prepare_archive_images()
    load = image_loader()
    images = list_images(load)
    images.to_csv(FOLDER / "images.csv", index=False)
    counts = images.groupby(["sample", "state"]).size().rename("images").reset_index()
    counts.to_csv(IMAGE_LISTS / "selection_other_sites.csv", index=False)
    score(images, load).to_csv(FOLDER / "scores.csv", index=False)


if __name__ == "__main__":
    main()
