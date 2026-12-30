"""Select the 133 sites (sample 2 of Table S1) and prepare their images.

These sites were left over by 1_select_209_sites.py, which has to run first: they have at least
five, but not ten, clear images without a logged plume in the 120 days before the target. No score
is read here.
Reads   index and images of the MARS-S2L archive (downloaded); data/image_lists/earlier_sites.csv;
        work/09_reference_replacement/209_sites/candidates.csv
Writes  work/09_reference_replacement/133_sites: tables and prepared images
Gives   the second part of Table S1; the sites are also part of the injection experiment (Figure 2)

earlier_sites.csv lists the MARS-S2L sites used in earlier work of this project, which a new sample
must avoid. Without this file the selection cannot be repeated. The chosen images can still be
prepared with 01_injection_pathways/prepare_listed_sites.py.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from insertion_controls.archive.image_index import (
    MIN_SITE_DISTANCE_KM,
    clear_images_without_plume,
    load_image_index,
)
from insertion_controls.archive.prepare_images import prepare_candidates
from insertion_controls.archive.site_selection import (
    Funnel,
    candidate_row,
    count_earlier_images,
    describe_sites,
    nearest_earlier_images,
    one_site_per_group,
    onshore_sites_of_2024,
    reference_rows,
    sites_of_earlier_work,
)
from insertion_controls.paths import work

FOLDER = work("09_reference_replacement") / "133_sites"
CANDIDATES_209 = work("09_reference_replacement") / "209_sites/candidates.csv"
SEED = 251229
WINDOW_DAYS = 120
REFERENCES = 5
DATES_PER_SITE = 5  # dates drawn per site
IMAGES_PER_SITE = 3  # the first usable dates are kept


def usable_images(index):
    images = clear_images_without_plume(index[(index.split_name == "test_2023") & index.s2])
    images = images.assign(date=pd.to_datetime(images.day))
    counts = [
        count_earlier_images(of_site, WINDOW_DAYS) for _, of_site in images.groupby("id_location")
    ]
    images["earlier_references"] = pd.concat(counts)
    return images


def select_sites(index, targets, random):
    """Ids of the selected sites, the table of sites and the number left after every step."""
    used = sites_of_earlier_work() | set(pd.read_csv(CANDIDATES_209).archive_site_id)
    sites = describe_sites(index, used)
    funnel = Funnel(sites)
    remaining = onshore_sites_of_2024(index, funnel)
    remaining = funnel.record("not used in an earlier experiment", remaining - used)
    far = [site for site in remaining if sites.km_to_used_site[site] >= MIN_SITE_DISTANCE_KM]
    remaining = funnel.record(">= 3 km from every used site", far)
    with_target = set(targets.id_location) & remaining
    remaining = funnel.record("with a date that has >= 5 past references", with_target)
    selected = funnel.record(
        "one site per group closer than 2.83 km",
        one_site_per_group(sites.loc[sorted(remaining)], random),
    )
    return sorted(selected), sites, funnel.table()


def draw_dates(selected, images, targets, sites, random):
    """Candidate images of the sites in random order, and their five nearest earlier images."""
    candidates, reference_lists = [], []
    for number, site_id in enumerate(selected, 1):
        of_site = images[images.id_location == site_id]
        drawn = targets[targets.id_location == site_id]
        drawn = drawn.sample(frac=1, random_state=int(random.integers(2**31))).head(DATES_PER_SITE)
        for attempt, target in enumerate(drawn.itertuples()):
            name = f"N{number:03d}{'abcde'[attempt]}"
            site = sites.loc[site_id]
            row = candidate_row(name, attempt, target, site, site.new_to_network)
            row["random_direction_rad"] = random.uniform(0, 2 * np.pi)
            candidates.append(row)
            references = nearest_earlier_images(of_site, target.date, REFERENCES, WINDOW_DAYS)
            reference_lists.extend(reference_rows(name, references))
    return pd.DataFrame(candidates), pd.DataFrame(reference_lists)


def select():
    random = np.random.default_rng(SEED)
    index = load_image_index()
    images = usable_images(index)
    targets = images[images.earlier_references >= REFERENCES]
    selected, sites, funnel = select_sites(index, targets, random)
    candidates, reference_lists = draw_dates(selected, images, targets, sites, random)
    FOLDER.mkdir(parents=True, exist_ok=True)
    funnel.to_csv(FOLDER / "selection.csv", index=False)
    candidates.to_csv(FOLDER / "candidates.csv", index=False)
    reference_lists.to_csv(FOLDER / "reference_lists.csv", index=False)
    print(funnel.to_string())
    return candidates, reference_lists


def main():
    candidates, reference_lists = select()
    with ThreadPoolExecutor(12) as threads:
        sites, references = prepare_candidates(
            candidates, reference_lists, FOLDER / "prepared", threads, IMAGES_PER_SITE
        )
    sites.to_csv(FOLDER / "sites.csv", index=False)
    references.to_csv(FOLDER / "references.csv", index=False)


if __name__ == "__main__":
    main()
