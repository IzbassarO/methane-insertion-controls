"""Select the 209 sites (sample 1 of Table S1) and the 94 calibration sites; prepare their images.

An image can be a target if the same site has at least ten clear images without a logged plume in
the 120 days before it. No score is read here.
Reads   index and images of the MARS-S2L archive (downloaded); data/image_lists/earlier_sites.csv
Writes  work/09_reference_replacement/209_sites: tables and prepared images
Gives   the first part of Table S1; the sites are also part of the injection experiment (Figure 2)

earlier_sites.csv lists the MARS-S2L sites used in earlier work of this project. The calibration
sites come from this list, and the 209 sites must avoid it. Without the file neither sample can be
drawn. The images of the 209 sites can still be prepared with
01_injection_pathways/prepare_listed_sites.py; those of the calibration sites cannot.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from insertion_controls.archive.image_index import (
    MIN_SITE_DISTANCE_KM,
    clear_images_without_plume,
    load_image_index,
    offshore_sites,
)
from insertion_controls.archive.prepare_images import prepare_candidates
from insertion_controls.archive.site_selection import (
    Funnel,
    candidate_row,
    count_earlier_images,
    day_numbers,
    describe_sites,
    one_site_per_group,
    onshore_sites_of_2024,
    reference_rows,
    sites_of_earlier_work,
)
from insertion_controls.paths import work

FOLDER = work("09_reference_replacement") / "209_sites"
SEED = 251228
WINDOW_DAYS = 120
REFERENCES = 10
TEST_DATES = 3  # dates drawn per site; the first one that passes the image checks is used
CALIBRATION_DATES = 5  # all usable dates of a calibration site are used
# Scores of these sites were known, so they only set thresholds.
CALIBRATION_SAMPLE = "development set A"


def count_references(images):
    """References within 120 days of every image of one site: of any date, and earlier ones only."""
    day = day_numbers(images)
    distance = np.abs(day[:, None] - day[None])
    return pd.DataFrame(
        {
            "references_of_any_date": (distance <= WINDOW_DAYS).sum(1) - 1,
            "earlier_references": count_earlier_images(images, WINDOW_DAYS),
        },
        index=images.index,
    )


def usable_images(index):
    images = clear_images_without_plume(index[(index.split_name == "test_2023") & index.s2])
    images = images.assign(date=pd.to_datetime(images.day))
    counts = [count_references(of_site) for _, of_site in images.groupby("id_location")]
    return images.join(pd.concat(counts))


def select_sites(index, images, random):
    """Ids of test and calibration sites, the table of sites, and the numbers after every step."""
    used = sites_of_earlier_work()
    sites = describe_sites(index, used)
    funnel = Funnel(sites)
    remaining = onshore_sites_of_2024(index, funnel)
    remaining = funnel.record("not used in an earlier experiment", remaining - used)
    far = [site for site in remaining if sites.km_to_used_site[site] >= MIN_SITE_DISTANCE_KM]
    remaining = funnel.record(">= 3 km from every used site", far)

    here = images[images.id_location.isin(remaining)]
    enough = here[here.references_of_any_date >= REFERENCES].id_location
    funnel.record("... with a date that has >= 10 references within 120 days", set(enough))
    enough_earlier = here[here.earlier_references >= REFERENCES].id_location
    remaining = funnel.record(
        "... with a date that has >= 10 past references", set(enough_earlier)
    )
    test = funnel.record(
        "one site per group closer than 2.83 km",
        one_site_per_group(sites.loc[sorted(remaining)], random),
    )
    calibration = images[
        images.id_location.isin(sites_of_earlier_work([CALIBRATION_SAMPLE]) - offshore_sites(index))
        & (images.earlier_references >= REFERENCES)
    ]
    calibration = funnel.record(
        "calibration sites with such a date", set(calibration.id_location)
    )
    return sorted(test), sorted(calibration), sites, funnel.table()


def references_of(target, images):
    """The ten images nearest in time and the ten nearest earlier ones (the two sets overlap)."""
    images = images.assign(days_from_target=(images.date - target.date).dt.days)
    images["distance"] = images.days_from_target.abs()
    near = images[(images.distance > 0) & (images.distance <= WINDOW_DAYS)]
    near = near.sort_values(["distance", "tile"])
    is_earlier = near.days_from_target < 0
    near["among_ten_nearest"] = np.arange(len(near)) < REFERENCES
    near["among_ten_nearest_earlier"] = is_earlier & (is_earlier.cumsum() <= REFERENCES)
    return near[near.among_ten_nearest | near.among_ten_nearest_earlier]


def draw_dates(role, selected, dates_per_site, images, sites, random):
    """Candidate images of the selected sites in random order, and their references."""
    candidates, reference_lists = [], []
    letter = {"test": "T", "calibration": "K"}[role]
    for number, site_id in enumerate(selected, 1):
        of_site = images[images.id_location == site_id]
        targets = of_site[of_site.earlier_references >= REFERENCES]
        targets = targets.sample(frac=1, random_state=int(random.integers(2**31)))
        for attempt, target in enumerate(targets.head(dates_per_site).itertuples()):
            name = f"{letter}{number:03d}{'abcde'[attempt]}"
            references = references_of(target, of_site)
            site = sites.loc[site_id]
            row = candidate_row(name, attempt, target, site, site.new_to_network)
            row["role"] = role
            row["random_direction_rad"] = random.uniform(0, 2 * np.pi)
            candidates.append(row)
            sets = references[["among_ten_nearest", "among_ten_nearest_earlier"]].to_dict("records")
            rows = reference_rows(name, references)
            reference_lists.extend(row | membership for row, membership in zip(rows, sets))
    return pd.DataFrame(candidates), pd.DataFrame(reference_lists)


def select():
    random = np.random.default_rng(SEED)
    index = load_image_index()
    images = usable_images(index)
    test, calibration, sites, funnel = select_sites(index, images, random)
    drawn = [
        draw_dates("test", test, TEST_DATES, images, sites, random),
        draw_dates("calibration", calibration, CALIBRATION_DATES, images, sites, random),
    ]
    candidates = pd.concat([table for table, _ in drawn], ignore_index=True)
    reference_lists = pd.concat([table for _, table in drawn], ignore_index=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    funnel.to_csv(FOLDER / "selection.csv", index=False)
    candidates.to_csv(FOLDER / "candidates.csv", index=False)
    reference_lists.to_csv(FOLDER / "reference_lists.csv", index=False)
    print(funnel.to_string())
    return candidates, reference_lists


def main():
    candidates, reference_lists = select()
    images_per_site = {"test": 1, "calibration": None}
    with ThreadPoolExecutor(12) as threads:
        for role, limit in images_per_site.items():
            of_role = candidates[candidates.role == role]
            sites, references = prepare_candidates(
                of_role, reference_lists, FOLDER / "prepared", threads, limit
            )
            sites.to_csv(FOLDER / f"sites_{role}.csv", index=False)
            references.to_csv(FOLDER / f"references_{role}.csv", index=False)


if __name__ == "__main__":
    main()
