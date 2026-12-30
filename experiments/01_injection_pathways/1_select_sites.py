"""Collect the 374 sites of the injection experiment: 209 sites, 133 sites and 32 further sites.

The first two samples come from experiments/09_reference_replacement (1_select_209_sites.py and
1_select_133_sites.py). The further sites are places that no selection had used; their references
may be up to 365 days old. The list of overpasses near cataloged plumes is needed to keep the
distance from them.
Reads   the MARS-S2L archive; data/image_lists/earlier_sites.csv; work/09_reference_replacement/;
        work/03_cataloged_overpasses/overpass_list.csv;
        work/01_injection_pathways/selection_seed.txt
Writes  work/01_injection_pathways: further_sites/, injection_sites.csv, links in prepared_images/
Gives   data/image_lists/injection_sites.csv (without coordinates), the sites of Figures 2-4 and S1

Three inputs are special. earlier_sites.csv lists the MARS-S2L sites used in earlier work of this
project; new sites must avoid them. overpass_list.csv holds rows of the Carbon Mapper catalog, which
may not be redistributed. selection_seed.txt holds the starting number of the random generator,
which is withheld. Without these files use prepare_listed_sites.py: it prepares the same 374
images from the published list.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from insertion_controls.archive.download import array_sha256
from insertion_controls.archive.image_index import (
    MIN_IMAGE_DISTANCE_KM,
    MIN_SITE_DISTANCE_KM,
    clear_images_without_plume,
    distance_km,
    load_image_index,
    offshore_sites,
    one_row_per_site,
    sites_seen_by_network,
    spatial_groups,
)
from insertion_controls.archive.prepare_images import prepare_candidates
from insertion_controls.archive.site_selection import (
    candidate_row,
    groups_without_common_pixels,
    nearest_earlier_images,
    reference_rows,
    sites_of_earlier_work,
)
from insertion_controls.forward.instrument import SWIR_BANDS
from insertion_controls.paths import work
from insertion_controls.projection.grid import recover_20m_pixels

WINDOW_DAYS = 365
REFERENCES = 5
DATES_PER_SITE = 4  # dates drawn per site; the first usable one is kept

HERE = work("01_injection_pathways")
FOLDER = HERE / "further_sites"
REPLACEMENT = work("09_reference_replacement")
SEED_FILE = HERE / "selection_seed.txt"  # not published, see registered/WITHHELD.md
OVERPASS_LIST = work("03_cataloged_overpasses") / "overpass_list.csv"

SAMPLES = [
    {
        "name": "209 sites",
        "sites": REPLACEMENT / "209_sites/sites_test.csv",
        "references": REPLACEMENT / "209_sites/references_test.csv",
        "prepared": REPLACEMENT / "209_sites/prepared",
    },
    {
        "name": "133 sites",
        "sites": REPLACEMENT / "133_sites/sites.csv",
        "references": REPLACEMENT / "133_sites/references.csv",
        "prepared": REPLACEMENT / "133_sites/prepared",
    },
    {
        "name": "32 further sites",
        "sites": FOLDER / "sites.csv",
        "references": FOLDER / "references.csv",
        "prepared": FOLDER / "prepared",
    },
]


def unused_sites(index, images):
    """Onshore sites at least 3 km from every place of the project, as a table."""
    sites = one_row_per_site(index)
    used = sites_of_earlier_work()
    for folder in ("209_sites", "133_sites"):
        used |= set(pd.read_csv(REPLACEMENT / folder / "candidates.csv").archive_site_id)
    used &= set(sites.index)
    overpasses = pd.read_csv(OVERPASS_LIST)
    places = pd.concat([sites.loc[sorted(used), ["lat", "lon"]], overpasses[["lat", "lon"]]])
    unused = sites.loc[sorted(set(images.id_location) - used - offshore_sites(index))]
    return unused[distance_km(unused, places) >= MIN_SITE_DISTANCE_KM]


def images_with_references(images):
    """Images of one site that have enough earlier images."""
    return [
        image
        for image in images.itertuples()
        if len(nearest_earlier_images(images, image.date, REFERENCES, WINDOW_DAYS)) == REFERENCES
    ]


def select_further_sites():
    random = np.random.default_rng(int(SEED_FILE.read_text()))
    index = load_image_index()
    images = clear_images_without_plume(index[(index.split_name == "test_2023") & index.s2])
    images = images.assign(date=pd.to_datetime(images.day))
    sites = unused_sites(index, images)
    group = pd.Series(groups_without_common_pixels(sites), sites.index)
    seen = sites_seen_by_network(index)
    to_seen = distance_km(sites, one_row_per_site(index).loc[sorted(seen)])
    new_to_network = ~sites.index.isin(list(seen)) & (to_seen >= MIN_IMAGE_DISTANCE_KM)
    new_to_network = pd.Series(new_to_network, sites.index)

    candidates, reference_lists = [], []
    groups_done = set()
    for site_id in random.permutation(list(sites.index)):
        of_site = images[images.id_location == site_id]
        targets = images_with_references(of_site)
        if not targets or group[site_id] in groups_done:
            continue
        groups_done.add(group[site_id])
        for attempt, chosen in enumerate(random.permutation(len(targets))[:DATES_PER_SITE]):
            target = targets[chosen]
            name = f"E{len(groups_done):03d}{'abcd'[attempt]}"
            row = candidate_row(name, attempt, target, sites.loc[site_id], new_to_network[site_id])
            row["random_direction_rad"] = random.uniform(0, 2 * np.pi)
            candidates.append(row)
            references = nearest_earlier_images(of_site, target.date, REFERENCES, WINDOW_DAYS)
            reference_lists.extend(reference_rows(name, references))
    return pd.DataFrame(candidates), pd.DataFrame(reference_lists)


def select():
    candidates, reference_lists = select_further_sites()
    FOLDER.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(FOLDER / "candidates.csv", index=False)
    reference_lists.to_csv(FOLDER / "reference_lists.csv", index=False)
    return candidates, reference_lists


def nearest_five_earlier(references):
    earlier = references[references.days_from_target < 0]
    return earlier.sort_values("days_from_target", ascending=False).head(REFERENCES)


def describe_image(site, references, prepared):
    """Row of injection_sites.csv."""
    target, clear = prepared["target"], prepared["common"]
    if array_sha256(target) != site.target_sha256:
        raise ValueError(f"{site.site}: the prepared image is not that of the table")
    recovered = [recover_20m_pixels(target[band]) for band in SWIR_BANDS.values()]
    residuals = [residual for residual, _, _, _ in recovered]
    phases = [(row_phase, col_phase) for _, row_phase, col_phase, _ in recovered]
    b11, b12 = (target[band][clear] for band in SWIR_BANDS.values())
    log_ratio = np.log(np.maximum(b12, 1) / np.maximum(b11, 1))
    return {
        "reference_numbers": " ".join(str(number) for number in references.reference_number),
        "reference_differences": " ".join(f"{value:.9g}" for value in references.difference),
        "oldest_reference_days": int(references.days_from_target.min()),
        "recovery_rms_dn": max(residuals),
        "same_grid_in_b11_b12": phases[0] == phases[1],
        "clear_share": clear.mean(),
        "median_b12_reflectance": np.median(b12) / 1e4,
        "surface_texture": float(np.std(log_ratio)),
        "target_sha256": site.target_sha256,
        "references_sha256": site.references_sha256,
    }


SITE_COLUMNS = [
    "site", "archive_site_id", "country", "lat", "lon", "new_to_network", "date", "satellite",
    "sun_zenith_deg", "view_zenith_deg", "wind_u_m_s", "wind_v_m_s", "source_row", "source_col",
]  # fmt: skip


def join_samples():
    """One image per site of the three samples, each with its five nearest earlier references."""
    links = HERE / "prepared_images"
    links.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in SAMPLES:
        sites = pd.read_csv(sample["sites"])
        usable = sites[sites.excluded.isna()].sort_values("site")
        references_of = dict(list(pd.read_csv(sample["references"]).groupby("site")))
        for site in usable.drop_duplicates("archive_site_id").itertuples():
            file = sample["prepared"] / f"{site.site}.npz"
            with np.load(file) as prepared:
                description = describe_image(
                    site, nearest_five_earlier(references_of[site.site]), prepared
                )
            known = {column: getattr(site, column) for column in SITE_COLUMNS}
            rows.append({"sample": sample["name"]} | known | description)
            link = links / file.name
            if not link.exists():
                link.symlink_to(file)
    table = pd.DataFrame(rows)
    table["spatial_group"] = spatial_groups(table)
    table.to_csv(HERE / "injection_sites.csv", index=False)
    print(table.groupby("sample").agg(sites=("site", "size"), countries=("country", "nunique")))
    return table


def main():
    candidates, reference_lists = select()
    with ThreadPoolExecutor(8) as threads:
        sites, references = prepare_candidates(
            candidates, reference_lists, FOLDER / "prepared", threads, images_per_site=1
        )
    sites.to_csv(FOLDER / "sites.csv", index=False)
    references.to_csv(FOLDER / "references.csv", index=False)
    join_samples()


if __name__ == "__main__":
    main()
