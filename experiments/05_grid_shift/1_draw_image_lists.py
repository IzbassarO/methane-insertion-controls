"""Draws the images of the registered experiments. No image is scored or downloaded here.

Writes  data/image_lists/grid_shift_images.csv: 373 images for the shifted texture (experiment 05)
        data/image_lists/release_insertions.csv: plumes for days without a release (experiment 02)
        work/06_other_sites: field.csv, archive.csv, archive_refs.csv for experiment 06
        work/08_training/image_lists: train.csv, val.csv, test.csv for experiment 08
Reads   the index of MARS-S2L, the site lists and prepared images of experiments 01, 02, 03 and 09

The training experiment uses the registered copies in registered/task10/results/lists; this script
shows how they were drawn. The lists of the other sites stay in work/, because some come from the
Carbon Mapper catalog, whose rows may not be redistributed. Supports Sections S9.2-S9.5.
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.image_index import (
    METERED_SITES,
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
from insertion_controls.archive.metered_releases import (
    NO_RELEASE,
    REFERENCE_WINDOW_DAYS,
    RELEASE,
    archive_overpasses,
    near_release_point,
    stanford_overpasses,
)
from insertion_controls.archive.site_selection import (
    ALL_EARLIER_WORK,
    groups_without_common_pixels,
    sites_of_earlier_work,
)
from insertion_controls.names import INJECTION_10M
from insertion_controls.paths import IMAGE_LISTS, results, work

SEED = 20261227
CATALOGED = work("03_cataloged_overpasses")
OTHER_SITES = work("06_other_sites")
TRAINING_LISTS = work("08_training") / "image_lists"
CANDIDATES_OF_EARLIER_SAMPLES = [
    work("09_reference_replacement") / "209_sites/candidates.csv",
    work("09_reference_replacement") / "133_sites/candidates.csv",
    work("01_injection_pathways") / "further_sites/candidates.csv",
]

# Plumes and positions of the source inside a 20 m pixel, as in the injection experiment
REGIMES = 10
FIELDS_PER_REGIME = 12
STEPS_M = (2.5, 7.5, 12.5, 17.5)
OFFSETS = np.array([(down, right) for down in STEPS_M for right in STEPS_M])

# Other sites
MAX_REFERENCE_AGE_DAYS = 365
REFERENCES_PER_IMAGE = 5
IMAGES_PER_SITE = 3  # the second and third are used only if the first cannot be

# Days without a release
IMAGES_PER_RELEASE = 5
FIELDS_PER_IMAGE = 2
EARLIER_IMAGES_NEEDED = 10
MIN_CLEAR_SHARE = 0.95
MIN_CLEAR_SHARE_NEAR_SOURCE = 0.9

# Training. The archive has far more images without a plume than with one.
NO_PLUME_IMAGES_PER_SITE = 30
NO_PLUME_IMAGES_VALIDATION = 1000
NO_PLUME_IMAGES_TEST = 3000
TRAINING_COLUMNS = [
    "id_loc_image", "id_location", "location_name", "country", "tile", "day", "satellite",
    "observability", "isplume", "s2path", "cloudmaskpath", "ch4path", "plumepath",
]  # fmt: skip


# ---------------------------------------------------------------- shifted texture
def draw_grid_shift_images():
    """One of ten wind regimes per site, in rotation, with the plume of the injection experiment.

    The list has the 373 sites at which enough pixels under the plume are clear.
    """
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    design = design[(design.experiment == "main") & (design.pathway == INJECTION_10M)]
    plumes_of_site = dict(list(design.groupby("site")))
    used_sites = set(pd.read_csv(results("07_released_versions") / "scores.csv.gz").site)
    rows = []
    for number, site in enumerate(pd.read_csv(IMAGE_LISTS / "injection_sites.csv").itertuples()):
        if site.site not in used_sites:
            continue
        plume = plumes_of_site[site.site].iloc[number % REGIMES]
        rows.append(
            {
                "site": site.site,
                "spatial_group": site.spatial_group,
                "new_to_network": site.new_to_network,
                "wind_regime": plume.wind_regime,
                "field": plume.field,
                "offset_row": plume.offset_row,
                "offset_col": plume.offset_col,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- other sites
def draw_plumes(count, random):
    """Wind regimes in rotation, balanced use of their fields, and a random source position."""
    fields = pd.read_csv(IMAGE_LISTS / "plume_fields.csv")
    regimes = sorted(regime for regime in fields.wind_regime.unique() if regime.startswith("L"))
    rounds = count // FIELDS_PER_REGIME + 1
    drawn = {}
    for regime in regimes:
        members = fields.field[fields.wind_regime == regime]
        drawn[regime] = np.concatenate([random.permutation(members) for _ in range(rounds)])
    offsets = OFFSETS[random.integers(len(OFFSETS), size=count)]
    chosen = [regimes[number % REGIMES] for number in range(count)]
    return pd.DataFrame(
        {
            "cluster": chosen,
            "field": [int(drawn[regime][number]) for number, regime in enumerate(chosen)],
            "off_row": offsets[:, 0],
            "off_col": offsets[:, 1],
        }
    )


def used_places(sites):
    """Positions of all sites and overpasses of the other experiments."""
    used = sites_of_earlier_work(ALL_EARLIER_WORK)
    for file in CANDIDATES_OF_EARLIER_SAMPLES:
        used |= set(pd.read_csv(file).archive_site_id)
    overpasses = pd.read_csv(CATALOGED / "overpass_list.csv")
    position = ["lat", "lon"]
    return used, pd.concat([sites.loc[sorted(used), position], overpasses[position]])


def earlier_images(images, date):
    oldest = date - pd.Timedelta(days=MAX_REFERENCE_AGE_DAYS)
    return images[(images.date < date) & (images.date >= oldest)]


def rows_of_image(name, attempt, image, site, new_to_network, references, random):
    """Row of a target image and rows of its references, with the registered column names."""
    target = {
        "scene_code": name,
        "attempt": attempt,
        "id_location": image.id_location,
        "country": site.country,
        "lat": site.lat,
        "lon": site.lon,
        "strictly_new": new_to_network,
        "day": image.day,
        "satellite": image.satellite,
        "sza": image.sza,
        "vza": image.vza,
        "wind_u": image.wind_u,
        "wind_v": image.wind_v,
        "tile": image.tile,
        "s2path": image.s2path,
        "cloudmaskpath": image.cloudmaskpath,
        "turn": random.uniform(0, 2 * np.pi),  # wind direction where the logged wind is too weak
    }
    reference_rows = [
        {
            "scene_code": name,
            "ref": number,
            "tile": reference.tile,
            "lag": (reference.date - image.date).days,
            "satellite": reference.satellite,
            "s2path": reference.s2path,
            "cloudmaskpath": reference.cloudmaskpath,
        }
        for number, reference in enumerate(references.itertuples())
    ]
    return target, reference_rows


def draw_archive_images(index, random):
    """Up to three images at every test site of MARS-S2L far from all places used before."""
    test_images = index[(index.split_name == "test_2023") & index.s2]
    sites = one_row_per_site(index)
    used, places = used_places(sites)
    images = clear_images_without_plume(test_images)
    images = images.assign(date=pd.to_datetime(images.day))
    unused = sorted(set(images.id_location) - used - offshore_sites(index))
    far = distance_km(sites.loc[unused], places) >= MIN_SITE_DISTANCE_KM
    unused = [site for site, is_far in zip(unused, far) if is_far]

    overlapping = pd.Series(groups_without_common_pixels(sites.loc[unused]), unused)
    seen = sites.loc[sorted(sites_seen_by_network(index))]
    km_to_seen = pd.Series(distance_km(sites.loc[unused], seen), unused)

    targets, references, finished_groups = [], [], set()
    for site in random.permutation(unused):
        own_images = images[images.id_location == site]
        with_reference = [
            image
            for image in own_images.itertuples()
            if len(earlier_images(own_images, image.date))
        ]
        if not with_reference or overlapping[site] in finished_groups:
            continue
        finished_groups.add(overlapping[site])
        new_to_network = bool(km_to_seen[site] >= MIN_IMAGE_DISTANCE_KM)
        chosen = random.permutation(len(with_reference))[:IMAGES_PER_SITE]
        for attempt, position in enumerate(chosen):
            image = with_reference[position]
            name = f"G{len(finished_groups):03d}{'abc'[attempt]}"
            earlier = earlier_images(own_images, image.date)
            newest_first = earlier.sort_values("date", ascending=False)
            target, reference_rows = rows_of_image(
                name, attempt, image, sites.loc[site], new_to_network,
                newest_first.head(REFERENCES_PER_IMAGE), random,
            )
            targets.append(target)
            references += reference_rows
    return pd.DataFrame(targets), pd.DataFrame(references)


def draw_other_sites(index, random):
    """Lists of the places of cataloged plumes, of the archive images, and of their references."""
    overpasses = pd.read_csv(CATALOGED / "overpasses.csv")
    overpasses = overpasses[overpasses.excluded.isna()].sort_values("code")
    cataloged = overpasses.drop_duplicates("place").reset_index(drop=True)
    archive, references = draw_archive_images(index, random)
    archive_sites = archive.drop_duplicates("id_location")

    # Spatial groups are formed over both samples, because the shares are averaged over both.
    position = ["lat", "lon"]
    both = pd.concat([cataloged[position], archive_sites[position]], ignore_index=True)
    plumes = draw_plumes(len(both), random)
    plumes.insert(0, "group", spatial_groups(both))
    count = len(cataloged)
    cataloged = pd.concat([cataloged[["code", "place"]], plumes[:count]], axis=1)
    plumes_of_archive = plumes[count:].assign(id_location=archive_sites.id_location.to_numpy())
    return cataloged, archive.merge(plumes_of_archive, on="id_location"), references


# ---------------------------------------------------------------- days without a release
def releases_to_match():
    """Overpasses with a release that were scored with earlier references."""
    scores = pd.read_csv(
        results("02_metered_releases") / "scores_metered_overpasses.csv", low_memory=False
    )
    return scores[
        scores.skipped.isna()
        & (scores.status == RELEASE)
        & (scores.references == "earlier references only")
        & (scores.rule == "best single reference")
        & (scores.threshold_type == "threshold 0.5")
    ]


def days_with_metered_release():
    """(site, date) of every release of any satellite or aircraft in 2024-2025."""
    releases = pd.read_csv(work("02_metered_releases") / "metered_releases.csv")
    dates = pd.to_datetime(releases.time).dt.strftime("%Y-%m-%d")
    return set(zip(releases.location, dates))


def can_receive_plume(overpass, without_release, load):
    """Enough earlier images without a release, and clear pixels around the release point."""
    oldest = overpass.day - pd.Timedelta(days=REFERENCE_WINDOW_DAYS)
    earlier = without_release[
        (without_release.site == overpass.site)
        & (without_release.day < overpass.day)
        & (without_release.day >= oldest)
    ]
    if len(earlier) < EARLIER_IMAGES_NEEDED:
        return False
    _, clear = load(overpass)
    near = near_release_point(overpass)
    return clear.values.squeeze()[near].mean() > MIN_CLEAR_SHARE_NEAR_SOURCE


def remember_answers(can_be_used, without_release, load):
    """The same test for one overpass, but every image is opened only once."""
    answers = {}

    def is_usable(overpass):
        if overpass.overpass not in answers:
            answers[overpass.overpass] = can_be_used(overpass, without_release, load)
        return answers[overpass.overpass]

    return is_usable


def nearest_days_without_release(release, without_release, metered_days, is_usable):
    """The usable images without a release at the same site that are nearest in time."""
    candidates = without_release[without_release.site == release.site].copy()
    candidates["days_between"] = (candidates.day - pd.Timestamp(release.date)).abs()
    chosen = []
    for overpass in candidates.sort_values(["days_between", "date"]).itertuples():
        if len(chosen) == IMAGES_PER_RELEASE:
            break
        without_metered_flow = (overpass.site, str(overpass.date)) not in metered_days
        if overpass.date != release.date and without_metered_flow and is_usable(overpass):
            chosen.append(overpass)
    return chosen


def draw_release_insertions():
    """For every release: images without a release and two plumes of similar wind speed."""
    releases = releases_to_match()
    metered_days = days_with_metered_release()
    fields = pd.read_csv(IMAGE_LISTS / "plume_fields.csv")
    fields = fields[fields.plume_source == "MethaNet LES"]
    regime_speed = fields.groupby("wind_regime").transport_speed_m_s.first()
    random = np.random.default_rng(SEED + 2)
    rows = []
    sources = {"2024-2025": stanford_overpasses, "2021-2022": archive_overpasses}
    for source, load_source in sources.items():
        overpasses, load = load_source()
        overpasses = overpasses.assign(day=pd.to_datetime(overpasses.date))
        without_release = overpasses[
            (overpasses.status == NO_RELEASE) & (overpasses.clear_share >= MIN_CLEAR_SHARE)
        ]
        is_usable = remember_answers(can_receive_plume, without_release, load)
        for release in releases[releases.data_source == source].itertuples():
            speed = float(np.hypot(release.wind_u_m_s, release.wind_v_m_s))
            regime = (regime_speed - speed).abs().idxmin()
            members = fields.field[fields.wind_regime == regime]
            chosen = nearest_days_without_release(release, without_release, metered_days, is_usable)
            for overpass in chosen:
                for field in random.permutation(members)[:FIELDS_PER_IMAGE]:
                    rows.append(
                        {
                            "data_source": source,
                            "site": release.site,
                            "release": release.overpass,
                            "date": release.date,
                            "rate_kg_h": release.rate_kg_h,
                            "wind_u_m_s": release.wind_u_m_s,
                            "wind_v_m_s": release.wind_v_m_s,
                            "wind_speed_m_s": speed,
                            "wind_regime": regime,
                            "regime_transport_speed_m_s": regime_speed[regime],
                            "image_without_release": overpass.overpass,
                            "image_date": overpass.date,
                            "days_between": overpass.days_between.days,
                            "field": int(field),
                        }
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- training experiment
def split_by_plume(images):
    return images[images.isplume], images[~images.isplume]


def draw_training_images(index):
    """All images with a plume and 30 without per site, except on site and day of a test image."""
    test_images = index[index.split_name == "test_2023"]
    test_days = set(zip(test_images.id_location, test_images.day))
    images = index[index.s2 & ~index.location_name.isin(METERED_SITES)]
    images = images[
        (images.split_name == "train_2023") & ~images.id_loc_image.isin(test_images.id_loc_image)
    ]
    images = images[[key not in test_days for key in zip(images.id_location, images.day)]]
    with_plume, without_plume = split_by_plume(images)
    shuffled = without_plume.sample(frac=1, random_state=SEED)
    drawn = shuffled.groupby("id_location").head(NO_PLUME_IMAGES_PER_SITE)
    return pd.concat([with_plume, drawn]).sort_values("id_loc_image")


def draw_clear_images(index, split, without_plume_count):
    """All clear images of a split with a plume, and a random set without."""
    images = index[
        index.s2
        & ~index.location_name.isin(METERED_SITES)
        & (index.split_name == split)
        & (index.observability == "clear")
    ]
    with_plume, without_plume = split_by_plume(images)
    drawn = without_plume.sample(without_plume_count, random_state=SEED)
    return pd.concat([with_plume, drawn]).sort_values("id_loc_image")


def describe_test_sites(test, index):
    """Adds whether the site is new to the network, and its spatial group."""
    sites = one_row_per_site(index)
    test_sites = sites.loc[sorted(set(test.id_location))]
    seen = sites.loc[sorted(sites_seen_by_network(index))]
    is_new = pd.Series(distance_km(test_sites, seen) >= MIN_IMAGE_DISTANCE_KM, test_sites.index)
    group = pd.Series(spatial_groups(test_sites), test_sites.index)
    return test.assign(new_site=test.id_location.map(is_new), group=test.id_location.map(group))


def draw_training_lists(index):
    test = draw_clear_images(index, "test_2023", NO_PLUME_IMAGES_TEST)
    return {
        "train": draw_training_images(index)[TRAINING_COLUMNS],
        "val": draw_clear_images(index, "val_2023", NO_PLUME_IMAGES_VALIDATION)[TRAINING_COLUMNS],
        "test": describe_test_sites(test[TRAINING_COLUMNS], index),
    }


def main():
    for folder in (OTHER_SITES, TRAINING_LISTS):
        folder.mkdir(parents=True, exist_ok=True)
    index = load_image_index()

    draw_grid_shift_images().to_csv(IMAGE_LISTS / "grid_shift_images.csv", index=False)

    cataloged, archive, references = draw_other_sites(index, np.random.default_rng(SEED))
    cataloged.to_csv(OTHER_SITES / "field.csv", index=False)
    archive.to_csv(OTHER_SITES / "archive.csv", index=False)
    references.to_csv(OTHER_SITES / "archive_refs.csv", index=False)

    draw_release_insertions().to_csv(IMAGE_LISTS / "release_insertions.csv", index=False)

    for name, images in draw_training_lists(index).items():
        images.to_csv(TRAINING_LISTS / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
