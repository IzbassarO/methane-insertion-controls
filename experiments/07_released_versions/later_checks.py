"""Checks of the released networks that were calculated after their scores were known.

Reads the stored scores of experiments 01, 04 and 07. Writes later_checks.csv in
data/results/07_released_versions/. Supports the text of Sections S8.1, S8.4 and S9.3. No network is
run.

The last nine rows (other sites farther than 50 km from the first 373 sites) need the coordinates
and scores of experiments/06_other_sites, which are withheld. Without them these rows are copied
from the stored table and a message says so.
"""

import numpy as np
import pandas as pd

from insertion_controls.archive import other_sites
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    MARS_S2L_WITHOUT_SIMULATION,
    NOTHING_ADDED,
    PUBLISHED_NETWORK,
    SENSOR_CONSISTENT,
    incompatible_part_label,
)
from insertion_controls.paths import ARCHIVE, IMAGE_LISTS, results
from insertion_controls.stats.registered_rules import MIN_SHARE_IN_MASK, add_decisions
from insertion_controls.stats.spatial_groups import registered_group_numbers

STORED_TABLE = results("07_released_versions") / "later_checks.csv"
COLUMNS = ["quantity", "network", "image", "value", "low", "high"]
SEED = 20261228
ROC_DRAWS = 4000
CONTRAST_DRAWS = 20_000
ALERTS = 24  # alerts in the 373 unchanged images at which all networks are compared
EARTH_RADIUS_KM = 6371
FAR_KM = 50
FILES_FOR_FAR_SITES = [
    other_sites.FOLDER / "scores.csv",
    other_sites.FOLDER / "archive.csv",
    ARCHIVE / "validated_images_all.csv",
]
# Short names of the conditions in the last rows of the table.
LABELS = {
    INJECTION_10M: "10 m injection",
    COMPATIBLE_TEXTURE: "compatible",
    INCOMPATIBLE_TEXTURE: "incompatible",
    NOTHING_ADDED: "nothing",
    SENSOR_CONSISTENT: "sensor-consistent",
}


def table_row(quantity, network, image, value, limits=(np.nan, np.nan)):
    return dict(zip(COLUMNS, (quantity, network, image, value, *limits)))


def members_of_groups(groups):
    """Positions of the members of each group, in the order of the group numbers."""
    return [np.flatnonzero(groups == group) for group in np.unique(groups)]


# Area under the ROC curve


def times_each_image_is_drawn(groups):
    """Bootstrap draws of whole spatial groups: draw x image."""
    members = members_of_groups(groups)
    random = np.random.default_rng(SEED)
    counts = []
    for _ in range(ROC_DRAWS):
        drawn = random.integers(0, len(members), len(members))
        images = np.concatenate([members[group] for group in drawn])
        counts.append(np.bincount(images, minlength=len(groups)))
    return np.array(counts)


def area_under_roc(changed, unchanged, counts):
    """Chance that a changed image scores higher than an unchanged one, with its 95% limits."""
    higher = (changed[:, None] > unchanged) + 0.5 * (changed[:, None] == unchanged)
    sums = np.einsum("bi,ij,bj->b", counts, higher, counts, optimize=True)
    return higher.mean(), np.quantile(sums / counts.sum(1) ** 2, [0.025, 0.975])


def roc_rows(scores, groups):
    """scores: image x (network, condition)."""
    counts = times_each_image_is_drawn(groups)
    rows = []
    for network in (PUBLISHED_NETWORK, MARS_S2L_WITHOUT_SIMULATION):
        unchanged = scores[network, NOTHING_ADDED].to_numpy()
        for image in (INCOMPATIBLE_TEXTURE, COMPATIBLE_TEXTURE, SENSOR_CONSISTENT):
            changed = scores[network, image].to_numpy()
            area, limits = area_under_roc(changed, unchanged, counts)
            quantity = "area under the ROC curve against unchanged images"
            rows.append(table_row(quantity, network, image, area, limits))
    return rows


# Decisions at an equal number of alerts


def equal_alert_rows(scores, shares):
    """scores and shares (of the strongest region in the plume mask): image x (network, condition).
    """
    rows = []
    for network in scores.columns.unique("network"):
        unchanged = np.sort(scores[network, NOTHING_ADDED])[::-1]
        threshold = unchanged[ALERTS]
        quantity = f"threshold that gives {ALERTS} alerts in {len(unchanged)} unchanged images"
        rows.append(table_row(quantity, network, NOTHING_ADDED, threshold))
        for image in (SENSOR_CONSISTENT, INJECTION_10M, INCOMPATIBLE_TEXTURE):
            in_mask = shares[network, image] >= MIN_SHARE_IN_MASK
            localized = (scores[network, image] > threshold) & in_mask
            rows.append(table_row("localized at this threshold", network, image, localized.mean()))
    rows.append(table_row("share of alerts", "all", NOTHING_ADDED, ALERTS / len(scores)))
    return rows


# Agreement with the injection experiment


def agreement_rows(scores):
    """The injection experiment averaged the maps of five references; here one reference is used."""
    first = pd.read_csv(results("04_texture_controls") / "decisions.csv")
    first = first.set_index(["site", "image"]).localized
    now = add_decisions(scores[scores.network == PUBLISHED_NETWORK])
    now = now.set_index(["site", "image"]).localized
    quantity = "same localized decision as in the first experiment, images of 373"
    rows = []
    for image in (incompatible_part_label(INJECTION_10M), INCOMPATIBLE_TEXTURE, COMPATIBLE_TEXTURE):
        one_reference = now.xs(image, level="image")
        five_references = first.xs(image, level="image")[one_reference.index]
        same = (one_reference == five_references).sum()
        rows.append(table_row(quantity, PUBLISHED_NETWORK, image, same))
    return rows


def fixed_regimes_row():
    """Main contrast when only the sites are drawn and the ten wind regimes are fixed."""
    runs = pd.read_csv(results("01_injection_pathways") / "scores.csv.gz", low_memory=False)
    pathways = [INJECTION_10M, SENSOR_CONSISTENT]
    runs = runs[(runs.experiment == "main") & runs.pathway.isin(pathways)]
    table = runs.pivot_table(index=["site", "wind_regime"], columns="pathway", values="localized")
    table = table.dropna()
    change = (table[INJECTION_10M] - table[SENSOR_CONSISTENT]).unstack("wind_regime")
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv").set_index("site")
    groups = registered_group_numbers(sites.spatial_group[change.index])
    members = members_of_groups(groups.to_numpy())
    counts = np.array([change.iloc[rows].notna().sum().to_numpy() for rows in members])
    sums = np.array([change.iloc[rows].sum().to_numpy() for rows in members])
    shape = (CONTRAST_DRAWS, len(members))
    drawn = np.random.default_rng(SEED).integers(0, len(members), shape)
    means = (sums[drawn].sum(1) / counts[drawn].sum(1)).mean(1)
    return table_row(
        "primary contrast, sites resampled, regimes fixed",
        PUBLISHED_NETWORK,
        f"{INJECTION_10M} - {SENSOR_CONSISTENT}",
        (sums.sum(0) / counts.sum(0)).mean(),
        np.quantile(means, [0.025, 0.975]),
    )


# Other sites far from the first 373


def positions_km(places):
    """Points on the globe from the columns lat and lon."""
    lat, lon = np.radians(places.lat.astype(float)), np.radians(places.lon.astype(float))
    directions = (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    return EARTH_RADIUS_KM * np.column_stack(directions)


def distance_to_nearest(places, others):
    steps = positions_km(places)[:, None] - positions_km(others)[None]
    return np.sqrt((steps**2).sum(2)).min(1)


def coordinates_of_first_sites():
    sites = pd.read_csv(IMAGE_LISTS / "grid_shift_images.csv").site
    archive_site = (
        pd.read_csv(IMAGE_LISTS / "injection_sites.csv").set_index("site").archive_site_id
    )
    index = pd.read_csv(ARCHIVE / "validated_images_all.csv", low_memory=False)
    index = index.drop_duplicates("id_location").set_index("id_location")
    return index.loc[archive_site[sites], ["lat", "lon"]]


def far_site_rows():
    scores = pd.read_csv(other_sites.FOLDER / "scores.csv")
    decisions = add_decisions(scores[scores.network == PUBLISHED_NETWORK])
    localized = decisions.pivot(index="site", columns="condition", values="localized").astype(float)
    cataloged = other_sites.read_cataloged_places()[["lat", "lon"]]
    archive = other_sites.read_list("archive").set_index("site")[["lat", "lon"]]
    places = pd.concat([cataloged, archive]).loc[localized.index]
    is_far = distance_to_nearest(places, coordinates_of_first_sites()) >= FAR_KM
    far = localized[is_far]
    texture = far[INCOMPATIBLE_TEXTURE] - far[COMPATIBLE_TEXTURE]
    plume = far[INJECTION_10M] - far[SENSOR_CONSISTENT]
    values = {
        f"other sites farther than {FAR_KM} km: number": is_far.sum(),
        f"other sites within {FAR_KM} km: number": (~is_far).sum(),
        f"farther than {FAR_KM} km: H1": texture.mean(),
        f"farther than {FAR_KM} km: H2": plume.mean(),
    }
    for condition, label in LABELS.items():
        values[f"farther than {FAR_KM} km: {label}"] = far[condition].mean()
    return [table_row(name, PUBLISHED_NETWORK, "localized", v) for name, v in values.items()]


def stored_far_site_rows():
    stored = pd.read_csv(STORED_TABLE)[COLUMNS]
    return stored[stored.quantity.str.contains(f"{FAR_KM} km")].to_dict("records")


def main():
    scores = pd.read_csv(results("07_released_versions") / "scores.csv.gz")
    columns = ["network", "image"]
    score_table = scores.pivot(index="site", columns=columns, values="score")
    share_table = scores.pivot(index="site", columns=columns, values="share_in_mask")
    group_of_site = scores.drop_duplicates("site").set_index("site").spatial_group
    groups = registered_group_numbers(group_of_site[score_table.index]).to_numpy()

    rows = roc_rows(score_table, groups)
    rows += equal_alert_rows(score_table, share_table)
    rows += agreement_rows(scores)
    rows.append(fixed_regimes_row())
    withheld = not all(path.exists() for path in FILES_FOR_FAR_SITES)
    rows += stored_far_site_rows() if withheld else far_site_rows()
    checks = pd.DataFrame(rows)
    if withheld:
        print("The rows on sites farther than 50 km are copied: their coordinates are withheld.")
    checks.to_csv(STORED_TABLE, index=False)


if __name__ == "__main__":
    main()
