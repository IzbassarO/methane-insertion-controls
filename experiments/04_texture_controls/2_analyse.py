"""Texture controls, step 2: shares of localized images and differences between them.

Reads   decisions.csv (step 1) and the decisions of experiment 01 for the same sites and regimes
Writes  shares_and_differences.csv and shares.csv in data/results/04_texture_controls
Gives   Figure 4c-d, Table S9 and the numbers of Section
        "The Network Responds to Insertion Texture without Methane".
"""
import numpy as np
import pandas as pd

from insertion_controls.names import (
    AVERAGING_20M,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
    compatible_part_label,
    incompatible_part_label,
)
from insertion_controls.paths import results
from insertion_controls.stats.crossed_bootstrap import (
    bootstrap_means,
    interval,
    load_scores,
    load_sites,
    share_with_interval,
)

RESULTS = results("04_texture_controls")

INJECTION_ON_GRID = compatible_part_label(INJECTION_10M)
RESPONSE_ON_GRID = compatible_part_label(RESPONSE_10M)
RESIDUE = incompatible_part_label(INJECTION_10M)
CONSISTENT_WITH_RESIDUE = f"{SENSOR_CONSISTENT} + {RESIDUE}"

IMAGES = [
    INJECTION_10M,
    AVERAGING_20M,
    CONSISTENT_WITH_RESIDUE,
    SENSOR_CONSISTENT,
    RESPONSE_10M,
    INJECTION_ON_GRID,
    RESPONSE_ON_GRID,
    NOTHING_ADDED,
    INCOMPATIBLE_TEXTURE,
    COMPATIBLE_TEXTURE,
    RESIDUE,
]
DIFFERENCES = [
    (INJECTION_10M, SENSOR_CONSISTENT),
    (INJECTION_ON_GRID, SENSOR_CONSISTENT),
    (INJECTION_10M, INJECTION_ON_GRID),
    (RESPONSE_10M, SENSOR_CONSISTENT),
    (RESPONSE_ON_GRID, SENSOR_CONSISTENT),
    (RESPONSE_10M, RESPONSE_ON_GRID),
    (RESPONSE_10M, AVERAGING_20M),
    (RESPONSE_ON_GRID, AVERAGING_20M),
    (INJECTION_ON_GRID, RESPONSE_ON_GRID),
    (CONSISTENT_WITH_RESIDUE, SENSOR_CONSISTENT),
    (INCOMPATIBLE_TEXTURE, NOTHING_ADDED),
    (COMPATIBLE_TEXTURE, NOTHING_ADDED),
    (RESIDUE, NOTHING_ADDED),
]


def load_decisions():
    """Decisions of step 1 and those of experiment 01 for the same sites and wind regimes."""
    columns = ["site", "wind_regime", "image", "alert", "localized"]
    new = pd.read_csv(RESULTS / "decisions.csv")[columns]
    scored_before = load_scores()
    plumes = scored_before[scored_before["experiment"] == "main"]
    plumes = plumes.assign(image=plumes["pathway"])[columns]
    unchanged = scored_before[scored_before["experiment"] == "nothing added"]
    unchanged = unchanged.assign(image=NOTHING_ADDED)[columns]
    same_cells = new[["site", "wind_regime"]].drop_duplicates()
    return pd.concat([new, plumes.merge(same_cells), unchanged.merge(same_cells)])


def tables_of_images(decisions, measure, sites):
    """Image -> table sites x wind regimes; NaN where the image was not made."""
    tables = {}
    for name in IMAGES:
        chosen = decisions[decisions["image"] == name]
        table = chosen.pivot_table(
            index="site", columns="wind_regime", values=measure, aggfunc="mean"
        )
        tables[name] = table.astype(float).reindex(sites)
    return tables


def shares_and_differences(decisions, groups):
    rows = []
    for measure in ("localized", "alert"):
        tables = tables_of_images(decisions, measure, groups.index)
        for name, table in tables.items():
            rows.append({
                "measure": measure,
                "image": name,
                "kind": "share",
                "images": int(table.notna().sum().sum()),
                "estimate": np.nanmean(table),
            })
        for first, second in DIFFERENCES:
            difference = tables[first] - tables[second]
            means = bootstrap_means([difference.to_numpy()], groups)[0]
            rows.append({
                "measure": measure,
                "image": f"{first} - {second}",
                "kind": "difference",
                "images": int(difference.notna().sum().sum()),
                **interval(means, difference.shape[1]),
            })
    return pd.DataFrame(rows)


def share_table(decisions, groups):
    """Shares of localized images with intervals, as drawn in Figure 4c."""
    rows = []
    for name, table in tables_of_images(decisions, "localized", groups.index).items():
        table = table.dropna(how="all")
        images = int(table.notna().sum().sum())
        rows.append({
            "subset": f"{images} images",
            "image": name,
            **share_with_interval(table, groups[table.index]),
            "localized_images": int(table.sum().sum()),
            "images": images,
        })
    return pd.DataFrame(rows)


def main():
    decisions = load_decisions()
    group_of_site = load_sites().set_index("site")["spatial_group"]
    groups = group_of_site[decisions["site"].drop_duplicates()]
    table = shares_and_differences(decisions, groups)
    table.round(5).to_csv(RESULTS / "shares_and_differences.csv", index=False)
    shares = share_table(decisions, groups)
    shares.round(6).to_csv(RESULTS / "shares.csv", index=False)
    print(shares.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
