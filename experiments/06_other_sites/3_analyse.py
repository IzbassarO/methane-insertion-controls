"""Hypotheses H1-H3, shares and differences at the 302 other sites.

Reads work/06_other_sites/scores.csv from 2_prepare_and_score.py. Writes hypotheses.csv, shares.csv
and differences.csv in data/results/06_other_sites/. Gives Table S16, Figure 5b and H1-H3 of Table
S14.

This program cannot run from the public tables. Intervals and p values need the spatial group of
every site, and the groups are withheld so that places of the Carbon Mapper catalog cannot be
located from them. The public table decisions.csv.gz holds the same decisions, with new site names
in random order and without groups or the type of place. recompute_shares.py checks what this table
allows.
"""

import pandas as pd

from insertion_controls.archive.other_sites import (
    ARCHIVE_SITES,
    CATALOGED,
    FOLDER,
    shares_by_places,
    with_decisions,
)
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results
from insertion_controls.stats import registered_rules as rules

DIFFERENCES = [
    (INCOMPATIBLE_TEXTURE, COMPATIBLE_TEXTURE),
    (INJECTION_10M, SENSOR_CONSISTENT),
    (INCOMPATIBLE_TEXTURE, NOTHING_ADDED),
]


def read_scores():
    path = FOLDER / "scores.csv"
    if not path.exists():
        raise SystemExit(f"{path} is withheld (see WITHHELD.md). Use recompute_shares.py instead.")
    return pd.read_csv(path)


def parts_of_the_sample(decisions):
    at_archive_sites = decisions["sample"] == ARCHIVE_SITES
    return {
        "all": decisions,
        CATALOGED: decisions[decisions["sample"] == CATALOGED],
        ARCHIVE_SITES: decisions[at_archive_sites],
        "archive sites new to the network": decisions[at_archive_sites & decisions.new_to_network],
    }


def localized_differences(places, decisions):
    table, weights = rules.decisions_by_image(decisions, "localized")
    rows = []
    for network in decisions.network.unique():
        for first, second in DIFFERENCES:
            change = table[network, first] - table[network, second]
            row = {"places": places, "images": len(table), "network": network}
            row["difference"] = f"{first} - {second}"
            rows.append(row | rules.interval_of_mean(weights, change))
    return rows


def main():
    folder = results("06_other_sites")
    decisions = with_decisions(read_scores())
    hypotheses = rules.other_sites_hypotheses(decisions)
    hypotheses.to_csv(folder / "hypotheses.csv", index=False)
    parts = parts_of_the_sample(decisions)
    shares_by_places(parts).round(6).to_csv(folder / "shares.csv", index=False)
    differences = []
    for places, rows in parts.items():
        differences += localized_differences(places, rows)
    pd.DataFrame(differences).round(6).to_csv(folder / "differences.csv", index=False)
    print(hypotheses.to_string(index=False))


if __name__ == "__main__":
    main()
