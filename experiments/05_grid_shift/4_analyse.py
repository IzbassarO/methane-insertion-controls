"""Shares, differences and the registered reading for the shift of the 20 m grid.

Reads data/results/05_grid_shift/scores.csv.gz and the registered numbers of the spatial groups.
Writes shares.csv, differences.csv and registered_reading.json in data/results/05_grid_shift/.
Gives Table S15 and Figure 5a. No network is run.
"""

import json

import pandas as pd

from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    PUBLISHED_NETWORK,
    SENSOR_CONSISTENT,
    SHIFTED_TEXTURE,
)
from insertion_controls.paths import results
from insertion_controls.stats import registered_rules as rules
from insertion_controls.stats.finite import finite
from insertion_controls.stats.spatial_groups import registered_group_numbers

FOLDER = results("05_grid_shift")

SHIFTED_AMPLIFIED = f"{SHIFTED_TEXTURE}, amplified"
COMPATIBLE_AMPLIFIED = f"{COMPATIBLE_TEXTURE}, amplified"
DIFFERENCES = [
    (SHIFTED_TEXTURE, COMPATIBLE_TEXTURE),
    (SHIFTED_AMPLIFIED, COMPATIBLE_AMPLIFIED),
    (COMPATIBLE_AMPLIFIED, NOTHING_ADDED),
    (INCOMPATIBLE_TEXTURE, SHIFTED_AMPLIFIED),
    ("texture outside both grids", COMPATIBLE_TEXTURE),
    (INCOMPATIBLE_TEXTURE, COMPATIBLE_TEXTURE),
    (f"{SENSOR_CONSISTENT}, shifted 20 m grid", SENSOR_CONSISTENT),
    (INJECTION_10M, SENSOR_CONSISTENT),
]


def read_decisions():
    scores = pd.read_csv(FOLDER / "scores.csv.gz")
    finite(scores, "scores")
    scores["spatial_group"] = registered_group_numbers(scores.spatial_group)
    return rules.add_decisions(scores)


def localized_differences(decisions):
    """{(network, first, second): estimate, interval, margin and p of the difference of localized
    detections}.
    """
    table, weights = rules.decisions_by_image(decisions, "localized")
    differences = {}
    for network in decisions.network.unique():
        for first, second in DIFFERENCES:
            change = table[network, first] - table[network, second]
            differences[network, first, second] = rules.summary_row(
                rules.weighted_mean(weights, change)
            )
    return differences


def write_differences(differences):
    rows = []
    for (network, first, second), row in differences.items():
        limits = {name: row[name] for name in ("estimate", "low", "high")}
        rows.append({"network": network, "difference": f"{first} - {second}"} | limits)
    pd.DataFrame(rows).round(6).to_csv(FOLDER / "differences.csv", index=False)


def registered_reading(differences, decisions):
    """Reading of the published network by the two rules that were fixed before scoring."""

    def difference(first, second):
        return differences[PUBLISHED_NETWORK, first, second]

    first_rule = rules.grid_shift_reading(difference(SHIFTED_TEXTURE, COMPATIBLE_TEXTURE))
    pair = rules.amplified_pair_reading(
        difference(SHIFTED_AMPLIFIED, COMPATIBLE_AMPLIFIED),
        difference(COMPATIBLE_AMPLIFIED, NOTHING_ADDED),
        difference(INCOMPATIBLE_TEXTURE, SHIFTED_AMPLIFIED),
    )
    is_control = (decisions.network == PUBLISHED_NETWORK) & (
        decisions.condition == COMPATIBLE_AMPLIFIED
    )
    return {
        "first_rule": first_rule,
        "pair": pair,
        "conclusion": rules.combined_grid_reading(first_rule, pair),
        # Near 100% the control could not show a difference to the shifted texture.
        "control_above_80": bool(decisions[is_control].localized.mean() > 0.8),
    }


def main():
    decisions = read_decisions()
    rules.table_of_shares(decisions).round(6).to_csv(FOLDER / "shares.csv", index=False)
    differences = localized_differences(decisions)
    write_differences(differences)
    reading = registered_reading(differences, decisions)
    (FOLDER / "registered_reading.json").write_text(json.dumps(reading, indent=1))
    print(json.dumps(reading, indent=1))


if __name__ == "__main__":
    main()
