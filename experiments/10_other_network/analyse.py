"""Shares and differences for a network from another group, and a check that it is informative.

Reads data/results/10_other_network/scores.csv and the registered numbers of the spatial groups.
Writes shares.csv and differences.csv in data/results/10_other_network/.
Supports the text of Section S9.6 of the Supporting Information. No network is run.
"""

import pandas as pd

from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results
from insertion_controls.stats import registered_rules as rules
from insertion_controls.stats.finite import finite
from insertion_controls.stats.spatial_groups import registered_group_numbers

FOLDER = results("10_other_network")
STRONG_PLUME = f"{INJECTION_10M}, 20 t/h"
MIN_RESPONSE_TO_STRONG_PLUME = 0.10
DIFFERENCES = [
    (STRONG_PLUME, NOTHING_ADDED),
    (INCOMPATIBLE_TEXTURE, COMPATIBLE_TEXTURE),
    (INCOMPATIBLE_TEXTURE, NOTHING_ADDED),
    (COMPATIBLE_TEXTURE, NOTHING_ADDED),
    (INJECTION_10M, SENSOR_CONSISTENT),
    (INJECTION_10M, NOTHING_ADDED),
]


def table_of_differences(decisions):
    network = decisions.network.iloc[0]
    rows = []
    for measure in ("localized", "alert"):
        table, weights = rules.decisions_by_image(decisions, measure)
        for first, second in DIFFERENCES:
            change = table[network, first] - table[network, second]
            row = {"measure": measure, "difference": f"{first} - {second}"}
            rows.append(row | rules.interval_of_mean(weights, change))
    return pd.DataFrame(rows)


def main():
    scores = pd.read_csv(FOLDER / "scores.csv")
    finite(scores, "scores")
    scores["spatial_group"] = registered_group_numbers(scores.spatial_group)
    decisions = rules.add_decisions(scores)

    shares = rules.table_of_shares(decisions).drop(columns=["network", "groups"])
    shares.round(6).to_csv(FOLDER / "shares.csv", index=False)
    differences = table_of_differences(decisions)
    differences.round(6).to_csv(FOLDER / "differences.csv", index=False)

    # The network was trained on plumes of 10-50 t/h, so it should at least find one of 20 t/h.
    response = differences.estimate[0]
    verdict = (
        "passed"
        if response > MIN_RESPONSE_TO_STRONG_PLUME
        else "failed: the experiment is uninformative"
    )
    print(
        f"Check with plumes of 20 t/h: {100 * response:.1f} points above nothing added, {verdict}"
    )


if __name__ == "__main__":
    main()
