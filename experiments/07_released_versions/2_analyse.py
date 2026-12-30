"""Shares and differences for the four released networks, trained with and without simulated plumes.

Reads data/results/07_released_versions/scores.csv.gz and the registered numbers of the spatial
groups. Writes shares_and_differences.csv in the same folder. Gives Table S10 and Figure 6. No
network is run.
"""

import numpy as np
import pandas as pd

from insertion_controls.names import (
    CH4NET_WITH_SIMULATION,
    CH4NET_WITHOUT_SIMULATION,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    MARS_S2L_WITHOUT_SIMULATION,
    PUBLISHED_NETWORK,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results
from insertion_controls.stats.registered_rules import add_decisions
from insertion_controls.stats.spatial_groups import registered_group_numbers

FOLDER = results("07_released_versions")
SEED = 91226
DRAWS = 20_000
IMAGE_DIFFERENCES = [
    (INJECTION_10M, SENSOR_CONSISTENT),
    (INCOMPATIBLE_TEXTURE, COMPATIBLE_TEXTURE),
    (INCOMPATIBLE_TEXTURE, f"{INCOMPATIBLE_TEXTURE} in a disk"),
]
# Trained with simulated plumes, and the version of the same network trained without them.
NETWORK_PAIRS = [
    (PUBLISHED_NETWORK, MARS_S2L_WITHOUT_SIMULATION),
    (CH4NET_WITH_SIMULATION, CH4NET_WITHOUT_SIMULATION),
]


def interval(values, groups, random):
    """95% limits of the mean when whole spatial groups are drawn with replacement."""
    per_group = values.groupby(groups).agg(["sum", "count"]).to_numpy()
    drawn = random.integers(0, len(per_group), (DRAWS, len(per_group)))
    means = per_group[drawn, 0].sum(1) / per_group[drawn, 1].sum(1)
    return np.quantile(means, [0.025, 0.975])


def analyse_measure(decisions, measure, groups, random):
    """Shares, differences between images and differences between networks.

    One generator serves all rows.
    """
    table = decisions.pivot(index="site", columns=["network", "image"], values=measure).astype(
        float
    )
    images = list(decisions.image.unique())
    rows = []

    def add(network, image, kind, values, count=np.nan):
        low, high = interval(values, groups, random)
        rows.append(
            {
                "measure": measure,
                "network": network,
                "image": image,
                "kind": kind,
                "sites": len(values),
                "count": count,
                "estimate": values.mean(),
                "low": low,
                "high": high,
            }
        )

    for network in decisions.network.unique():
        for image in images:
            values = table[network, image]
            add(network, image, "share", values, count=int(values.sum()))
        for first, second in IMAGE_DIFFERENCES:
            difference = table[network, first] - table[network, second]
            add(network, f"{first} - {second}", "difference", difference)
    for with_simulation, without_simulation in NETWORK_PAIRS:
        for image in images:
            difference = table[with_simulation, image] - table[without_simulation, image]
            add(f"{with_simulation} - {without_simulation}", image, "difference", difference)
    return rows


def main():
    scores = pd.read_csv(FOLDER / "scores.csv.gz")
    scores["spatial_group"] = registered_group_numbers(scores.spatial_group)
    decisions = add_decisions(scores)
    groups = decisions.drop_duplicates("site").set_index("site").spatial_group
    random = np.random.default_rng(SEED)
    rows = []
    for measure in ("localized", "alert"):
        rows += analyse_measure(decisions, measure, groups, random)
    pd.DataFrame(rows).round(5).to_csv(FOLDER / "shares_and_differences.csv", index=False)


if __name__ == "__main__":
    main()
