"""Scores of the ten conditions of the shifted 20 m grid with the four released networks.

Reads the prepared images and plume fields in work/01_injection_pathways/ and the scores of
data/results/07_released_versions/, which contain five of the ten conditions. Writes
data/results/05_grid_shift/scores.csv.gz, the source of Table S15 and Figure 5a (see 4_analyse.py).
The new conditions are scored only if at least 99% of the earlier decisions come back.
"""

import pandas as pd

from insertion_controls.detectors.released_versions import NETWORKS, load_released_networks
from insertion_controls.detectors.scoring_jobs import (
    HELPER_PROCESSES,
    score_conditions,
    texture_images,
)
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
    SHIFTED_TEXTURE,
)
from insertion_controls.paths import results
from insertion_controls.projection.textures import (
    AMPLIFIED_COMPATIBLE_TEXTURE,
    AMPLIFIED_SHIFTED_TEXTURE,
    PLUME_ON_SHIFTED_GRID,
    TEXTURE_OUTSIDE_BOTH_GRIDS,
    amplify_pair,
)
from insertion_controls.stats.finite import finite, worker_pool
from insertion_controls.stats.registered_rules import add_decisions

SCORED_EARLIER = [
    NOTHING_ADDED,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    SENSOR_CONSISTENT,
    INJECTION_10M,
]
NEW = [
    SHIFTED_TEXTURE,
    TEXTURE_OUTSIDE_BOTH_GRIDS,
    AMPLIFIED_SHIFTED_TEXTURE,
    AMPLIFIED_COMPATIBLE_TEXTURE,
    PLUME_ON_SHIFTED_GRID,
]
MIN_SHARE_OF_EQUAL_DECISIONS = 0.99


def score(conditions, run_network, pool):
    rows = []
    for image in texture_images():
        amplified, _ = amplify_pair(image.textures, image.target)
        changes = image.plumes | image.textures | amplified
        head = {
            "site": image.site.site,
            "spatial_group": image.site.spatial_group,
            "wind_regime": image.design.wind_regime,
        }
        chosen = {name: changes[name] for name in conditions}
        rows += score_conditions(run_network, NETWORKS, pool, head, chosen, image)
    return finite(pd.DataFrame(rows), "scores")


def check_earlier_decisions(scores):
    """Compare with the decisions stored for the released versions, in every network and condition.
    """
    earlier = pd.read_csv(results("07_released_versions") / "scores.csv.gz")
    earlier = earlier.rename(columns={"image": "condition"})
    keys = ["site", "network", "condition"]
    both = add_decisions(scores).merge(
        add_decisions(earlier), on=keys, suffixes=("", "_earlier"), validate="one_to_one"
    )
    if len(both) != len(scores):
        raise ValueError("an image has no earlier score")
    for measure in ("localized", "alert"):
        both[f"same_{measure}"] = both[measure] == both[f"{measure}_earlier"]
    agreement = both.groupby(["network", "condition"])[["same_localized", "same_alert"]].mean()
    print(agreement)
    if agreement.min().min() < MIN_SHARE_OF_EQUAL_DECISIONS:
        raise ValueError("the earlier decisions did not come back")


def main():
    run_network = load_released_networks()
    with worker_pool(HELPER_PROCESSES) as pool:
        again = score(SCORED_EARLIER, run_network, pool)
        check_earlier_decisions(again)
        new = score(NEW, run_network, pool)
    # The column tells which conditions had been scored once before the registration.
    scores = pd.concat(
        [
            again.assign(scored="before registration"),
            new.assign(scored="after registration"),
        ]
    )
    file = results("05_grid_shift") / "scores.csv.gz"
    scores.to_csv(file, index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
