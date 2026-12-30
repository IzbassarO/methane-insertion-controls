"""Repeats the scoring at the 153 cataloged places with the wind speed of the catalog.

In 2_prepare_and_score.py the networks get the wind direction of the catalog and the speed of the
inserted plume. The registered text can also be read as direction and speed of the catalog (Section
S9.7). This version was calculated after the main scores were known. Reads and writes scores in
work/06_other_sites/ (withheld, see WITHHELD.md). Writes hypotheses_catalog_wind.csv and
shares_catalog_wind.csv in data/results/06_other_sites/.
"""

import numpy as np
import pandas as pd

from insertion_controls.archive import other_sites
from insertion_controls.archive.cataloged import wind_vector
from insertion_controls.archive.other_sites import CATALOGED, FOLDER, shares_by_places
from insertion_controls.detectors.released_versions import NETWORKS, load_released_networks
from insertion_controls.detectors.scoring_jobs import HELPER_PROCESSES, score_other_site
from insertion_controls.paths import results
from insertion_controls.stats import registered_rules as rules
from insertion_controls.stats.finite import finite, worker_pool

# The seed of 2_prepare_and_score.py. Cataloged places come first there and keep their patterns.
SEED = 20261230


def score_with_catalog_wind():
    images = other_sites.read_list("field").assign(sample=CATALOGED, new_to_network=False)
    overpasses = other_sites.read_cataloged_places()
    random = np.random.default_rng(SEED)
    run_network = load_released_networks()
    rows = []
    with worker_pool(HELPER_PROCESSES) as pool:
        for row in images.itertuples():
            overpass = overpasses.loc[row.site]
            image = other_sites.load_cataloged_image(row.site, overpass)
            wind = wind_vector(overpass)
            rows += score_other_site(run_network, NETWORKS, pool, row, image, random, wind)
    return finite(pd.DataFrame(rows), "scores")


def check_networks_without_wind(scores, first_scores):
    """CH4Net gets no wind, so its scores must not change."""
    keys = ["site", "network", "condition"]
    both = scores.merge(first_scores, on=keys, suffixes=("", "_first"), validate="one_to_one")
    both = both[both.network.str.startswith("CH4Net")]
    same_score = both.score == both.score_first
    same_share = both.share_in_mask == both.share_in_mask_first
    if both.empty or not (same_score & same_share).all():
        raise ValueError("scores of a network without wind input have changed")


def analyse(scores, first_scores):
    check_networks_without_wind(scores, first_scores)
    archive_scores = first_scores[first_scores["sample"] != CATALOGED]
    combined = pd.concat([scores, archive_scores], ignore_index=True)
    decisions = other_sites.with_decisions(combined)
    parts = {"all": decisions, CATALOGED: decisions[decisions["sample"] == CATALOGED]}
    folder = results("06_other_sites")
    hypotheses = rules.other_sites_hypotheses(decisions)
    hypotheses.to_csv(folder / "hypotheses_catalog_wind.csv", index=False)
    shares_by_places(parts).round(6).to_csv(folder / "shares_catalog_wind.csv", index=False)


def main():
    scores = score_with_catalog_wind()
    scores.to_csv(FOLDER / "scores_catalog_wind.csv", index=False)
    analyse(scores, pd.read_csv(FOLDER / "scores.csv"))


if __name__ == "__main__":
    main()
