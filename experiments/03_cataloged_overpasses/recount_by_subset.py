"""Localized responses near cataloged plumes in nine subsets, counted a second time with other
random draws.

Reads the list of overpasses and the MARS-S2L scores in work/03_cataloged_overpasses. They are not
in the repository.
Writes data/results/03_cataloged_overpasses/recount_by_subset.csv (Table S13: response from 2 t/h
upward against the earlier day; the cut at 2 t/h was chosen after the results were known).
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.cataloged import (
    CATALOG_DAY,
    EARLIER_DAY,
    LOCALIZED,
    SINGLE_REFERENCES,
    WITH_10M_INJECTION,
    WITH_HALF_THE_RATE,
    WITH_SENSOR_CONSISTENT,
    load_responses,
)
from insertion_controls.archive.reference_scenes import OVERPASSES, load_scenes, score_file
from insertion_controls.detectors.reference_subsets import SUBSETS_OF_FIVE_REFERENCES
from insertion_controls.paths import results
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    MEAN_OF_SCORES,
    PUBLISHED_INDEX,
    bootstrap_weights,
    mean_over_images_of_sites,
    percentile_interval,
    weighted_means,
)

SEED = 20261225
DRAWS = 10_000
THRESHOLD_OF_MEAN = .368
TRIPLES = np.array([subset for subset in SUBSETS_OF_FIVE_REFERENCES if len(subset) == 3])

# quantity -> (image and rule, image and rule that is subtracted)
BEST, MEAN = BEST_REFERENCE, MEAN_OF_SCORES
QUANTITIES = {
    "catalog day": ((CATALOG_DAY, BEST), None),
    "earlier day": ((EARLIER_DAY, BEST), None),
    "earlier day + sensor-consistent": ((WITH_SENSOR_CONSISTENT, BEST), None),
    "earlier day + 10 m injection": ((WITH_10M_INJECTION, BEST), None),
    "catalog day - earlier day": ((CATALOG_DAY, BEST), (EARLIER_DAY, BEST)),
    "catalog day - (earlier day + sensor-consistent)":
        ((CATALOG_DAY, BEST), (WITH_SENSOR_CONSISTENT, BEST)),
    "catalog day - (earlier day + sensor-consistent, half the rate)":
        ((CATALOG_DAY, BEST), (WITH_HALF_THE_RATE, BEST)),
    "catalog day - (earlier day + 10 m injection)":
        ((CATALOG_DAY, BEST), (WITH_10M_INJECTION, BEST)),
    "(earlier day + 10 m injection) - (earlier day + sensor-consistent)":
        ((WITH_10M_INJECTION, BEST), (WITH_SENSOR_CONSISTENT, BEST)),
    "(earlier day + sensor-consistent) - earlier day":
        ((WITH_SENSOR_CONSISTENT, BEST), (EARLIER_DAY, BEST)),
    "catalog day, mean of five scores - best single reference":
        ((CATALOG_DAY, MEAN), (CATALOG_DAY, BEST)),
    "catalog day - earlier day, mean of five scores":
        ((CATALOG_DAY, MEAN), (EARLIER_DAY, MEAN)),
}


def subsets_of_overpasses(overpasses, earlier_response):
    rate = overpasses.rate_kg_h
    no_earlier_response = earlier_response == 0
    return {
        "all": rate > 0,
        "without rates above 5 t/h": rate < 5000,
        "1-2 t/h": rate < 2000,
        "2 t/h and more": rate >= 2000,
        "2-5 t/h": (rate >= 2000) & (rate < 5000),
        "at most 15 min apart": overpasses.minutes_to_catalog.abs() <= 15,
        "no response on the earlier day": no_earlier_response,
        "plume on one day only": overpasses.days_with_plume <= 1,
        "without rates above 5 t/h, no response on the earlier day":
            (rate < 5000) & no_earlier_response,
    }


def alerts_changed_by_loss(overpasses):
    """Share of the ten choices of three references that change the alert of all five: one column
    for the best single reference at 0.5, two for the mean of the scores at 0.5 and at its
    calibrated threshold.
    """
    rows = []
    for image in overpasses.image:
        stored = np.load(score_file(OVERPASSES, image))
        scores, differences = stored[CATALOG_DAY][SINGLE_REFERENCES, 0], stored["difference"]
        best_of_three = TRIPLES[np.arange(len(TRIPLES)), differences[TRIPLES].argmin(1)]
        best_alert = scores[differences.argmin()] > .5
        row = [np.mean((scores[best_of_three] > .5) != best_alert)]
        for threshold in (.5, THRESHOLD_OF_MEAN):
            mean_of_three = scores[TRIPLES].mean(1)
            row.append(np.mean((mean_of_three > threshold) != (scores.mean() > threshold)))
        rows.append(row)
    return np.array(rows)


def interval_columns(draws):
    interval = percentile_interval(draws)
    return {name: interval[name] for name in ("estimate", "low", "high", "standard_error")}


def main():
    random = np.random.default_rng(SEED)
    # The generator first served the recount in
    # experiments/09_reference_replacement/earlier_averaging_experiments.py. Its draws for 209, 94,
    # 133 and 303 sites are skipped here, so that the stored intervals are obtained again.
    for sites in (209, 94, 133, 303):
        bootstrap_weights(np.arange(sites), DRAWS, random)

    overpasses = load_scenes(OVERPASSES)
    response = load_responses(overpasses)
    localized = {
        (image, rule): response[image][LOCALIZED, rule][:, PUBLISHED_INDEX]
        for image in response for rule in (BEST_REFERENCE, MEAN_OF_SCORES)
    }

    rows = []
    for name, chosen in subsets_of_overpasses(
            overpasses, localized[EARLIER_DAY, BEST_REFERENCE]).items():
        places = overpasses.site[chosen]
        shares = {
            key: mean_over_images_of_sites(values[chosen], places)[:, 0]
            for key, values in localized.items()
        }
        weights = bootstrap_weights(np.arange(places.nunique()), DRAWS, random)
        labels = {"subset": name, "places": places.nunique(), "overpasses": int(chosen.sum())}
        for quantity, (first, second) in QUANTITIES.items():
            values = shares[first] - (shares[second] if second else 0)
            draws = weighted_means(weights, values[:, None])[:, 0]
            rows.append(labels | {"quantity": quantity} | interval_columns(draws))

    changed = mean_over_images_of_sites(alerts_changed_by_loss(overpasses), overpasses.site)
    weights = bootstrap_weights(np.arange(len(changed)), DRAWS, random)
    labels = {"subset": "all", "places": len(changed), "overpasses": len(overpasses)}
    for column, threshold in ((1, .5), (2, THRESHOLD_OF_MEAN)):
        quantity = ("changed alerts after losing two of five references, "
                    f"mean of five scores at {threshold:g} - best single reference")
        draws = weighted_means(weights, (changed[:, column] - changed[:, 0])[:, None])[:, 0]
        rows.append(labels | {"quantity": quantity} | interval_columns(draws))
    pd.DataFrame(rows).round(5).to_csv(
        results("03_cataloged_overpasses") / "recount_by_subset.csv", index=False)


if __name__ == "__main__":
    main()
