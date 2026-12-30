"""Shares of localized responses near cataloged plumes, in all 173 overpasses and in 17 subsets, and
the two prespecified hypotheses.

Reads work/03_cataloged_overpasses (overpasses.csv with rows of the Carbon Mapper catalog, and the
scores of 2_score.py) and the scores of the calibration sites in work/09_reference_replacement. None
of them is in the repository, so this script cannot be run without them.
Writes data/results/03_cataloged_overpasses/response_shares.csv (text of Section S8.8, earlier days
in Table S12) and hypotheses.csv (rows "cataloged plumes" of Table S6; the row on averaging in Table
S13).
"""
from functools import partial

import numpy as np
import pandas as pd

from insertion_controls.archive.cataloged import (
    CATALOG_DAY,
    EARLIER_DAY,
    IMAGES,
    LOCALIZED,
    MEASURES,
    WITH_10M_INJECTION,
    WITH_SENSOR_CONSISTENT,
    load_responses,
)
from insertion_controls.archive.image_index import spatial_groups
from insertion_controls.archive.reference_scenes import OVERPASSES, load_scenes
from insertion_controls.paths import results
from insertion_controls.stats.holm import holm
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    DRAWS,
    MEAN_OF_SCORES,
    PUBLISHED_INDEX,
    bootstrap_weights,
    calibrated_threshold,
    false_alerts_of_303_sites,
    means_at_thresholds,
    percentile_interval,
    published_threshold,
)

SEED = 251229
PUBLISHED = "threshold 0.5"
CALIBRATED = "calibrated threshold"
MEAN_MINUS_BEST = f"{MEAN_OF_SCORES} - {BEST_REFERENCE}"
SIMULATED = (WITH_SENSOR_CONSISTENT, WITH_10M_INJECTION)
OUTPUT = results("03_cataloged_overpasses")


def subsets_of_overpasses(overpasses, response):
    """{name: boolean mask over the overpasses}"""
    minutes = overpasses.minutes_to_catalog.abs()
    rate = overpasses.rate_kg_h
    in_usa = overpasses.country == "United States"
    earlier_response = response[EARLIER_DAY][LOCALIZED, BEST_REFERENCE][:, PUBLISHED_INDEX]
    direction_missing = overpasses.wind_not_in_catalog.fillna("").str.contains("direction")
    subsets = {
        "all": np.ones(len(overpasses), bool),
        "at most 15 min apart": minutes <= 15,
        "at most 30 min apart": minutes <= 30,
        "more than 30 min apart": minutes > 30,
        "1-2 t/h": rate < 2000,
        "2-3 t/h": (rate >= 2000) & (rate < 3000),
        "3-5 t/h": (rate >= 3000) & (rate < 5000),
        "above 5 t/h": rate >= 5000,
        "United States": in_usa,
        "other countries": ~in_usa,
        "wind below 3 m/s": overpasses.wind < 3,
        "wind 3 m/s and more": overpasses.wind >= 3,
        "no response on the earlier day": earlier_response == 0,
        "one cataloged plume in the image": overpasses.other_plumes_in_image == 0,
        "plume on one day only": overpasses.days_with_plume <= 1,
        "plume on several days": overpasses.days_with_plume > 1,
        "wind direction from the catalog": ~direction_missing,
        "wind within 45 degrees of the plume axis":
            overpasses.degrees_between_wind_and_outline <= 45,
    }
    return {name: np.asarray(mask) for name, mask in subsets.items()}


def mean_over_places(values, subset, threshold_index, place, weights):
    """Mean over places of the mean over their overpasses, one per draw. values: overpasses x
    thresholds.
    """
    places = weights.shape[1]
    overpasses_at_place = np.bincount(place[subset], minlength=places)
    present = overpasses_at_place > 0
    weights = weights * present
    # A draw can miss a small subset altogether; it then counts every place of the subset once.
    weights[weights.sum(1) == 0] = present
    by_place = np.zeros((places, values.shape[1]))
    for index in np.unique(threshold_index):
        total = np.bincount(place[subset], values[subset][:, index], places)
        by_place[:, index] = total / np.maximum(overpasses_at_place, 1)
    return means_at_thresholds(by_place, threshold_index, weights)


def shares_of_subset(description, subset, response, thresholds, mean):
    """Rows of response_shares.csv for one subset."""
    rows, draws = [], {}

    def add(image, measure, rule, threshold_type, means):
        labels = {
            "image": image,
            "measure": measure,
            "rule": rule,
            "threshold_type": threshold_type,
        }
        rows.append(description | labels | percentile_interval(means))

    for image in IMAGES:
        for measure in MEASURES:
            best = mean(response[image][measure, BEST_REFERENCE], subset, thresholds[PUBLISHED])
            draws[image, measure, BEST_REFERENCE, PUBLISHED] = best
            add(image, measure, BEST_REFERENCE, PUBLISHED, best)
            for threshold_type, index in thresholds.items():
                averaged = mean(response[image][measure, MEAN_OF_SCORES], subset, index)
                draws[image, measure, MEAN_OF_SCORES, threshold_type] = averaged
                add(image, measure, MEAN_OF_SCORES, threshold_type, averaged)
                add(image, measure, MEAN_MINUS_BEST, threshold_type, averaged - best)

    rules = [(BEST_REFERENCE, PUBLISHED), (MEAN_OF_SCORES, PUBLISHED), (MEAN_OF_SCORES, CALIBRATED)]
    for image in IMAGES[1:]:
        for rule in rules:
            difference = draws[image, LOCALIZED, *rule] - draws[CATALOG_DAY, LOCALIZED, *rule]
            add(f"{image} - {CATALOG_DAY}", LOCALIZED, *rule, difference)

    # The ratio is the share of sources that would have to be active if the inserted plumes were
    # right in everything else.
    for image in SIMULATED:
        for measure in (LOCALIZED, "localized, downwind"):
            observed = draws[CATALOG_DAY, measure, BEST_REFERENCE, PUBLISHED]
            predicted = draws[image, measure, BEST_REFERENCE, PUBLISHED]
            ratio = observed / np.maximum(predicted, 1e-3)
            add(f"{CATALOG_DAY} / {image}", measure, BEST_REFERENCE, PUBLISHED, ratio)
    return rows


def hypothesis_contrasts(response, mean, subset, measure=LOCALIZED):
    """Draws of the two contrasts that were specified in advance, at the published threshold."""
    def share(image, rule):
        return mean(response[image][measure, rule], subset, published_threshold())

    observed = share(CATALOG_DAY, BEST_REFERENCE)
    predicted = [share(image, BEST_REFERENCE) for image in SIMULATED]
    return {
        "averaging five scores localizes fewer responses on the catalog day":
            share(CATALOG_DAY, MEAN_OF_SCORES) - observed,
        "fewer responses on the catalog day than the mean of the predictions with "
        "10 m injection and sensor-consistent injection":
            observed - (predicted[0] + predicted[1]) / 2,
    }


def test_hypotheses(response, subsets, place, groups, weights):
    """The two hypotheses with resampled places, and the same contrasts under five other choices."""
    largest = groups == np.bincount(groups).argmax()
    without_largest = weights * ~largest
    without_largest[without_largest.sum(1) == 0] = ~largest
    everything = subsets["all"]

    mean = partial(mean_over_places, place=place, weights=weights)
    mean_groups = partial(
        mean_over_places, place=place, weights=bootstrap_weights(groups, DRAWS, SEED + 2))
    mean_without = partial(mean_over_places, place=place, weights=without_largest)
    main = hypothesis_contrasts(response, mean, everything)
    checks = {
        "downwind_rule": hypothesis_contrasts(response, mean, everything, "localized, downwind"),
        "no_response_earlier_day": hypothesis_contrasts(
            response, mean, subsets["no response on the earlier day"]),
        "one_plume_in_image": hypothesis_contrasts(
            response, mean, subsets["one cataloged plume in the image"]),
        "group": hypothesis_contrasts(response, mean_groups, everything),
        "without_largest_group": hypothesis_contrasts(response, mean_without, everything),
    }

    rows = []
    for hypothesis, draws in main.items():
        low, high = np.percentile(draws[1:], [2.5, 97.5])
        row = {
            "hypothesis": hypothesis,
            "estimate": draws[0],
            "low": low,
            "high": high,
            "p_one_sided": ((draws[1:] >= 0).sum() + 1) / len(draws),
        }
        for name, contrasts in checks.items():
            check = contrasts[hypothesis]
            row[f"{name}_estimate"] = check[0]
            row[f"{name}_low"], row[f"{name}_high"] = np.percentile(check[1:], [2.5, 97.5])
        row["checks_hold"] = all(row[f"{name}_high"] < 0 for name in checks)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p_one_sided)
    table["confirmed"] = table.p_holm < .025
    return table


def main():
    overpasses = load_scenes(OVERPASSES)
    response = load_responses(overpasses)
    place_names, place = np.unique(overpasses.site, return_inverse=True)
    false_alerts = false_alerts_of_303_sites()
    calibration_weights = bootstrap_weights(
        np.arange(len(false_alerts[BEST_REFERENCE])), DRAWS, SEED + 1)
    thresholds = {
        PUBLISHED: published_threshold(),
        CALIBRATED: calibrated_threshold(false_alerts, calibration_weights),
    }
    weights = bootstrap_weights(np.arange(len(place_names)), DRAWS, SEED)
    mean = partial(mean_over_places, place=place, weights=weights)

    subsets = subsets_of_overpasses(overpasses, response)
    rows = []
    for name, subset in subsets.items():
        description = {
            "subset": name,
            "places": len(np.unique(place[subset])),
            "overpasses": int(subset.sum()),
        }
        rows += shares_of_subset(description, subset, response, thresholds, mean)
    pd.DataFrame(rows).round(5).to_csv(OUTPUT / "response_shares.csv", index=False)

    groups = spatial_groups(overpasses.drop_duplicates("site").sort_values("site"))
    table = test_hypotheses(response, subsets, place, groups, weights)
    table.round(6).to_csv(OUTPUT / "hypotheses.csv", index=False)


if __name__ == "__main__":
    main()
