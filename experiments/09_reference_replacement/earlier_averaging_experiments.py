"""Averaging five scores instead of using the best single reference, in two earlier experiments at
209 and at 133 sites.

Reads the MARS-S2L scores of scripts 2 in work/09_reference_replacement. They are not in the
repository.
Writes to data/results/09_reference_replacement: earlier_209_sites_test.csv and
earlier_133_sites_hypotheses.csv (Table S6), and earlier_averaging_five_scores.csv (first part of
Table S13, Figure S11). The last table holds the original analysis and, in the columns recount_low
and recount_high, the limits of a later recount from the same scores with other random draws.
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.image_index import spatial_groups
from insertion_controls.archive.reference_scenes import (
    ANY_DATE,
    EARLIER,
    SITES_133,
    SITES_209,
    WEAK_RATES,
    load_scenes,
    plume_key,
)
from insertion_controls.names import INJECTION_10M
from insertion_controls.paths import results
from insertion_controls.stats.holm import holm
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    CHANGED_BY_LOSS,
    DRAWS,
    MEAN_OF_SCORES,
    NEVER_LOCALIZED,
    PUBLISHED_INDEX,
    SEED,
    THRESHOLDS,
    bootstrap_weights,
    calibrated_threshold,
    calibrated_thresholds,
    false_alerts_of_94_sites,
    false_alerts_of_303_sites,
    means_at_thresholds,
    measures_of_133_sites,
    measures_of_209_sites,
    percentile_interval,
    published_threshold,
)

SEED_133_SITES = 251229
RECOUNT_SEED = 20261225
RECOUNT_DRAWS = 10_000
PUBLISHED = "threshold 0.5"
CALIBRATED = "calibrated threshold"
MEAN_OF_WEAK_RATES = -1  # value of the column rate_kg_h for the mean over 1, 1.5, 2 and 3 t/h
LARGEST_ACCEPTED_LOSS = -.05
SMALLEST_RELEVANT_GAP = .10
OUTPUT = results("09_reference_replacement")


def mean_over_rates(tables):
    """Mean of {name: array} over the weak emission rates."""
    return {name: np.mean([table[name] for table in tables], 0) for name in tables[0]}


def averaging_minus_best(tables, measure, threshold_index, weights):
    """Draws of the change caused by averaging; the best single reference always keeps the threshold
    of 0.5.

    tables: measures at each emission rate, or one table that is a mean over the rates already.
    """
    def draws(rule, index):
        return np.mean(
            [means_at_thresholds(table[measure, rule], index, weights) for table in tables], 0)

    fixed = published_threshold(len(weights) - 1)
    return draws(MEAN_OF_SCORES, threshold_index) - draws(BEST_REFERENCE, fixed)


def effects_of_averaging(tables, names, thresholds, weights, recount_thresholds, recount_weights):
    """Rows of earlier_averaging_five_scores.csv for one sample."""
    rows = []
    for threshold_type, index in thresholds.items():
        for measure in names:
            interval = percentile_interval(averaging_minus_best(tables, measure, index, weights))
            recount = averaging_minus_best(
                tables, measure, recount_thresholds[threshold_type], recount_weights)
            recount_low, recount_high = np.percentile(recount[1:], [2.5, 97.5])
            rows.append({
                "threshold_type": threshold_type,
                "threshold": THRESHOLDS[index[0]],
                "measure": measure,
                "estimate": round(interval["estimate"], 6),
                "low": round(interval["low"], 6),
                "high": round(interval["high"], 6),
                "standard_error": round(interval["standard_error"], 6),
                "p_two_sided": round(interval["p"], 6),
                "recount_low": round(recount_low, 5),
                "recount_high": round(recount_high, 5),
            })
    return rows


# ---------------------------------------------------------------- 209 sites, references of any date
def test_209_sites(tables, thresholds, weights):
    """The four tests specified in advance: fewer changed decisions and fewer localized plumes, at
    both thresholds.
    """
    measures = mean_over_rates(tables)
    rows = []
    for threshold_type, index in thresholds.items():
        for measure in ("changed decisions", "localized"):
            interval = percentile_interval(averaging_minus_best(tables, measure, index, weights))
            p_value = interval.pop("p")
            by_site = (
                measures[measure, MEAN_OF_SCORES][:, index[0]]
                - measures[measure, BEST_REFERENCE][:, PUBLISHED_INDEX])
            labels = {
                "threshold_type": threshold_type,
                "measure": measure,
                "rate_kg_h": MEAN_OF_WEAK_RATES,
                "sites": len(by_site),
            }
            rows.append(labels | interval | {
                "standard_deviation": by_site.std(ddof=1), "p": p_value})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p)
    table["confirmed_below_zero"] = (table.p_holm < .05) & (table.estimate < 0)
    return table


def analyse_209_sites(random):
    scenes = load_scenes(SITES_209)
    # One image per site. The original analysis ordered the sites by name, the recount by their
    # order in the list.
    by_name = np.argsort(scenes.image.to_numpy())
    tables = [measures_of_209_sites(ANY_DATE, rate) for rate in WEAK_RATES]
    thresholds = {
        PUBLISHED: published_threshold(),
        CALIBRATED: calibrated_thresholds(ANY_DATE)[MEAN_OF_SCORES],
    }
    weights = bootstrap_weights(scenes.site.iloc[by_name], DRAWS, SEED)
    test_209_sites(tables, thresholds, weights).round(6).to_csv(
        OUTPUT / "earlier_209_sites_test.csv", index=False)

    false_alerts = false_alerts_of_94_sites(ANY_DATE)
    recount_weights = bootstrap_weights(np.arange(len(scenes)), RECOUNT_DRAWS, random)[:, by_name]
    calibration_weights = bootstrap_weights(
        np.arange(len(false_alerts[BEST_REFERENCE])), RECOUNT_DRAWS, random)
    recount_thresholds = {
        PUBLISHED: published_threshold(RECOUNT_DRAWS),
        CALIBRATED: calibrated_threshold(false_alerts, calibration_weights),
    }
    names = ("localized", "changed decisions", NEVER_LOCALIZED)
    rows = effects_of_averaging(
        tables, names, thresholds, weights, recount_thresholds, recount_weights)
    labels = {"sample": SITES_209, "references": ANY_DATE, "sites": len(scenes)}
    return [labels | row for row in rows]


# ---------------------------------------------------------------- 133 sites, earlier references
# only
def test_133_sites(
    weak, sensor_consistent, injection_10m, thresholds, own_threshold, weights, groups
):
    """Four hypotheses specified in advance, with resampled sites, and the same contrasts under
    other choices.

    H1: at the calibrated threshold averaging loses less than 5 points of localized plumes. H2: at
    0.5 it loses some. H3: at 0.5 more plumes are missed with every set. H4: 10 m injection is
    localized more often than sensor-consistent injection by over 10 points.
    """
    fixed = thresholds[PUBLISHED]

    def insertion_gap(_, draws):
        first, second = (
            means_at_thresholds(measures["localized", BEST_REFERENCE], fixed, draws)
            for measures in (injection_10m, sensor_consistent))
        return first - second

    # The contrast is a function of the calibrated threshold and of the weights; only H1 uses the
    # first.
    hypotheses = [
        {"name": "H1", "limit": LARGEST_ACCEPTED_LOSS, "sign": 1,
         "contrast": lambda index, draws: averaging_minus_best([weak], "localized", index, draws)},
        {"name": "H2", "limit": 0, "sign": -1,
         "contrast": lambda _, draws: averaging_minus_best([weak], "localized", fixed, draws)},
        {"name": "H3", "limit": 0, "sign": 1,
         "contrast": lambda _, draws: averaging_minus_best([weak], NEVER_LOCALIZED, fixed, draws)},
        {"name": "H4", "limit": SMALLEST_RELEVANT_GAP, "sign": 1, "contrast": insertion_gap},
    ]
    outside_largest = groups != np.bincount(groups).argmax()
    without_largest = weights * outside_largest
    without_largest[without_largest.sum(1) == 0] = outside_largest
    calibrated = thresholds[CALIBRATED]
    group_weights = bootstrap_weights(groups, DRAWS, SEED_133_SITES + 2)

    rows = []
    for hypothesis in hypotheses:
        contrast, limit, sign = hypothesis["contrast"], hypothesis["limit"], hypothesis["sign"]
        draws = contrast(calibrated, weights)
        low, high = np.percentile(draws[1:], [2.5, 97.5])
        row = {
            "hypothesis": hypothesis["name"],
            "limit": limit,
            "estimate": draws[0],
            "low": low,
            "high": high,
            "p_one_sided": ((sign * draws[1:] <= sign * limit).sum() + 1) / len(draws),
        }
        checks = {
            "group": contrast(calibrated, group_weights),
            "without_largest_group": contrast(calibrated, without_largest),
        }
        if hypothesis["name"] == "H1":
            checks["own_threshold"] = contrast(own_threshold, weights)
        holds = []
        for name, check in checks.items():
            check_low, check_high = np.percentile(check[1:], [2.5, 97.5])
            row[f"{name}_estimate"] = check[0]
            row[f"{name}_low"], row[f"{name}_high"] = check_low, check_high
            holds.append(check_low > limit if sign > 0 else check_high < limit)
        row["checks_hold"] = all(holds)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p_one_sided)
    table["confirmed"] = table.p_holm < .025
    return table


def analyse_133_sites(random):
    scenes = load_scenes(SITES_133).sort_values("image")
    sites = scenes.drop_duplicates("site").sort_values("site")
    by_rate = {rate: measures_of_133_sites(plume_key(rate)) for rate in (0, *WEAK_RATES)}
    weak = mean_over_rates([by_rate[rate] for rate in WEAK_RATES])
    injection_10m = measures_of_133_sites(plume_key(1500, INJECTION_10M))

    false_alerts = false_alerts_of_303_sites()
    calibration_sites = np.arange(len(false_alerts[BEST_REFERENCE]))
    weights = bootstrap_weights(np.arange(len(sites)), DRAWS, SEED_133_SITES)
    thresholds = {
        PUBLISHED: published_threshold(),
        CALIBRATED: calibrated_threshold(
            false_alerts, bootstrap_weights(calibration_sites, DRAWS, SEED_133_SITES + 1)),
    }
    own_false_alerts = {
        rule: by_rate[0]["alert", rule] for rule in (BEST_REFERENCE, MEAN_OF_SCORES)}
    own_threshold = calibrated_threshold(own_false_alerts, weights)
    table = test_133_sites(
        weak, by_rate[1500], injection_10m, thresholds, own_threshold, weights,
        spatial_groups(sites))
    table.round(6).to_csv(OUTPUT / "earlier_133_sites_hypotheses.csv", index=False)

    recount_weights = bootstrap_weights(np.arange(len(sites)), RECOUNT_DRAWS, random)
    recount_thresholds = {
        PUBLISHED: published_threshold(RECOUNT_DRAWS),
        CALIBRATED: calibrated_threshold(
            false_alerts, bootstrap_weights(calibration_sites, RECOUNT_DRAWS, random)),
    }
    names = ("localized", CHANGED_BY_LOSS, NEVER_LOCALIZED)
    rows = effects_of_averaging(
        [weak], names, thresholds, weights, recount_thresholds, recount_weights)
    labels = {"sample": SITES_133, "references": EARLIER, "sites": len(sites)}
    return [labels | row for row in rows]


def main():
    # One generator serves the recounts of both samples, in this order.
    random = np.random.default_rng(RECOUNT_SEED)
    rows = analyse_209_sites(random) + analyse_133_sites(random)
    pd.DataFrame(rows).to_csv(OUTPUT / "earlier_averaging_five_scores.csv", index=False)


if __name__ == "__main__":
    main()
