"""Effect of replacing all reference images on the decisions of MARS-S2L and of the MBMP detector,
for single references and averages.

Reads the scores of scripts 2 to 4 in work/09_reference_replacement and
work/03_cataloged_overpasses. They are not in the repository, and neither are the image lists with
the sites, so this script cannot be run without repeating the scoring.
Writes to data/results/09_reference_replacement: effects_*.csv (Table S11, Figure S8; Figure 3c
takes the shares near cataloged plumes from it), hypotheses_209_sites.csv and
hypotheses_133_sites.csv (Table S6), calibrated_thresholds.csv (Section S6.3), samples.csv (Section
S1), and turnover_of_alerts.csv (Figure S10a).
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.reference_scenes import (
    CALIBRATION,
    CATALOG_DAY,
    EARLIER_DAY,
    OVERPASSES,
    OVERPASSES_WITH_TEN,
    SITES_133,
    SITES_209,
    load_scenes,
)
from insertion_controls.archive.cataloged import WITH_10M_INJECTION, WITH_SENSOR_CONSISTENT
from insertion_controls.names import NOTHING_ADDED, PUBLISHED_NETWORK
from insertion_controls.paths import results
from insertion_controls.stats.reference_replacement import (
    DETECTORS,
    DRAWS,
    INJECTION_10M_1500,
    MBMP,
    MEAN_OF_MAPS,
    SEED,
    SEED_STEP,
    SENSOR_CONSISTENT_1500,
    WEAK_PLUMES,
    apply_rule,
    both_resamplings,
    calibration_scores,
    effects_difference,
    equal_alert_thresholds,
    estimate_and_interval,
    group_of_site,
    load_sample,
    resampled_effects,
    resampled_thresholds,
    scores_of_rule,
    summary,
    thresholds_of_detectors,
)
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE
from insertion_controls.stats.reference_sets import BEST_REFERENCE, MEAN_OF_SCORES

OUTPUT = results("09_reference_replacement")

# Types of thresholds as they are called in the tables.
SINGLE = "published 0.5 or calibrated single-reference threshold"
SAME = "same threshold as the best single reference"
CALIBRATED = "calibrated for the mean"

MEAN_MINUS_BEST = f"{MEAN_OF_SCORES} - {BEST_REFERENCE}"
MBMP_MINUS_NETWORK = f"{MBMP} - {PUBLISHED_NETWORK}"
COMPARED_IMAGES = [
    (WITH_10M_INJECTION, WITH_SENSOR_CONSISTENT),
    (CATALOG_DAY, EARLIER_DAY),
    (WITH_SENSOR_CONSISTENT, CATALOG_DAY),
    (WITH_10M_INJECTION, EARLIER_DAY),
    (WITH_SENSOR_CONSISTENT, EARLIER_DAY),
]
MEASURES_OF_COMPARED_IMAGES = [
    "alert",
    "localized",
    "changed decisions",
    "never localized with any set",
    "localized with every set",
    "response in the shifted circle",
    "localized in the map of the best reference",
]
CONDITION_WITHOUT_PLUME = {SITES_209: NOTHING_ADDED, OVERPASSES: EARLIER_DAY}


# ---------------------------------------------------------------- thresholds and samples
def calibrate():
    """Calibrated thresholds, resampled as in resampled_thresholds(); writes
    calibrated_thresholds.csv.
    """
    scenes, scores = calibration_scores()
    images_of_site = scenes.groupby("site").image.transform("size").to_numpy()
    weights = 1. / images_of_site
    thresholds = equal_alert_thresholds(scores, weights)
    resampled = resampled_thresholds(scenes, scores)
    np.testing.assert_allclose(resampled[0], thresholds)

    rules = [f"{detector}, {rule}"
             for detector in DETECTORS for rule in (BEST_REFERENCE, MEAN_OF_SCORES)]
    rows = []
    for column, rule in enumerate([*rules, f"{MBMP}, {MEAN_OF_MAPS}"]):
        _, site_low, site_high = estimate_and_interval(resampled[:DRAWS + 1, column])
        _, group_low, group_high = estimate_and_interval(resampled[DRAWS + 1:, column])
        alerts = scores[:, column] > thresholds[column]
        rows.append({
            "rule": rule,
            "threshold": thresholds[column],
            "alert_rate": weights @ alerts / weights.sum(),
            "images": len(scenes),
            "sites": scenes.site.nunique(),
            "site_low": site_low,
            "site_high": site_high,
            "group_low": group_low,
            "group_high": group_high,
        })
    pd.DataFrame(rows).to_csv(OUTPUT / "calibrated_thresholds.csv", index=False)
    return thresholds, resampled


def describe_sample(name, scenes):
    sites_in_group = np.bincount(group_of_site(scenes))
    return {
        "sample": name,
        "images": len(scenes),
        "places": scenes.site.nunique(),
        "countries": scenes.country.nunique(),
        "spatial_groups": len(sites_in_group),
        "largest_group": int(sites_in_group.max()),
        "effective_groups": float(sites_in_group.sum() ** 2 / (sites_in_group @ sites_in_group)),
    }


# ---------------------------------------------------------------- effects
def effects_of_detector(data, condition, detector, weights, thresholds):
    """{(type of threshold, rule): {measure: Effect}}"""
    best_rule = scores_of_rule(data, condition, detector, BEST_REFERENCE)
    mean_rule = scores_of_rule(data, condition, detector, MEAN_OF_SCORES)
    best = resampled_effects(best_rule, weights, thresholds.best_reference)
    effects = {(SINGLE, BEST_REFERENCE): best}
    for threshold_type, values in (
        (SAME, thresholds.best_reference),
        (CALIBRATED, thresholds.mean_of_scores),
    ):
        mean = resampled_effects(mean_rule, weights, values)
        effects[threshold_type, MEAN_OF_SCORES] = mean
        effects[threshold_type, MEAN_MINUS_BEST] = effects_difference(mean, best)
    if data.sample == OVERPASSES and detector == MBMP:
        map_rule = scores_of_rule(data, condition, detector, MEAN_OF_MAPS)
        effects[CALIBRATED, MEAN_OF_MAPS] = resampled_effects(
            map_rule, weights, thresholds.mean_of_maps)
    return effects


def effects_of_sample(data, weights, thresholds):
    """{(condition, detector, type of threshold, rule): {measure: Effect}} in the order of the
    table.
    """
    effects = {}
    for condition in data.scores:
        for detector in DETECTORS:
            by_rule = effects_of_detector(data, condition, detector, weights, thresholds[detector])
            for (threshold_type, rule), measures in by_rule.items():
                effects[condition, detector, threshold_type, rule] = measures
        for threshold_type in (SAME, CALIBRATED):
            effects[condition, MBMP_MINUS_NETWORK, threshold_type, MEAN_MINUS_BEST] = (
                effects_difference(
                    effects[condition, MBMP, threshold_type, MEAN_MINUS_BEST],
                    effects[condition, PUBLISHED_NETWORK, threshold_type, MEAN_MINUS_BEST]))
    if data.sample == OVERPASSES:
        add_compared_images(effects)
    if data.sample in CONDITION_WITHOUT_PLUME:
        add_alert_rates_against_network(effects, CONDITION_WITHOUT_PLUME[data.sample])
    return effects


def add_compared_images(effects):
    """Paired differences between two images of the same overpass."""
    for first, second in COMPARED_IMAGES:
        name = f"{first} - {second}"
        for detector in DETECTORS:
            for rule in (
                (SINGLE, BEST_REFERENCE), (SAME, MEAN_OF_SCORES), (CALIBRATED, MEAN_OF_SCORES)):
                effects[name, detector, *rule] = effects_difference(
                    effects[first, detector, *rule],
                    effects[second, detector, *rule],
                    MEASURES_OF_COMPARED_IMAGES)
        effects[name, MBMP_MINUS_NETWORK, SINGLE, BEST_REFERENCE] = effects_difference(
            effects[name, MBMP, SINGLE, BEST_REFERENCE],
            effects[name, PUBLISHED_NETWORK, SINGLE, BEST_REFERENCE])


def add_alert_rates_against_network(effects, condition):
    """Did the calibration equalize the alert rates in images without an added plume?"""
    network = effects[condition, PUBLISHED_NETWORK, SINGLE, BEST_REFERENCE]
    for detector in DETECTORS:
        for threshold_type, rule in ((SINGLE, BEST_REFERENCE), (CALIBRATED, MEAN_OF_SCORES)):
            name = f"{rule} - {PUBLISHED_NETWORK} {BEST_REFERENCE}"
            effects[condition, detector, threshold_type, name] = effects_difference(
                effects[condition, detector, threshold_type, rule], network, ["alert"])


def table_of_effects(data, effects):
    rows = []
    for (condition, detector, threshold_type, rule), measures in effects.items():
        for measure, effect in measures.items():
            labels = {
                "sample": data.sample,
                "condition": condition,
                "detector": detector,
                "threshold_type": threshold_type,
                "rule": rule,
                "measure": measure,
            }
            rows.append(labels | summary(data.scenes, effect.draws, effect.values))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- hypotheses
def test_hypothesis(name, detector, sign, scenes, effect):
    """One-sided test; sign is that of the expected effect."""
    against = np.sum(sign * effect.draws[1:DRAWS + 1] <= 0)
    row = {"hypothesis": name, "detector": detector, "sign": sign}
    row |= summary(scenes, effect.draws, effect.values)
    return row | {"p_one_sided": (1 + against) / (DRAWS + 1)}


def test_209_sites(scenes, effects):
    """H1: averaging lowers the share of changed decisions at the calibrated threshold."""
    rows = []
    for detector in DETECTORS:
        change = effects[WEAK_PLUMES, detector, CALIBRATED, MEAN_MINUS_BEST]["changed decisions"]
        rows.append(test_hypothesis("H1", detector, -1, scenes, change))
    return pd.DataFrame(rows)


def test_133_sites(data, weights, thresholds):
    """At an unchanged threshold averaging localizes fewer plumes (H2) and misses more of them with
    every set of references (H3); 10 m injection is localized more often than sensor-consistent
    injection (H4).
    """
    rows = {name: [] for name in ("H2", "H3", "H4")}
    for detector in DETECTORS:
        threshold = thresholds[detector].best_reference

        def effects(condition, rule):
            return resampled_effects(
                scores_of_rule(data, condition, detector, rule), weights, threshold)

        averaging = effects_difference(
            effects(WEAK_PLUMES, MEAN_OF_SCORES), effects(WEAK_PLUMES, BEST_REFERENCE))
        insertion = effects_difference(
            effects(INJECTION_10M_1500, BEST_REFERENCE),
            effects(SENSOR_CONSISTENT_1500, BEST_REFERENCE))
        tests = [
            ("H2", -1, averaging["localized"]),
            ("H3", 1, averaging["never localized with any set"]),
            ("H4", 1, insertion["localized"]),
        ]
        for name, sign, effect in tests:
            rows[name].append(test_hypothesis(name, detector, sign, data.scenes, effect))
    return pd.DataFrame([row for tests in rows.values() for row in tests])


# ---------------------------------------------------------------- turnover of alerts
def turnover_of_alerts(data, thresholds):
    """Which alerts of the five newest references persist with the five references before them (148
    overpasses).
    """
    weights = both_resamplings(data.scenes, SEED + 810)
    rows, changed = [], {}

    def add(detector, rule, metric, count, values):
        labels = {"detector": detector, "rule": rule, "metric": metric, "count": count}
        rows.append(labels | summary(data.scenes, weights @ values, values))

    for detector in DETECTORS:
        scores = data.of(CATALOG_DAY, detector)
        rule_thresholds = {
            BEST_REFERENCE: thresholds[detector].best_reference,
            MEAN_OF_SCORES: thresholds[detector].mean_of_scores,
        }
        for rule, threshold in rule_thresholds.items():
            set_scores = apply_rule(
                scores[:, :, :10, 0], data.differences[CATALOG_DAY], SETS_OF_FIVE, rule)
            alerts = set_scores[:, 0] > threshold
            changed[detector, rule] = alerts != alerts[:, ::-1]
            newest, older = alerts[:, 0], alerts[:, -1]
            localized = alerts & (scores[:, 0, 10:, 1] > 0)
            metrics = {
                "alert added": ~newest & older,
                "alert removed": newest & ~older,
                "no alert with the five newest but with some set": ~newest & alerts.any(1),
                "alert with the five newest but not with every set": newest & ~alerts.all(1),
                "alerts, five newest": newest,
                "alerts, five older": older,
                "alerts with both": newest & older,
                "localized, five newest": localized[:, 0],
                "localized, five older": localized[:, -1],
                "localized changed": localized[:, 0] != localized[:, -1],
            }
            for metric, values in metrics.items():
                add(detector, rule, metric, values.sum(), values)

    for rule in (BEST_REFERENCE, MEAN_OF_SCORES):
        network, mbmp = changed[PUBLISHED_NETWORK, rule], changed[MBMP, rule]
        for metric, divisions in (
            ("changed for both detectors", network & mbmp),
            ("changed for at least one detector", network | mbmp),
        ):
            add("both detectors", rule, metric, "", divisions.mean(1))
    return pd.DataFrame(rows)


def main():
    thresholds, resampled = calibrate()
    of_detectors = thresholds_of_detectors(resampled)
    samples = [describe_sample(CALIBRATION, load_scenes(CALIBRATION))]
    tables = {
        SITES_209: "effects_209_sites.csv",
        SITES_133: None,
        OVERPASSES: "effects_173_overpasses.csv",
        OVERPASSES_WITH_TEN: "effects_148_overpasses.csv",
    }
    for sample, file_name in tables.items():
        data = load_sample(sample)
        samples.append(describe_sample(sample, data.scenes))
        weights = both_resamplings(data.scenes, SEED + SEED_STEP[sample])
        if sample == SITES_133:
            table = test_133_sites(data, weights, of_detectors)
            table.to_csv(OUTPUT / "hypotheses_133_sites.csv", index=False)
            continue
        effects = effects_of_sample(data, weights, of_detectors)
        table_of_effects(data, effects).to_csv(OUTPUT / file_name, index=False)
        if sample == SITES_209:
            table = test_209_sites(data.scenes, effects)
            table.to_csv(OUTPUT / "hypotheses_209_sites.csv", index=False)
        if sample == OVERPASSES_WITH_TEN:
            table = turnover_of_alerts(data, thresholds_of_detectors(thresholds))
            table.to_csv(OUTPUT / "turnover_of_alerts.csv", index=False)
    pd.DataFrame(samples).to_csv(OUTPUT / "samples.csv", index=False)


if __name__ == "__main__":
    main()
