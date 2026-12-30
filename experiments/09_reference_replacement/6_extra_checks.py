"""What changes near cataloged plumes with fewer references, and how many scenes need a check if any
reference may raise an alert.

Reads the scores of the 173 overpasses in work/03_cataloged_overpasses (MARS-S2L) and
work/09_reference_replacement (MBMP), and calibrated_thresholds.csv. The scores and the list of
overpasses are not in the repository.
Writes to data/results/09_reference_replacement: extra_checks.csv (Figure S10b),
number_of_references.csv (Figure S9), and catalog_day_minus_earlier_day.csv (Table S13, "Is the
response higher than on an earlier day?").
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.reference_scenes import (
    CATALOG_DAY,
    EARLIER_DAY,
    OVERPASSES,
)
from insertion_controls.detectors.reference_subsets import SUBSETS_OF_FIVE_REFERENCES
from insertion_controls.paths import results
from insertion_controls.stats.reference_replacement import (
    DETECTORS,
    SEED,
    SEED_STEP,
    apply_rule,
    both_resamplings,
    calibration_scores,
    effects_difference,
    estimate_and_interval,
    load_sample,
    resampled_effects,
    resampled_thresholds,
    resampling_weights,
    scores_of_rule,
    summary,
    thresholds_of_detectors,
)
from insertion_controls.stats.reference_sets import BEST_REFERENCE, MEAN_OF_SCORES

OUTPUT = results("09_reference_replacement")
MEAN_SAME_THRESHOLD = "mean of scores, threshold of the single reference"
MEAN_CALIBRATED = "mean of scores, calibrated threshold"
TRIPLES = np.array([subset for subset in SUBSETS_OF_FIVE_REFERENCES if len(subset) == 3])


def decisions_with_newest(count, scores, in_plume, differences, best_threshold, mean_threshold):
    """Decisions with the `count` most recent references: {rule: alert}, and whether the region
    touches the source circle.
    """
    row = SUBSETS_OF_FIVE_REFERENCES.index(tuple(range(count)))
    most_similar = differences[:, :count].argmin(1)
    best_score = scores[np.arange(len(scores)), most_similar]
    mean_score = scores[:, :count].mean(1)
    alerts = {
        BEST_REFERENCE: best_score > best_threshold,
        MEAN_SAME_THRESHOLD: mean_score > best_threshold,
        MEAN_CALIBRATED: mean_score > mean_threshold,
    }
    return alerts, in_plume[:, row]


def shares_with_fewer_references(decisions, weights):
    """Rows of number_of_references.csv for one image and one detector."""
    with_five, _ = decisions[5]
    rows = []
    for count, (alerts, in_plume) in decisions.items():
        for rule, alert in alerts.items():
            reference = with_five[rule]
            rows.append({
                "references_used": count,
                "rule": rule,
                "alert": weights @ alert,
                "localized": weights @ (alert & in_plume),
                "changed_against_five": weights @ (alert != reference),
                "new_alerts_against_five": weights @ (~reference & alert),
            })
    return rows


def events_per_overpass(decisions, scores, in_plume, differences, best_threshold, mean_threshold):
    """{column of extra_checks.csv: one value per overpass}. An extra check is needed if the best
    reference raises no alert but at least one of the other four does.
    """
    alerts, five_in_plume = decisions[5]
    best, mean_same = alerts[BEST_REFERENCE], alerts[MEAN_SAME_THRESHOLD]
    mean = alerts[MEAN_CALIBRATED]
    any_reference = scores > best_threshold
    extra = ~best & any_reference.any(1)
    own_map_in_plume = in_plume[:, :5]
    best_in_own_map = own_map_in_plume[np.arange(len(scores)), differences.argmin(1)]
    localized = best & five_in_plume
    events = {
        "alert_best_reference": best,
        "no_alert_best_reference": ~best,
        "extra_checks": extra,
        "alert_any_reference": best | extra,
        "extra_checks_localized": extra & five_in_plume,
        "extra_checks_localized_own_map": extra & (any_reference & own_map_in_plume).any(1),
        "lost_with_mean_same_threshold": best & ~mean_same,
        "gained_with_mean_same_threshold": ~best & mean_same,
        "lost_with_mean_calibrated": best & ~mean,
        "gained_with_mean_calibrated": ~best & mean,
        "localized_lost_with_mean_calibrated": localized & ~mean,
        "localized_gained_with_mean_calibrated": ~localized & mean & five_in_plume,
        "localized_best_reference_map": best & best_in_own_map,
        "localized_best_reference": localized,
        "localized_mean_calibrated": mean & five_in_plume,
        "no_alert_any_reference": ~any_reference.any(1),
    }
    for name, rule, decision, threshold in (
        ("best_reference", BEST_REFERENCE, best, best_threshold),
        ("mean", MEAN_OF_SCORES, mean, mean_threshold),
    ):
        with_three = apply_rule(scores[:, None], differences, TRIPLES, rule)[:, 0] > threshold
        events[f"{name}_no_alert_but_alert_with_three"] = ~decision & with_three.any(1)
        events[f"{name}_alert_lost_with_some_three"] = decision & ~with_three.all(1)
        events[f"{name}_changed_with_three"] = (with_three != decision[:, None]).mean(1)
    events["mean_minus_best_changed_with_three"] = (
        events["mean_changed_with_three"] - events["best_reference_changed_with_three"])
    return {name: values.astype(float) for name, values in events.items()}


def summary_of_events(events, weights):
    """Shares, two intervals and counts for one row of extra_checks.csv."""
    row = {name: weights[0] @ values for name, values in events.items()}
    extra = weights @ events["extra_checks"]
    share, share_low, share_high = estimate_and_interval(
        extra / (weights @ events["no_alert_best_reference"]))
    _, extra_low, extra_high = estimate_and_interval(extra)
    return row | {
        "extra_checks_per_no_alert": share,
        "extra_checks_per_no_alert_low": share_low,
        "extra_checks_per_no_alert_high": share_high,
        "extra_checks_low": extra_low,
        "extra_checks_high": extra_high,
        "alerts_count": int(events["alert_best_reference"].sum()),
        "extra_checks_count": int(events["extra_checks"].sum()),
        "extra_checks_localized_count": int(events["extra_checks_localized"].sum()),
    }


def catalog_day_minus_earlier_day(data, thresholds):
    """Paired differences between the two days, for both rules and for the difference of the rules.
    """
    weights = both_resamplings(data.scenes, SEED + SEED_STEP[OVERPASSES])
    measures = [
        "changed decisions",
        "localized",
        "alert",
        "localized, mean over sets",
        "never localized with any set",
    ]
    rows = []
    for detector in DETECTORS:
        rule_thresholds = {
            BEST_REFERENCE: thresholds[detector].best_reference,
            MEAN_OF_SCORES: thresholds[detector].mean_of_scores,
        }
        between_days = {}
        for rule, values in rule_thresholds.items():
            on_day = {
                day: resampled_effects(scores_of_rule(data, day, detector, rule), weights, values)
                for day in (CATALOG_DAY, EARLIER_DAY)
            }
            between_days[rule] = effects_difference(
                on_day[CATALOG_DAY], on_day[EARLIER_DAY], measures)
        between_days[f"{MEAN_OF_SCORES} - {BEST_REFERENCE}"] = effects_difference(
            between_days[MEAN_OF_SCORES], between_days[BEST_REFERENCE])
        for rule, effects in between_days.items():
            for measure, effect in effects.items():
                labels = {
                    "sample": OVERPASSES,
                    "condition": f"{CATALOG_DAY} - {EARLIER_DAY}",
                    "detector": detector,
                    "rule": rule,
                    "measure": measure,
                }
                rows.append(labels | summary(data.scenes, effect.draws, effect.values))
    return pd.DataFrame(rows)


def main():
    data = load_sample(OVERPASSES)
    table = pd.read_csv(OUTPUT / "calibrated_thresholds.csv")
    thresholds = thresholds_of_detectors(table.threshold.to_numpy())
    weights = resampling_weights(data.scenes, SEED + 91)

    checks, fewer = [], []
    for condition in data.scores:
        for detector in DETECTORS:
            stored = data.of(condition, detector)[:, 0]
            scores, in_plume = stored[:, :5, 0], stored[:, :, 1] > 0
            differences = data.differences[condition]
            limits = thresholds[detector].best_reference, thresholds[detector].mean_of_scores
            decisions = {
                count: decisions_with_newest(count, scores, in_plume, differences, *limits)
                for count in range(1, 6)
            }
            events = events_per_overpass(decisions, scores, in_plume, differences, *limits)
            labels = {"sample": OVERPASSES, "condition": condition, "detector": detector}
            checks.append(labels | summary_of_events(events, weights))
            for row in shares_with_fewer_references(decisions, weights[0]):
                fewer.append(labels | row)
    pd.DataFrame(checks).to_csv(OUTPUT / "extra_checks.csv", index=False)
    pd.DataFrame(fewer).to_csv(OUTPUT / "number_of_references.csv", index=False)

    resampled = resampled_thresholds(*calibration_scores())
    days = catalog_day_minus_earlier_day(data, thresholds_of_detectors(resampled))
    days.to_csv(OUTPUT / "catalog_day_minus_earlier_day.csv", index=False)


if __name__ == "__main__":
    main()
