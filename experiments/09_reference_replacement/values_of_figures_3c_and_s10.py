"""Collect the values drawn in Figure 3c (cataloged plumes) and in Figure S10 (turnover of alerts
and extra checks).

Reads effects_173_overpasses.csv, turnover_of_alerts.csv and extra_checks.csv in
data/results/09_reference_replacement, so this script runs from the repository alone. Writes
localized_shares.csv (Figure 3c) and alerts_and_checks.csv (Figure S10) in
data/results/03_cataloged_overpasses.
"""
import pandas as pd

from insertion_controls.archive.cataloged import WITH_10M_INJECTION, WITH_SENSOR_CONSISTENT
from insertion_controls.archive.reference_scenes import CATALOG_DAY, EARLIER_DAY
from insertion_controls.paths import results
from insertion_controls.stats.reference_replacement import DETECTORS
from insertion_controls.stats.reference_sets import BEST_REFERENCE, MEAN_OF_SCORES

INPUT = results("09_reference_replacement")
OUTPUT = results("03_cataloged_overpasses")


def localized_shares():
    effects = pd.read_csv(INPUT / "effects_173_overpasses.csv")
    effects = effects[(effects.rule == BEST_REFERENCE) & (effects.measure == "localized")]
    effects = effects.set_index(["detector", "condition"])
    rows = []
    for detector in DETECTORS:
        for image in (WITH_10M_INJECTION, WITH_SENSOR_CONSISTENT, CATALOG_DAY, EARLIER_DAY):
            effect = effects.loc[(detector, image)]
            rows.append({
                "detector": detector,
                "image": image,
                "estimate": effect.estimate,
                "low": effect.group_low,
                "high": effect.group_high,
            })
    return pd.DataFrame(rows)


def alerts_and_checks():
    turnover = pd.read_csv(INPUT / "turnover_of_alerts.csv")
    counts = turnover.set_index(["detector", "rule", "metric"])["count"]
    checks = pd.read_csv(INPUT / "extra_checks.csv").set_index(["detector", "condition"])
    rows = []
    for detector in DETECTORS:
        for rule in (BEST_REFERENCE, MEAN_OF_SCORES):
            rows.append({
                "detector": detector,
                "item": rule,
                "removed": counts[detector, rule, "alert removed"],
                "added": counts[detector, rule, "alert added"],
                "unchanged_alerts": counts[detector, rule, "alerts with both"],
            })
    for detector in DETECTORS:
        for day in (CATALOG_DAY, EARLIER_DAY):
            shares = checks.loc[(detector, day)]
            rows.append({
                "detector": detector,
                "item": day,
                "alerts_per_100": 100 * shares.alert_best_reference,
                "extra_per_100": 100 * shares.extra_checks,
                "union_per_100": 100 * shares.alert_any_reference,
            })
    return pd.DataFrame(rows)


def main():
    localized_shares().to_csv(OUTPUT / "localized_shares.csv", index=False)
    alerts_and_checks().to_csv(OUTPUT / "alerts_and_checks.csv", index=False)


if __name__ == "__main__":
    main()
