"""Cohen's kappa: agreement of the decisions made with two disjoint sets of five references,
relative to chance.

Reads the scores of scripts 2 to 4 in work/ (not in the repository) and calibrated_thresholds.csv.
Writes data/results/09_reference_replacement/agreement_beyond_chance.csv (the two columns kappa of
Table S11, intervals in Section S7.2). Kappa was not among the measures chosen in advance.
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.reference_scenes import CATALOG_DAY, OVERPASSES_WITH_TEN, SITES_209
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE
from insertion_controls.names import NOTHING_ADDED
from insertion_controls.paths import results
from insertion_controls.stats.reference_replacement import (
    DETECTORS,
    WEAK_PLUMES,
    apply_rule,
    changed_by_replacement,
    group_of_site,
    load_sample,
    thresholds_of_detectors,
)
from insertion_controls.stats.reference_sets import BEST_REFERENCE, MEAN_OF_SCORES

SEED = 91227
DRAWS = 10_000
OUTPUT = results("09_reference_replacement")


def kappa(sums):
    """1 - D / (2 p (1 - p)). sums (last axis): weights, weighted D, weighted share of alerts p at
    every emission rate.

    The disagreement expected by chance is taken at each rate and then averaged.
    """
    total = sums[..., :1]
    changed = sums[..., 1] / total[..., 0]
    alert_rate = sums[..., 2:] / total
    return 1 - changed / (2 * alert_rate * (1 - alert_rate)).mean(-1)


def agreement(alerts, scenes, random):
    """Share of changed decisions, alert rate and kappa with an interval from resampling spatial
    groups.

    alerts: image x emission rate x 252 sets. Every site has the same weight.
    """
    changed = changed_by_replacement(alerts).mean(1)
    alert_rate = alerts.mean(2)
    weights = 1 / scenes.groupby("site").image.transform("size").to_numpy()
    sites = sorted(scenes.site.unique())
    group = scenes.site.map(dict(zip(sites, group_of_site(scenes)))).to_numpy()
    weighted = np.column_stack([weights, weights * changed, weights[:, None] * alert_rate])
    by_group = pd.DataFrame(weighted).groupby(group).sum().to_numpy()

    chosen = random.integers(0, len(by_group), (DRAWS, len(by_group)))
    # A draw without any alert has no chance agreement; it is left out of the interval.
    with np.errstate(all="ignore"):
        resampled = kappa(by_group[chosen].sum(1))
    return {
        "changed_decisions": (weights * changed).sum() / weights.sum(),
        "alert_rate": (weights * alert_rate.mean(1)).sum() / weights.sum(),
        "kappa": kappa(by_group.sum(0)),
        "low": np.nanquantile(resampled, .025),
        "high": np.nanquantile(resampled, .975),
        "spatial_groups": len(by_group),
    }


def main():
    random = np.random.default_rng(SEED)
    table = pd.read_csv(OUTPUT / "calibrated_thresholds.csv")
    thresholds = thresholds_of_detectors(table.threshold.to_numpy())
    rows = []
    for sample, conditions in (
        (SITES_209, (WEAK_PLUMES, NOTHING_ADDED)),
        (OVERPASSES_WITH_TEN, (CATALOG_DAY,)),
    ):
        data = load_sample(sample)
        for condition in conditions:
            for detector in DETECTORS:
                scores = data.of(condition, detector)[:, :, :10, 0]
                rule_thresholds = {
                    BEST_REFERENCE: thresholds[detector].best_reference,
                    MEAN_OF_SCORES: thresholds[detector].mean_of_scores,
                }
                for rule, threshold in rule_thresholds.items():
                    set_scores = apply_rule(
                        scores, data.differences[condition], SETS_OF_FIVE, rule)
                    labels = {"condition": condition, "detector": detector, "rule": rule}
                    rows.append(labels | agreement(set_scores > threshold, data.scenes, random))
    pd.DataFrame(rows).round(5).to_csv(OUTPUT / "agreement_beyond_chance.csv", index=False)


if __name__ == "__main__":
    main()
