"""Shares for the metered releases by emission rate, for all rules, thresholds and references.

Reads scores_metered_overpasses.csv and writes earlier_summary.csv, both in
data/results/02_metered_releases/. Supports the text of Section S8.2 of the Supporting Information;
Table S8 uses other classes (observed_by_rate.py). Intervals come from resampling overpasses within
each site, so they say nothing about other sites. No network is run.
"""

import numpy as np
import pandas as pd

from insertion_controls.paths import results

FOLDER = results("02_metered_releases")
SEED = 251228
DRAWS = 5000
BEST_REFERENCE = "best single reference"

# Upper limit included, kg/h.
CLASS_LIMITS = [-1, 50, 500, 800, 1300, 1e5]
CLASS_NAMES = ["no release", "0.05-0.5 t/h", "0.5-0.8 t/h", "0.8-1.3 t/h", "above 1.3 t/h"]
# The class of weak releases overlaps the others. This order is also the order of the random draws.
CLASS_ORDER = [
    "0.05-0.5 t/h",
    "0.5-0.8 t/h",
    "0.8-1.3 t/h",
    "above 1.3 t/h",
    "all below 1.3 t/h",
    "no release",
]
SOURCES = ["2021-2022", "2024-2025"]
REFERENCES = ["references of any date", "earlier references only"]
THRESHOLD_TYPES = ["calibrated threshold", "threshold 0.5"]
MEASURES = ["alert", "localized", "changed_decisions"]
RULES = [
    BEST_REFERENCE,
    "mean of five maps",
    "largest of five scores",
    "mean of five scores",
    "median of five scores",
    "random single reference",
    "weighted mean of five scores",
]


def read_scores():
    scores = pd.read_csv(FOLDER / "scores_metered_overpasses.csv", low_memory=False)
    scores = scores[scores.skipped.isna()].copy()
    scores["rate_class"] = pd.cut(scores.rate_kg_h, CLASS_LIMITS, labels=CLASS_NAMES).astype(str)
    weak = scores[scores.rate_kg_h.between(50, 1300)].assign(rate_class="all below 1.3 t/h")
    return pd.concat([scores, weak])


def draw_within_sites(sites, random):
    """Row numbers of 5000 bootstrap samples; each site keeps its number of overpasses."""
    drawn = []
    for site in np.unique(sites):
        rows = np.flatnonzero(sites == site)
        drawn.append(random.choice(rows, size=(DRAWS, len(rows))))
    return np.hstack(drawn)


def summarize(values, drawn):
    low, high = np.percentile(values[drawn].mean(1), [2.5, 97.5])
    return {"estimate": values.mean(), "low": low, "high": high}


def summarize_measure(group, measure, random):
    """One row per rule, and one per difference from the best single reference."""
    shares = group.pivot_table(index=["site", "date"], columns="rule", values=measure)
    sites = shares.index.get_level_values("site").to_numpy()
    drawn = draw_within_sites(sites, random)
    size = {"overpasses": len(shares), "sites": len(np.unique(sites))}
    name = measure.replace("_", " ")
    rows = []
    for rule in RULES:
        head = {"measure": name, "rule": rule}
        values = shares[rule].to_numpy()
        rows.append(head | {"compared_with": ""} | size | summarize(values, drawn))
        if rule != BEST_REFERENCE:
            difference = values - shares[BEST_REFERENCE].to_numpy()
            comparison = {"compared_with": BEST_REFERENCE}
            rows.append(head | comparison | size | summarize(difference, drawn))
    return rows


def main():
    scores = read_scores()
    random = np.random.default_rng(SEED)
    keys = ["data_source", "references", "threshold_type", "rate_class"]
    order = pd.MultiIndex.from_product(
        [SOURCES, REFERENCES, THRESHOLD_TYPES, CLASS_ORDER], names=keys
    )
    groups = dict(list(scores.groupby(keys)))
    rows = []
    for key in order:
        if key not in groups:
            continue
        for measure in MEASURES:
            for row in summarize_measure(groups[key], measure, random):
                rows.append(dict(zip(keys, key)) | row)
    pd.DataFrame(rows).round(5).to_csv(FOLDER / "earlier_summary.csv", index=False)


if __name__ == "__main__":
    main()
