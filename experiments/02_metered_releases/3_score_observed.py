"""Scores of the published network for the overpasses at the sites of metered releases.

Reads images and winds from work/02_metered_releases/, images of 2021-2022 from the MARS-S2L
archive, and the scores of the 94 calibration sites from work/09_reference_replacement/. Writes
data/results/02_metered_releases/scores_metered_overpasses.csv, the source of Table S8 and of the
observed shares in Figure 3a,b. Each share is taken over the 252 sets of five that ten references
allow.
"""

import numpy as np
import pandas as pd

from insertion_controls.archive.metered_releases import NO_RELEASE, RELEASE
from insertion_controls.archive.reference_scenes import ANY_DATE, EARLIER
from insertion_controls.detectors.marss2l import probability_maps, start_network
from insertion_controls.detectors.regions import scores_of_mean_maps, scores_of_single_maps
from insertion_controls.detectors.scoring_jobs import MeteredOverpasses
from insertion_controls.paths import results
from insertion_controls.stats.finite import limit_threads, worker_pool
from insertion_controls.stats.reference_sets import (
    MIN_SHARE_IN_MASK,
    OPPOSITE_SETS,
    THRESHOLDS,
    calibrated_thresholds,
    scores_by_rule,
)

MIN_CLEAR_SHARE = 0.80
MIN_CLEAR_SHARE_NEAR_RELEASE = 0.90
DESCRIPTION = [
    "overpass",
    "site",
    "date",
    "satellite",
    "status",
    "rate_kg_h",
    "clear_share",
    "wind_u_m_s",
    "wind_v_m_s",
]


def overpasses_to_score(overpasses):
    """(source, overpass) for all days with a release or without any, and for the metered days of
    2021-2022.
    """
    recent, _ = overpasses.sources["2024-2025"]
    for overpass in recent[recent.status.isin([RELEASE, NO_RELEASE])].itertuples():
        yield "2024-2025", overpass
    archive, _ = overpasses.sources["2021-2022"]
    for overpass in archive[archive.overpass.str.fullmatch(r"C\d+")].itertuples():
        yield "2021-2022", overpass


def choose_references(overpasses, source, overpass):
    """The ten nearest images of any date and the ten nearest earlier ones, if there are ten."""
    images = overpasses.possible_references(source, overpass)
    images["distance"] = images.days_from_overpass.abs()
    images = images.sort_values(["distance", "date"])
    number = overpasses.NUMBER_OF_REFERENCES
    choices = {
        ANY_DATE: images.head(number),
        EARLIER: images[images.days_from_overpass < 0].head(number),
    }
    return {name: chosen for name, chosen in choices.items() if len(chosen) == number}


def reason_to_skip(overpass, choices):
    if overpass.clear_share < MIN_CLEAR_SHARE:
        return "cloud"
    if not np.isfinite([overpass.wind_u_m_s, overpass.wind_v_m_s]).all():
        return "wind missing"
    if not choices:
        return "fewer than 10 references"
    return ""


def shares_by_rule(prepared, wind, thresholds, pool):
    """Shares over the 252 sets of five references, for every rule and both kinds of threshold."""
    maps = probability_maps(prepared.target, prepared.references, prepared.cloud_mask, wind)
    near_release = prepared.near_release[None]
    single = pool.apply(scores_of_single_maps, (maps, near_release))
    mean_maps = pool.apply(scores_of_mean_maps, (maps, 5, near_release))
    scores = scores_by_rule(single[None, :, 0], prepared.differences[None], mean_maps[None, :, 0])
    # The strongest region is that of the mean map of the five references, for every rule.
    localized = mean_maps[:, 1] >= MIN_SHARE_IN_MASK
    rows = []
    for rule, set_scores in scores.items():
        threshold_types = {
            "threshold 0.5": 0.5,
            "calibrated threshold": THRESHOLDS[thresholds[rule][0]],
        }
        for threshold_type, threshold in threshold_types.items():
            alert = set_scores[0] > threshold
            changed = alert[OPPOSITE_SETS[:, 0]] != alert[OPPOSITE_SETS[:, 1]]
            rows.append(
                {
                    "rule": rule,
                    "threshold_type": threshold_type,
                    "threshold": threshold,
                    "alert": alert.mean(),
                    "localized": (alert & localized).mean(),
                    "changed_decisions": changed.mean(),
                }
            )
    return rows


def score_overpass(overpasses, source, overpass, thresholds, pool, threads):
    head = {"data_source": source} | {name: getattr(overpass, name) for name in DESCRIPTION}
    choices = choose_references(overpasses, source, overpass)
    reason = reason_to_skip(overpass, choices)
    if reason:
        return [head | {"skipped": reason}]
    rows = []
    for name, references in choices.items():
        prepared = overpasses.prepare(source, overpass, references, threads)
        if not prepared.clear[prepared.near_release].mean() > MIN_CLEAR_SHARE_NEAR_RELEASE:
            return [head | {"skipped": "cloud at the source"}]
        wind = (overpass.wind_u_m_s, overpass.wind_v_m_s)
        for row in shares_by_rule(prepared, wind, thresholds[name], pool):
            rows.append(head | {"skipped": "", "references": name} | row)
    return rows


def main():
    # Only the first entry, the threshold without resampling, is used.
    thresholds = {name: calibrated_thresholds(name, draws=1) for name in (ANY_DATE, EARLIER)}
    overpasses = MeteredOverpasses()
    start_network()
    rows = []
    with worker_pool(2) as pool, limit_threads(4) as threads:
        for source, overpass in overpasses_to_score(overpasses):
            rows += score_overpass(overpasses, source, overpass, thresholds, pool, threads)
            print(source, overpass.overpass, flush=True)
    file = results("02_metered_releases") / "scores_metered_overpasses.csv"
    pd.DataFrame(rows).round(5).to_csv(file, index=False)


if __name__ == "__main__":
    main()
