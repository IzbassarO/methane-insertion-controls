"""Which step of the insertion makes a wide Gaussian plume easier to find: four pathways at 209
sites, 1.5 and 3 t/h.

Reads the MARS-S2L scores of the 209 sites and of the calibration sites in
work/09_reference_replacement (script 2; not in the repository). Only earlier references are used,
and the mean of five scores has its calibrated threshold.
Writes data/results/09_reference_replacement/earlier_insertion_steps.csv (Table S13, "Which step
matters?").
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.reference_scenes import EARLIER
from insertion_controls.names import PATHWAYS
from insertion_controls.paths import results
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    DRAWS,
    MEAN_OF_SCORES,
    NEVER_LOCALIZED,
    SEED,
    bootstrap_weights,
    calibrated_thresholds,
    means_at_thresholds,
    measures_of_209_sites,
    percentile_interval,
)

COLUMNS = {
    "localized": "localized",
    NEVER_LOCALIZED: "never_localized",
    "alert": "alert",
}


def main():
    thresholds = calibrated_thresholds(EARLIER)
    rows = []
    for rate in (1500, 3000):
        for pathway in PATHWAYS:
            measures = measures_of_209_sites(EARLIER, rate, pathway)
            sites = len(measures["localized", BEST_REFERENCE])
            weights = bootstrap_weights(np.arange(sites), DRAWS, SEED)
            for rule in (BEST_REFERENCE, MEAN_OF_SCORES):
                row = {"rate_kg_h": rate, "insertion": pathway, "rule": rule}
                for measure, column in COLUMNS.items():
                    interval = percentile_interval(
                        means_at_thresholds(measures[measure, rule], thresholds[rule], weights))
                    row[column] = interval["estimate"]
                    row[f"{column}_low"], row[f"{column}_high"] = interval["low"], interval["high"]
                rows.append(row)
    output = results("09_reference_replacement") / "earlier_insertion_steps.csv"
    pd.DataFrame(rows).round(5).to_csv(output, index=False)


if __name__ == "__main__":
    main()
