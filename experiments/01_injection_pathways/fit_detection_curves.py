"""Emission rates at which half and 90% of the plumes are found, from fitted detection curves.

Fits a logistic curve in the logarithm of the emission rate to the injection experiment (1 to
5 t/h, five wind regimes), for 10 m and for sensor-consistent injection.
Reads   data/results/01_injection_pathways/scores.csv.gz and data/image_lists/injection_sites.csv
Writes  data/results/01_injection_pathways/fitted_detection_curves.csv
Supports the earlier comparison with metered releases in Section S8.2. Takes about one minute.
"""
import numpy as np
import pandas as pd

from insertion_controls.paths import results
from insertion_controls.stats.detection_curves import curves_of_pathways, detection_curve_table

SEED = 20261226


def main():
    # One generator for both measures, in this order, as in the stored table.
    random = np.random.default_rng(SEED)
    tables = []
    for measure in ("localized", "alert"):
        tables.append(detection_curve_table(measure, curves_of_pathways(measure, random)))
    table = pd.concat(tables)
    table.to_csv(results("01_injection_pathways") / "fitted_detection_curves.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
