"""Localized responses near cataloged plumes by cataloged rate, next to the published detection
curve of the Sentinel-2 alerts.

Reads the list of overpasses with their cataloged rates and the scores in
work/03_cataloged_overpasses, and the scores of the 133 sites in work/09_reference_replacement. None
of them is in the repository.
Writes data/results/03_cataloged_overpasses/by_rate_and_published_curve.csv (Table S12; the dashes
of Figure 3c).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from insertion_controls.archive.cataloged import (
    CATALOG_DAY,
    EARLIER_DAY,
    LOCALIZED,
    WITH_10M_INJECTION,
    WITH_SENSOR_CONSISTENT,
    load_responses,
)
from insertion_controls.archive.reference_scenes import OVERPASSES, RATES, load_scenes, plume_key
from insertion_controls.paths import results
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    PUBLISHED_INDEX,
    measures_of_133_sites,
)

# Jervis et al. (2026), Table S2 of the preprint: Sentinel-2 in the alert system of IMEO-MARS.
RATE_AT_50_PERCENT_T_H = 3.41
LOGARITHMIC_WIDTH = .73

COLUMNS = {
    CATALOG_DAY: "catalog_day",
    EARLIER_DAY: "earlier_day",
    WITH_SENSOR_CONSISTENT: "earlier_day_sensor_consistent",
    WITH_10M_INJECTION: "earlier_day_10m_injection",
}


def published_detection_probability(rate_t_h):
    return norm.cdf(np.log(np.asarray(rate_t_h) / RATE_AT_50_PERCENT_T_H) / LOGARITHMIC_WIDTH)


def shares_near_cataloged_plumes():
    """Mean over the places of each rate class. The published curve is averaged over the same
    overpasses.
    """
    overpasses = load_scenes(OVERPASSES)
    response = load_responses(overpasses, tuple(COLUMNS))
    for image, column in COLUMNS.items():
        overpasses[column] = response[image][LOCALIZED, BEST_REFERENCE][:, PUBLISHED_INDEX]
    overpasses["published_curve"] = published_detection_probability(overpasses.rate_kg_h / 1000)
    rate_class = pd.cut(
        overpasses.rate_kg_h,
        [1000, 2000, 3000, 5000, 1e9],
        labels=["1-2 t/h", "2-3 t/h", "3-5 t/h", "above 5 t/h"],
        right=False)

    columns = [*COLUMNS.values(), "published_curve"]
    rows = []
    for name in ("all", *rate_class.cat.categories):
        chosen = overpasses if name == "all" else overpasses[rate_class == name]
        rows.append({"subset": name} | chosen.groupby("site")[columns].mean().mean().to_dict())
    return pd.DataFrame(rows)


def shares_at_133_sites():
    """The same comparison for sensor-consistent plumes of known rate at the 133 sites."""
    rows = []
    for rate in RATES[1:]:
        localized = measures_of_133_sites(plume_key(rate))[LOCALIZED, BEST_REFERENCE]
        rows.append({
            "subset": f"133 sites, {rate / 1000:g} t/h",
            "earlier_day_sensor_consistent": localized[:, PUBLISHED_INDEX].mean(),
            "published_curve": published_detection_probability(rate / 1000),
        })
    return pd.DataFrame(rows)


def main():
    table = pd.concat([shares_near_cataloged_plumes(), shares_at_133_sites()])
    output = results("03_cataloged_overpasses") / "by_rate_and_published_curve.csv"
    table.round(4).to_csv(output, index=False)


if __name__ == "__main__":
    main()
