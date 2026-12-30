"""Single numbers of the text that no other table holds.

Reads scores_metered_overpasses.csv in data/results/02_metered_releases/ and the prepared images in
work/01_injection_pathways/. Writes later_values.csv in data/results/07_released_versions/. Supports
the text of Sections S1.3 (metered releases) and S2 (recovery of the 20 m pixels) and Table S12
(published detection curve). No network is run.

Without the prepared images the five numbers on the recovery are copied from the stored table and
a message says so.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from insertion_controls.injection.plumes_in_scenes import PREPARED_IMAGES
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.projection.grid import SWIR_INDEX, compatible_part

STORED_TABLE = results("07_released_versions") / "later_values.csv"
RELEASES = "02_metered_releases/scores_metered_overpasses.csv"
WEAKEST_RATE_KG_H = 50
RECOVERY = "archive scenes"

# Jervis et al. (2026), Table S2 of the preprint: Sentinel-2 in the alert system of IMEO-MARS.
RATE_AT_50_PERCENT_T_H = 3.41
LOGARITHMIC_WIDTH = 0.73


def table_rows(values, source):
    return [{"quantity": name, "value": v, "source": source} for name, v in values.items()]


def release_rows():
    """Overpasses with a release that were scored with earlier references."""
    scores = pd.read_csv(results("02_metered_releases") / "scores_metered_overpasses.csv")
    scored = (scores.references == "earlier references only") & scores.rule.notna()
    overpasses = scores[scored].drop_duplicates("overpass")
    overpasses = overpasses[overpasses.rate_kg_h >= WEAKEST_RATE_KG_H]
    rate = overpasses.rate_kg_h
    values = {
        "release dates >= 50 kg/h": len(overpasses),
        "median rate kg/h": rate.median(),
        "dates >= 1000": (rate >= 1000).sum(),
        "dates >= 1500": (rate >= 1500).sum(),
        "sites": overpasses.site.nunique(),
        "dates at the main site": overpasses.site.value_counts().iloc[0],
    }
    return table_rows(values, RELEASES)


def published_curve_rows():
    values = {}
    for rate in (1, 1.5, 2, 3, 5):
        distance = np.log(rate / RATE_AT_50_PERCENT_T_H) / LOGARITHMIC_WIDTH
        values[f"published curve at {rate} t/h"] = norm.cdf(distance)
    source = f"lognormal, Q50 {RATE_AT_50_PERCENT_T_H} t/h, width {LOGARITHMIC_WIDTH}"
    return table_rows(values, source)


def recovery_rows():
    """How far B11 and B12 differ from interpolated 20 m pixels, in digital numbers."""
    rms, largest = [], []
    for site in pd.read_csv(IMAGE_LISTS / "injection_sites.csv").site:
        with np.load(PREPARED_IMAGES / f"{site}.npz") as stored:
            image = stored["target"]
        bands = image[SWIR_INDEX].astype(float)
        for residual in bands - compatible_part(bands, image):
            rms.append(np.sqrt((residual**2).mean()))
            largest.append(np.abs(residual).max())
    largest = np.array(largest)
    values = {
        "largest rms residual": max(rms),
        "median of largest absolute residual": np.median(largest),
        "largest absolute residual": largest.max(),
        "bands with a residual above 2": (largest > 2).sum(),
        "bands": len(largest),
    }
    return table_rows(values, RECOVERY)


def stored_recovery_rows():
    stored = pd.read_csv(STORED_TABLE)[["quantity", "value", "source"]]
    return stored[stored.source == RECOVERY].to_dict("records")


def main():
    rows = release_rows() + published_curve_rows()
    images_missing = not PREPARED_IMAGES.exists()
    rows += stored_recovery_rows() if images_missing else recovery_rows()
    values = pd.DataFrame(rows)
    if images_missing:
        print("The numbers on the recovery of 20 m pixels are copied: the images are missing.")
    values.to_csv(STORED_TABLE, index=False)


if __name__ == "__main__":
    main()
