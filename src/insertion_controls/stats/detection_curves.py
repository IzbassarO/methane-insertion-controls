"""Share of localized plumes as a function of the emission rate (Section S8.2 of the SI).

A logistic function of the logarithm of the rate is fitted to the shares of the injection experiment
at five rates in five wind regimes. Spatial groups and wind regimes are drawn independently for the
intervals.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.stats.spatial_groups import registered_group_numbers

REGIMES = ["L01", "L03", "L05", "L07", "L09"]
LOG_RATES = np.log(np.array([1, 1.5, 2, 3, 5.0]))  # t/h
CURVE_DRAWS = 4000


class Curve(NamedTuple):
    """Intercept and slope of the fitted curve, and of the curve in every bootstrap draw."""

    estimate: np.ndarray
    resampled: np.ndarray


def share_at_rate(curve, log_rates):
    intercept, slope = curve
    return expit(intercept + slope * log_rates)


def rate_at_share(curve, share):
    """Emission rate in t/h at which the curve reaches `share`."""
    intercept, slope = curve
    return np.exp((logit(share) - intercept) / slope)


def fit_curve(detected, images):
    """Curve of largest likelihood for `detected` of `images` at each of the five rates."""

    def negative_log_likelihood(curve):
        share = share_at_rate(curve, LOG_RATES)
        log_detected = np.log(np.clip(share, 1e-12, 1))
        log_missed = np.log(np.clip(1 - share, 1e-12, 1))
        return -(detected * log_detected + (images - detected) * log_missed).sum() / images.sum()

    options = {"xatol": 1e-4, "fatol": 1e-9}
    return minimize(negative_log_likelihood, [0, 1], method="Nelder-Mead", options=options).x


def _scores_at_five_rates():
    scores = pd.read_csv(results("01_injection_pathways") / "scores.csv.gz", low_memory=False)
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv").set_index("site")
    scores["spatial_group"] = registered_group_numbers(scores.site.map(sites.spatial_group))
    at_main_rate = (scores.experiment == "main") & scores.wind_regime.isin(REGIMES)
    at_other_rates = scores.experiment == "emission rate"
    return scores[at_main_rate | at_other_rates]


def _times_drawn(number, random):
    """How often each of `number` members is drawn when as many are drawn with replacement."""
    return np.bincount(random.integers(0, number, number), minlength=number)


def curves_of_pathways(measure, random):
    """Curves for 10 m and sensor-consistent injection. measure: "localized" or "alert"."""
    scores = _scores_at_five_rates()
    groups = np.sort(scores.spatial_group.unique())
    curves = {}
    for pathway in (INJECTION_10M, SENSOR_CONSISTENT):
        of_pathway = scores[scores.pathway == pathway]
        cells = (
            of_pathway.groupby(["spatial_group", "wind_regime", "rate_kg_h"])[measure]
            .agg(["sum", "size"])
            .unstack("rate_kg_h")
        )
        detected = cells["sum"].fillna(0).to_numpy(float)
        images = cells["size"].fillna(0).to_numpy(float)
        group_of_cell = np.searchsorted(groups, cells.index.get_level_values("spatial_group"))
        regime_of_cell = np.array(
            [REGIMES.index(regime) for regime in cells.index.get_level_values("wind_regime")]
        )
        resampled = []
        for _ in range(CURVE_DRAWS):
            group_counts = _times_drawn(len(groups), random)
            regime_counts = _times_drawn(len(REGIMES), random)
            weight = (group_counts[group_of_cell] * regime_counts[regime_of_cell])[:, None]
            resampled.append(fit_curve((detected * weight).sum(0), (images * weight).sum(0)))
        curves[pathway] = Curve(fit_curve(detected.sum(0), images.sum(0)), np.array(resampled))
    return curves


def detection_curve_table(measure, curves):
    """Rates at which the curves reach 50% and 90% (fitted_detection_curves.csv)."""
    rows = []
    for pathway, curve in curves.items():
        for share in (0.5, 0.9):
            low, high = np.percentile(
                [rate_at_share(drawn, share) for drawn in curve.resampled], [2.5, 97.5]
            )
            row = {"measure": measure, "pathway": pathway, "share_detected": share}
            rows.append(
                row | {"rate_t_h": rate_at_share(curve.estimate, share), "low": low, "high": high}
            )
    return pd.DataFrame(rows)
