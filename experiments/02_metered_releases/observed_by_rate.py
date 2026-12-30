"""Observed shares for the metered releases by class of emission rate, and an earlier comparison.

Reads the scores of the metered overpasses and of the injection experiment (data/results/). Writes
observed_by_rate_class.csv, observed_by_rate_class_figure.csv, observed_by_overpass.csv and
earlier_comparison.csv in data/results/02_metered_releases/. Gives Table S8 and Section S8.2 of the
Supporting Information, and the observed overpasses in Figure 3a. The prediction comes from a curve
fitted to the injection experiment, not from plumes at the release points (see 4_predict.py).
"""

import numpy as np
import pandas as pd

from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.paths import results
from insertion_controls.stats.detection_curves import curves_of_pathways, share_at_rate

FOLDER = results("02_metered_releases")
SEED = 20261226
DRAWS = 20_000

# kg/h, lower limit included, upper limit not. The names give the range of the rates that occur.
RATE_CLASSES = {
    "0.07-0.46": (50, 500),
    "0.54-0.99": (500, 1000),
    "1.00-1.68": (1000, 2000),
    "3.5-7.2": (2000, 10_000),
}


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def read_observed():
    """Shares for the rule of the article: best single reference, threshold 0.5."""
    scores = pd.read_csv(FOLDER / "scores_metered_overpasses.csv")
    rule = (scores.rule == "best single reference") & (scores.threshold_type == "threshold 0.5")
    observed = scores[rule].copy()
    # The archive and the later campaign name the facility at Casa Grande differently.
    observed["place"] = observed.site.replace("Casa Grande (2022)", "Casa Grande")
    observed["wind_speed_m_s"] = np.hypot(observed.wind_u_m_s, observed.wind_v_m_s)
    return observed


def summarize_class(name, overpasses, random):
    localized = overpasses.localized.to_numpy()
    low, high = interval(random.choice(localized, (DRAWS, len(localized))).mean(1))
    return {
        "rate_class_t_h": name,
        "overpasses": len(overpasses),
        "places": overpasses.place.nunique(),
        "median_rate_t_h": overpasses.rate_kg_h.median() / 1000,
        "localized": localized.mean(),
        "low": low,
        "high": high,
        "any_alert": overpasses.alert.mean(),
        "median_wind_10m_m_s": overpasses.wind_speed_m_s.median(),
    }


def summarize_classes(overpasses, random):
    releases = overpasses[overpasses.status == "release"]
    rows = []
    for name, (lowest, below) in RATE_CLASSES.items():
        in_class = (releases.rate_kg_h >= lowest) & (releases.rate_kg_h < below)
        rows.append(summarize_class(name, releases[in_class], random))
    rows.append(
        summarize_class("no release", overpasses[overpasses.status == "no release"], random)
    )
    return rows


def compare_with_curve(overpasses, measure, curve, random):
    """Share that the curve predicts for the metered rates, minus the observed share."""
    log_rates = np.log(overpasses.rate_kg_h.to_numpy() / 1000)
    observed = overpasses[measure].to_numpy(float)
    predicted = share_at_rate(curve.estimate, log_rates).mean()
    predicted_drawn = [share_at_rate(drawn, log_rates).mean() for drawn in curve.resampled]

    # The curve and the overpasses are both uncertain, so the difference draws them together.
    chosen = random.integers(0, len(observed), (len(curve.resampled), len(observed)))
    differences = [
        share_at_rate(drawn, log_rates[rows]).mean() - observed[rows].mean()
        for drawn, rows in zip(curve.resampled, chosen)
    ]
    observed_drawn = random.choice(observed, (DRAWS, len(observed))).mean(1)

    row = {"overpasses": len(observed)}
    row["predicted"] = predicted
    row["predicted_low"], row["predicted_high"] = interval(predicted_drawn)
    row["observed"] = observed.mean()
    row["observed_low"], row["observed_high"] = interval(observed_drawn)
    row["difference"] = predicted - observed.mean()
    row["difference_low"], row["difference_high"] = interval(differences)
    return row


def compare_releases_near_1_t_h(overpasses, curves, random):
    """The four comparisons of Section S8.2, for releases of 1.0-1.7 t/h."""
    releases = overpasses[
        (overpasses.status == "release") & overpasses.rate_kg_h.between(1000, 2000, "left")
    ]
    comparisons = [
        {"name": "localized", "overpasses": releases, "measure": "localized"},
        {"name": "any alert", "overpasses": releases, "measure": "alert"},
        {
            "name": "localized, Casa Grande only",
            "overpasses": releases[releases.place == "Casa Grande"],
            "measure": "localized",
        },
        {
            "name": "localized, 2024-2025 only",
            "overpasses": releases[releases.site == "Casa Grande"],
            "measure": "localized",
        },
    ]
    rows = []
    for pathway in (INJECTION_10M, SENSOR_CONSISTENT):
        for comparison in comparisons:
            measure = comparison["measure"]
            row = {"pathway": pathway, "measure": comparison["name"]}
            row |= compare_with_curve(
                comparison["overpasses"], measure, curves[measure][pathway], random
            )
            rows.append(row)
    return rows


def write_rate_classes(classes):
    """The full table, and the rows that Figure 3b needs."""
    classes.to_csv(FOLDER / "observed_by_rate_class.csv", index=False)
    of_figure = classes[classes.references == "earlier references only"]
    of_figure = of_figure.drop(columns=["references", "median_wind_10m_m_s"])
    of_figure.to_csv(FOLDER / "observed_by_rate_class_figure.csv", index=False)


def write_observed_by_overpass(overpasses):
    releases = (
        overpasses[overpasses.status == "release"]
        .drop(columns="site")
        .rename(columns={"place": "site"})
    )
    columns = ["site", "date", "satellite", "rate_kg_h", "wind_speed_m_s", "localized", "alert"]
    releases[columns].sort_values("rate_kg_h").to_csv(
        FOLDER / "observed_by_overpass.csv", index=False
    )


def main():
    # One generator serves all steps, so the order of the steps is part of the result.
    random = np.random.default_rng(SEED)
    curves = {measure: curves_of_pathways(measure, random) for measure in ("localized", "alert")}

    observed = read_observed()
    classes, comparisons = [], []
    for references in ("references of any date", "earlier references only"):
        overpasses = observed[observed.references == references]
        for row in summarize_classes(overpasses, random):
            classes.append({"references": references} | row)
        for row in compare_releases_near_1_t_h(overpasses, curves, random):
            comparisons.append({"references": references} | row)
    write_rate_classes(pd.DataFrame(classes))
    pd.DataFrame(comparisons).to_csv(FOLDER / "earlier_comparison.csv", index=False)
    write_observed_by_overpass(observed[observed.references == "earlier references only"])


if __name__ == "__main__":
    main()
