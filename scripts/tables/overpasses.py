"""Tables S8, S12 and S17: metered releases and overpasses near cataloged plumes."""

import pandas as pd

from insertion_controls.paths import IMAGE_LISTS
from tables.layout import Cell, count, number, percent, percent_with_interval, read_results, section

RATE_CLASSES_S8 = ["no release", "0.07-0.46", "0.54-0.99", "1.00-1.68", "3.5-7.2"]
RATE_CLASSES_S12 = {
    "1-2 t/h": "1–2 t/h",
    "2-3 t/h": "2–3 t/h",
    "3-5 t/h": "3–5 t/h",
    "above 5 t/h": "above 5 t/h",
}
PARTS_S17 = [
    {
        "title": "Localized within 500 m of the release point, all places",
        "measure": "localized within 500 m of the release",
        "sites_used": "all sites",
    },
    {
        "title": "Localized within 500 m of the release point, Casa Grande only",
        "measure": "localized within 500 m of the release",
        "sites_used": "Casa Grande only",
    },
    {
        "title": "Any alert in the scene, all places",
        "measure": "any alert",
        "sites_used": "all sites",
    },
    {
        "title": "Any alert in the scene, Casa Grande only",
        "measure": "any alert",
        "sites_used": "Casa Grande only",
    },
]


def localized_cell(row):
    # All three releases of the highest class were found with every set, so resampling gives
    # no interval.
    if row.low == row.high:
        return percent(row.localized)
    return percent_with_interval(row.localized, row.low, row.high)


def table_s8():
    stored = read_results("02_metered_releases", "observed_by_rate_class")
    stored = stored.set_index(["references", "rate_class_t_h"])
    header = [
        "emission rate (t/h)",
        "places",
        "median (t/h)",
        "overpasses, earlier references",
        "localized (%), earlier references",
        "any alert (%), earlier references",
        "overpasses, references of any date",
        "localized (%), references of any date",
    ]
    rows = []
    for rate_class in RATE_CLASSES_S8:
        earlier = stored.loc[("earlier references only", rate_class)]
        any_date = stored.loc[("references of any date", rate_class)]
        without_release = rate_class == "no release"
        rows.append(
            [
                "none recorded" if without_release else rate_class.replace("-", "–"),
                count(earlier.places),
                "–" if without_release else number(earlier.median_rate_t_h, 2),
                count(earlier.overpasses),
                localized_cell(earlier),
                percent(earlier.any_alert),
                count(any_date.overpasses),
                localized_cell(any_date),
            ]
        )
    return header, rows


def table_s12():
    by_rate = read_results("03_cataloged_overpasses", "by_rate_and_published_curve").set_index(
        "subset"
    )
    overpasses = (
        pd.read_csv(IMAGE_LISTS / "cataloged_by_rate.csv").set_index("rate_class").overpasses
    )
    recount = read_results("03_cataloged_overpasses", "recount_by_subset").query("subset == 'all'")
    recount = recount.set_index("quantity").estimate
    header = [
        "cataloged rate",
        "overpasses",
        "catalog day (%)",
        "earlier day (%)",
        "earlier day + sensor-consistent (%)",
        "earlier day + 10 m injection (%)",
        "published curve (%)",
    ]
    rows = []
    for rate_class, label in RATE_CLASSES_S12.items():
        row = by_rate.loc[rate_class]
        shares = [
            row.catalog_day,
            row.earlier_day,
            row.earlier_day_sensor_consistent,
            row.earlier_day_10m_injection,
        ]
        rows.append(
            [label, count(overpasses[rate_class])]
            + [percent(share) for share in shares]
            + [percent(row.published_curve)]
        )
    images = [
        "catalog day",
        "earlier day",
        "earlier day + sensor-consistent",
        "earlier day + 10 m injection",
    ]
    rows.append(
        ["all", count(overpasses.sum())]
        + [percent(recount[image]) for image in images]
        + [percent(by_rate.published_curve["all"])]
    )
    return header, rows


def table_s17():
    stored = read_results("02_metered_releases", "predicted_and_observed")
    header = [
        "rate (t/h)",
        "overpasses",
        "insertion",
        "predicted (%)",
        "observed (%)",
        "difference (points)",
    ]
    rows = []
    for part in PARTS_S17:
        rows.append(section(part["title"], 6))
        chosen = stored[
            (stored.measure == part["measure"]) & (stored.sites_used == part["sites_used"])
        ]
        for row in chosen.sort_values("rate_class", kind="stable").itertuples():
            rows.append(
                [
                    Cell(row.rate_class.removesuffix(" t/h").replace("-", "–")),
                    count(row.overpasses),
                    row.pathway,
                    percent_with_interval(row.predicted, row.predicted_low, row.predicted_high),
                    percent_with_interval(row.observed, row.observed_low, row.observed_high),
                    percent_with_interval(row.difference, row.low, row.high),
                ]
            )
    return header, rows
