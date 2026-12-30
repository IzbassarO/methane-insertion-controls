"""Figure 3: simulated tests compared with real plumes.

Reads the metered releases in data/results/02_metered_releases and the overpasses near cataloged
plumes in data/results/03_cataloged_overpasses. Writes work/figures/Figure_3.pdf and
data/source_data/Figure_3a.csv (one row per overpass), Figure_3b.csv (means of two rate classes, and
the images without a release) and Figure_3c.csv (cataloged plumes).
"""
import pandas as pd

import style
from insertion_controls.names import (
    INJECTION_10M, PUBLISHED_NETWORK, RESPONSE_10M, SENSOR_CONSISTENT)
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, LIGHT, NAVY, ORANGE, select

RELEASES = results("02_metered_releases")
CATALOGED = results("03_cataloged_overpasses")

LOOK = {
    INJECTION_10M: {"color": ORANGE, "marker": "^", "filled": True},
    RESPONSE_10M: {"color": GREY, "marker": "D", "filled": False},
    SENSOR_CONSISTENT: {"color": BLUE, "marker": "o", "filled": True},
}
OBSERVED = {"color": NAVY, "marker": "s", "filled": True}
OBSERVED_WITHOUT_PLUME = {"color": GREY, "marker": "s", "filled": False}

RATE_CLASSES = [
    {"name": "0.5-1.0 t/h", "low_kg_h": 500, "high_kg_h": 1000,
     "heading": "0.5–1.0 t h$^{-1}$, 39 overpasses:"},
    {"name": "1.0-1.7 t/h", "low_kg_h": 1000, "high_kg_h": 1700,
     "heading": "1.0–1.7 t h$^{-1}$, 15 overpasses:"},
]


def read_class_means():
    means = pd.read_csv(RELEASES / "predicted_and_observed.csv")
    means = select(means, sites_used="all sites", measure="localized within 500 m of the release")
    return means.set_index(["rate_class", "pathway"])


def predicted_values(row):
    return {"estimate": row.predicted, "low": row.predicted_low, "high": row.predicted_high}


def observed_values(row):
    return {"estimate": row.observed, "low": row.observed_low, "high": row.observed_high}


def draw_class_mean(axes, rate, values, look, size):
    lengths = [[100 * (values["estimate"] - values["low"])],
               [100 * (values["high"] - values["estimate"])]]
    axes.errorbar(rate, 100 * values["estimate"], yerr=lengths, fmt=look["marker"],
                  color=look["color"], ms=size, mec="white", mew=0.6, capsize=2.5, elinewidth=1.3,
                  capthick=1.3, zorder=5)


def draw_overpasses(axes, overpasses, class_means, share_without_release):
    """Panel a: shares of the 252 reference sets for single overpasses and means of rate classes."""
    for pathway in (INJECTION_10M, SENSOR_CONSISTENT):
        rows = overpasses[overpasses.pathway == pathway]
        axes.scatter(rows.rate_kg_h / 1000, 100 * rows.predicted_localized, s=8,
                     marker=LOOK[pathway]["marker"], facecolor=LOOK[pathway]["color"],
                     edgecolor="none", alpha=0.35, zorder=2)
    # The observed share is repeated in the rows of every pathway.
    rows = overpasses[overpasses.pathway == SENSOR_CONSISTENT]
    axes.scatter(rows.rate_kg_h / 1000, 100 * rows.observed_localized, s=11, facecolor="none",
                 edgecolor=NAVY, lw=0.6, zorder=3)

    for rate_class in RATE_CLASSES:
        inside = (rows.rate_kg_h > rate_class["low_kg_h"]) & (
            rows.rate_kg_h <= rate_class["high_kg_h"])
        median_rate = rows.rate_kg_h[inside].median() / 1000
        # Predictions and observations are moved apart, otherwise their bars would overlap.
        for pathway in (INJECTION_10M, SENSOR_CONSISTENT):
            row = class_means.loc[(rate_class["name"], pathway)]
            draw_class_mean(axes, median_rate * 0.94, predicted_values(row), LOOK[pathway], 6.5)
        row = class_means.loc[(rate_class["name"], INJECTION_10M)]
        draw_class_mean(axes, median_rate * 1.06, observed_values(row), OBSERVED, 6)

    height = 100 * share_without_release
    axes.axhline(height, color=GREY, lw=0.8, ls=style.DASHED, zorder=1)
    axes.text(8.2, height + 1.5, "no release", ha="right", va="bottom", color=GREY)
    axes.set(xscale="log", xlim=(0.055, 8.5), ylim=(-3, 103), xlabel="Metered rate (t h$^{-1}$)",
             ylabel="Localized within 500 m (%)", yticks=range(0, 101, 20))
    axes.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    axes.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    axes.xaxis.set_minor_locator(style.plt.NullLocator())
    style.light_grid(axes, "y")
    style.panel_letter(axes, "a", -34, 34)
    symbols = [
        style.symbol("^", ORANGE, 5, lw=0),
        style.symbol("o", BLUE, 5, lw=0),
        style.symbol("s", NAVY, 5.5, lw=0),
        style.symbol("o", None, 3.4, lw=0, mfc="none", mec=NAVY, mew=0.6),
    ]
    axes.legend(symbols, ["predicted, 10 m injection", "predicted, sensor-consistent",
                          "observed, mean of a rate class", "observed, one overpass"],
                loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncols=1, handletextpad=0.4,
                labelspacing=0.25)


def draw_rows(axes, rows):
    """Rows with a symbol, an interval and a number; a row without values is a heading."""
    top = len(rows) - 1
    for position, row in enumerate(rows):
        height = top - position
        if "values" not in row:
            style.write_group_name(axes, height, row["heading"], -0.03, color=GREY)
            axes.axhline(height, color=LIGHT, lw=0.8)
            continue
        values, look = row["values"], row["look"]
        if "low" in values:
            style.point_with_interval(axes, height, values, look["color"], look["marker"],
                                      look["filled"], limits=(0, 100), clip_marker=False)
        else:
            axes.plot([100 * values["estimate"]], [height], look["marker"], color=look["color"],
                      mfc="white", mec=look["color"], ms=5)
        style.write_beside(axes, height, f"{100 * values['estimate']:.1f}")
    axes.set(xlim=(0, 100), xticks=(0, 25, 50, 75, 100))
    style.label_rows(axes, [row.get("label") for row in rows])
    style.light_grid(axes, "x")


def class_rows(class_means, without_release):
    """Rows of panel b."""
    rows = []
    for rate_class in RATE_CLASSES:
        rows.append({"heading": rate_class["heading"]})
        for pathway, look in LOOK.items():
            row = class_means.loc[(rate_class["name"], pathway)]
            rows.append({"rate_class": rate_class["name"], "label": f"Predicted, {pathway}",
                         "values": predicted_values(row), "look": look})
        row = class_means.loc[(rate_class["name"], INJECTION_10M)]
        rows.append({"rate_class": rate_class["name"], "label": "Observed",
                     "values": observed_values(row), "look": OBSERVED})
    values = {"estimate": without_release.localized, "low": without_release.low,
              "high": without_release.high}
    rows.append({"rate_class": "no release", "label": "Observed, no release", "values": values,
                 "look": OBSERVED_WITHOUT_PLUME})
    return rows


def cataloged_rows():
    """Rows of panel c."""
    shares = pd.read_csv(CATALOGED / "localized_shares.csv")
    shares = select(shares, detector=PUBLISHED_NETWORK).set_index("image")
    # Detection probability published for the operational Sentinel-2 alerts, at the cataloged rates.
    by_rate = pd.read_csv(CATALOGED / "by_rate_and_published_curve.csv").set_index("subset")
    published_look = {"color": BLUE, "marker": "D", "filled": False}
    return [
        {"label": "10 m injection", "values": shares.loc["earlier day + 10 m injection"],
         "look": LOOK[INJECTION_10M]},
        {"label": "Sensor-consistent", "values": shares.loc["earlier day + sensor-consistent"],
         "look": LOOK[SENSOR_CONSISTENT]},
        {"label": "Published curve", "values": {"estimate": by_rate.published_curve["all"]},
         "look": published_look},
        {"label": "Observed, catalog day", "values": shares.loc["catalog day"], "look": OBSERVED},
        {"label": "Observed, earlier day", "values": shares.loc["earlier day"],
         "look": OBSERVED_WITHOUT_PLUME},
    ]


def write_panel_title(axes, letter, title):
    options = {"xycoords": "axes fraction", "textcoords": "offset points", "fontweight": "bold",
               "va": "bottom", "ha": "left", "annotation_clip": False}
    axes.annotate(f"({letter})", (-1.05, 1), (-10, 5), fontsize=9, **options)
    axes.annotate(title, (-1.05, 1), (8, 5), **options)


def save_overpasses(overpasses):
    names = {INJECTION_10M: "predicted_10m_injection_percent",
             RESPONSE_10M: "predicted_10m_response_percent",
             SENSOR_CONSISTENT: "predicted_sensor_consistent_percent"}
    keys = ["overpass", "site", "rate_kg_h", "observed_localized"]
    table = overpasses.pivot(index=keys, columns="pathway", values="predicted_localized")
    table = table.reset_index().sort_values("rate_kg_h")
    source = pd.DataFrame({"overpass": table.overpass, "site": table.site,
                           "rate_t_h": (table.rate_kg_h / 1000).round(6)})
    shares = style.in_percent(table, {"observed_localized": "observed_percent"} | names)
    style.save_source_data(source.join(shares), "3a")


def save_rows(rows, panel, *extra_columns):
    rows = [row for row in rows if "values" in row]
    values = pd.DataFrame([dict(row["values"]) for row in rows])
    source = pd.DataFrame({column: [row[column] for row in rows]
                           for column in (*extra_columns, "label")})
    source = source.rename(columns={"label": "share"})
    style.save_source_data(source.join(style.interval_in_percent(values)), panel)


def main():
    overpasses = pd.read_csv(RELEASES / "predicted_by_overpass.csv")
    class_means = read_class_means()
    observed = pd.read_csv(RELEASES / "observed_by_rate_class_figure.csv")
    without_release = observed.set_index("rate_class_t_h").loc["no release"]

    figure = style.plt.figure(figsize=(FULL_WIDTH, 4.3))
    single_overpasses = figure.add_axes((0.072, 0.11, 0.40, 0.72))
    draw_overpasses(single_overpasses, overpasses, class_means, without_release.localized)
    classes = figure.add_axes((0.735, 0.42, 0.205, 0.50))
    cataloged = figure.add_axes((0.735, 0.085, 0.205, 0.235))
    rows_b = class_rows(class_means, without_release)
    rows_c = cataloged_rows()
    draw_rows(classes, rows_b)
    classes.tick_params(labelbottom=False)
    draw_rows(cataloged, rows_c)
    cataloged.set_xlabel("Localized (%)")
    write_panel_title(classes, "b", "Metered releases")
    write_panel_title(cataloged, "c", "Overpasses near cataloged plumes")

    save_overpasses(overpasses)
    save_rows(rows_b, "3b", "rate_class")
    save_rows(rows_c, "3c")
    style.save_figure(figure, "3")


if __name__ == "__main__":
    main()
