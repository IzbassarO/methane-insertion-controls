"""Figure S10: alerts near cataloged plumes.

Reads data/results/03_cataloged_overpasses/alerts_and_checks.csv. Writes
work/figures/Figure_S10.pdf and data/source_data/Figure_S10a.csv (alerts removed and added when the
five most recent references are replaced by the next five) and Figure_S10b.csv (overpasses to
review per 100).
"""
import pandas as pd

import style
from insertion_controls.paths import results
from style import BLUE, NAVY, ORANGE

HATCH = "/////"
RULES = [
    {"detector": "MARS-S2L", "item": "best single reference", "label": "MARS-S2L,\nsingle"},
    {"detector": "MARS-S2L", "item": "mean of five scores", "label": "MARS-S2L,\nmean"},
    {"detector": "MBMP", "item": "best single reference", "label": "MBMP,\nsingle"},
    {"detector": "MBMP", "item": "mean of five scores", "label": "MBMP,\nmean"},
]
DAYS = [
    {"detector": "MARS-S2L", "item": "catalog day", "label": "MARS-S2L,\ncatalog day"},
    {"detector": "MARS-S2L", "item": "earlier day", "label": "MARS-S2L,\nearlier day"},
    {"detector": "MBMP", "item": "catalog day", "label": "MBMP,\ncatalog day"},
    {"detector": "MBMP", "item": "earlier day", "label": "MBMP,\nearlier day"},
]
HEIGHTS = (3, 2, 1, 0)


def draw_turnover(axes, table):
    """Panel a."""
    for height, row in zip(HEIGHTS, RULES):
        counts = table.loc[(row["detector"], row["item"])]
        axes.barh(height, -counts.removed, color="white", edgecolor=ORANGE, hatch=HATCH,
                  height=0.56, lw=0.8)
        axes.barh(height, counts.added, color=ORANGE, height=0.56)
        axes.text(-counts.removed - 0.8, height, f"{counts.removed:.0f}", ha="right", va="center")
        axes.text(counts.added + 0.8, height, f"{counts.added:.0f}", ha="left", va="center")
    axes.axvline(0, color=NAVY, lw=0.8)
    axes.set(yticks=HEIGHTS, yticklabels=[row["label"] for row in RULES], xlim=(-20, 20),
             xticks=(-15, 0, 15), ylim=(-0.6, 3.6), xlabel="Alerts among 148 overpasses")
    axes.set_xticklabels(["15", "0", "15"])
    axes.text(-1, 3.68, "removed", ha="right", va="bottom")
    axes.text(1, 3.68, "added", ha="left", va="bottom")
    axes.tick_params(axis="y", length=0)
    style.panel_letter(axes, "a", -54, 6)


def draw_reviews(axes, table):
    """Panel b: every scene with an alert from any of the five references would be checked."""
    for height, row in zip(HEIGHTS, DAYS):
        rates = table.loc[(row["detector"], row["item"])]
        alerts, extra = rates.alerts_per_100, rates.extra_per_100
        axes.barh(height, alerts, color=BLUE, height=0.56, label="alerts, best single reference")
        axes.barh(height, extra, left=alerts, color="white", edgecolor=BLUE, hatch=HATCH,
                  height=0.56, lw=0.8, label="extra checks")
        axes.text(alerts + extra + 1.2, height, f"+{extra:.1f}", va="center")
    axes.set(yticks=HEIGHTS, yticklabels=[row["label"] for row in DAYS], xlim=(0, 52),
             ylim=(-0.6, 3.6), xticks=(0, 20, 40), xlabel="Overpasses to review per 100")
    handles, labels = axes.get_legend_handles_labels()
    axes.legend(handles[:2], labels[:2], loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=1,
                labelspacing=0.2, handletextpad=0.5)
    axes.tick_params(axis="y", length=0)
    style.light_grid(axes, "x")
    style.panel_letter(axes, "b", -60, 6)


def save_tables(table):
    turnover = table.loc[[(row["detector"], row["item"]) for row in RULES]].reset_index()
    turnover = turnover.rename(columns={
        "item": "rule", "removed": "alerts_removed", "added": "alerts_added",
        "unchanged_alerts": "alerts_unchanged"})
    counts = ["alerts_removed", "alerts_added", "alerts_unchanged"]
    turnover[counts] = turnover[counts].astype(int)
    style.save_source_data(turnover[["detector", "rule", *counts]], "S10a")

    reviews = table.loc[[(row["detector"], row["item"]) for row in DAYS]].reset_index()
    reviews = reviews.rename(columns={
        "item": "images", "alerts_per_100": "alerts_per_100_overpasses",
        "extra_per_100": "extra_checks_per_100_overpasses",
        "union_per_100": "all_reviews_per_100_overpasses"})
    rates = ["alerts_per_100_overpasses", "extra_checks_per_100_overpasses",
             "all_reviews_per_100_overpasses"]
    style.save_source_data(reviews[["detector", "images", *rates]].round(4), "S10b")


def main():
    table = pd.read_csv(results("03_cataloged_overpasses") / "alerts_and_checks.csv")
    table = table.set_index(["detector", "item"])
    figure = style.plt.figure(figsize=(6.2, 2.6))
    draw_turnover(figure.add_axes((0.13, 0.185, 0.30, 0.66)), table)
    draw_reviews(figure.add_axes((0.62, 0.185, 0.33, 0.66)), table)
    save_tables(table)
    style.save_figure(figure, "S10")


if __name__ == "__main__":
    main()
