"""Figure S9: decisions with fewer than five references at 173 field overpasses.

Reads data/results/09_reference_replacement/number_of_references.csv. Writes
work/figures/Figure_S9.pdf and data/source_data/Figure_S9a.csv (alerts), Figure_S9b.csv (localized
responses) and Figure_S9c.csv (decisions that differ from those with all five references).
"""
import pandas as pd

import style
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, select

SINGLE = "best single reference"
MEAN = "mean of scores, calibrated threshold"

CURVES = [
    {"detector": "MARS-S2L", "rule": SINGLE, "label": "MARS-S2L, best single", "color": BLUE,
     "marker": "o", "face": "white", "line": "--"},
    {"detector": "MARS-S2L", "rule": MEAN, "label": "MARS-S2L, mean", "color": BLUE,
     "marker": "o", "face": BLUE, "line": "-"},
    {"detector": "MBMP", "rule": SINGLE, "label": "MBMP, best single", "color": GREY,
     "marker": "s", "face": "white", "line": "--"},
    {"detector": "MBMP", "rule": MEAN, "label": "MBMP, mean", "color": GREY,
     "marker": "s", "face": GREY, "line": "-"},
]

PANELS = [
    {"panel": "a", "left": 0.075, "column": "alert", "y_label": "Alerts (%)",
     "name": "alerts_percent"},
    {"panel": "b", "left": 0.405, "column": "localized", "y_label": "Localized responses (%)",
     "name": "localized_percent"},
    {"panel": "c", "left": 0.74, "column": "changed_against_five",
     "y_label": "Decisions unlike those\nwith five references (%)",
     "name": "decisions_unlike_five_references_percent"},
]


def draw_panel(axes, panel, table):
    drawn = []
    for curve in CURVES:
        rows = select(table, detector=curve["detector"], rule=curve["rule"])
        rows = rows.sort_values("references_used")
        axes.plot(rows.references_used, 100 * rows[panel["column"]], color=curve["color"],
                  marker=curve["marker"], mfc=curve["face"], ls=curve["line"], ms=4.5, lw=1,
                  label=curve["label"])
        drawn.append(rows)
    axes.set(xlabel="References available", ylabel=panel["y_label"], xticks=range(1, 6),
             ylim=(-0.5, None))
    style.light_grid(axes, "y")
    drawn = pd.concat(drawn)
    source = drawn[["detector", "rule", "references_used"]]
    percent = style.in_percent(drawn, {panel["column"]: panel["name"]})
    style.save_source_data(source.join(percent), f"S9{panel['panel']}")


def main():
    table = pd.read_csv(results("09_reference_replacement") / "number_of_references.csv")
    table = select(table, condition="catalog day")
    figure = style.plt.figure(figsize=(FULL_WIDTH, 2.7))
    all_axes = [figure.add_axes((panel["left"], 0.175, 0.24, 0.66)) for panel in PANELS]
    for axes, panel in zip(all_axes, PANELS):
        draw_panel(axes, panel, table)
    figure.legend(*all_axes[0].get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(0.53, 0.995), ncols=4, columnspacing=2)
    for axes, panel in zip(all_axes, PANELS):
        style.panel_letter(axes, panel["panel"], -32, 3)
    style.save_figure(figure, "S9")


if __name__ == "__main__":
    main()
