"""Figure S8: replacement of the reference images.

Reads effects_209_sites.csv and effects_148_overpasses.csv in
data/results/09_reference_replacement. Writes work/figures/Figure_S8.pdf and
data/source_data/Figure_S8a.csv to Figure_S8d.csv: changed decisions, effect of averaging five
scores, localized detections, and images never localized.
"""
import pandas as pd

import style
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, NAVY, ORANGE, select_one

FOLDER = results("09_reference_replacement")
SINGLE = "best single reference"
MEAN = "mean of five scores"
THRESHOLDS = {
    SINGLE: "published 0.5 or calibrated single-reference threshold",
    MEAN: "calibrated for the mean",
    f"{MEAN} - {SINGLE}": "calibrated for the mean",
}

ROWS = [
    {"detector": "MARS-S2L", "height": 7, "label": "Injected plumes", "sample": "209 sites",
     "condition": "simulated plumes, 1-3 t/h"},
    {"detector": "MARS-S2L", "height": 6, "label": "No plume added", "sample": "209 sites",
     "condition": "nothing added"},
    {"detector": "MARS-S2L", "height": 5, "label": "Field overpasses",
     "sample": "148 cataloged overpasses with ten references", "condition": "catalog day"},
    {"detector": "MBMP", "height": 2, "label": "Injected plumes", "sample": "209 sites",
     "condition": "simulated plumes, 1-3 t/h"},
    {"detector": "MBMP", "height": 1, "label": "No plume added", "sample": "209 sites",
     "condition": "nothing added"},
    {"detector": "MBMP", "height": 0, "label": "Field overpasses",
     "sample": "148 cataloged overpasses with ten references", "condition": "catalog day"},
]
DETECTOR_HEADINGS = [
    {"text": "MARS-S2L", "height": 7.95},
    {"text": "MBMP detector", "height": 2.95},
]

PAIR_PANELS = [
    {"panel": "a", "box": (0.175, 0.60, 0.315, 0.315), "measure": "changed decisions",
     "column": "changed_decisions", "x_limits": (-0.6, 24),
     "x_label": "Decisions that change after full\nreplacement of references (%)"},
    {"panel": "c", "box": (0.175, 0.105, 0.315, 0.315), "measure": "localized",
     "column": "localized", "x_limits": (-1, 40),
     "x_label": "Localized detections or responses (%)"},
    {"panel": "d", "box": (0.675, 0.105, 0.315, 0.315), "measure": "never localized with any set",
     "column": "never_localized", "x_limits": (40, 102),
     "x_label": "Never localized with any\nof 252 reference sets (%)"},
]


def effect(effects, row, rule, measure):
    return select_one(effects, sample=row["sample"], condition=row["condition"],
                      detector=row["detector"], rule=rule, threshold_type=THRESHOLDS[rule],
                      measure=measure)


def spatial_interval(values):
    """The article gives intervals from resampling spatial groups."""
    return {"estimate": values.estimate, "low": values.group_low, "high": values.group_high}


def draw_pairs(axes, panel, effects):
    """Panels a, c and d: the best single reference joined with the mean of five scores."""
    drawn = []
    for row in ROWS:
        single = effect(effects, row, SINGLE, panel["measure"])
        mean = effect(effects, row, MEAN, panel["measure"])
        upper, lower = row["height"] + 0.16, row["height"] - 0.16
        axes.plot([100 * single.estimate, 100 * mean.estimate], [upper, lower], color=GREY, lw=0.8,
                  zorder=1)
        axes.plot(100 * single.estimate, upper, "o", mfc="white", mec=ORANGE, mew=1.2, ms=5.5,
                  zorder=3)
        axes.plot(100 * mean.estimate, lower, "s", color=BLUE, ms=5.2, zorder=2)
        for rule, values in {SINGLE: single, MEAN: mean}.items():
            drawn.append({"detector": row["detector"], "images": row["label"], "rule": rule,
                          **spatial_interval(values)})
    axes.set(xlim=panel["x_limits"], xlabel=panel["x_label"])
    drawn = pd.DataFrame(drawn)
    source = drawn[["detector", "images", "rule"]]
    style.save_source_data(source.join(style.interval_in_percent(drawn, panel["column"])),
                           f"S8{panel['panel']}")


def draw_effect_of_averaging(axes, effects):
    """Panel b."""
    drawn = []
    for row in ROWS:
        values = effect(effects, row, f"{MEAN} - {SINGLE}", "changed decisions")
        values = spatial_interval(values)
        prespecified = row["detector"] == "MBMP" and row["label"] == "Injected plumes"
        style.point_with_interval(
            axes, row["height"], values, NAVY if prespecified else GREY,
            marker="o" if prespecified else "s", filled=prespecified,
            size=5.5 if prespecified else 5, line_width=1.8 if prespecified else 1.3)
        drawn.append({"detector": row["detector"], "images": row["label"],
                      "prespecified_test": prespecified, **values})
    axes.axvline(0, color=NAVY, lw=0.8)
    axes.set(xlim=(-18, 6), xticks=(-15, -10, -5, 0, 5),
             xlabel="Change with averaging\n(percentage points, spatial intervals)")
    drawn = pd.DataFrame(drawn)
    source = drawn[["detector", "images", "prespecified_test"]]
    interval = style.interval_in_percent(drawn, "change_of_changed_decisions", "percentage_points")
    style.save_source_data(source.join(interval), "S8b")


def format_axes(axes, letter):
    axes.set(yticks=[row["height"] for row in ROWS], ylim=(-0.7, 8.2))
    axes.set_yticklabels([row["label"] for row in ROWS])
    axes.tick_params(axis="y", length=0)
    for heading in DETECTOR_HEADINGS:
        style.write_group_name(axes, heading["height"], heading["text"], -0.03, fontweight="bold")
    style.light_grid(axes, "x")
    style.panel_letter(axes, letter, -84, 4)


def draw_legends(figure):
    rules = [style.symbol("o", None, 5.5, ls="", mfc="white", mec=ORANGE, mew=1.2),
             style.symbol("s", BLUE, 5.2, ls="")]
    tests = [style.symbol("o", NAVY, 5.5, lw=1.8), style.symbol("s", GREY, 5, mfc="white", lw=1.3)]
    figure.legend(rules, ["Best single reference", "Mean of five scores"], loc="upper left",
                  bbox_to_anchor=(0.03, 0.995), ncols=2, columnspacing=1.4, handletextpad=0.2)
    figure.legend(tests, ["Prespecified test", "Benchmark or exploratory"], loc="upper left",
                  bbox_to_anchor=(0.55, 0.995), ncols=2, columnspacing=1.2, handletextpad=0.5)


def main():
    effects = pd.concat([pd.read_csv(FOLDER / "effects_209_sites.csv"),
                         pd.read_csv(FOLDER / "effects_148_overpasses.csv")])
    figure = style.plt.figure(figsize=(FULL_WIDTH, 4.7))
    axes = {"a": figure.add_axes(PAIR_PANELS[0]["box"]),
            "b": figure.add_axes((0.675, 0.60, 0.315, 0.315)),
            "c": figure.add_axes(PAIR_PANELS[1]["box"]),
            "d": figure.add_axes(PAIR_PANELS[2]["box"])}
    for panel in PAIR_PANELS:
        draw_pairs(axes[panel["panel"]], panel, effects)
    draw_effect_of_averaging(axes["b"], effects)
    for letter, panel_axes in axes.items():
        format_axes(panel_axes, letter)
    draw_legends(figure)
    style.save_figure(figure, "S8")


if __name__ == "__main__":
    main()
