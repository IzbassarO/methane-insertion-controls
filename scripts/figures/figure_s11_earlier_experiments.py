"""Figure S11: mean of five scores against the best single reference in earlier experiments.

Reads earlier_209_sites_test.csv and earlier_133_sites_hypotheses.csv in
data/results/09_reference_replacement, and data/results/03_cataloged_overpasses/hypotheses.csv.
Writes work/figures/Figure_S11.pdf and data/source_data/Figure_S11.csv.
"""
import pandas as pd

import style
from insertion_controls.paths import results
from style import NAVY

REFERENCES = results("09_reference_replacement")
CATALOGED = results("03_cataloged_overpasses")


def interval(row, estimate, low, high):
    return {"estimate": row[estimate], "low": row[low], "high": row[high]}


def read_studies():
    """Studies from top to bottom, each with its outcomes. Study 1 has intervals over sites."""
    first = pd.read_csv(REFERENCES / "earlier_209_sites_test.csv")
    first = first.set_index(["threshold_type", "measure"])
    second = pd.read_csv(REFERENCES / "earlier_133_sites_hypotheses.csv").set_index("hypothesis")
    field = pd.read_csv(CATALOGED / "hypotheses.csv")
    # The first of the two hypotheses compares the mean with the best single reference.
    averaging_in_field = field.iloc[0]

    def over_sites(threshold, measure):
        return interval(first.loc[(threshold, measure)], "estimate", "low", "high")

    def over_groups(hypothesis):
        return interval(second.loc[hypothesis], "estimate", "group_low", "group_high")

    return [
        {"study": "Study 1: 209 sites, any date", "outcomes": [
            {"label": "Decisions that change, threshold 0.5", "criterion_met": True,
             "values": over_sites("threshold 0.5", "changed decisions")},
            {"label": "Localized detections, threshold 0.5", "criterion_met": True,
             "values": over_sites("threshold 0.5", "localized")},
            {"label": "Decisions that change, calibrated threshold", "criterion_met": True,
             "values": over_sites("calibrated threshold", "changed decisions")},
            {"label": "Localized detections, calibrated threshold", "criterion_met": False,
             "values": over_sites("calibrated threshold", "localized")}]},
        {"study": "Study 2: 133 sites, earlier dates only", "outcomes": [
            {"label": "Localized detections, calibrated threshold", "criterion_met": False,
             "values": over_groups("H1")},
            {"label": "Localized detections, threshold 0.5", "criterion_met": True,
             "values": over_groups("H2")},
            {"label": "Missed with every three of five, threshold 0.5", "criterion_met": True,
             "values": over_groups("H3")}]},
        {"study": "Field: 153 locations", "outcomes": [
            {"label": "Localized responses, threshold 0.5", "criterion_met": False,
             "values": interval(averaging_in_field, "estimate", "group_low", "group_high")}]},
    ]


def draw(axes, studies):
    height, heights, labels = 0, [], []
    for study in studies:
        style.write_group_name(axes, height, study["study"], -0.03, fontweight="bold")
        height -= 1
        for outcome in study["outcomes"]:
            values = outcome["values"]
            style.point_with_interval(axes, height, values, NAVY, filled=outcome["criterion_met"])
            text = (f"{100 * values['estimate']:+.1f} "
                    f"[{100 * values['low']:.1f}, {100 * values['high']:.1f}]").replace("-", "−")
            style.write_beside(axes, height, text)
            heights.append(height)
            labels.append(outcome["label"])
            height -= 1
        height -= 0.4
    axes.axvline(0, color=NAVY, lw=0.8)
    lowest = heights[-1]
    axes.set(yticks=heights, yticklabels=labels, ylim=(lowest - 0.7, 0.6), xlim=(-14, 10),
             xlabel="Mean of five − best single reference\n(percentage points)")
    axes.tick_params(axis="y", length=0)
    style.light_grid(axes, "x")


def save_table(studies):
    rows = [{"study": study["study"], "outcome": outcome["label"],
             "prespecified_criterion_met": outcome["criterion_met"], **outcome["values"]}
            for study in studies for outcome in study["outcomes"]]
    rows = pd.DataFrame(rows)
    difference = style.interval_in_percent(rows, "difference", "percentage_points")
    source = rows[["study", "outcome", "prespecified_criterion_met"]]
    style.save_source_data(source.join(difference), "S11")


def main():
    studies = read_studies()
    figure = style.plt.figure(figsize=(6.2, 3.7))
    draw(figure.add_axes((0.435, 0.14, 0.34, 0.84)), studies)
    save_table(studies)
    style.save_figure(figure, "S11")


if __name__ == "__main__":
    main()
