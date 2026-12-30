"""Figure 2: localized detections after injection of the same plumes in different ways.

Reads the shares, differences and hypotheses in data/results/01_injection_pathways. Writes
work/figures/Figure_2.pdf and data/source_data/Figure_2a.csv (emission rates), Figure_2b.csv
(sources of plume fields) and Figure_2c.csv (paired differences with 95% intervals).
"""
import numpy as np
import pandas as pd

import style
from insertion_controls.names import (
    AVERAGING_20M, INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT)
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, NAVY, ORANGE, select_one

FOLDER = results("01_injection_pathways")
BARS = {"elinewidth": 0.9, "capsize": 2, "capthick": 0.9}

# In the order of the legend; "shift" moves the symbols of one group apart.
PATHWAYS = {
    INJECTION_10M: {"label": "10 m injection", "color": ORANGE, "marker": "^", "face": ORANGE,
                    "shift": -0.27},
    RESPONSE_10M: {"label": "10 m response", "color": GREY, "marker": "D", "face": "white",
                   "shift": -0.09},
    AVERAGING_20M: {"label": "20 m averaging", "color": GREY, "marker": "s", "face": GREY,
                    "shift": 0.09},
    SENSOR_CONSISTENT: {"label": "Sensor-consistent", "color": BLUE, "marker": "o", "face": BLUE,
                        "shift": 0.27},
}

FIELD_SOURCES = {
    "main": "MethaNet\nLES",
    "MicroHH": "MicroHH\nLES",
    "Gaussian plume": "Gaussian",
    "WRF-LES": "WRF-LES\n(20 m cells)",
}


def draw_rates(axes, shares):
    """Panel a: all rates for the same five wind regimes, the only ones run at the other rates."""
    other_rates = shares[shares.experiment == "emission rate"]
    main_rate = shares[(shares.experiment == "main") & (shares.subset == "five regimes")]
    table = pd.concat([other_rates, main_rate]).sort_values("rate_kg_h")
    drawn = []
    for pathway in (INJECTION_10M, SENSOR_CONSISTENT):
        look = PATHWAYS[pathway]
        rows = table[table.pathway == pathway]
        drawn.append(rows)
        lengths = [rows.estimate - rows.low, rows.high.clip(upper=1) - rows.estimate]
        axes.errorbar(rows.rate_kg_h / 1000, 100 * rows.estimate, yerr=100 * np.array(lengths),
                      color=look["color"], marker=look["marker"], ms=4.5, lw=1.3, **BARS)
    axes.set(xlabel="Emission rate (t h$^{-1}$)", ylabel="Localized detections (%)",
             xlim=(0.6, 5.4), ylim=(0, 104), xticks=(1, 1.5, 2, 3, 5))
    axes.set_xticklabels(["1", "1.5", "2", "3", "5"])
    style.light_grid(axes, "y")
    style.panel_letter(axes, "a", -28, 4)

    drawn = pd.concat(drawn)
    source = pd.DataFrame({"pathway": drawn.pathway, "rate_t_h": drawn.rate_kg_h / 1000})
    style.save_source_data(source.join(style.interval_in_percent(drawn)), "2a")


def draw_field_sources(axes, shares):
    """Panel b."""
    drawn = []
    for position, experiment in enumerate(FIELD_SOURCES):
        rows = shares[(shares.experiment == experiment) & (shares.subset == "all")]
        drawn.append(rows)
        for _, row in rows.iterrows():
            look = PATHWAYS[row.pathway]
            lengths = [[100 * (row.estimate - row.low)], [100 * (min(row.high, 1) - row.estimate)]]
            axes.errorbar(position + look["shift"], 100 * row.estimate, yerr=lengths,
                          color=look["color"], marker=look["marker"], mfc=look["face"], ms=4.8,
                          lw=0, label=look["label"] if position == 0 else None, **BARS)
    axes.set(xticks=range(len(FIELD_SOURCES)), ylim=(0, 104), xlim=(-0.5, 3.5))
    axes.set_xticklabels(FIELD_SOURCES.values())
    style.light_grid(axes, "y")
    style.panel_letter(axes, "b", -28, 4)

    drawn = pd.concat(drawn)
    names = {"main": "MethaNet LES", "MicroHH": "MicroHH LES"}
    source = pd.DataFrame({"plume_fields": drawn.experiment.replace(names),
                           "pathway": drawn.pathway})
    style.save_source_data(source.join(style.interval_in_percent(drawn)), "2b")


def draw_legend(figure, axes):
    handles, labels = axes.get_legend_handles_labels()
    symbols = dict(zip(labels, handles))
    order = [look["label"] for look in PATHWAYS.values()]
    # The first element of an error bar is its symbol; the legend does not need the bar.
    figure.legend([symbols[label][0] for label in order], order, loc="upper center",
                  bbox_to_anchor=(0.53, 0.995), ncols=4, columnspacing=2.2, handletextpad=0.2,
                  handlelength=1.1)


def difference_rows():
    """Rows of panel c from top to bottom."""
    differences = pd.read_csv(FOLDER / "differences.csv")
    differences = differences[(differences.subset_type == "all")
                              & (differences.measure == "localized")]
    hypotheses = pd.read_csv(FOLDER / "hypotheses.csv").set_index("hypothesis")

    def difference(experiment, first, second, rate=1500):
        return select_one(differences, experiment=experiment, rate_kg_h=rate,
                          contrast=f"{first} - {second}")

    return [
        {"label": "10 m injection − sensor-consistent", "role": "Primary", "color": ORANGE,
         "values": difference("main", INJECTION_10M, SENSOR_CONSISTENT)},
        {"label": "10 m injection − 10 m response", "role": "Secondary", "color": NAVY,
         "values": difference("main", INJECTION_10M, RESPONSE_10M)},
        {"label": "10 m injection − 20 m averaging", "role": "Secondary", "color": NAVY,
         "values": difference("main", INJECTION_10M, AVERAGING_20M)},
        {"label": "Response effect − sampling effect", "role": "Secondary, not confirmed",
         "color": NAVY, "values": hypotheses.loc["S3"]},
        {"label": "Primary contrast, MicroHH fields", "role": "Secondary", "color": NAVY,
         "values": difference("MicroHH", INJECTION_10M, SENSOR_CONSISTENT)},
        # A stronger absorption acts like a higher rate: 1.5 t/h x 1.2 = 1.8 t/h.
        {"label": "Primary contrast, absorption × 1.2", "role": "Secondary, weakest case",
         "color": NAVY,
         "values": difference("absorption x1.2", INJECTION_10M, SENSOR_CONSISTENT, rate=1800)},
        {"label": "Primary contrast, WRF-LES fields", "role": "Descriptive", "color": GREY,
         "values": difference("WRF-LES", INJECTION_10M, SENSOR_CONSISTENT)},
        {"label": "20 m averaging − sensor-consistent", "role": "Descriptive", "color": GREY,
         "values": difference("main", AVERAGING_20M, SENSOR_CONSISTENT)},
    ]


def draw_differences(axes):
    """Panel c."""
    rows = difference_rows()
    top = len(rows) - 1
    for position, row in enumerate(rows):
        primary = row["role"] == "Primary"
        height = top - position
        values = row["values"]
        style.point_with_interval(
            axes, height, values, row["color"], marker="D" if primary else "o",
            filled=row["role"] != "Descriptive", size=6 if primary else 5,
            line_width=2 if primary else 1.3)
        text = (f"{100 * values.estimate:.1f} "
                f"[{100 * values.low:.1f}, {100 * values.high:.1f}]").replace("-", "−")
        style.write_beside(axes, height, text, 1.02, fontweight="bold" if primary else None)
    axes.axvline(0, color=NAVY, lw=0.8)
    axes.axvline(10, color=GREY, lw=0.8, ls=style.DASHED)
    axes.text(10, top + 0.58, "10-point margin", color=GREY, ha="center", va="bottom")
    axes.set(yticks=range(len(rows)), ylim=(-0.6, top + 0.6), xlim=(-6, 70),
             xlabel="Difference in localized detections (percentage points)")
    axes.set_yticklabels([row["label"] for row in reversed(rows)])
    axes.get_yticklabels()[top].set_fontweight("bold")
    axes.tick_params(axis="y", length=0)
    axes.spines["left"].set_visible(False)
    style.light_grid(axes, "x")
    style.panel_letter(axes, "c", -168, 6)

    values = pd.DataFrame([row["values"] for row in rows]).reset_index(drop=True)
    source = pd.DataFrame({"difference": [row["label"] for row in rows],
                           "role": [row["role"] for row in rows]})
    source = source.join(style.interval_in_percent(values, "difference", "percentage_points"))
    style.save_source_data(source, "2c")


def main():
    shares = pd.read_csv(FOLDER / "shares.csv")
    figure = style.plt.figure(figsize=(FULL_WIDTH, 5.35))
    rates = figure.add_axes((0.07, 0.575, 0.385, 0.345))
    field_sources = figure.add_axes((0.535, 0.575, 0.455, 0.345))
    differences = figure.add_axes((0.35, 0.075, 0.42, 0.375))
    draw_rates(rates, shares)
    draw_field_sources(field_sources, shares)
    draw_legend(figure, field_sources)
    draw_differences(differences)
    style.save_figure(figure, "2")


if __name__ == "__main__":
    main()
