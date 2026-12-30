"""Figure S3: results by wind regime at 1.5 t/h.

Reads data/results/01_injection_pathways/differences.csv. Writes work/figures/Figure_S3.pdf and
data/source_data/Figure_S3a.csv (localized detections for the four pathways) and Figure_S3b.csv
(10 m injection minus sensor-consistent injection, with 95% intervals).
"""
import numpy as np
import pandas as pd

import style
from insertion_controls.names import (
    AVERAGING_20M, INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT)
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, NAVY, ORANGE, select

SPEED_AXIS = {"xlabel": "Transport speed (m s$^{-1}$)", "xlim": (0.4, 4.9)}


def read_differences():
    """10 m injection minus each other pathway in the ten wind regimes, by transport speed."""
    table = pd.read_csv(results("01_injection_pathways") / "differences.csv")
    table = select(table, experiment="main", subset_type="regime", measure="localized",
                   rate_kg_h=1500)
    return {
        other: select(table, contrast=f"{INJECTION_10M} - {other}").sort_values(
            "transport_speed_m_s")
        for other in (SENSOR_CONSISTENT, AVERAGING_20M, RESPONSE_10M)}


def draw_shares(axes, differences):
    """Panel a. In a difference, "first" and "second" are the shares of its two pathways."""
    curves = [
        {"pathway": INJECTION_10M, "label": "10 m injection", "color": ORANGE, "marker": "^",
         "face": ORANGE, "shares": differences[SENSOR_CONSISTENT]["first"]},
        {"pathway": RESPONSE_10M, "label": "10 m response", "color": GREY, "marker": "D",
         "face": "white", "shares": differences[RESPONSE_10M]["second"]},
        {"pathway": AVERAGING_20M, "label": "20 m averaging", "color": GREY, "marker": "s",
         "face": GREY, "shares": differences[AVERAGING_20M]["second"]},
        {"pathway": SENSOR_CONSISTENT, "label": "Sensor-consistent", "color": BLUE, "marker": "o",
         "face": BLUE, "shares": differences[SENSOR_CONSISTENT]["second"]},
    ]
    regimes = differences[SENSOR_CONSISTENT]
    source = pd.DataFrame({"wind_regime": regimes.subset.values,
                           "transport_speed_m_s": regimes.transport_speed_m_s.values})
    for curve in curves:
        axes.plot(regimes.transport_speed_m_s, 100 * curve["shares"].values, color=curve["color"],
                  marker=curve["marker"], mfc=curve["face"], ms=4.5, lw=1, label=curve["label"])
        column = curve["pathway"].replace("10 m", "10m").replace("20 m", "20m")
        column = column.replace(" ", "_").replace("-", "_")
        source[f"{column}_percent"] = (100 * curve["shares"].values).round(4)
    axes.set(ylabel="Localized detections (%)", ylim=(0, 104), **SPEED_AXIS)
    style.save_source_data(source, "S3a")


def draw_difference(axes, difference):
    """Panel b."""
    lengths = [difference.estimate - difference.low, difference.high - difference.estimate]
    axes.errorbar(difference.transport_speed_m_s, 100 * difference.estimate,
                  yerr=100 * np.array(lengths), fmt="o", color=NAVY, ms=4.5, elinewidth=0.9,
                  capsize=2)
    axes.axhline(10, color=GREY, lw=0.8, ls=style.DASHED)
    axes.text(4.85, 11.5, "10-point margin", color=GREY, ha="right")
    axes.set(ylabel="10 m injection − sensor-\nconsistent (percentage points)", ylim=(0, 90),
             **SPEED_AXIS)
    source = difference[["subset", "transport_speed_m_s", "sites"]].rename(
        columns={"subset": "wind_regime"})
    interval = style.interval_in_percent(difference, "difference", "percentage_points")
    style.save_source_data(source.join(interval), "S3b")


def main():
    differences = read_differences()
    figure = style.plt.figure(figsize=(FULL_WIDTH, 2.85))
    shares = figure.add_axes((0.08, 0.175, 0.38, 0.67))
    difference = figure.add_axes((0.6, 0.175, 0.38, 0.67))
    draw_shares(shares, differences)
    figure.legend(*shares.get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(0.53, 0.995), ncols=4, columnspacing=2.2, handletextpad=0.4)
    draw_difference(difference, differences[SENSOR_CONSISTENT])
    style.light_grid(shares, "y")
    style.light_grid(difference, "y")
    style.panel_letter(shares, "a", -32, 3)
    style.panel_letter(difference, "b", -46, 3)
    style.save_figure(figure, "S3")


if __name__ == "__main__":
    main()
