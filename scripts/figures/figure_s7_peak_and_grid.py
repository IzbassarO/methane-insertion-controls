"""Figure S7: absorption peak and 20 m grid.

Reads equal_peak_shares.csv and share_outside_grid_by_site.csv in data/results/04_texture_controls.
Writes work/figures/Figure_S7.pdf and data/source_data/Figure_S7a.csv (localized detections when
the peak reduction of B12 is made equal) and Figure_S7b.csv (share of the change outside the 20 m
grid by site).
"""
import numpy as np
import pandas as pd

import style
from insertion_controls.names import (
    AVERAGING_20M, INJECTION_10M, NOTHING_ADDED, RESPONSE_10M, SENSOR_CONSISTENT,
    compatible_part_label, incompatible_part_label)
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, LIGHT, NAVY, ORANGE, select

FOLDER = results("04_texture_controls")
JITTER_SEED = 20261226

PEAKS = [
    {"label": "10 m injection", "image": INJECTION_10M, "color": ORANGE, "filled": True},
    {"label": "its grid-compatible part,\npeak raised to 10 m injection",
     "image": f"{compatible_part_label(INJECTION_10M)}, peak of {INJECTION_10M}", "color": ORANGE,
     "filled": False},
    {"label": "sensor-consistent,\npeak raised to 10 m injection",
     "image": f"{SENSOR_CONSISTENT}, peak of {INJECTION_10M}", "color": BLUE, "filled": False},
    {"label": "10 m injection,\npeak lowered to sensor-consistent",
     "image": f"{INJECTION_10M}, peak of {SENSOR_CONSISTENT}", "color": ORANGE, "filled": False},
    {"label": "sensor-consistent", "image": SENSOR_CONSISTENT, "color": BLUE, "filled": True},
    {"heading": "No methane:"},
    {"label": "incompatible part of\n10 m injection",
     "image": incompatible_part_label(INJECTION_10M),
     "color": NAVY, "filled": True},
    {"label": "incompatible part of\n10 m response", "image": incompatible_part_label(RESPONSE_10M),
     "color": NAVY, "filled": True},
    {"label": "nothing added", "image": NOTHING_ADDED, "color": GREY, "filled": False},
]

INSERTIONS = [
    {"label": "10 m injection", "insertion": INJECTION_10M, "color": ORANGE},
    {"label": "10 m response", "insertion": RESPONSE_10M, "color": GREY},
    {"label": "insertion routine of the\ndetector, plume rotated",
     "insertion": "insertion routine of the detector, plume rotated", "color": NAVY},
    {"label": "insertion routine of the\ndetector, not rotated",
     "insertion": "insertion routine of the detector, not rotated", "color": NAVY},
    {"label": "20 m averaging", "insertion": AVERAGING_20M, "color": GREY},
    {"label": "sensor-consistent", "insertion": SENSOR_CONSISTENT, "color": BLUE},
]


def draw_peaks(axes, shares):
    """Panel a."""
    top = len(PEAKS) - 1
    for position, row in enumerate(PEAKS):
        height = top - position
        if "heading" in row:
            axes.axhline(height, color=LIGHT, lw=0.8)
            style.write_group_name(axes, height, row["heading"], color=GREY)
            continue
        values = shares.loc[row["image"]].rename({"share": "estimate"})
        style.point_with_interval(axes, height, values, row["color"], filled=row["filled"],
                                  limits=(0, 100))
        style.write_beside(axes, height, f"{100 * values.estimate:.1f}", 1.04)
    axes.set(xlim=(0, 100), xticks=(0, 50, 100), xlabel="Localized (%), 76 sites")
    style.label_rows(axes, [row.get("label") for row in PEAKS])
    style.light_grid(axes, "x")
    style.panel_letter(axes, "a", -138, 4)

    drawn = shares.loc[[row["image"] for row in PEAKS if "image" in row]].reset_index()
    drawn = drawn.rename(columns={"share": "estimate"})
    counts = pd.DataFrame({"image": drawn.image, "sites": drawn.images,
                           "localized_images": drawn.localized})
    style.save_source_data(counts.join(style.interval_in_percent(drawn)), "S7a")


def draw_outside_grid(axes, table):
    """Panel b: one circle per site, and the mean as a vertical bar."""
    random = np.random.default_rng(JITTER_SEED)
    top = len(INSERTIONS) - 1
    drawn = []
    for position, row in enumerate(INSERTIONS):
        height = top - position
        percent = 100 * select(table, insertion=row["insertion"]).share_outside_grid
        percent = np.sort(percent.values)
        # Circles are moved up or down at random only to keep them apart.
        shifted = height + random.uniform(-0.16, 0.16, len(percent))
        axes.plot(percent, shifted, "o", ms=2.2, mfc="none", mec=row["color"], mew=0.5, alpha=0.8)
        mean = percent.mean()
        axes.plot([mean, mean], [height - 0.3, height + 0.3], color=row["color"], lw=2)
        style.write_beside(axes, height, f"{mean:.1f}", 1.04)
        drawn.append(pd.DataFrame({"insertion": row["insertion"],
                                   "outside_20m_grid_percent": percent.round(4)}))
    axes.set(xlim=(1, 45), xscale="log", xlabel="Outside the 20 m grid (%), 40 sites")
    style.label_rows(axes, [row["label"] for row in INSERTIONS])
    axes.set_xticks([1, 2, 5, 10, 20, 40])
    axes.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    axes.xaxis.set_minor_locator(style.plt.NullLocator())
    style.light_grid(axes, "x")
    style.panel_letter(axes, "b", -112, 4)
    style.save_source_data(pd.concat(drawn), "S7b")


def main():
    shares = pd.read_csv(FOLDER / "equal_peak_shares.csv").set_index("image")
    outside_grid = pd.read_csv(FOLDER / "share_outside_grid_by_site.csv")
    figure = style.plt.figure(figsize=(FULL_WIDTH, 3.35))
    draw_peaks(figure.add_axes((0.285, 0.125, 0.20, 0.78)), shares)
    draw_outside_grid(figure.add_axes((0.745, 0.125, 0.195, 0.78)), outside_grid)
    style.save_figure(figure, "S7")


if __name__ == "__main__":
    main()
