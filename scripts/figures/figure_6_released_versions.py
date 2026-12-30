"""Figure 6: the same images scored with networks trained with and without simulated plumes.

Reads data/results/07_released_versions/shares_and_differences.csv. Writes
work/figures/Figure_6.pdf and data/source_data/Figure_6a.csv (MARS-S2L) and Figure_6b.csv (CH4Net).
"""
import pandas as pd

import style
from insertion_controls.names import (
    CH4NET_WITH_SIMULATION, CH4NET_WITHOUT_SIMULATION, COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE,
    INJECTION_10M, MARS_S2L_WITHOUT_SIMULATION, NOTHING_ADDED, PUBLISHED_NETWORK, SENSOR_CONSISTENT,
    incompatible_part_label)
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, LIGHT, ORANGE, select

IMAGES = [
    {"label": "10 m injection", "image": INJECTION_10M},
    {"label": "Sensor-consistent injection", "image": SENSOR_CONSISTENT},
    {"heading": "No methane:"},
    {"label": "Incompatible part of 10 m injection",
     "image": incompatible_part_label(INJECTION_10M)},
    {"label": "Incompatible texture", "image": INCOMPATIBLE_TEXTURE},
    {"label": "same, in a disk", "image": f"{INCOMPATIBLE_TEXTURE} in a disk"},
    {"label": "same, in B12 only", "image": f"{INCOMPATIBLE_TEXTURE} in B12 only"},
    {"label": "Compatible texture", "image": COMPATIBLE_TEXTURE},
    {"label": "same, amplitude × 2", "image": f"{COMPATIBLE_TEXTURE}, amplitude x2"},
    {"label": "same, amplitude × 4", "image": f"{COMPATIBLE_TEXTURE}, amplitude x4"},
    {"label": "same, amplitude × 8", "image": f"{COMPATIBLE_TEXTURE}, amplitude x8"},
    {"label": "Nothing added", "image": NOTHING_ADDED},
]

WITH_SIMULATION = {"color": ORANGE, "marker": "o", "filled": True, "shift": 0.17}
WITHOUT_SIMULATION = {"color": BLUE, "marker": "s", "filled": False, "shift": -0.17}
DETECTORS = [
    {"panel": "a", "title": "MARS-S2L (two images)", "left": 0.3, "letter_right": -148,
     "networks": {PUBLISHED_NETWORK: WITH_SIMULATION,
                  MARS_S2L_WITHOUT_SIMULATION: WITHOUT_SIMULATION}},
    {"panel": "b", "title": "CH4Net (one image)", "left": 0.655, "letter_right": -10,
     "networks": {CH4NET_WITH_SIMULATION: WITH_SIMULATION,
                  CH4NET_WITHOUT_SIMULATION: WITHOUT_SIMULATION}},
]


def draw_detector(axes, detector, shares, with_labels):
    top = len(IMAGES) - 1
    drawn = []
    for position, row in enumerate(IMAGES):
        height = top - position
        if "heading" in row:
            axes.axhline(height, color=LIGHT, lw=0.8)
            heading_height, heading = height, row["heading"]
            continue
        for network, look in detector["networks"].items():
            values = shares.loc[(network, row["image"])]
            style.point_with_interval(axes, height + look["shift"], values, look["color"],
                                      look["marker"], look["filled"], size=4.8)
            drawn.append({"network": network, "image": row["image"], **values})
    axes.set(xlim=(-2, 102), xticks=(0, 25, 50, 75, 100), xlabel="Localized detections (%)")
    style.label_rows(axes, [row.get("label") for row in IMAGES])
    axes.set_title(detector["title"], pad=4)
    style.light_grid(axes, "x")
    style.panel_letter(axes, detector["panel"], detector["letter_right"], 4)
    if with_labels:
        style.write_group_name(axes, heading_height, heading, color=GREY)
    else:
        axes.set_yticklabels([])

    drawn = pd.DataFrame(drawn)
    counts = pd.DataFrame({"network": drawn.network, "image": drawn.image, "images": drawn.sites,
                           "localized_images": drawn["count"].astype(int)})
    style.save_source_data(counts.join(style.interval_in_percent(drawn)), f"6{detector['panel']}")


def main():
    shares = pd.read_csv(results("07_released_versions") / "shares_and_differences.csv")
    shares = select(shares, measure="localized", kind="share").set_index(["network", "image"])
    figure = style.plt.figure(figsize=(FULL_WIDTH, 3.35))
    for detector in DETECTORS:
        axes = figure.add_axes((detector["left"], 0.125, 0.33, 0.725))
        draw_detector(axes, detector, shares, with_labels=detector["panel"] == "a")
    figure.legend([style.symbol("o", ORANGE, 4.8), style.symbol("s", BLUE, 4.8, mfc="white")],
                  ["trained with simulated plumes", "trained without simulated plumes"],
                  loc="upper center", bbox_to_anchor=(0.64, 1.0), ncols=2, columnspacing=2)
    style.save_figure(figure, "6")


if __name__ == "__main__":
    main()
