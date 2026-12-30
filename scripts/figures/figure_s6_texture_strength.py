"""Figure S6: strength of the inserted texture.

Reads data/results/04_texture_controls/decisions.csv (one row per image). Writes
work/figures/Figure_S6.pdf and data/source_data/Figure_S6a.csv (images ordered by the largest
change of B12) and Figure_S6b.csv (localized detections in fifths of the images).
"""
import numpy as np
import pandas as pd

import style
from insertion_controls.names import (
    COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE, INJECTION_10M, incompatible_part_label)
from insertion_controls.paths import results
from style import FULL_WIDTH, GREY, NAVY, ORANGE, select

TEXTURES = [
    {"image": INCOMPATIBLE_TEXTURE, "label": "Incompatible texture", "color": NAVY, "marker": "o",
     "face": NAVY, "line": "-"},
    {"image": COMPATIBLE_TEXTURE, "label": "Compatible texture", "color": GREY, "marker": "s",
     "face": "white", "line": "--"},
    {"image": incompatible_part_label(INJECTION_10M),
     "label": "Incompatible part of\n10 m injection",
     "color": ORANGE, "marker": "D", "face": "white", "line": ":"},
]


def draw_cumulative_share(axes, texture, images):
    """Panel a."""
    peaks = np.sort(images.peak_reduction_b12_percent)
    share = np.linspace(0, 100, len(peaks))
    axes.plot(peaks, share, color=texture["color"], lw=1.3, ls=texture["line"],
              label=texture["label"])
    return pd.DataFrame({"image": texture["image"], "largest_change_b12_percent": peaks.round(4),
                         "share_of_images_percent": share.round(4)})


def draw_fifths(axes, texture, images):
    """Panel b: images ordered by the largest change of B12 and divided into five equal parts."""
    fifth = pd.qcut(images.peak_reduction_b12_percent, 5)
    groups = images.groupby(fifth, observed=True)
    peak = groups.peak_reduction_b12_percent.median()
    localized = 100 * groups.localized.mean()
    axes.plot(peak, localized, color=texture["color"], marker=texture["marker"],
              mfc=texture["face"], ms=5, lw=0.9)
    return pd.DataFrame({"image": texture["image"], "fifth": range(1, 6),
                         "median_largest_change_b12_percent": peak.round(4).values,
                         "localized_percent": localized.round(4).values,
                         "images": groups.size().values})


def main():
    decisions = pd.read_csv(results("04_texture_controls") / "decisions.csv")
    figure = style.plt.figure(figsize=(FULL_WIDTH, 2.7))
    cumulative = figure.add_axes((0.08, 0.19, 0.38, 0.7))
    fifths = figure.add_axes((0.6, 0.19, 0.38, 0.7))
    curves, points = [], []
    for texture in TEXTURES:
        images = select(decisions, image=texture["image"])
        curves.append(draw_cumulative_share(cumulative, texture, images))
        points.append(draw_fifths(fifths, texture, images))
    cumulative.set(xscale="log", xlabel="Largest change of B12 (%)", ylabel="Share of images (%)",
                   ylim=(0, 100))
    cumulative.legend(loc="lower right", bbox_to_anchor=(1.13, 0.02))
    fifths.set(xscale="log", xlabel="Largest change of B12 (%), fifths",
               ylabel="Localized detections (%)", ylim=(-3, 103))
    for axes in (cumulative, fifths):
        axes.set_xticks([0.2, 0.5, 1, 2, 5, 10])
        axes.xaxis.set_major_formatter(lambda value, _: f"{value:g}")
        axes.minorticks_off()
        style.light_grid(axes, "y")
    style.panel_letter(cumulative, "a", -34, 4)
    style.panel_letter(fifths, "b", -34, 4)
    style.save_source_data(pd.concat(curves), "S6a")
    style.save_source_data(pd.concat(points), "S6b")
    style.save_figure(figure, "S6")


if __name__ == "__main__":
    main()
