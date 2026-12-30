"""Figure S5: output of the network in four further scenes.

Reads the prepared scenes example_{10,30,70,90}.npz and the images of B12 from Copernicus,
copernicus_b12_{10,30,70,90}.npz, in work/04_texture_controls (not in the repository), and the
scores in data/results/04_texture_controls/example_scenes.csv. Writes work/figures/Figure_S5.pdf and
the scores to data/source_data/Figure_S5.csv.
"""
import numpy as np
import pandas as pd

import style
from example_scene import PIXELS, load_copernicus_b12, load_scene, point_downwind
from insertion_controls.names import (
    COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE, INJECTION_10M, SENSOR_CONSISTENT,
    compatible_part_label)
from insertion_controls.paths import results
from style import FULL_WIDTH, ORANGE, SEQUENTIAL, select_one

PERCENTILES = (10, 30, 70, 90)
HALF_WIDTH = 45  # pixels of 10 m
EXTENT_KM = (0, 0.9, 0, 0.9)
IMAGES = {
    INJECTION_10M: "10 m injection",
    SENSOR_CONSISTENT: "Sensor-consistent",
    compatible_part_label(INJECTION_10M): "Grid-compatible\npart of injection",
    INCOMPATIBLE_TEXTURE: "Incompatible\ntexture only",
    COMPATIBLE_TEXTURE: "Compatible\ntexture only",
}


def shown_window(scene):
    """Square downwind of the source, moved inside the image where it would cross the edge."""
    row, column = np.clip(point_downwind(scene, 28), HALF_WIDTH, PIXELS - HALF_WIDTH)
    return np.s_[row - HALF_WIDTH:row + HALF_WIDTH, column - HALF_WIDTH:column + HALF_WIDTH]


def draw_band(axes, percentile, window):
    band = load_copernicus_b12(percentile)[window]
    axes.imshow(band, cmap="gray", vmin=np.percentile(band, 1), vmax=np.percentile(band, 99),
                extent=EXTENT_KM)


def draw_output(axes, output, score):
    image = axes.imshow(output, cmap=SEQUENTIAL, vmin=0, vmax=1, extent=EXTENT_KM,
                        interpolation="nearest")
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9}
    axes.text(0.05, 0.06, f"{score.score_best_reference:.2f}", transform=axes.transAxes,
              fontweight="bold" if score.localized else None, bbox=box)
    return image


def draw_outline(axes, mask):
    # contour() counts rows from the bottom, imshow() from the top.
    axes.contour(mask[::-1], levels=[0.5], colors=[ORANGE], linewidths=0.6, extent=EXTENT_KM)
    axes.set(xticks=[], yticks=[])
    axes.spines[["top", "right"]].set_visible(True)


def draw_scene(row_of_axes, percentile, scores):
    scene = load_scene(percentile)
    window = shown_window(scene)
    draw_band(row_of_axes[0], percentile, window)
    for axes, name in zip(row_of_axes[1:], IMAGES):
        score = select_one(scores, quantile=percentile / 100, image=name)
        image = draw_output(axes, scene["output"][name][window], score)
    for axes in row_of_axes:
        draw_outline(axes, scene["plume_mask"][window])
    row_of_axes[0].set_ylabel(f"{percentile}th percentile")
    return image


def draw_scale_bar(axes):
    axes.plot([0.6, 0.8], [0.07, 0.07], color="white", lw=2)
    axes.text(0.7, 0.1, "200 m", color="white", ha="center", va="bottom")


def save_table(scores):
    drawn = scores[scores["quantile"].isin([percentile / 100 for percentile in PERCENTILES])
                   & scores.image.isin(list(IMAGES))]
    source = pd.DataFrame({"percentile": (100 * drawn["quantile"]).round().astype(int),
                           "image": drawn.image,
                           "score_best_reference": drawn.score_best_reference,
                           "localized": drawn.localized})
    style.save_source_data(source, "S5")


def main():
    scores = pd.read_csv(results("04_texture_controls") / "example_scenes.csv")
    layout = {"left": 0.035, "right": 0.905, "top": 0.915, "bottom": 0.01, "wspace": 0.05,
              "hspace": 0.05}
    figure, axes = style.plt.subplots(len(PERCENTILES), 1 + len(IMAGES), figsize=(FULL_WIDTH, 4.55),
                                      gridspec_kw=layout)
    for row_of_axes, percentile in zip(axes, PERCENTILES):
        image = draw_scene(row_of_axes, percentile, scores)
    axes[0, 0].set_title("B12 scene", fontsize=8, pad=3)
    for title_axes, title in zip(axes[0, 1:], IMAGES.values()):
        title_axes.set_title(title, fontsize=8, pad=3, linespacing=1.1)
    style.color_bar(figure, image, (0.915, 0.25, 0.012, 0.45), "Network output", (0, 0.5, 1),
                    vertical=True, distance=3)
    draw_scale_bar(axes[-1, 0])
    save_table(scores)
    style.save_figure(figure, "S5")


if __name__ == "__main__":
    main()
