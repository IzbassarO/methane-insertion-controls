"""Figure 1: four ways to insert one simulated plume of 1.5 t/h into one Sentinel-2 image.

Reads the prepared scene work/04_texture_controls/example_50.npz, which is not in the repository.
Writes work/figures/Figure_1.pdf and, for panels b and c, the largest and the typical values of the
maps in data/source_data/Figure_1b.csv and Figure_1c.csv. The maps themselves are not written: the
pixels of the satellite image could be calculated from them.
"""
import numpy as np
import pandas as pd

import style
from example_scene import PIXELS, load_scene, point_downwind
from insertion_controls.forward.instrument import MARGIN
from insertion_controls.names import (
    AVERAGING_20M, INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT)
from insertion_controls.projection.grid import BILINEAR_BASES, recover_20m_pixels
from style import BLUE, DIVERGING, FULL_WIDTH, NAVY, ORANGE, SEQUENTIAL

HEIGHT = 4.35
PANEL_WIDTH = 0.152
PANEL_HEIGHT = PANEL_WIDTH * FULL_WIDTH / HEIGHT
GAP = 0.024
INPUT_LEFT = 0.072
PATHWAYS_LEFT = 0.30
UPPER = 0.545
LOWER = UPPER - PANEL_HEIGHT - 0.062
HALF_WIDTH = 16  # pixels of 10 m shown on each side of the centre
EXTENT_M = (-10 * HALF_WIDTH, 10 * HALF_WIDTH, -10 * HALF_WIDTH, 10 * HALF_WIDTH)

PATHWAYS = [
    {"name": INJECTION_10M, "title": "10 m injection", "color": ORANGE,
     "method": "mean over the 10 m\npixel, no response"},
    {"name": AVERAGING_20M, "title": "20 m averaging", "color": NAVY,
     "method": "mean over the 20 m\npixel, interpolated"},
    {"name": RESPONSE_10M, "title": "10 m response", "color": NAVY,
     "method": "instrument response,\nmultiplied at 10 m"},
    {"name": SENSOR_CONSISTENT, "title": "Sensor-consistent", "color": BLUE,
     "method": "instrument response\nat 20 m, interpolated"},
]


def outside_20m_grid(reduction, band):
    """Part of a reduction (percent) that interpolation from 20 m pixels cannot produce."""
    change = reduction / 100 * band
    _, row_phase, column_phase, _ = recover_20m_pixels(band)
    row_basis = BILINEAR_BASES[row_phase][0]
    column_basis = BILINEAR_BASES[column_phase][0]
    compatible = row_basis @ (row_basis.T @ change @ column_basis) @ column_basis.T
    return (change - compatible) / band * 100


def windows(scene):
    """Shown parts of the image (10 m pixels) and of the plume (5 m cells); source in metres."""
    row, column = point_downwind(scene, 10)
    image = np.s_[row - HALF_WIDTH:row + HALF_WIDTH, column - HALF_WIDTH:column + HALF_WIDTH]
    # The plume is stored on cells of 5 m with a margin around the image.
    fine_row, fine_column = 2 * (row + MARGIN), 2 * (column + MARGIN)
    fine = np.s_[fine_row - 2 * HALF_WIDTH:fine_row + 2 * HALF_WIDTH,
                 fine_column - 2 * HALF_WIDTH:fine_column + 2 * HALF_WIDTH]
    source_row, source_column = scene["source"]
    source_m = ((source_column + 0.5 - column) * 10, -(source_row + 0.5 - row) * 10)
    return image, fine, source_m


def add_panel(figure, left, bottom):
    return figure.add_axes((left, bottom, PANEL_WIDTH, PANEL_HEIGHT))


def pathway_left(position):
    return PATHWAYS_LEFT + position * (PANEL_WIDTH + GAP)


def show_map(axes, values, colors, limits, source_m, left_label=False, bottom_label=False):
    image = axes.imshow(values, cmap=colors, vmin=limits[0], vmax=limits[1], extent=EXTENT_M,
                        interpolation="nearest")
    cross_color = ORANGE if colors is SEQUENTIAL else NAVY
    axes.plot(*source_m, "+", color=cross_color, ms=5, mew=0.9)
    axes.spines[["top", "right"]].set_visible(True)
    axes.set(xticks=(-100, 0, 100), yticks=(-100, 0, 100))
    axes.tick_params(labelbottom=bottom_label, labelleft=left_label)
    return image


def draw_input(figure, scene, fine, source_m):
    """Panel a: added column and its absorption, before the instrument sees them."""
    upper = add_panel(figure, INPUT_LEFT, UPPER)
    lower = add_panel(figure, INPUT_LEFT, LOWER)
    column = scene["column"][fine]
    absorption = 100 * scene["absorption"][fine]
    column_limits = (0, float(np.ceil(column.max() * 5) / 5))
    absorption_limits = (0, float(np.ceil(absorption.max())))
    column_image = show_map(upper, column, SEQUENTIAL, column_limits, source_m, left_label=True)
    absorption_image = show_map(lower, absorption, SEQUENTIAL, absorption_limits, source_m,
                                left_label=True, bottom_label=True)
    upper.set_ylabel("Distance (m)", labelpad=1)
    lower.set_ylabel("Distance (m)", labelpad=1)
    lower.set_xlabel("Distance (m)", labelpad=1)
    return column_image, absorption_image


def write_peak(axes, values):
    peak = np.abs(values).max()
    text = f"peak {peak:.1f}%" if peak >= 0.1 else f"peak {peak:.2f}%"
    axes.text(0.04, 0.04, text, transform=axes.transAxes,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.85})


def write_heading(figure, left, height, text, letter=None, letter_left=None):
    if letter:
        figure.text(letter_left, height, f"({letter})", fontsize=9, fontweight="bold", va="center")
    figure.text(left, height, text, va="center", fontweight="bold")


def draw_pathway(figure, position, pathway, reduction, outside, image_window, source_m):
    """Panels b and c for one pathway."""
    upper = add_panel(figure, pathway_left(position), UPPER)
    lower = add_panel(figure, pathway_left(position), LOWER)
    reduction_image = show_map(upper, reduction[image_window], SEQUENTIAL, (0, 3.2), source_m)
    outside_image = show_map(lower, outside[image_window], DIVERGING, (-0.6, 0.6), source_m,
                             bottom_label=True)
    lower.set_xlabel("Distance (m)", labelpad=1)
    left = upper.get_position().x0
    above = UPPER + PANEL_HEIGHT
    figure.text(left, above + 0.012, pathway["method"], va="bottom", linespacing=1.15)
    figure.text(left, above + 0.088, pathway["title"], va="bottom", fontweight="bold",
                color=pathway["color"])
    write_peak(upper, reduction)
    write_peak(lower, outside)
    return reduction_image, outside_image


def draw_color_bars(figure, column_image, absorption_image, reduction_image, outside_image):
    column_top = column_image.get_clim()[1]
    absorption_top = absorption_image.get_clim()[1]
    style.color_bar(figure, column_image, (INPUT_LEFT, 0.1, 0.058, 0.017), "mol m$^{-2}$",
                    (0, column_top))
    style.color_bar(figure, absorption_image, (INPUT_LEFT + 0.094, 0.1, 0.058, 0.017), "%",
                    (0, absorption_top))
    width = 2 * PANEL_WIDTH + GAP - 0.03
    style.color_bar(figure, reduction_image, (PATHWAYS_LEFT, 0.1, width, 0.017),
                    "Reduction of B12 radiance, (b) (%)", (0, 1, 2, 3))
    style.color_bar(figure, outside_image, (pathway_left(2), 0.1, width, 0.017),
                    "Component outside the 20 m grid, (c) (%)", (-0.6, -0.3, 0, 0.3, 0.6))


def main():
    scene = load_scene(50)
    image_window, fine_window, source_m = windows(scene)
    band = scene["b12"].astype(float)
    mask = scene["plume_mask"]
    assert band.shape == (PIXELS, PIXELS)

    figure = style.plt.figure(figsize=(FULL_WIDTH, HEIGHT))
    column_image, absorption_image = draw_input(figure, scene, fine_window, source_m)
    above_upper = UPPER + PANEL_HEIGHT
    above_lower = LOWER + PANEL_HEIGHT
    figure.text(INPUT_LEFT, above_upper + 0.012, "Simulated CH$_4$ column,\n5 m cells", va="bottom",
                linespacing=1.15)
    write_heading(figure, INPUT_LEFT, 0.98, "Input", "a", INPUT_LEFT - 0.062)
    write_heading(figure, PATHWAYS_LEFT, 0.98, "Reduction of B12 radiance after insertion", "b",
                  PATHWAYS_LEFT - 0.035)

    reduction_rows, outside_rows = [], []
    for position, pathway in enumerate(PATHWAYS):
        reduction = scene["reduction"][pathway["name"]]
        outside = outside_20m_grid(reduction, band)
        reduction_image, outside_image = draw_pathway(
            figure, position, pathway, reduction, outside, image_window, source_m)
        reduction_rows.append({
            "pathway": pathway["name"],
            "peak_reduction_b12_percent": reduction.max(),
            "mean_reduction_in_plume_mask_b12_percent": reduction[mask].mean()})
        outside_rows.append({
            "pathway": pathway["name"],
            "peak_outside_20m_grid_b12_percent": np.abs(outside).max(),
            "rms_outside_20m_grid_in_plume_mask_b12_percent": np.sqrt((outside[mask] ** 2).mean())})

    write_heading(figure, PATHWAYS_LEFT, above_lower + 0.02,
                  "Part of (b) that interpolation from 20 m pixels cannot produce", "c",
                  PATHWAYS_LEFT - 0.035)
    figure.text(INPUT_LEFT, above_lower + 0.02, "B12 absorption, 5 m", va="center")
    draw_color_bars(figure, column_image, absorption_image, reduction_image, outside_image)

    style.save_source_data(pd.DataFrame(reduction_rows).round(4), "1b")
    style.save_source_data(pd.DataFrame(outside_rows).round(4), "1c")
    style.save_figure(figure, "1")


if __name__ == "__main__":
    main()
