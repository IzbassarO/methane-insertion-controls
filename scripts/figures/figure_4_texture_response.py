"""Figure 4: response of the published network to image texture.

Reads the tables in data/results/04_texture_controls and two files that are not in the repository,
work/04_texture_controls/example_50.npz and copernicus_b12_50.npz (the grey image of B12). Writes
work/figures/Figure_4.pdf and data/source_data/Figure_4a.csv and Figure_4b.csv (strength of each
change and score in the shown scene), Figure_4c.csv (shares) and Figure_4d.csv (differences). The
images of panels a and b are not written, because the pixels of the satellite image could be
calculated from them.
"""
import numpy as np
import pandas as pd

import style
from example_scene import load_copernicus_b12, load_scene, point_downwind
from insertion_controls.names import (
    COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE, INJECTION_10M, NOTHING_ADDED, RESPONSE_10M,
    SENSOR_CONSISTENT, compatible_part_label, incompatible_part_label)
from insertion_controls.paths import results
from style import (
    BLUE, DIVERGING, FULL_WIDTH, GREY, LIGHT, NAVY, ORANGE, SEQUENTIAL, select)

FOLDER = results("04_texture_controls")
HEIGHT = 6.35
PANEL_LEFT = 0.066
PANEL_WIDTH = 0.154
PANEL_HEIGHT = PANEL_WIDTH * FULL_WIDTH / HEIGHT
GAP = 0.013
UPPER = 0.97 - PANEL_HEIGHT - 0.035
LOWER = 0.97 - 2 * PANEL_HEIGHT - 0.06
HALF_WIDTH = 45  # pixels of 10 m
EXTENT_KM = (0, 0.9, 0, 0.9)
THRESHOLD = 0.5

IMAGES = {
    NOTHING_ADDED: "Unmodified scene",
    INJECTION_10M: "10 m injection",
    compatible_part_label(INJECTION_10M): "Its grid-compatible\npart",
    INCOMPATIBLE_TEXTURE: "Incompatible texture,\nno methane",
    COMPATIBLE_TEXTURE: "Compatible texture,\nno methane",
}


def shown_window(scene):
    row, column = point_downwind(scene, 28)
    return np.s_[max(row - HALF_WIDTH, 0):row + HALF_WIDTH,
                 max(column - HALF_WIDTH, 0):column + HALF_WIDTH]


def draw_outline(axes, mask, color):
    # contour() counts rows from the bottom, imshow() from the top.
    axes.contour(mask[::-1], levels=[0.5], colors=[color], linewidths=0.6, extent=EXTENT_KM)


def write_in_corner(axes, text, bold=False, alpha=None):
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": alpha}
    axes.text(0.04, 0.05, text, transform=axes.transAxes, fontweight="bold" if bold else None,
              bbox=box)


def draw_change(axes, image, scene, window):
    """Panel a: the scene itself, or the reduction of B12 made to it."""
    mask = scene["plume_mask"][window]
    if image == NOTHING_ADDED:
        band = load_copernicus_b12(50)[window]
        shown = axes.imshow(band, cmap="gray", vmin=np.percentile(band, 1),
                            vmax=np.percentile(band, 99), extent=EXTENT_KM, interpolation="nearest")
        write_in_corner(axes, "B12")
        draw_outline(axes, mask, ORANGE)
    else:
        shown = axes.imshow(scene["reduction"][image][window], cmap=DIVERGING, vmin=-0.6, vmax=0.6,
                            extent=EXTENT_KM, interpolation="nearest")
        draw_outline(axes, mask, NAVY)
    return shown


def draw_output(axes, image, scene, window, score):
    """Panel b: output of the network and its score."""
    shown = axes.imshow(scene["output"][image][window], cmap=SEQUENTIAL, vmin=0, vmax=1,
                        extent=EXTENT_KM, interpolation="nearest")
    draw_outline(axes, scene["plume_mask"][window], ORANGE)
    write_in_corner(axes, f"score {score:.2f}", bold=score > THRESHOLD, alpha=0.9)
    return shown


def format_image_axes(axes, left_label, bottom_label):
    axes.spines[["top", "right"]].set_visible(True)
    axes.set(xticks=(0, 0.4, 0.8), yticks=(0, 0.4, 0.8))
    axes.tick_params(labelbottom=bottom_label, labelleft=left_label)
    if left_label:
        axes.set_ylabel("Distance (km)", labelpad=2)
    if bottom_label:
        axes.set_xlabel("Distance (km)", labelpad=1)


def draw_scene(figure, example):
    scene = load_scene(50)
    window = shown_window(scene)
    for position, (image, title) in enumerate(IMAGES.items()):
        left = PANEL_LEFT + position * (PANEL_WIDTH + GAP)
        upper = figure.add_axes((left, UPPER, PANEL_WIDTH, PANEL_HEIGHT))
        lower = figure.add_axes((left, LOWER, PANEL_WIDTH, PANEL_HEIGHT))
        change_image = draw_change(upper, image, scene, window)
        output_image = draw_output(lower, image, scene, window, example.score_best_reference[image])
        upper.set_title(title, fontsize=8, pad=3, linespacing=1.1, va="bottom")
        format_image_axes(upper, left_label=position == 0, bottom_label=False)
        format_image_axes(lower, left_label=position == 0, bottom_label=True)
        if position == 0:
            style.panel_letter(upper, "a", -32, 14)
            style.panel_letter(lower, "b", -32, -4)
    bar_left = PANEL_LEFT + len(IMAGES) * (PANEL_WIDTH + GAP) + 0.002
    style.color_bar(figure, change_image, (bar_left, UPPER, 0.012, PANEL_HEIGHT),
                    "Reduction of B12 (%)", (-0.6, -0.3, 0, 0.3, 0.6), vertical=True, distance=5)
    style.color_bar(figure, output_image, (bar_left, LOWER, 0.012, PANEL_HEIGHT), "Network output",
                    (0, 0.5, 1), vertical=True, distance=5)


SHARES = [
    {"label": "10 m injection", "image": INJECTION_10M, "color": ORANGE, "filled": True},
    {"label": "Its grid-compatible part", "image": compatible_part_label(INJECTION_10M),
     "color": ORANGE, "filled": False},
    {"label": "Sensor-consistent", "image": SENSOR_CONSISTENT, "color": BLUE, "filled": True},
    {"label": "Sensor-consistent\n+ incompatible part",
     "image": f"{SENSOR_CONSISTENT} + {incompatible_part_label(INJECTION_10M)}", "color": BLUE,
     "filled": False},
    {"heading": "No methane:"},
    {"label": "Incompatible part of\n10 m injection, alone",
     "image": incompatible_part_label(INJECTION_10M), "color": NAVY, "filled": False},
    {"label": "Incompatible texture", "image": INCOMPATIBLE_TEXTURE, "color": NAVY, "filled": True},
    {"label": "Compatible texture", "image": COMPATIBLE_TEXTURE, "color": GREY, "filled": True},
    {"label": "Nothing added", "image": NOTHING_ADDED, "color": GREY, "filled": False},
]


def draw_shares(axes, shares):
    """Panel c."""
    top = len(SHARES) - 1
    for position, row in enumerate(SHARES):
        height = top - position
        if "heading" in row:
            heading_height, heading = height, row["heading"]
            continue
        values = shares.loc[row["image"]]
        style.point_with_interval(axes, height, values, row["color"], filled=row["filled"],
                                  limits=(0, 100))
        style.write_beside(axes, height, f"{100 * values.estimate:.1f}", 1.04)
    axes.set(xlim=(0, 100), xlabel="Localized detections (%)", xticks=(0, 25, 50, 75, 100))
    style.label_rows(axes, [row.get("label") for row in SHARES])
    axes.axhline(heading_height, color=LIGHT, lw=0.8)
    style.write_group_name(axes, heading_height, heading, color=GREY)
    style.light_grid(axes, "x")
    style.panel_letter(axes, "c", -152, 2)


def excess_rows():
    """Rows of panel d: excess of an insertion and of its grid-compatible part."""
    differences = pd.read_csv(FOLDER / "shares_and_differences.csv")
    differences = select(differences, measure="localized").set_index("image")
    # An earlier experiment at 133 sites used a wide Gaussian plume.
    gaussian = pd.read_csv(FOLDER / "wide_gaussian_plume_differences.csv").set_index("contrast")
    rows = []
    for label, table, pathway in (
            ("10 m injection", differences, INJECTION_10M),
            ("10 m response", differences, RESPONSE_10M),
            ("10 m injection,\nwide Gaussian\nplume", gaussian, INJECTION_10M)):
        rows.append({
            "label": label,
            "as inserted": table.loc[f"{pathway} - {SENSOR_CONSISTENT}"],
            "grid-compatible part":
                table.loc[f"{compatible_part_label(pathway)} - {SENSOR_CONSISTENT}"]})
    return rows


def draw_excess(axes, rows):
    """Panel d."""
    looks = {
        "as inserted": {"shift": 0.17, "color": ORANGE, "marker": "o", "face": ORANGE},
        "grid-compatible part": {"shift": -0.17, "color": NAVY, "marker": "s", "face": "white"},
    }
    top = len(rows) - 1
    for position, row in enumerate(rows):
        for kind, look in looks.items():
            height = top - position + look["shift"]
            values = row[kind]
            axes.plot([100 * values.low, 100 * values.high], [height, height], color=look["color"],
                      lw=1.4, solid_capstyle="butt")
            axes.plot([100 * values.estimate], [height], look["marker"], color=look["color"],
                      mfc=look["face"], ms=5)
    axes.axvline(0, color=NAVY, lw=0.8)
    axes.axvline(10, color=GREY, lw=0.8, ls=style.DASHED)
    for kind, look in looks.items():
        axes.plot([], [], look["marker"] + "-", color=look["color"], mfc=look["face"], ms=5,
                  label=kind)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.12, 1.0), ncols=1, labelspacing=0.25)
    axes.set(yticks=(2, 1, 0), yticklabels=[row["label"] for row in rows], ylim=(-0.5, 2.5),
             xlim=(-3, 70), xticks=(0, 20, 40, 60),
             xlabel="Excess over sensor-consistent\n(percentage points)")
    axes.tick_params(axis="y", length=0)
    style.light_grid(axes, "x")
    style.panel_letter(axes, "d", -80, 2)


def save_tables(example, shares, excess):
    example = example.loc[list(IMAGES)].reset_index()
    style.save_source_data(
        example[["image", "peak_reduction_b12_percent", "rms_change_in_mask_percent"]].rename(
            columns={"rms_change_in_mask_percent": "rms_change_in_plume_mask_b12_percent"}), "4a")
    style.save_source_data(example[["image", "score_best_reference", "localized"]], "4b")

    images = [row["image"] for row in SHARES if "image" in row]
    drawn = shares.loc[images].reset_index()
    counts = pd.DataFrame({"image": drawn.image, "images": drawn.images.astype(int),
                           "localized_images": drawn.localized_images.astype(int)})
    style.save_source_data(counts.join(style.interval_in_percent(drawn)), "4c")

    rows = [{"insertion": row["label"].replace("\n", " "), "part": kind, **row[kind]}
            for row in excess for kind in ("as inserted", "grid-compatible part")]
    rows = pd.DataFrame(rows)
    difference = style.interval_in_percent(rows, "excess_over_sensor_consistent",
                                           "percentage_points")
    style.save_source_data(rows[["insertion", "part"]].join(difference), "4d")


def main():
    examples = pd.read_csv(FOLDER / "example_scenes.csv")
    example = select(examples, quantile=0.5).set_index("image")
    shares = pd.read_csv(FOLDER / "shares.csv").set_index("image")
    excess = excess_rows()
    figure = style.plt.figure(figsize=(FULL_WIDTH, HEIGHT))
    draw_scene(figure, example)
    draw_shares(figure.add_axes((0.31, 0.085, 0.245, 0.325)), shares)
    draw_excess(figure.add_axes((0.765, 0.085, 0.225, 0.325)), excess)
    save_tables(example, shares, excess)
    style.save_figure(figure, "4")


if __name__ == "__main__":
    main()
