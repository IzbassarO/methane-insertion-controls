"""Table of Contents graphic (3.25 x 1.75 inches).

Draws the image panels of Figure 4 again: the B12 scene, the two inserted textures and the two
outputs of the network. The percentages are the shares of 373 images in Figure 4c and Table S9.
Reads the same files as figure_4_texture_response.py. Writes work/figures/TOC_graphic.pdf. The B12
scene is from Copernicus Sentinel-2 data. The outputs were made with the weights of MARS-S2L, so
the graphic has the license CC BY-NC-SA 4.0.
"""
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

import figure_4_texture_response as figure_4
import style
from style import plt

TARGET = style.FIGURES / "TOC_graphic.pdf"

WIDTH, HEIGHT = 3.25, 1.75  # inches; positions below are in inches as well
NAVY, ORANGE, GREY = "#14283c", "#d4551c", "#5d6875"
OUTPUT_COLOR = np.array([0.88, 0.36, 0.10])
SHOWN_PART = (slice(20, 108), slice(8, 108))
PANEL_WIDTH, PANEL_HEIGHT = 0.74, 0.65
TEXTURE_LEFT, OUTPUT_LEFT = 0.10, 1.17

PANEL_DPI = 100  # resolution of the images in the PDF file of Figure 4
# Position of the panels among the images of Figure 4, in the order in which they are drawn.
PANEL_NUMBERS = {
    "scene": 0,
    "incompatible texture": 6,
    "incompatible output": 7,
    "compatible texture": 8,
    "compatible output": 9,
}

ROWS = [
    # 353 and 11 of 373 images were localized.
    {"bottom": 0.77, "texture": "incompatible", "share": "95%", "side": "off", "color": ORANGE},
    {"bottom": 0.05, "texture": "compatible", "share": "3%", "side": "on", "color": GREY},
]


def read_panels():
    """RGB values (0 to 1) of the panels, exactly as they appear in Figure 4."""
    examples = pd.read_csv(figure_4.FOLDER / "example_scenes.csv")
    example = style.select(examples, quantile=0.5).set_index("image")
    figure = plt.figure(figsize=(style.FULL_WIDTH, figure_4.HEIGHT), dpi=PANEL_DPI)
    figure_4.draw_scene(figure, example)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    images = [image for axes in figure.axes for image in axes.images]
    plt.close(figure)
    panels = {}
    for name, number in PANEL_NUMBERS.items():
        pixels = images[number].make_image(renderer)[0]
        # The renderer counts rows from the bottom.
        panels[name] = pixels[::-1, :, :3] / 255
    return panels


def stretched_texture(panel):
    """Texture with more contrast for print; the same change for both textures."""
    return np.clip(1 - (1 - panel) * 1.9, 0, 1)[SHOWN_PART]


def output_over_scene(output, scene, largest_output):
    """Network output in orange over the grey B12 scene."""
    grey = scene.mean(2)
    grey = 0.18 + 0.72 * (grey - grey.min()) / (grey.max() - grey.min())
    strength = np.clip((1 - output.mean(2)) / largest_output, 0, 1)[..., None] * 0.88
    return (grey[..., None] * (1 - strength) + OUTPUT_COLOR * strength)[SHOWN_PART]


def write(figure, x, y, text, **options):
    look = {"color": NAVY, "ha": "left", "va": "center", "fontsize": 7} | options
    figure.text(x / WIDTH, y / HEIGHT, text, **look)


def show(figure, left, bottom, image):
    axes = figure.add_axes(
        [left / WIDTH, bottom / HEIGHT, PANEL_WIDTH / WIDTH, PANEL_HEIGHT / HEIGHT])
    axes.imshow(image, aspect="auto", interpolation="nearest")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color(NAVY)
        spine.set_linewidth(0.6)


def draw_arrow(figure, height):
    start = ((TEXTURE_LEFT + PANEL_WIDTH + 0.05) / WIDTH, height / HEIGHT)
    end = ((OUTPUT_LEFT - 0.05) / WIDTH, height / HEIGHT)
    figure.add_artist(FancyArrowPatch(start, end, transform=figure.transFigure, arrowstyle="-|>",
                                      mutation_scale=8, color=NAVY, lw=1.1))


def main():
    panels = read_panels()
    largest_output = (1 - panels["incompatible output"].mean(2)).max()
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    figure = plt.figure(figsize=(WIDTH, HEIGHT))
    write(figure, TEXTURE_LEFT, 1.64, "No methane was added to these images", fontsize=8,
          fontweight="bold")
    write(figure, TEXTURE_LEFT + PANEL_WIDTH / 2, 1.50, "Inserted texture", ha="center")
    write(figure, OUTPUT_LEFT + PANEL_WIDTH / 2, 1.50, "Detector output", ha="center")
    for row in ROWS:
        texture = panels[f"{row['texture']} texture"]
        output = panels[f"{row['texture']} output"]
        bottom = row["bottom"]
        show(figure, TEXTURE_LEFT, bottom, stretched_texture(texture))
        show(figure, OUTPUT_LEFT, bottom,
             output_over_scene(output, panels["scene"], largest_output))
        draw_arrow(figure, bottom + PANEL_HEIGHT / 2)
        write(figure, 2.02, bottom + PANEL_HEIGHT * 0.66, row["share"], fontsize=21,
              fontweight="bold", color=row["color"])
        write(figure, 2.03, bottom + PANEL_HEIGHT * 0.19,
              f"flagged as a plume:\ntexture {row['side']} sensor grid", linespacing=1.1)
    figure.savefig(TARGET, dpi=400, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
