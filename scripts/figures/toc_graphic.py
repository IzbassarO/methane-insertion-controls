"""Table of Contents graphic (3.25 x 1.75 inches).

Takes the image panels from work/figures/Figure_4.pdf: the B12 scene, the two inserted textures and
the two outputs of the network. The percentages are the shares of 373 images in Figure 4c and Table
S9. Writes work/figures/TOC_graphic.pdf. Needs Pillow and the program pdfimages (part of poppler).
The scene comes from the MARS-S2L archive: any image that contains it carries the license CC
BY-NC-SA 4.0.
"""
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from insertion_controls.paths import WORK

SOURCE = WORK / "figures/Figure_4.pdf"
TARGET = WORK / "figures/TOC_graphic.pdf"

WIDTH, HEIGHT = 3.25, 1.75  # inches; positions below are in inches as well
NAVY, ORANGE, GREY = "#14283c", "#d4551c", "#5d6875"
OUTPUT_COLOR = np.array([0.88, 0.36, 0.10])
SHOWN_PART = (slice(20, 108), slice(8, 108))
PANEL_WIDTH, PANEL_HEIGHT = 0.74, 0.65
TEXTURE_LEFT, OUTPUT_LEFT = 0.10, 1.17

# Position of the panels among the images that pdfimages finds in the file.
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
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["pdfimages", "-png", str(SOURCE), f"{folder}/image"], check=True)
        panels = {}
        for name, number in PANEL_NUMBERS.items():
            with Image.open(Path(folder) / f"image-{number:03d}.png") as image:
                panels[name] = np.asarray(image.convert("RGB")) / 255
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
