"""Prepared example scenes for Figures 1, 4 and S5.

The scenes were chosen by rule: the 73 sites that follow the majority outcome and have an image
without clouds were ranked by the strength of the incompatible part of the 10 m injection, and
those at the 10th, 30th, 50th, 70th and 90th percentile were taken. Each file holds one Sentinel-2
image of the MARS-S2L archive, the reduction of B12 after every change made to it, and the output
of the network.

The files are not in the repository. The images carry the license CC BY-NC-SA 4.0, and many of
their pixels inside the plume can be calculated from the reductions as well.
"""
import numpy as np

from insertion_controls.names import translate
from insertion_controls.paths import work

FOLDER = work("04_texture_controls")
PIXELS = 200


def scene_file(percentile):
    return FOLDER / f"example_{percentile}.npz"


def load_scene(percentile):
    """Arrays of one scene under readable names.

    "reduction" (percent of B12) and "output" (network, 0 to 1) are dictionaries whose keys are the
    names of the images in the tables, for example "10 m injection".
    """
    stored = np.load(scene_file(percentile))
    scene = {
        "b12": stored["b12"],
        "column": stored["column"],
        "absorption": stored["fine"],
        "plume_mask": stored["rim"],
        "source": tuple(int(value) for value in stored["src"]),
        "wind": tuple(stored["wind"]),
        "reduction": {},
        "output": {},
    }
    # Some files name the images by the short codes of the registered programs. translate() turns
    # these into the names of the article and leaves all other names unchanged.
    for name in stored.files:
        kind, _, code = name.partition("_")
        if kind == "loss":
            scene["reduction"][translate(code)] = stored[name]
        elif kind == "map":
            scene["output"][translate(code)] = stored[name]
    return scene


def point_downwind(scene, pixels):
    """Pixel (row, column) at a distance downwind of the source. Rows run from north to south."""
    row, column = scene["source"]
    east, north = scene["wind"]
    return round(row - north * pixels), round(column + east * pixels)
