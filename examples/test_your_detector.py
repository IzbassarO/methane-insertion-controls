"""How to apply the controls to your own detector. Uses made-up images and needs no downloads.

Replace `my_detector` by a call of your detector and `images_without_plume` by real images. The
script counts how often the detector reports a plume at the right place in five versions of every
image. Two versions contain a plume, three contain no methane.
Reads two small tables in data/results/01_injection_pathways, writes nothing.

How to read the result: a detector that localizes the incompatible texture much more often than
the compatible one responds to the way of insertion. Its detection rates for 10 m injection are
then too high. The rates for sensor-consistent injection are the ones to use.
"""
from collections import Counter
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter

from minimal_control import made_up_image, made_up_plume

from insertion_controls.controls import control_images

NUMBER_OF_IMAGES = 20
B12 = 5  # position in the six bands


def my_detector(target, reference):
    """REPLACE THIS. Returns (alert, row, column) of the strongest response in the image.

    This stand-in is faulty on purpose. It looks for fine structure in the change of B12 since the
    reference image, so it also "finds" plumes where there is only incompatible texture.
    The limit of 1.7 was set for the made-up images.
    """
    change = target[B12] / reference[B12]
    fine_structure = change - uniform_filter(change, 3)
    strength = uniform_filter(fine_structure ** 2, 15)
    row, column = np.unravel_index(strength.argmax(), strength.shape)
    return strength.max() > 1.7 * np.median(strength), row, column


def images_without_plume(random):
    """REPLACE THIS. Pairs of a target and an earlier image of the same place."""
    for _ in range(NUMBER_OF_IMAGES):
        target = made_up_image(random)
        noise = random.integers(-2, 3, target.shape)
        yield target, (target.astype(int) + noise).astype(target.dtype)


def main():
    random = np.random.default_rng(0)
    scene = SimpleNamespace(satellite="S2A", sun_zenith_deg=30.0, view_zenith_deg=5.0)
    column = made_up_plume()
    localized = Counter()
    for number, (target, reference) in enumerate(images_without_plume(random)):
        images, mask = control_images(target, column, scene, seed=number)
        for name, image in images.items():
            alert, row, column_number = my_detector(image, reference)
            # The article uses the strongest connected region: half of it must lie in the mask.
            localized[name] += int(alert and mask[row, column_number])

    print(f"Localized in {NUMBER_OF_IMAGES} made-up images:")
    for name in images:
        print(f"  {name:21s} {localized[name]:3d}")


if __name__ == "__main__":
    main()
