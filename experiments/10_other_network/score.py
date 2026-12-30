"""Scores of a network from another group (CH4UNet) for textures and plumes.

The network is by F. Martin-Monier, license CC BY 4.0. Reads the prepared images and plume fields in
work/01_injection_pathways/ and the files model.pth and ch4_unet.py of
https://huggingface.co/fmartinmonier/methane-plume-detector in work/10_other_network/ch4unet/.
Writes data/results/10_other_network/scores.csv. Supports the text of Section S9.6 of the Supporting
Information.
"""

import sys
import types

import numpy as np
import pandas as pd
import torch

from insertion_controls.archive.download import file_sha256
from insertion_controls.detectors.marss2l import DEVICE
from insertion_controls.detectors.scoring_jobs import (
    HELPER_PROCESSES,
    largest_column,
    score_one_map,
    share_of_mass_above,
    texture_images,
)
from insertion_controls.forward.instrument import insert_plume
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results, work
from insertion_controls.projection.textures import apply_change
from insertion_controls.stats.finite import finite, worker_pool

MODEL_FOLDER = work("10_other_network") / "ch4unet"
WEIGHTS_SHA256 = "86a01ddb196f1f95ebdba4495b28acca9527b03a55ceb7509fc36136a451010e"
NETWORK_NAME = "CH4UNet"
CONDITIONS = [
    NOTHING_ADDED,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    SENSOR_CONSISTENT,
    INJECTION_10M,
]
STRONG_PLUME = f"{INJECTION_10M}, 20 t/h"  # the network was trained on plumes of 10-50 t/h
STRONG_RATE_KG_H = 20_000
MARGIN = 4  # the network halves the image four times, so 200 pixels are extended to 208
B10_CHANNEL = 4


def network_input(image):
    """Six archive bands -> the eleven standardized channels named in the description of the
    network.
    """
    blue, green, red, near_infrared, b11, b12 = image.astype(float) / 10_000

    def normalized_difference(first, second):
        return (first - second) / (first + second)

    channels = np.stack(
        [
            blue,
            green,
            red,
            near_infrared,
            np.zeros_like(
                blue
            ),  # B10 is not in the archive; after standardization zero is its mean
            b11,
            b12,
            normalized_difference(b12, b11),
            normalized_difference(b11, near_infrared),
            normalized_difference(near_infrared, red),
            normalized_difference(b11 + red, near_infrared + blue),
        ]
    )
    spread = channels.std((1, 2), keepdims=True)
    spread[B10_CHANNEL] = 1
    if (spread == 0).any():
        raise ValueError("a channel is constant")
    standardized = (channels - channels.mean((1, 2), keepdims=True)) / spread
    margins = ((0, 0), (MARGIN, MARGIN), (MARGIN, MARGIN))
    return np.pad(standardized, margins, mode="reflect").astype(np.float32)


def import_network_class():
    """The published class inherits from Lightning, which prediction does not need.

    A plain module replaces it.
    """
    module = types.ModuleType("lightning.pytorch")
    module.LightningModule = type(
        "LightningModule", (torch.nn.Module,), {"save_hyperparameters": lambda self: None}
    )
    package = types.ModuleType("lightning")
    package.pytorch = module
    sys.modules["lightning"] = package
    sys.modules["lightning.pytorch"] = module
    sys.path.insert(0, str(MODEL_FOLDER))
    from ch4_unet import CH4UNet

    return CH4UNet


def load_network():
    """A function from a list of images to their output maps."""
    weights = MODEL_FOLDER / "model.pth"
    if file_sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("the weights differ from those used in the study")
    network = import_network_class()(11, 1, 64)
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    network.to(DEVICE).eval()

    def output_maps(images):
        inputs = finite(
            np.stack([network_input(image) for image in images]), "input of the network"
        )
        with torch.no_grad():
            output = network(torch.tensor(inputs, device=DEVICE))[0].cpu().numpy()
        return output[:, MARGIN:-MARGIN, MARGIN:-MARGIN]

    return output_maps


def make_images(image):
    """{condition: image}, and the share of the strong plume that exceeds the range of the
    absorption table.
    """
    changes = image.plumes | image.textures
    images = {name: apply_change(image.target, changes[name]) for name in CONDITIONS}
    column = image.column_at_1_kg_h * STRONG_RATE_KG_H
    limit = largest_column()
    within_table = np.minimum(column, limit)
    images[STRONG_PLUME] = insert_plume(image.target, within_table, image.site, INJECTION_10M)
    return images, share_of_mass_above(column, limit)


def main():
    output_maps = load_network()
    rows = []
    with worker_pool(HELPER_PROCESSES) as pool:
        for image in texture_images():
            images, mass_cut = make_images(image)
            jobs = [(one_map, image.mask_with_margin) for one_map in output_maps(images.values())]
            for condition, (score, share) in zip(images, pool.map(score_one_map, jobs)):
                rows.append(
                    {
                        "site": image.site.site,
                        "spatial_group": image.site.spatial_group,
                        "network": NETWORK_NAME,
                        "condition": condition,
                        "score": score,
                        "share_in_mask": share,
                        "mass_cut": mass_cut if condition == STRONG_PLUME else 0.0,
                    }
                )
    scores = finite(pd.DataFrame(rows), "scores")
    scores.to_csv(results("10_other_network") / "scores.csv", index=False)


if __name__ == "__main__":
    main()
