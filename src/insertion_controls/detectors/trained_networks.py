"""Networks of the training experiment: loading, and scores of annotated real plumes.

All runs start from the released version of MARS-S2L that was trained without simulated plumes.
"""

import numpy as np
import pandas as pd
import torch
from marss2l import loaders
from marss2l.models import UnetOriginal

from insertion_controls.archive.training_images import load_images
from insertion_controls.detectors.marss2l import (
    BATCH_SIZE,
    DEVICE,
    as_network_input,
    load_network,
    with_georeference,
)
from insertion_controls.detectors.regions import strongest_region
from insertion_controls.paths import ARCHIVE
from insertion_controls.stats.finite import finite, worker_pool

STARTING_WEIGHTS = ARCHIVE / "models/MARSS2Lnosim_20250605.ckpt"
PUBLISHED_WEIGHTS = ARCHIVE / "models/IMEO_UNEP_MARS-S2L.ckpt"


def load_for_training(weights):
    """Network of MARS-S2L with these weights on the graphics processor.

    It takes and gives plain tensors.
    """
    stored = torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
    layers = {}
    for name, values in stored.items():
        name = name.removeprefix("_orig_mod.").removeprefix("module.")
        if not name.startswith(
            "out_mlp"
        ):  # head of the published network that the plume maps do not use
            layers[name] = values
    network = UnetOriginal(in_channels=16, out_channels=1, batch_norm=True)
    network.load_state_dict(layers, strict=True)
    finite(layers, f"weights {weights}")
    return network.to(DEVICE)


def load_trained_networks(weights):
    """A function (run, images, reference, cloud_mask, wind) -> maps between 0 and 1, one per image.

    weights: {run: file}. The input is prepared by the published detector; this does not depend
    on its weights.
    """
    preparation = load_network()
    networks = {run: load_for_training(file).eval() for run, file in weights.items()}

    def run_network(run, images, reference, cloud_mask, wind):
        other_inputs = {
            "background_image": as_network_input(reference),
            "wind_vector": np.array(wind, np.float32),
            "validmask": with_georeference(cloud_mask == 0, False),
        }
        inputs = np.stack(
            [
                np.asarray(preparation.tensor_to_predict(as_network_input(image), **other_inputs))
                for image in images
            ]
        )
        maps = []
        with torch.no_grad():
            for batch in torch.tensor(inputs, device=DEVICE).split(BATCH_SIZE):
                maps.append(torch.sigmoid(networks[run]({"y_context_ls0_0": batch})))
        return torch.cat(maps).cpu().numpy().reshape(len(images), *images.shape[2:])

    return run_network


class AnnotatedImages(loaders.DatasetPlumes):
    """Images of the list "val" or "test" with the reference stored in the archive."""

    def __init__(self, list_name):
        images = load_images(list_name).sort_values("id_loc_image")
        super().__init__(mode="test", do_simulation=False, image_dataframe=images)
        self.image_ids = images.id_loc_image.tolist()
        self.has_plume = images.isplume.astype(bool).tolist()

    def __getitem__(self, number):
        network_input = super().__getitem__(number)["y_context_ls0_0"]
        return finite(network_input, self.image_ids[number]), number


def score_annotated_images(list_name, weights):
    """Score of every image of a list with every network of `weights` ({name: file})."""
    images = AnnotatedImages(list_name)
    networks = {name: load_for_training(file).eval() for name, file in weights.items()}
    batches = torch.utils.data.DataLoader(images, batch_size=8, num_workers=2)
    rows = []
    with worker_pool(4) as pool:
        for network_input, numbers in batches:
            network_input = network_input.to(DEVICE)
            for name, network in networks.items():
                with torch.no_grad():
                    maps = torch.sigmoid(network({"y_context_ls0_0": network_input})).cpu().numpy()
                finite(maps, f"probability maps of {name}")
                for number, score in zip(numbers.tolist(), pool.map(score_of_map, list(maps))):
                    rows.append(
                        {
                            "archive_image_id": images.image_ids[number],
                            "plume": images.has_plume[number],
                            "run": name,
                            "score": score,
                        }
                    )
    return finite(pd.DataFrame(rows), "scores of annotated images")


def score_of_map(probability_map):
    score, _ = strongest_region(probability_map)
    return score
