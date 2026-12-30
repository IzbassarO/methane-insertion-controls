"""Did the training examples carry the texture that raises the published scores? (exploratory)

Draws 1500 examples of the first training seed again and takes those with an inserted plume
(332). Each is given to five networks in five forms: nothing added, 10 m insertion, 20 m-grid
insertion, only the part of the 10 m insertion outside the 20 m grid, and the 10 m insertion
without that part. Reads the images of 1_download_images.py and the weights of 3_train.py. Writes
data/results/08_training/training_examples.csv, the source of the paragraph on training examples
in the Supporting Information, Section "Training experiment".
"""

import numpy as np
import pandas as pd
import torch
from marss2l.loss import DeltaXCH4Loss
from scipy.ndimage import label

from insertion_controls.archive.training_images import load_images, load_plumes
from insertion_controls.detectors.marss2l import DEVICE
from insertion_controls.detectors.trained_networks import (
    PUBLISHED_WEIGHTS,
    STARTING_WEIGHTS,
    load_for_training,
)
from insertion_controls.detectors.training_runs import SEEDS, final_weights, run_name
from insertion_controls.injection.training_insertion import (
    EXAMPLE_KINDS,
    TrainingImages,
    TrainingInsertion,
)
from insertion_controls.names import (
    INSERTION_10M,
    INSERTION_20M_GRID,
    NO_INSERTION,
    NOTHING_ADDED,
    PUBLISHED_NETWORK,
    TRAINING_VARIANTS,
)
from insertion_controls.paths import results
from insertion_controls.projection.grid import SWIR_INDEX, compatible_part

SEED = SEEDS[0]
EXAMPLES_IN_TRAINING = 200_000
DRAWN_EXAMPLES = 1500

ONLY_TEXTURE = "part outside the 20 m grid alone"
WITHOUT_TEXTURE = "10 m insertion without the part outside the grid"
FORMS_WITH_PLUME = (INSERTION_10M, INSERTION_20M_GRID, WITHOUT_TEXTURE)

# Channels of the network input: MBMP, six bands of the target, six bands of the reference, wind,
# clouds.
MBMP = 0
SWIR = [5, 6]  # B11 and B12 of the target
REFERENCE_SWIR = [11, 12]
INPUT_UNIT_DN = 5000  # the network receives digital numbers divided by this
LARGEST_DN = 10_000


class RecordingInsertion(TrainingInsertion):
    """Keeps the last image and what the insertion took from it, before the window is cut."""

    def simulate_plume(self, *args, **settings):
        result = super().simulate_plume(*args, **settings)
        self.image = np.asarray(settings["image"]).astype(float)
        self.change = self.image[SWIR_INDEX] - result["image"][SWIR_INDEX]
        return result


def main():
    images = load_images("train")
    plumes = load_plumes(images)
    data_sets = {
        variant: TrainingImages(variant, SEED, images, plumes, EXAMPLES_IN_TRAINING)
        for variant in TRAINING_VARIANTS
    }
    data_sets[INSERTION_10M].simulator = RecordingInsertion(INSERTION_10M)

    networks = load_networks()
    loss_function = DeltaXCH4Loss(weight_by_ch4=True, pos_weight=10.0, device=DEVICE)
    drawn = np.random.default_rng(1).choice(EXAMPLES_IN_TRAINING, DRAWN_EXAMPLES, replace=False)
    rows = []
    for number in np.sort(drawn):
        example = five_forms(data_sets, int(number))
        if example is None:
            continue
        forms, plume_mask = example
        rows += score_forms(int(number), forms, plume_mask, networks, loss_function)

    table = pd.DataFrame(rows)
    table.to_csv(results("08_training") / "training_examples.csv", index=False)
    print(table.example.nunique(), "examples with an inserted plume; localized, %:")
    localized = table.pivot_table(index="input", columns="run", values="localized", sort=False)
    print((100 * localized).round(1).to_string())


def load_networks():
    trained = final_weights()
    weights = {PUBLISHED_NETWORK: PUBLISHED_WEIGHTS, "starting network": STARTING_WEIGHTS}
    for variant in TRAINING_VARIANTS:
        weights[run_name(variant, SEED)] = trained[run_name(variant, SEED)]
    return {run: load_for_training(file).eval() for run, file in weights.items()}


# ---------------------------------------------------------------- the five forms of an example
def five_forms(data_sets, number):
    """({form: network input}, plume mask) of one example, or None if no plume was inserted."""
    network_input, plume_mask, _, kind = data_sets[INSERTION_10M][number]
    if EXAMPLE_KINDS[kind] != "inserted":
        return None
    with_10m = network_input.numpy()
    unchanged = data_sets[NO_INSERTION][number][0].numpy()
    with_20m_grid = data_sets[INSERTION_20M_GRID][number][0].numpy()

    texture = texture_in_window(data_sets[INSERTION_10M].simulator, with_10m)
    forms = {
        NOTHING_ADDED: unchanged,
        INSERTION_10M: with_10m,
        INSERTION_20M_GRID: with_20m_grid,
        ONLY_TEXTURE: subtract(unchanged, texture),
        WITHOUT_TEXTURE: subtract(with_10m, -texture),
    }
    # The loader rotates its images without copying them. In another order in memory, the
    # single-precision sum of the loss would differ in the last digit.
    return forms, np.ascontiguousarray(plume_mask.numpy() > 0)


def texture_in_window(simulator, network_input):
    """Part of the 10 m insertion outside the 20 m grid, rotated and cut like the example."""
    texture = simulator.change - compatible_part(simulator.change, simulator.image)
    with_plume = simulator.image[SWIR_INDEX] - simulator.change
    rotation, first_row, first_column = find_window(with_plume, network_input[SWIR])
    size = network_input.shape[-1]
    rotated = np.rot90(texture, rotation, (1, 2))
    return rotated[:, first_row : first_row + size, first_column : first_column + size].astype(
        np.float32
    )


def find_window(image, network_bands):
    """(quarter turns, first row, first column) of the example.

    The loader does not return them, so all are tried.
    """
    size = network_bands.shape[-1]
    positions = range(image.shape[-1] - size + 1)
    for rotation in range(4):
        rotated = np.rot90(image / INPUT_UNIT_DN, rotation, (1, 2)).clip(0, 2).astype(np.float32)
        for row in positions:
            for column in positions:
                window = rotated[:, row : row + size, column : column + size]
                if np.abs(window - network_bands).max() < 1e-6:
                    return rotation, row, column
    raise ValueError("the window of the example was not found in the image")


def subtract(network_input, change_dn):
    """Network input after a change of B11 and B12, rounded to whole digital numbers."""
    values = np.clip(np.round(network_input[SWIR] * INPUT_UNIT_DN - change_dn), 0, LARGEST_DN)
    changed = network_input.copy()
    changed[SWIR] = (values / INPUT_UNIT_DN).astype(np.float32)
    changed[MBMP] = multi_band_multi_pass(changed)
    return changed


def multi_band_multi_pass(network_input):
    """B12 / B11 of the target divided by that of the reference, calculated as in marss2l."""
    target = normalized_band_ratio(*network_input[SWIR])
    reference = normalized_band_ratio(*network_input[REFERENCE_SWIR])
    valid = reference > 0
    return np.where(valid, target / np.where(valid, reference, 1), 1).clip(-10, 10)


def normalized_band_ratio(b11, b12):
    """B12 / B11 divided by its median (the lower of the two middle values, as in torch)."""
    valid = b11 != 0
    ratio = np.ones(b11.shape, np.float32)
    ratio[valid] = b12[valid] / b11[valid]
    in_order = np.sort(ratio[valid])
    ratio[valid] /= in_order[(len(in_order) - 1) // 2]
    return ratio.clip(0, 10)


# ---------------------------------------------------------------- scores
def score_forms(number, forms, plume_mask, networks, loss_function):
    network_inputs = torch.tensor(np.stack(list(forms.values())), device=DEVICE)
    with_plume = torch.tensor(plume_mask.astype(np.float32), device=DEVICE)[None]
    # The loader hands over no methane for inserted plumes, which gives them the smallest weight in
    # the loss.
    no_methane = torch.zeros_like(with_plume)[None]
    rows = []
    for run, network in networks.items():
        with torch.no_grad():
            outputs = network({"y_context_ls0_0": network_inputs})
        for position, form in enumerate(forms):
            output = outputs[position : position + 1]
            logits = output.cpu().numpy().reshape(plume_mask.shape)
            score, region = strongest_region(1 / (1 + np.exp(-logits.astype(float))))
            share_in_plume = (region & plume_mask).sum() / region.sum()
            target = with_plume if form in FORMS_WITH_PLUME else torch.zeros_like(with_plume)
            rows.append(
                {
                    "example": number,
                    "run": run,
                    "input": form,
                    "score": score,
                    "localized": score > 0.5 and share_in_plume >= 0.5,
                    "logit_in_plume": float(logits[plume_mask].mean()),
                    "loss": float(loss_function(target=target, pred=output, ch4=no_methane)),
                }
            )
    return rows


def strongest_region(probability_map):
    """Score and region by the rule of detectors/regions.py, written a second time as a check."""
    low, high = 0.0, 1.0
    strongest = np.ones(probability_map.shape, bool)
    for _ in range(18):
        threshold = (low + high) / 2
        regions, _ = label(probability_map > threshold, np.ones((3, 3)))
        pixels = np.bincount(regions.ravel(), minlength=2)[1:]
        if pixels.max() >= 100:
            low = threshold
            strongest = regions == pixels.argmax() + 1
        else:
            high = threshold
    return low, strongest


if __name__ == "__main__":
    main()
