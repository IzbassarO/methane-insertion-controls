"""Plumes inserted while a network is trained (Supporting Information, "Training experiment").

The data loader of the MARS-S2L developers draws an image, a methane map, a place and a scale at
random and multiplies the transmittance of the map onto the 10 m bands. Here the same loader
works in three variants: without insertion, with this 10 m insertion, and with the same
absorption applied to the recovered 20 m pixels before interpolation (20 m-grid insertion).
"""

import importlib.util

import numpy as np
import torch
from marss2l import loaders
from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator

from insertion_controls.names import INSERTION_20M_GRID, NO_INSERTION
from insertion_controls.paths import REPO
from insertion_controls.projection.grid import apply_on_20m_grid
from insertion_controls.stats.finite import NotFinite, finite

# What an example turned out to be; these words are also the counters in training_log.jsonl.
# "blank": a plume was drawn, but the image stays as it is and the example counts as one without a
# plume.
EXAMPLE_KINDS = ("none", "real", "inserted", "blank")


def _correct_training_window():
    """Load patches/marss2l_window.py.

    It has the license of marss2l and is therefore not in this package.
    """
    file = REPO / "patches/marss2l_window.py"
    specification = importlib.util.spec_from_file_location("marss2l_window", file)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.apply()


# Done on import, because the helper processes of the data loader import this module on their own.
_correct_training_window()


class TrainingInsertion(PlumeSimulator):
    """Simulator of marss2l with a choice between the three variants of insertion.

    After each call `stays_without_plume` tells whether the image has to be used without the
    plume: always in the variant without insertion, and in all three variants if B11 or B12 is
    not an interpolation of 20 m pixels. The three variants therefore train on the same images.
    """

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.was_called = False
        self.stays_without_plume = False

    def simulate_plume(self, *args, return_transmittance_and_ch4=False, **settings):
        self.was_called = True
        result = super().simulate_plume(*args, return_transmittance_and_ch4=True, **settings)
        image = np.asarray(settings["image"])
        bands_on_20m_grid = {
            settings["b11_index"]: self._absorb_on_20m_grid(
                image, settings["b11_index"], result["transmittance_b11"]
            ),
            settings["b12_index"]: self._absorb_on_20m_grid(
                image, settings["b12_index"], result["transmittance_b12"]
            ),
        }
        has_20m_grid = all(band is not None for band in bands_on_20m_grid.values())
        self.stays_without_plume = self.variant == NO_INSERTION or not has_20m_grid
        if self.variant == INSERTION_20M_GRID and has_20m_grid:
            result["image"] = image.copy()
            for index, band in bands_on_20m_grid.items():
                result["image"][index] = band
        if not return_transmittance_and_ch4:
            for name in ("transmittance_b11", "transmittance_b12", "ch4"):
                del result[name]
        return result

    @staticmethod
    def _absorb_on_20m_grid(image, index, transmittance):
        return apply_on_20m_grid(
            image[index], finite(transmittance, "transmittance of the inserted plume")
        )


class TrainingImages(loaders.DatasetPlumes):
    """Training set of marss2l for one variant of insertion and one seed.

    An item is (network input, plume mask, methane for the weights of the loss, index in
    EXAMPLE_KINDS). Item i of a seed has the same image, window, rotation, methane map, place and
    scale in all variants.
    """

    def __init__(self, variant, seed, images, plumes, examples):
        super().__init__(
            mode="train",
            do_simulation=True,
            analysis_mode=False,
            image_dataframe=images,
            plume_dataframe=plumes,
            window_size_training=192,
            n_samples_per_epoch_train=examples,
        )
        self.simulator = TrainingInsertion(variant)
        self.seed = seed
        self.kind = "none"

    def __getitem__(self, number):
        self.simulator.was_called = False
        # Everything the loader draws at random follows from the seed and the number of the example.
        np.random.seed([self.seed, number])
        try:
            example = super().__getitem__(number)
        except RuntimeError as error:
            # Report the cause and not only that the plume was lost, see postprocess_item.
            if isinstance(error.__context__, NotFinite):
                raise error.__context__ from None
            raise
        tensors = (example["y_context_ls0_0"], example["y_target"], example["ch4forweighting"])
        finite(tensors, f"training example {number}")
        return *tensors, EXAMPLE_KINDS.index(self.kind)

    def postprocess_item(self, **item):
        """Take the plume out again where the variant demands it, after all random choices."""
        inserted = bool(item["simulated"])
        # The loader catches every error of an insertion and goes on without the plume. It passes a
        # cloud mask only when it leaves out a plume on purpose, because clouds cover it.
        if self.simulator.was_called and not inserted and item.get("cm") is None:
            raise RuntimeError("the data loader lost an inserted plume after an error")
        left_out = inserted and self.simulator.stays_without_plume
        if left_out:
            item["s2_data"] = item["s2_data_before_sim"]
            item["label"] = np.zeros_like(item["label"])
            item["simulated"] = 0
        if left_out:
            self.kind = "blank"
        elif inserted:
            self.kind = "inserted"
        elif item["isplume"]:
            self.kind = "real"
        else:
            self.kind = "none"
        example = super().postprocess_item(**item)
        if left_out:
            example["isplume"] = torch.zeros_like(example["isplume"])
        return example
