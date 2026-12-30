"""Check, before any training, that both kinds of insertion absorb the same amount of radiation.

Every methane map that may be used is inserted once in both ways, with the same rotation, place
and scale, into a different training image without a plume. Reads the images of
1_download_images.py. Writes data/results/08_training/insertion_pairs.csv and prints the summary
quoted in the Supporting Information, Section "Training experiment", paragraph "Check of the
insertions".
"""

import numpy as np
import pandas as pd
from marss2l.sampling import get_window_from_item

from insertion_controls.archive.training_images import load_images, load_plumes
from insertion_controls.injection.training_insertion import TrainingImages, TrainingInsertion
from insertion_controls.names import INSERTION_10M, INSERTION_20M_GRID
from insertion_controls.paths import results
from insertion_controls.projection.grid import SWIR_BANDS, SWIR_INDEX, compatible_part
from insertion_controls.projection.textures import rms

RANDOM_SEED = 20261231
LARGEST_ROTATION_SEED = 1 << 31

# The loader hands the plume mask to the insertion routine as numbers 0 and 1, which the routine
# uses as row numbers when it smooths the edge of the plume. With a mask of True and False, as in
# the check of the archive (Section "Recovery of 20 m pixels"), the edge is smoothed more. Both ways
# are compared.
AS_IN_TRAINING = "as in training"
AS_IN_ARCHIVE_CHECK = "as in the archive check"


def main():
    images = load_images("train")
    loader = TrainingImages(INSERTION_10M, 0, images, load_plumes(images), examples=1)
    random = np.random.default_rng(RANDOM_SEED)
    plumes = plumes_for_insertion(loader)
    targets = images_that_may_receive_a_plume(loader.image_dataframe)
    targets = targets.iloc[random.permutation(len(targets))[: len(plumes)]]
    simulators = {
        variant: TrainingInsertion(variant) for variant in (INSERTION_10M, INSERTION_20M_GRID)
    }

    rows = []
    for (_, plume), (_, target) in zip(plumes.iterrows(), targets.iterrows()):
        image = loader.load_image(target, "s2path")
        scale = random.uniform(0.5, 1.5)
        rotation_and_place_seed = int(random.integers(LARGEST_ROTATION_SEED))
        for calculation, (methane, mask) in methane_and_mask(loader, plume).items():
            inserted = {}
            for variant, simulator in simulators.items():
                np.random.seed(rotation_and_place_seed)
                inserted[variant] = insert(simulator, methane * scale, mask, plume, image, target)
            row = {
                "calculation": calculation,
                "archive_plume_id": plume.id_plume,
                "target_image_id": target.id_loc_image,
                "usable": not simulators[INSERTION_20M_GRID].stays_without_plume,
                "pixels": int(inserted[INSERTION_10M]["label"].sum()),
            }
            if row["usable"]:
                row |= compare(
                    image, inserted[INSERTION_10M]["image"], inserted[INSERTION_20M_GRID]["image"]
                )
            rows.append(row)
        if len(rows) % 400 == 0:
            print(f"{len(rows) // 2} of {len(plumes)} plumes", flush=True)

    pairs = pd.DataFrame(rows)
    pairs.to_csv(results("08_training") / "insertion_pairs.csv", index=False)
    print(summary(pairs).to_string(index=False))


def plumes_for_insertion(loader):
    plumes = loader.plume_dataframe
    allowed = (plumes.ch4_fluxrate > loader.min_fluxrate_sim) & (
        plumes.ch4_fluxrate < loader.max_fluxrate_sim
    )
    return plumes[allowed].sort_values("id_plume")


def images_that_may_receive_a_plume(images):
    """The conditions of the loader: no plume, clear, on land, wind up to 9 m/s."""
    allowed = (
        ~images.isplume
        & (images.observability == "clear")
        & ~images.offshore
        & (images.wind_speed <= 9)
    )
    return images[allowed].sort_values("id_loc_image")


def methane_and_mask(loader, plume):
    methane, mask = loader.load_plume_simulation(plume)
    window = get_window_from_item(plume, include_source=True)
    rows = slice(window.row_off, window.row_off + window.height)
    columns = slice(window.col_off, window.col_off + window.width)
    return {
        AS_IN_TRAINING: (methane[rows, columns], mask[rows, columns]),
        AS_IN_ARCHIVE_CHECK: (np.nan_to_num(methane.astype(float)), mask.astype(bool)),
    }


def insert(simulator, methane, mask, plume, image, target):
    return simulator.simulate_plume(
        ch4=methane,
        plume_mask=mask,
        wind_vector_ch4=[plume.wind_u, plume.wind_v],
        image=image,
        b11_index=SWIR_BANDS["B11"],
        b12_index=SWIR_BANDS["B12"],
        satellite=target.satellite,
        vza=target.vza,
        sza=target.sza,
        wind_vector_image=[target.wind_u, target.wind_v],
    )


def compare(image, image_10m, image_20m_grid):
    """Summed change of B11 and B12 and its part outside the 20 m grid, for both insertions."""
    original = image[SWIR_INDEX].astype(float)
    change_10m = original - image_10m[SWIR_INDEX]
    change_20m = original - image_20m_grid[SWIR_INDEX]
    outside_10m = change_10m - compatible_part(change_10m, image)
    outside_20m = change_20m - compatible_part(change_20m, image)
    return {
        "summed_change_10m_insertion_dn": float(change_10m.sum()),
        "summed_change_20m_insertion_dn": float(change_20m.sum()),
        "outside_grid_10m_insertion": share_of_change(outside_10m, change_10m),
        "outside_grid_20m_insertion": share_of_change(outside_20m, change_20m),
        "rms_outside_grid_20m_insertion_dn": float(np.sqrt((outside_20m**2).mean())),
        "rms_10m_insertion_dn": float(rms(change_10m)[1, 0, 0]),  # B12
    }


def share_of_change(part, change):
    return float(np.sqrt((part**2).sum() / max((change**2).sum(), 1e-9)))


def summary(pairs):
    rows = []
    for calculation, group in pairs.groupby("calculation"):
        usable = group[group.usable]
        sums = usable[["summed_change_10m_insertion_dn", "summed_change_20m_insertion_dn"]].sum()
        with_change = usable[usable.summed_change_10m_insertion_dn > 0]
        rows.append(
            {
                "calculation": calculation,
                "pairs": len(group),
                "usable": len(usable),
                "sum_20m_grid_to_10m": sums.iloc[1] / sums.iloc[0],
                "median_outside_grid_10m": with_change.outside_grid_10m_insertion.median(),
                "median_outside_grid_20m_grid": with_change.outside_grid_20m_insertion.median(),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
