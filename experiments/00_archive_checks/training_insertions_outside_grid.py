"""What the developers' insertion code does to training images: 300 maps in 300 images.

Each methane map is inserted twice with the same rotation, place and scale: onto the 10 m bands,
as the released code does, and onto the recovered 20 m pixels. No network is run.
Reads   sample_300_methane_maps.csv and sample_300_training_images.csv in
        data/results/00_archive_checks, and the archive files in work/mars_s2l
Writes  data/results/00_archive_checks/training_insertions_outside_grid.csv
Supports the medians in Section S2 (8.6% outside the grid after insertion with their code).
"""
import numpy as np
import pandas as pd
import rasterio
from georeader import rasterize
from marss2l.dataframe_image_plumes import fake_reader
from shapely import wkt

from insertion_controls.archive.download import find_archive_file
from insertion_controls.injection.changes import share_outside_grid
from insertion_controls.injection.training_insertion import TrainingInsertion
from insertion_controls.names import INSERTION_10M, INSERTION_20M_GRID
from insertion_controls.paths import ARCHIVE, results
from insertion_controls.projection.grid import (
    IMAGE_SIZE,
    SWIR_BANDS,
    SWIR_INDEX,
    compatible_part,
)
from insertion_controls.projection.textures import rms

RESULTS = results("00_archive_checks")
SEED = 1
B12 = 1  # position in a change of B11 and B12


def read_image(path):
    with rasterio.open(find_archive_file(path)) as file:
        return file.read()[:, :IMAGE_SIZE, :IMAGE_SIZE]


def read_methane_and_mask(plume, plume_image, outlines):
    """Methane map and the annotated outline of its plume as a mask, cut to a common size."""
    with rasterio.open(find_archive_file(plume.methane_map_path)) as file:
        methane = np.nan_to_num(file.read(1).astype(float))
    mask = rasterize.rasterize_geometry_like(
        wkt.loads(outlines[plume.archive_plume_id]),
        fake_reader(plume_image),
        crs_geometry="EPSG:4326",
        all_touched=True,
        return_only_data=True,
    )
    mask = np.asarray(mask).astype(bool)
    height = min(methane.shape[0], mask.shape[0])
    width = min(methane.shape[1], mask.shape[1])
    return methane[:height, :width], mask[:height, :width]


def insert(simulator, image, target, methane, mask, plume_image, seed):
    """Result of the developers' simulator; the seed fixes the random rotation and place."""
    np.random.seed(seed)
    return simulator.simulate_plume(
        ch4=methane,
        plume_mask=mask,
        wind_vector_ch4=[plume_image.wind_u, plume_image.wind_v],
        image=image,
        b11_index=SWIR_BANDS["B11"],
        b12_index=SWIR_BANDS["B12"],
        satellite=target.satellite,
        vza=target.vza,
        sza=target.sza,
        wind_vector_image=[target.wind_u, target.wind_v],
    )


def compare_insertions(image, on_10m, on_20m_grid):
    original = image[SWIR_INDEX].astype(float)
    change_10m = original - on_10m["image"][SWIR_INDEX]
    change_20m = original - on_20m_grid["image"][SWIR_INDEX]
    sum_10m, sum_20m = float(change_10m.sum()), float(change_20m.sum())
    outside_20m = change_20m - compatible_part(change_20m, image)
    return {
        "pixels": int(on_10m["label"].sum()),
        "absorbed_signal_ratio_20m_grid_to_10m": sum_20m / sum_10m if sum_10m else np.nan,
        "outside_grid_10m_insertion": share_outside_grid(change_10m, image),
        "outside_grid_20m_insertion": share_outside_grid(change_20m, image),
        "rms_10m_insertion_dn": float(rms(change_10m)[B12, 0, 0]),
        "rms_outside_grid_20m_insertion_dn": float(np.sqrt((outside_20m ** 2).mean())),
        "summed_change_10m_insertion_dn": sum_10m,
        "summed_change_20m_insertion_dn": sum_20m,
    }


def main():
    maps = pd.read_csv(RESULTS / "sample_300_methane_maps.csv")
    targets = pd.read_csv(RESULTS / "sample_300_training_images.csv")
    # The loader of the developers inserts plumes only into clear images without a plume.
    targets = targets[(targets["observability"] == "clear") & ~targets["isplume"]]
    index = pd.read_csv(ARCHIVE / "validated_images_all.csv", low_memory=False)
    index = index.set_index("id_loc_image")
    outlines = pd.read_csv(ARCHIVE / "validated_images_plumes.csv", low_memory=False)
    outlines = outlines.set_index("id_plume")["geometry"]
    onto_10m = TrainingInsertion(INSERTION_10M)
    onto_20m_grid = TrainingInsertion(INSERTION_20M_GRID)
    random = np.random.default_rng(SEED)

    rows = []
    for number, plume in enumerate(maps.itertuples()):
        target = targets.iloc[number % len(targets)]
        image = read_image(target["image_path"])
        target_info = index.loc[target["archive_image_id"]]
        plume_image = index.loc[plume.archive_image_id]
        methane, mask = read_methane_and_mask(plume, plume_image, outlines)
        if not mask.any():
            continue
        methane = methane * random.uniform(0.5, 1.5)
        seed = int(random.integers(1 << 31))
        settings = (image, target_info, methane, mask, plume_image, seed)
        on_10m = insert(onto_10m, *settings)
        on_20m_grid = insert(onto_20m_grid, *settings)

        # Images whose B11 or B12 is not an interpolation of 20 m pixels cannot be compared.
        usable = not onto_20m_grid.stays_without_plume
        row = {
            "archive_plume_id": plume.archive_plume_id,
            "target_image_id": target["archive_image_id"],
            "usable": usable,
        }
        if usable:
            row |= compare_insertions(image, on_10m, on_20m_grid)
        rows.append(row)

    table = pd.DataFrame(rows)
    file = RESULTS / "training_insertions_outside_grid.csv"
    table.round(5).to_csv(file, index=False)
    print(f"{len(table)} maps, {int(table['usable'].sum())} in images with a 20 m grid")
    print(table.median(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
