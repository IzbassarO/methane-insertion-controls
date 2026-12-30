"""Find the interpolation behind B11 and B12: in 300 training images and in the 374 test scenes.

Reads   data/results/00_archive_checks/sample_300_training_images.csv; images and index of the
        MARS-S2L archive (downloaded); images prepared by 01_injection_pathways/1_select_sites.py
Writes  data/results/00_archive_checks: interpolation_of_300_images.csv,
        interpolation_by_update_month.csv and interpolation_of_test_scenes.csv
Supports the text of SI Section "Recovery of 20 m pixels".
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.download import fetch_archive_file, read_archive_image
from insertion_controls.archive.image_index import load_image_index
from insertion_controls.archive.interpolation import (
    BICUBIC,
    BILINEAR,
    KERNEL_PHASES,
    ROUNDING_LIMIT,
    SAME_SPACE_PHASES,
    WHOLE_NUMBER_LIMIT,
    residuals,
    whole_number_test,
)
from insertion_controls.forward.instrument import SWIR_BANDS
from insertion_controls.injection.plumes_in_scenes import PREPARED_IMAGES
from insertion_controls.paths import IMAGE_LISTS, results

TABLES = results("00_archive_checks")
UNDECIDED = "bilinear or bicubic a=-0.5"
FIRST_BAND = {"image": 0, "reference": 6}  # an archive file holds six bands of both images
RESIDUAL_COLUMNS = dict(
    zip(
        KERNEL_PHASES,
        [
            "residual_nearest",
            "residual_bilinear",
            "residual_bicubic_a05",
            "residual_bicubic_a075",
            "residual_cubic_spline",
        ],
    )
)


def find_kernel(band):
    """The kernel that explains a band, its phases, and the results of the whole-number test."""
    fits = residuals(band)
    kernel = min(fits, key=lambda name: fits[name][0])
    residual, phase_row, phase_col = fits[kernel]
    bilinear = bicubic = np.nan
    phases_ambiguous = phase_row in SAME_SPACE_PHASES and phase_col in SAME_SPACE_PHASES
    if kernel in (BILINEAR, BICUBIC) and phases_ambiguous:
        bilinear = whole_number_test(band, BILINEAR, phase_row, phase_col)
        bicubic = whole_number_test(band, BICUBIC, phase_row, phase_col)
        if bilinear > max(WHOLE_NUMBER_LIMIT, bicubic):
            kernel = BILINEAR
        elif bicubic > WHOLE_NUMBER_LIMIT:
            kernel = BICUBIC
        else:
            kernel = UNDECIDED
        # The two residuals are equal up to the last digits; those of the named kernel are reported.
        residual, phase_row, phase_col = fits.get(kernel, fits[BILINEAR])
    row = {
        "best_kernel": kernel,
        "phase_row": phase_row,
        "phase_col": phase_col,
        "residual_is_rounding": residual < ROUNDING_LIMIT,
        "zeros": float((band == 0).mean()),
        "whole_number_score_bilinear": bilinear,
        "whole_number_score_bicubic": bicubic,
    }
    for name, column in RESIDUAL_COLUMNS.items():
        row[column] = round(fits[name][0], 4)
    return row


def test_training_images(sample):
    rows = []
    for image in sample.itertuples():
        fetch_archive_file(image.image_path)
        bands = read_archive_image(image.image_path).values
        for role, first_band in FIRST_BAND.items():
            for band, position in SWIR_BANDS.items():
                description = {
                    "archive_image_id": image.archive_image_id,
                    "archive_site_id": image.archive_site_id,
                    "satellite": image.satellite,
                    "role": role,
                    "band": band,
                }
                rows.append(description | find_kernel(bands[first_band + position]))
    return pd.DataFrame(rows)


def count_by_update_month(tested):
    """Number of images by kernel and by the month of the last change of their files."""
    images = tested[tested.role == "image"]
    by_band = images.pivot(
        index="archive_image_id", columns="band", values=["best_kernel", "residual_is_rounding"]
    )
    kernel_b11, kernel_b12 = by_band["best_kernel"].B11, by_band["best_kernel"].B12
    explained = by_band["residual_is_rounding"].all(axis=1) & (kernel_b11 == kernel_b12)
    explained &= kernel_b11.isin([BILINEAR, BICUBIC])
    kernel = kernel_b11.where(explained, "neither").replace(BICUBIC, "bicubic")
    updates = load_image_index().set_index("id_loc_image").last_update
    month = updates.reindex(kernel.index).str[:7]
    return pd.crosstab(month.rename("archive_update"), kernel.rename("kernel")).reset_index()


def test_scenes_of_experiment(sites):
    rows = []
    for site in sites:
        with np.load(PREPARED_IMAGES / f"{site}.npz") as prepared:
            target = prepared["target"]
        for band, position in SWIR_BANDS.items():
            residual, *phases = residuals(target[position])[BILINEAR]
            rows.append(
                {
                    "site": site,
                    "band": band,
                    "residual_dn": residual,
                    "whole_number_score_bilinear": whole_number_test(
                        target[position], BILINEAR, *phases
                    ),
                    "whole_number_score_bicubic": whole_number_test(
                        target[position], BICUBIC, *phases
                    ),
                }
            )
    table = pd.DataFrame(rows)
    bilinear, bicubic = table.whole_number_score_bilinear, table.whole_number_score_bicubic
    is_bilinear = bilinear > np.maximum(WHOLE_NUMBER_LIMIT, bicubic)
    other = np.where(bicubic > WHOLE_NUMBER_LIMIT, "bicubic", "unclear")
    table["kernel"] = np.where(is_bilinear, "bilinear", other)
    return table.round(4)


def main():
    sample = pd.read_csv(TABLES / "sample_300_training_images.csv")
    tested = test_training_images(sample)
    tested.to_csv(TABLES / "interpolation_of_300_images.csv", index=False)
    by_month = count_by_update_month(tested)
    by_month.to_csv(TABLES / "interpolation_by_update_month.csv", index=False)
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv").site
    scenes = test_scenes_of_experiment(sites)
    scenes.to_csv(TABLES / "interpolation_of_test_scenes.csv", index=False)
    print(tested.groupby(["role", "band", "best_kernel"]).size().to_string())
    print(scenes.groupby(["band", "kernel"]).size().to_string())


if __name__ == "__main__":
    main()
