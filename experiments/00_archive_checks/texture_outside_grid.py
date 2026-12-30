"""How much of every texture and plume lies outside the 20 m grid, at the 373 sites.

Shares are given before and after rounding to integers, and also for the part that neither
bilinear nor cubic interpolation can produce. No network is run.
Reads   design.csv.gz of experiment 01, injection_sites.csv, prepared images in work/
Writes  data/results/00_archive_checks/texture_outside_grid.csv
Supports the shares quoted in Sections "Controls without Methane", S8.3 and S9.2.
"""
import numpy as np
import pandas as pd

from insertion_controls.detectors.scoring_jobs import texture_images
from insertion_controls.forward.instrument import SWIR_INDEX
from insertion_controls.injection.changes import share_outside_grid
from insertion_controls.paths import results
from insertion_controls.projection.grid import outside_both_grids
from insertion_controls.projection.textures import apply_change, rms

B12 = 1  # position in a change of B11 and B12


def share_of_energy(part, change):
    return (part ** 2).sum() / max((change ** 2).sum(), 1e-9)


def describe_change(change, target, mask_with_margin):
    rounded = target[SWIR_INDEX].astype(float) - apply_change(target, change)[SWIR_INDEX]
    relative_b12 = np.abs(change[B12] / np.maximum(target[SWIR_INDEX[B12]], 1))
    outside_both = outside_both_grids(change, target)
    return {
        "outside_grid": share_outside_grid(change, target),
        "outside_grid_rounded": share_outside_grid(rounded, target),
        "outside_both": float(np.sqrt(share_of_energy(outside_both, change))),
        "rms_b12_dn": float(rms(change)[B12, 0, 0]),
        "largest_b12_change": float(relative_b12.max()),
        "share_of_energy_in_mask": float(share_of_energy(change * mask_with_margin, change)),
    }


def main():
    rows = []
    for image in texture_images():
        for name, change in {**image.textures, **image.plumes}.items():
            description = describe_change(change, image.target, image.mask_with_margin)
            rows.append({"site": image.site.site, "condition": name, **description})
    table = pd.DataFrame(rows)
    file = results("00_archive_checks") / "texture_outside_grid.csv"
    table.round(5).to_csv(file, index=False)
    print(table.groupby("condition", sort=False).median(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
