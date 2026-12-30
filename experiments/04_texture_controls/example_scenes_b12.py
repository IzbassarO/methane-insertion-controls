"""B12 of the five example scenes, taken directly from Copernicus Sentinel-2 Level-1C files.

These are the grey images in Figures 4a and S5 and in the table-of-contents graphic. The band is
interpolated from 20 m to 10 m in the same way and with the same alignment as in the MARS-S2L
archive, so the plume outlines fit. The script stops if a pixel differs from the archive image by
more than one digital number.
Reads   the image index in work/mars_s2l, work/04_texture_controls/example_<percentile>.npz from
        example_scenes.py, and public Level-1C files (Google Cloud bucket, no account needed)
Writes  work/04_texture_controls/copernicus_b12_<percentile>.npz
"""
import json
import re

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

from insertion_controls.archive.download import SENTINEL2_BUCKET, fetch_url
from insertion_controls.archive.image_index import load_image_index
from insertion_controls.archive.sentinel2_l1c import (
    STORAGE,
    find_product,
    harmonise,
)
from insertion_controls.injection.plumes_in_scenes import load_sites
from insertion_controls.paths import results, work

FOLDER = work("04_texture_controls")
LARGEST_DIFFERENCE_DN = 1  # from rounding
IMAGE_SIZE = 200  # pixels of 10 m
MARGIN = 2  # pixels of 20 m read around the image


def image_of_site(index, site):
    """Row of the archive index for the image of one site."""
    found = index[
        (index.id_location == site.archive_site_id)
        & (index.day == site.date)
        & (index.satellite == site.satellite)
    ]
    return found.iloc[0]


def positions_in_file(first_edge_m):
    """Centres of the 10 m pixels in units of 20 m pixels, from the edge of the file.

    In the archive the band lies 10 m off along every axis on which the image starts at a multiple
    of 20 m. The same shift is made here.
    """
    archive_shift = 0.5 if round(first_edge_m / 10) % 2 == 0 else 0
    return first_edge_m / 20 + (np.arange(IMAGE_SIZE) + 0.5) / 2 - 0.5 + archive_shift


def interpolate_band(address, image, baseline):
    """The band at the 10 m pixels of the image, by bilinear interpolation of the 20 m pixels."""
    with rasterio.open(address) as file:
        row = positions_in_file(file.transform.f - image.transform_f)
        column = positions_in_file(image.transform_c - file.transform.c)
        first_row, first_column = int(row[0]) - MARGIN, int(column[0]) - MARGIN
        size = IMAGE_SIZE // 2 + 2 * MARGIN + 2
        pixels_20m = file.read(1, window=Window(first_column, first_row, size, size))
    grid = np.meshgrid(row - first_row, column - first_column, indexing="ij")
    numbers = harmonise(pixels_20m, baseline).astype(float)
    return np.round(map_coordinates(numbers, grid, order=1)).astype(np.uint16)


def b12_from_copernicus(image):
    """B12 at 10 m on the pixels of an archive image, and the name of the product."""
    tile = re.search(r"_T(\d{2}[A-Z]{3})_", image.tile)[1]
    product = find_product(image.satellite, tile, image.day)
    address = f"{STORAGE}/storage/v1/b/{SENTINEL2_BUCKET}/o?prefix={product}GRANULE/"
    files = [item["name"] for item in json.loads(fetch_url(address))["items"]]
    file = next(name for name in files if name.endswith("_B12.jp2"))
    name = product.rstrip("/").split("/")[-1]
    baseline = int(re.search(r"_N(\d{4})_", name)[1])
    address = f"/vsicurl/{STORAGE}/{SENTINEL2_BUCKET}/{file}"
    return interpolate_band(address, image, baseline), name


def main():
    index = load_image_index()
    sites = load_sites().set_index("site")
    examples = pd.read_csv(results("04_texture_controls") / "example_scenes.csv")
    for quantile, site in examples.groupby("quantile").site.first().items():
        percentile = round(100 * quantile)
        band, product = b12_from_copernicus(image_of_site(index, sites.loc[site]))
        archive_band = np.load(FOLDER / f"example_{percentile}.npz")["b12"].astype(int)
        difference = np.abs(band.astype(int) - archive_band)
        if difference.max() > LARGEST_DIFFERENCE_DN:
            raise ValueError(f"{site}: B12 differs from the archive by {difference.max()}")
        np.savez_compressed(FOLDER / f"copernicus_b12_{percentile}.npz", b12=band, product=product)
        print(f"{percentile}th percentile, {product}: {100 * (difference == 0).mean():.2f}% of the "
              "pixels equal the archive image, the others differ by 1")


if __name__ == "__main__":
    main()
