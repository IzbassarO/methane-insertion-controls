"""Cuts Sentinel-2 images of the two release sites of 2024-2025 from public Level-1C files.

Takes every overpass with less than 60 % tile cloud, with and without a release: days without a
release give the reference images and the comparison images. No network is run.
Reads   the public image catalog and the free Google bucket of Sentinel-2 files (no account needed)
Writes  data/image_lists/release_overpasses.csv; images in work/02_metered_releases/images/
Leads to Figure 3 and Section S1.3; the images of 2021-2022 come from the MARS-S2L archive instead.
"""
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from insertion_controls.archive.download import fetch_url
from insertion_controls.archive.sentinel2_l1c import (
    ALL_BANDS,
    cloud_mask,
    find_product,
    read_window,
    six_bands,
    window_around,
)
from insertion_controls.paths import IMAGE_LISTS, work

IMAGES = work("02_metered_releases") / "images"
SENTINEL2_SEARCH = "https://earth-search.aws.element84.com/v1/search"
PERIOD = "2024-04-01T00:00:00Z/2025-12-31T23:59:59Z"
MAX_TILE_CLOUD_PERCENT = 60
SITES = {
    "Casa Grande": {"position": (32.821749, -111.785795), "before": "2026"},
    # The releases at Evanston ended in 2024.
    "Evanston": {"position": (41.276075, -110.93061), "before": "2025-02-01"},
}
COLUMNS = [
    "site", "date", "satellite", "tile", "tile_cloud", "crs", "window_x_m", "window_y_m",
    "source_row", "source_col", "product", "sensing", "sun_zenith_deg", "view_zenith_deg",
    "file", "clear_share",
]  # fmt: skip


def search_images(latitude, longitude):
    """All Sentinel-2 Level-1C images of a point in the period, as a table."""
    half = 0.0005  # degrees; the search needs a small area
    area = [longitude - half, latitude - half, longitude + half, latitude + half]
    query = {
        "collections": "sentinel-2-l1c",
        "limit": 500,
        "datetime": PERIOD,
        "bbox": ",".join(f"{edge:.5f}" for edge in area),
    }
    url = f"{SENTINEL2_SEARCH}?{urllib.parse.urlencode(query)}"
    images = []
    while url:
        page = json.loads(fetch_url(url))
        for image in page["features"]:
            satellite, tile = image["id"].split("_")[:2]
            properties = image["properties"]
            images.append(
                {
                    "time": properties["datetime"],
                    "date": properties["datetime"][:10],
                    "satellite": satellite,
                    "tile": tile,
                    "tile_cloud": properties.get("eo:cloud_cover"),
                }
            )
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
    return pd.DataFrame(images)


def choose_overpasses(images, before):
    """Overpasses with few clouds, all from the tile that covers the site most often."""
    images = images[
        (images.tile == images.tile.mode()[0])
        & (images.tile_cloud < MAX_TILE_CLOUD_PERCENT)
        & (images.date < before)
    ]
    return images.sort_values("time").drop_duplicates(["date", "satellite"])


def save_image(file, all_bands, transform, crs, satellite):
    no_data = (all_bands == 0).any(0)
    np.savez_compressed(
        file,
        image=six_bands(all_bands, transform),
        cloudmask=cloud_mask(all_bands, transform, crs, satellite).astype(np.uint8),
        nodata=no_data,
    )


def read_overpass(site, position, overpass, threads):
    """Save the image of one overpass and return its row of the table."""
    crs, transform, (source_row, source_col) = window_around(*position, overpass.tile)
    row = {
        "site": site,
        "date": overpass.date,
        "satellite": overpass.satellite,
        "tile": overpass.tile,
        "tile_cloud": overpass.tile_cloud,
        "crs": crs,
        "window_x_m": transform.c,
        "window_y_m": transform.f,
        "source_row": source_row,
        "source_col": source_col,
    }
    file = IMAGES / f"{site.replace(' ', '')}_{overpass.date}_{overpass.satellite}.npz"
    try:
        product = find_product(overpass.satellite, overpass.tile, overpass.date)
        name, all_bands, sun_zenith, view_zenith = read_window(product, transform, threads)
        if not file.exists():
            save_image(file, all_bands, transform, crs, overpass.satellite)
    except Exception as error:  # a missing product must not stop the others
        print(f"{file.stem} was not read: {error!r}", flush=True)
        return row
    stored = np.load(file)
    clear = (stored["cloudmask"] == 0) & ~stored["nodata"]
    return row | {
        "product": name,
        "sensing": name.split("_")[2],
        "sun_zenith_deg": sun_zenith,
        "view_zenith_deg": view_zenith,
        "file": file.name,
        "clear_share": float(clear.mean()),
    }


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(len(ALL_BANDS)) as threads:
        for site, details in SITES.items():
            images = search_images(*details["position"])
            overpasses = choose_overpasses(images, details["before"])
            print(site, len(overpasses), "overpasses", flush=True)
            for overpass in overpasses.itertuples():
                rows.append(read_overpass(site, details["position"], overpass, threads))
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table.to_csv(IMAGE_LISTS / "release_overpasses.csv", index=False)


if __name__ == "__main__":
    main()
