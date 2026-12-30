"""Cut 2 km images from public Sentinel-2 Level-1C files, in the form of the archive images.

Used for the metered releases of 2024-2025 and for the overpasses near cataloged plumes, which are
not in the archive (SI, Section "Samples"). The files come from the free Google Cloud bucket; no
account is needed.
"""
import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ElementTree

# GDAL reads these settings in every thread; rasterio.Env would reach only the thread that opens it.
os.environ.update(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="2",
)

import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from georeader.geotensor import GeoTensor  # noqa: E402
from pyproj import Transformer  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

from insertion_controls.archive.download import BANDS, SENTINEL2_BUCKET, fetch_url  # noqa: E402
from insertion_controls.paths import WORK  # noqa: E402

ALL_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
]  # fmt: skip
IMAGE_SIZE = 200  # pixels of 10 m
L1C_FOLDER = WORK / "sentinel2_l1c"
STORAGE = "https://storage.googleapis.com"
READ_ATTEMPTS = 4
_one_cloud_mask_at_a_time = threading.Lock()


def find_product(satellite, tile, date):
    """Folder of the Level-1C product in the bucket; the newest processing if there are several."""
    zone, latitude_band, square = re.fullmatch(r"(\d{1,2})([A-Z])([A-Z]{2})", tile).groups()
    day = date.replace("-", "")
    prefix = f"tiles/{int(zone):02d}/{latitude_band}/{square}/{satellite}_MSIL1C_{day}"
    url = f"{STORAGE}/storage/v1/b/{SENTINEL2_BUCKET}/o?prefix={prefix}&delimiter=/"
    found = json.loads(fetch_url(url)).get("prefixes", [])
    products = [folder for folder in found if folder.endswith(".SAFE/")]
    if not products:
        raise FileNotFoundError(f"no L1C product {prefix}")
    return max(products, key=lambda folder: folder.rstrip("/").split("_")[-1])


def harmonise(numbers, baseline):
    """Remove the offset of 1000 that products carry since processing baseline 04.00.

    Zero means no data.
    """
    if baseline < 400:
        return numbers
    shifted = np.maximum(numbers.astype(np.int32) - 1000, 1)
    return np.where(numbers == 0, 0, shifted).astype(np.uint16)


def read_band(path, transform):
    """Nearest-neighbor values of one band at the 200 x 200 pixels of the image."""
    x = transform.c + 10 * (np.arange(IMAGE_SIZE) + 0.5)
    y = transform.f - 10 * (np.arange(IMAGE_SIZE) + 0.5)
    for attempt in range(READ_ATTEMPTS):
        try:
            with rasterio.open(path) as file:
                col = np.floor((x - file.transform.c) / file.transform.a).astype(int)
                row = np.floor((y - file.transform.f) / file.transform.e).astype(int)
                starts_outside = min(col.min(), row.min()) < 0
                ends_outside = col.max() >= file.width or row.max() >= file.height
                if starts_outside or ends_outside:
                    raise ValueError("the image crosses the edge of the tile")
                height, width = row[-1] - row[0] + 1, col[-1] - col[0] + 1
                values = file.read(1, window=Window(col[0], row[0], width, height))
            return values[np.ix_(row - row[0], col - col[0])]
        except rasterio.errors.RasterioError:
            if attempt == READ_ATTEMPTS - 1:
                raise
            time.sleep(2 * (attempt + 1))


def interpolate_like_archive(nearest, transform):
    """Bilinear interpolation of a 20 m band to 10 m, from its nearest-neighbor copy at 10 m.

    In the archive the SWIR bands lie 10 m off along every axis on which the image starts at a
    multiple of 20 m. References and targets must share this shift, so it is repeated here.
    """
    starts_inside_row = int(round(transform.f / 10)) % 2
    starts_inside_col = int(round(transform.c / 10)) % 2
    margins = ((starts_inside_row, starts_inside_row), (starts_inside_col, starts_inside_col))
    pixels_20m = np.pad(nearest, margins, mode="edge")[::2, ::2].astype(np.float64)

    def positions(size, starts_inside):
        archive_shift = not starts_inside
        return (np.arange(size) + starts_inside + 0.5 + archive_shift) / 2 - 0.5

    row = positions(nearest.shape[0], starts_inside_row)
    col = positions(nearest.shape[1], starts_inside_col)
    grid = np.meshgrid(row, col, indexing="ij")
    return np.round(map_coordinates(pixels_20m, grid, order=1, mode="nearest")).astype(np.uint16)


def six_bands(all_bands, transform):
    """The six bands of the archive images from the 13 bands of read_window."""
    image = []
    for band in BANDS:
        values = all_bands[ALL_BANDS.index(band)]
        if band in ("B11", "B12"):
            values = interpolate_like_archive(values, transform)
        image.append(values)
    return np.stack(image)


def download_window(product, transform, threads):
    """All bands as stored in the product, and the mean zenith angles of sun and sensor."""
    bucket = f"{STORAGE}/storage/v1/b/{SENTINEL2_BUCKET}/o"
    listing = f"{bucket}?prefix={product}GRANULE/&fields=items(name)"
    names = [item["name"] for item in json.loads(fetch_url(listing))["items"]]
    file_of_band = {
        band: next(name for name in names if name.endswith(f"_{band}.jp2")) for band in ALL_BANDS
    }
    metadata_file = next(name for name in names if name.endswith("MTD_TL.xml"))
    metadata = ElementTree.fromstring(fetch_url(f"{STORAGE}/{SENTINEL2_BUCKET}/{metadata_file}"))
    sun_zenith = float(metadata.find(".//Mean_Sun_Angle/ZENITH_ANGLE").text)
    view_angle = ".//Mean_Viewing_Incidence_Angle[@bandId='12']/ZENITH_ANGLE"
    view_zenith = float(metadata.find(view_angle).text)

    def read(band):
        address = f"/vsicurl/{STORAGE}/{SENTINEL2_BUCKET}/{file_of_band[band]}"
        return read_band(address, transform)

    return np.stack(list(threads.map(read, ALL_BANDS))), sun_zenith, view_zenith


def read_window(product, transform, threads):
    """Product name, 13 harmonised bands (nearest neighbor, 10 m), zenith angles of sun and sensor.

    A window is downloaded once and kept in L1C_FOLDER.
    """
    name = product.rstrip("/").split("/")[-1].removesuffix(".SAFE")
    file = L1C_FOLDER / f"{name}_{int(transform.c)}_{int(transform.f)}.npz"
    if not file.exists():
        numbers, sun_zenith, view_zenith = download_window(product, transform, threads)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, dn=numbers, sza=sun_zenith, vza=view_zenith)
    stored = np.load(file)
    baseline = int(re.search(r"_N(\d{4})_", name)[1])
    bands = harmonise(stored["dn"], baseline)
    return name, bands, float(stored["sza"]), float(stored["vza"])


def cloud_mask(all_bands, transform, crs, satellite):
    """Cloud mask of the detector package: 0 where the pixel is clear."""
    from marss2l.mars_sentinel2.s2lutils import compute_cloud_mask

    image = GeoTensor(all_bands, transform, crs, fill_value_default=0)
    with _one_cloud_mask_at_a_time:
        mask = compute_cloud_mask(image, ALL_BANDS, satellite=satellite)
    return np.asarray(mask.values).squeeze()


def window_around(latitude, longitude, tile):
    """Map projection and transform of a 2 km image around a point; row and column of the point."""
    hemisphere = 6 if latitude >= 0 else 7
    zone = int(re.match(r"[0-9]+", tile)[0])
    crs = f"EPSG:32{hemisphere}{zone:02d}"
    to_map = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = to_map.transform(longitude, latitude)
    transform = Affine(10, 0, round(x / 10) * 10 - 1000, 0, -10, round(y / 10) * 10 + 1000)
    row = (transform.f - y) / 10 - 0.5
    col = (x - transform.c) / 10 - 0.5
    return crs, transform, (row, col)
