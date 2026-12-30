"""Add five older references to the overpasses near cataloged plumes, and score these images with
both detectors.

Reads work/03_cataloged_overpasses (list of overpasses, prepared images, and the Carbon Mapper
catalog plumes_og_ch4.csv, whose rows may not be redistributed) and the weights of the published
network. None of them is in the repository. Downloads public Level-1C images.
Writes work/09_reference_replacement/ten_references_cataloged/<detector>/<image>.npz for the 148
overpasses with ten usable references, the basis of the rows for these overpasses in Table S11 and
of Figure S10a.
"""
import json
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd
from georeader.geotensor import GeoTensor
from shapely.geometry import Point, shape

from insertion_controls.archive.cataloged import search_areas, wind_vector
from insertion_controls.archive.cataloged_windows import (
    geometry_of_references,
    image_window,
    product_name,
    stored_window,
)
from insertion_controls.archive.prepare_images import compare_with_reference
from insertion_controls.archive.reference_scenes import (
    CATALOG_DAY,
    OVERPASSES,
    TEN_REFERENCES,
    load_prepared,
    load_scenes,
    save_arrays,
)
from insertion_controls.archive.sentinel2_l1c import (
    cloud_mask,
    find_product,
    read_window,
    six_bands,
)
from insertion_controls.detectors.marss2l import score_image_list
from insertion_controls.detectors.mbmp import collect_scores, retrieval_maps
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE
from insertion_controls.names import PUBLISHED_NETWORK
from insertion_controls.paths import work

CATALOG = work("03_cataloged_overpasses") / "plumes_og_ch4.csv"
SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
SEARCH_ATTEMPTS = 4
MOST_SEARCH_RESULTS = 300

WINDOW_DAYS = 120
MAX_CLOUD_PERCENT = 30
MIN_CLEAR_SHARE = 0.95
SAME_PLACE_DEGREES = 0.03
MOST_CANDIDATES = 24

SINGLES_AND_SETS_OF_FIVE = [(number,) for number in range(10)] + list(SETS_OF_FIVE)
OLDER_REFERENCES = TEN_REFERENCES / "older_references"


# ---------------------------------------------------------------- choice of older images
def search_images(query):
    request = urllib.request.Request(
        SEARCH_URL, json.dumps(query).encode(), {"Content-Type": "application/json"})
    for attempt in range(SEARCH_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=40) as answer:
                return json.load(answer)["features"]
        except OSError:
            if attempt == SEARCH_ATTEMPTS - 1:
                raise
            time.sleep(3 * (attempt + 1))


def images_before(overpass):
    """Entries of the public image catalog for the tile. The query holds only tile and dates, so no
    plume position leaves the computer.
    """
    end = pd.Timestamp(overpass.when)
    first, last = end - pd.Timedelta(days=WINDOW_DAYS), end - pd.Timedelta(hours=12)
    found = search_images({
        "collections": ["sentinel-2-l1c"],
        "query": {"grid:code": {"eq": f"MGRS-{overpass.tile}"}},
        "datetime": f"{first:%Y-%m-%dT%H:%M:%SZ}/{last:%Y-%m-%dT%H:%M:%SZ}",
        "limit": MOST_SEARCH_RESULTS,
    })
    if len(found) >= MOST_SEARCH_RESULTS:
        raise ValueError("the list of images may be cut off")
    return sorted(found, key=lambda image: image["properties"]["datetime"])


def days_with_cataloged_plume(overpass, catalog):
    north = abs(catalog.plume_latitude - overpass.lat)
    east = abs(catalog.plume_longitude - overpass.lon) * np.cos(np.radians(overpass.lat))
    near = (north < SAME_PLACE_DEGREES) & (east < SAME_PLACE_DEGREES)
    return set(catalog.datetime[near].str[:10])


def older_candidates(overpass, catalog):
    """(day, satellite) of usable images older than the six known reference days, newest first."""
    source = Point(overpass.lon, overpass.lat)
    days_with_plume = days_with_cataloged_plume(overpass, catalog)
    satellite_of_day = {}
    for image in images_before(overpass):
        day = image["properties"]["datetime"][:10]
        satellite, tile = image["id"].split("_")[:2]
        usable = (
            day not in days_with_plume
            and day < overpass.day
            and tile == overpass.tile
            and image["properties"]["eo:cloud_cover"] < MAX_CLOUD_PERCENT
            and shape(image["geometry"]).covers(source)
        )
        if usable:
            satellite_of_day[day] = satellite
    known_days = overpass.reference_days.split()
    # The known days count toward the limit, whether or not the search returned them.
    newest = sorted({*satellite_of_day, *known_days}, reverse=True)[:MOST_CANDIDATES]
    return [(day, satellite_of_day[day]) for day in newest if day < known_days[-1]]


# ---------------------------------------------------------------- preparation
def aligned_reference(overpass, day, satellite, prepared, threads):
    """(aligned image, difference, geometry) of one day, or None if fewer than 95% of the pixels are
    clear.
    """
    crs, transform = image_window(overpass)
    stored = stored_window(overpass, day)
    if stored:
        product = product_name(stored)
    else:
        product = find_product(satellite, overpass.tile, day)
    _, bands, sun_zenith, view_zenith = read_window(product, transform, threads)
    clear = (cloud_mask(bands, transform, crs, satellite) == 0) & (bands != 0).all(0)
    if clear.mean() < MIN_CLEAR_SHARE:
        return None
    difference, aligned, _ = compare_with_reference(
        GeoTensor(prepared["target"], transform, crs, fill_value_default=0),
        GeoTensor(prepared["cloudmask"] == 0, transform, crs, fill_value_default=False),
        GeoTensor(six_bands(bands, transform), transform, crs, fill_value_default=0),
        GeoTensor(clear, transform, crs, fill_value_default=False))
    if not np.isfinite(difference):
        return None
    return aligned, difference, (satellite, sun_zenith, view_zenith)


def prepare_older_references(overpass, catalog, threads):
    """Save the sixth to tenth reference of an overpass, if there are that many. Returns whether
    there are.
    """
    file = OLDER_REFERENCES / f"{overpass.image}.npz"
    if file.exists():
        return True
    candidates = older_candidates(overpass, catalog)
    if len(candidates) < 4:
        return False
    prepared = load_prepared(OVERPASSES, overpass.image)
    # The sixth reference is already on disk: it is the oldest reference of the earlier day.
    sixth_day = overpass.reference_days.split()[-1]
    sixth_satellite = stored_window(overpass, sixth_day).name[:3]
    chosen = []
    for day, satellite in [(sixth_day, sixth_satellite), *candidates]:
        try:
            reference = aligned_reference(overpass, day, satellite, prepared, threads)
        except (FileNotFoundError, ValueError, StopIteration) as error:
            print(overpass.image, "image left out:", type(error).__name__, flush=True)
            reference = None
        if reference is None and day == sixth_day:
            return False
        if reference is not None:
            chosen.append(reference)
        if len(chosen) == 5:
            break
    if len(chosen) < 5:
        return False
    images, differences, geometries = zip(*chosen)
    satellites, sun_zeniths, view_zeniths = zip(*geometries)
    save_arrays(file, {
        "references": np.stack(images),
        "difference": differences,
        "satellite": satellites,
        "sun_zenith_deg": sun_zeniths,
        "view_zenith_deg": view_zeniths,
    })
    return True


# ---------------------------------------------------------------- scores
def ten_references(overpass):
    """Prepared arrays of the overpass, its ten references and their differences, newest first."""
    prepared = load_prepared(OVERPASSES, overpass.image)
    older = np.load(OLDER_REFERENCES / f"{overpass.image}.npz")
    references = np.concatenate([prepared["refs"], older["references"]])
    differences = np.concatenate([prepared["difference"], older["difference"]])
    return prepared, older, references, differences


def circles_of(overpass):
    """The circle around the source and the same circle shifted upwind."""
    areas = search_areas((overpass.source_row, overpass.source_col), wind_vector(overpass))
    return areas[[0, 2]]


def score_with_network(overpasses):
    by_name = {overpass.image: overpass for overpass in overpasses}

    def images_of(name):
        overpass = by_name[name]
        prepared, _, references, differences = ten_references(overpass)
        image = (
            CATALOG_DAY, prepared["target"], references, prepared["cloudmask"],
            wind_vector(overpass))
        return {"difference": differences}, circles_of(overpass), [image]

    # Scores of the network lie between 0 and 1 and need a finer search than those of MBMP.
    measure = partial(collect_scores, subsets=SINGLES_AND_SETS_OF_FIVE, tolerance=1e-5)
    score_image_list(TEN_REFERENCES / PUBLISHED_NETWORK, list(by_name), images_of, measure)


def score_with_mbmp(overpass):
    file = TEN_REFERENCES / "MBMP" / f"{overpass.image}.npz"
    if file.exists():
        return
    prepared, older, references, differences = ten_references(overpass)
    target_geometry = (
        overpass.satellite, overpass.sun_zenith_deg, overpass.view_zenith_deg)
    older_geometries = zip(
        older["satellite"].tolist(), older["sun_zenith_deg"], older["view_zenith_deg"])
    maps = retrieval_maps(
        prepared["target"], references, prepared["cloudmask"],
        [target_geometry, *geometry_of_references(overpass)[:5], *older_geometries])
    scores = collect_scores(maps, circles_of(overpass), SINGLES_AND_SETS_OF_FIVE)
    save_arrays(file, {"difference": differences, CATALOG_DAY: scores})


def main():
    catalog = pd.read_csv(CATALOG)
    overpasses = [row for _, row in load_scenes(OVERPASSES).iterrows()]
    with ThreadPoolExecutor(32) as threads, ThreadPoolExecutor(6) as pool:
        complete = list(pool.map(
            lambda overpass: prepare_older_references(overpass, catalog, threads), overpasses))
    overpasses = [overpass for overpass, usable in zip(overpasses, complete) if usable]
    print(len(overpasses), "overpasses with ten references", flush=True)

    score_with_network(overpasses)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        list(pool.map(score_with_mbmp, overpasses))


if __name__ == "__main__":
    main()
