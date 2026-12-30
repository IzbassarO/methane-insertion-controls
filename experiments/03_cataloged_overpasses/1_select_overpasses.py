"""Selects Sentinel-2 overpasses near cataloged methane plumes and prepares their images.

You have to download the plume catalog of Carbon Mapper yourself, because its rows may not be
redistributed. Everything written to work/ here holds such rows and must not be published either.
Save the table of oil and gas plumes as work/03_cataloged_overpasses/plumes_og_ch4.csv. Address:
https://api.carbonmapper.org/api/v1/catalog/plume-csv?sectors=1B2&plume_gas=CH4&limit=50000

The study used the catalog of 23 December 2026. A later one gives another selection.

Reads   the catalog; public Sentinel-2 Level-1C files; the sites used in the other experiments,
        among them earlier_sites.csv, a list of sites of our earlier work that is not published
Writes  work/03_cataloged_overpasses: overpass_list.csv, overpasses.csv, prepared/<code>.npz;
        data/image_lists: selection_cataloged.csv, cataloged_by_rate.csv, cataloged_by_country.csv
Gives   the lower part of Table S1 and the numbers of overpasses in Section S1.4
"""
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# A stalled read must fail, so that it is tried again.
os.environ.update(GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from georeader.geotensor import GeoTensor  # noqa: E402

from insertion_controls.archive.download import USER_AGENT  # noqa: E402
from insertion_controls.archive.image_index import (  # noqa: E402
    MIN_IMAGE_DISTANCE_KM,
    MIN_SITE_DISTANCE_KM,
    distance_km,
    load_image_index,
    one_row_per_site,
    sites_seen_by_network,
)
from insertion_controls.archive.prepare_images import (  # noqa: E402
    MAX_RECOVERY_RMS,
    compare_with_reference,
)
from insertion_controls.archive.sentinel2_l1c import (  # noqa: E402
    IMAGE_SIZE,
    cloud_mask,
    find_product,
    read_window,
    six_bands,
    window_around,
)
from insertion_controls.archive.site_selection import (  # noqa: E402
    groups_without_common_pixels,
    sites_of_earlier_work,
)
from insertion_controls.forward.gaussian_plume import recover_20m  # noqa: E402
from insertion_controls.forward.instrument import SWIR_INDEX  # noqa: E402
from insertion_controls.paths import IMAGE_LISTS, work  # noqa: E402

FOLDER = work("03_cataloged_overpasses")
CATALOG = FOLDER / "plumes_og_ch4.csv"
OVERPASS_LIST = FOLDER / "overpass_list.csv"
PREPARED = FOLDER / "prepared"
CANDIDATES_OF_OTHER_SAMPLES = [
    work("09_reference_replacement") / "209_sites/candidates.csv",
    work("09_reference_replacement") / "133_sites/candidates.csv",
]
SENTINEL2_SEARCH = "https://earth-search.aws.element84.com/v1/search"

# Selection of plumes
FIRST_YEAR = "2017"
MIN_RATE_KG_H = 1000
LOCAL_SOLAR_HOURS = (9, 13)
MAX_MINUTES_APART = 60
MAX_TILE_CLOUD_PERCENT = 40
OVERPASSES_PER_PLACE = 3

# Selection of images. The overpass needs five references. The newest of the six serves as an image
# without a plume, whose references are the other five.
EARLIER_IMAGES = 6
MAX_DAYS_BEFORE = 120
MAX_EARLIER_TILE_CLOUD_PERCENT = 30
MAX_EARLIER_IMAGES_TRIED = 14
MIN_CLEAR_SHARE = 0.8
MIN_CLEAR_SHARE_EARLIER = 0.95
MIN_CLEAR_SHARE_AT_SOURCE = 0.95
SOURCE_RADIUS_PIXELS = 30

ASSUMED_WIND_SPEED_M_S = 4.0  # where the catalog has none
KM_PER_DEGREE = 111.2
OVERPASSES_AT_ONCE = 4
FILE_READERS = 26


# ---------------------------------------------------------------- search for Sentinel-2 images
def search_images(query):
    """Answer of the public image catalog; tried again if the connection fails."""
    content = json.dumps(query).encode()
    headers = {"Content-Type": "application/json", **USER_AGENT}
    for attempt in range(6):
        try:
            request = urllib.request.Request(SENTINEL2_SEARCH, content, headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)["features"]
        except OSError:
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))


def find_images(latitude, longitude, start, end):
    """Sentinel-2 Level-1C images that cover a point between two times."""
    time_format = "%Y-%m-%dT%H:%M:%SZ"
    found = search_images(
        {
            "collections": ["sentinel-2-l1c"],
            "intersects": {"type": "Point", "coordinates": [longitude, latitude]},
            "datetime": f"{start.strftime(time_format)}/{end.strftime(time_format)}",
            "limit": 400,
        }
    )
    rows = [
        {
            "item": image["id"],
            "when": image["properties"]["datetime"],
            "cloud": image["properties"].get("eo:cloud_cover"),
        }
        for image in found
    ]
    images = pd.DataFrame(rows, columns=["item", "when", "cloud"])
    images["when"] = pd.to_datetime(images.when, utc=True, format="mixed")
    images["satellite"] = images["item"].str[:3]
    images["mgrs"] = images["item"].str.split("_").str[1]
    return images


# ---------------------------------------------------------------- list of overpasses
def load_catalog():
    """The catalog with shorter column names; `t` is the time of the plume."""
    if not CATALOG.exists():
        raise SystemExit(f"{CATALOG} is missing; see the text at the top of this script.")
    catalog = pd.read_csv(CATALOG, low_memory=False)
    catalog = catalog.rename(
        columns={"plume_latitude": "lat", "plume_longitude": "lon", "emission_auto": "kgh"}
    )
    catalog["t"] = pd.to_datetime(catalog.datetime, utc=True, format="mixed")
    catalog["day"] = catalog.datetime.str[:10]
    return catalog


def nearest_overpass(plume):
    """The Sentinel-2 image nearest in time to a plume, as a row of the list, or None."""
    margin = pd.Timedelta(minutes=MAX_MINUTES_APART)
    images = find_images(plume.lat, plume.lon, plume.t - margin, plume.t + margin)
    if images.empty:
        return None
    images["minutes"] = (images.when - plume.t).dt.total_seconds() / 60
    image = images.sort_values("minutes", key=abs).iloc[0]
    return {
        "plume_id": plume.plume_id,
        "lat": plume.lat,
        "lon": plume.lon,
        "t": plume.t,
        "instrument": plume.instrument,
        "country": plume.country,
        "kgh": plume.kgh,
        "kgh_sd": plume.emission_uncertainty_auto,
        "wind": plume.wind_speed_avg_auto,
        "wind_from": plume.wind_direction_avg_auto,
        "dt_min": image.minutes,
        "cloud": image.cloud,
        "item": image["item"],
        "when": image.when,
        "satellite": image.satellite,
        "mgrs": image.mgrs,
    }


def far_from_sites(plumes):
    """Plumes far from the sites of the network, and those of them far from all used sites."""
    index = load_image_index()
    sites = one_row_per_site(index)
    used = sites_of_earlier_work()
    for file in CANDIDATES_OF_OTHER_SAMPLES:
        used |= set(pd.read_csv(file).archive_site_id)
    distance_to_seen = distance_km(plumes, sites.loc[sorted(sites_seen_by_network(index))])
    far_from_seen = plumes[distance_to_seen >= MIN_IMAGE_DISTANCE_KM]
    distance_to_used = distance_km(far_from_seen, sites.loc[sorted(used)])
    return far_from_seen, far_from_seen[distance_to_used >= MIN_SITE_DISTANCE_KM].copy()


def strongest_plume_per_overpass(plumes):
    """One plume per place and day; at each place the overpasses nearest in time to their plumes."""
    plumes["place"] = groups_without_common_pixels(plumes)
    plumes["day"] = plumes.when.dt.strftime("%Y-%m-%d")
    plumes = plumes.sort_values("kgh", ascending=False).drop_duplicates(["place", "day"])
    plumes["minutes_apart"] = plumes.dt_min.abs()
    plumes = plumes.sort_values(["place", "minutes_apart"]).drop(columns="minutes_apart")
    return plumes[plumes.groupby("place").cumcount() < OVERPASSES_PER_PLACE].copy()


def list_overpasses(catalog):
    """The list of overpasses to prepare, and the number of plumes left after every criterion."""
    counts = []

    def count(step, plumes):
        places = len(set(groups_without_common_pixels(plumes)))
        counts.append({"step": step, "plumes": len(plumes), "places": places})

    strong = catalog[(catalog.t >= FIRST_YEAR) & (catalog.kgh >= MIN_RATE_KG_H)]
    counts.append(
        {"step": "plumes of at least 1 t/h since 2017", "plumes": len(strong), "places": None}
    )
    solar_time = (strong.t.dt.hour + strong.t.dt.minute / 60 + strong.lon / 15) % 24
    near_noon = strong[solar_time.between(*LOCAL_SOLAR_HOURS)]
    with ThreadPoolExecutor(6) as threads:
        found = list(threads.map(nearest_overpass, near_noon.itertuples()))
    plumes = pd.DataFrame([row for row in found if row is not None])

    plumes = plumes[plumes.dt_min.abs() <= MAX_MINUTES_APART]
    count("Sentinel-2 L1C within 60 minutes", plumes)
    plumes = plumes[plumes.cloud < MAX_TILE_CLOUD_PERCENT]
    count("tile cloud below 40 %", plumes)
    far_from_seen, plumes = far_from_sites(plumes)
    count(">= 2.83 km from every training and validation site of the network", far_from_seen)
    count(">= 3 km from every site used in an earlier experiment", plumes)
    plumes = strongest_plume_per_overpass(plumes)
    count("strongest plume of an overpass, at most 3 overpasses per place", plumes)
    plumes["code"] = [f"R{number:03d}" for number in range(1, len(plumes) + 1)]
    return plumes, pd.DataFrame(counts)


# ---------------------------------------------------------------- images of one overpass
def read_image(satellite, tile, day, window, threads):
    """Six bands, clear pixels, and zenith angles of sun and sensor of one Sentinel-2 image."""
    crs, transform, _ = window
    product = find_product(satellite, tile, day)
    _, all_bands, sun_zenith, view_zenith = read_window(product, transform, threads)
    clouds = cloud_mask(all_bands, transform, crs, satellite)
    clear = (clouds == 0) & ~(all_bands == 0).any(0)
    return six_bands(all_bands, transform), clear, sun_zenith, view_zenith


def clear_around_source(clear, source):
    row, col = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    near = np.hypot(row - source[0], col - source[1]) <= SOURCE_RADIUS_PIXELS
    return clear[near].mean()


def clear_earlier_images(overpass, days_with_plume, window, threads):
    """The six newest clear images before the overpass, without days with a cataloged plume."""
    when = pd.Timestamp(overpass.when)
    start, end = when - pd.Timedelta(days=MAX_DAYS_BEFORE), when - pd.Timedelta(hours=12)
    found = find_images(overpass.lat, overpass.lon, start, end)
    found = found[
        (found.mgrs == overpass.mgrs) & (found.cloud < MAX_EARLIER_TILE_CLOUD_PERCENT)
    ].copy()
    found["day"] = found.when.dt.strftime("%Y-%m-%d")
    found = found.sort_values("when", ascending=False).drop_duplicates("day")
    found = found[~found.day.isin(days_with_plume)]

    images = []
    for candidate in found.head(MAX_EARLIER_IMAGES_TRIED).itertuples():
        try:
            image, clear, sun_zenith, view_zenith = read_image(
                candidate.satellite, overpass.mgrs, candidate.day, window, threads
            )
        except (ValueError, FileNotFoundError):  # tile edge, or the product is not in the bucket
            continue
        if clear.mean() >= MIN_CLEAR_SHARE_EARLIER:
            images.append(
                {
                    "day": candidate.day,
                    "satellite": candidate.satellite,
                    "image": image,
                    "clear": clear,
                    "sun_zenith": sun_zenith,
                    "view_zenith": view_zenith,
                }
            )
        if len(images) == EARLIER_IMAGES:
            break
    return images


def align_references(image, clear, references, window):
    """Mean differences of the references from an image, and the references aligned to it."""
    crs, transform, _ = window

    def with_position(values, fill_value):
        return GeoTensor(values, transform, crs, fill_value_default=fill_value)

    differences, aligned = [], []
    for reference in references:
        difference, moved, _ = compare_with_reference(
            with_position(image, 0),
            with_position(clear, False),
            with_position(reference["image"], 0),
            with_position(reference["clear"], False),
        )
        differences.append(difference)
        aligned.append(moved)
    return differences, np.stack(aligned)


def prepare_overpass(overpass, days_with_plume, threads):
    """Prepare one overpass and an earlier image of the same place, and save prepared/<code>.npz.

    Returns a description, whose entry `excluded` names the reason if the overpass cannot be used.
    In the file, `blank` is the earlier image; masks are 1 where a pixel is cloudy or has no data.
    """
    file = PREPARED / f"{overpass.code}.npz"
    description = {"code": overpass.code, "excluded": ""}
    if file.exists():
        return description | json.loads(str(np.load(file)["info"]))
    window = window_around(overpass.lat, overpass.lon, overpass.mgrs)
    source = window[2]
    try:
        image, clear, sun_zenith, view_zenith = read_image(
            overpass.satellite, overpass.mgrs, overpass.day, window, threads
        )
    except (ValueError, FileNotFoundError) as error:
        return description | {"excluded": f"no usable product: {str(error)[:60]}"}

    description |= {"clear": float(clear.mean()), "sza": sun_zenith, "vza": view_zenith}
    source_is_clear = clear_around_source(clear, source) >= MIN_CLEAR_SHARE_AT_SOURCE
    if clear.mean() < MIN_CLEAR_SHARE or not source_is_clear:
        return description | {"excluded": "cloud over the image or the source"}

    earlier_images = clear_earlier_images(overpass, days_with_plume, window, threads)
    description["references"] = len(earlier_images)
    if len(earlier_images) < EARLIER_IMAGES:
        return description | {"excluded": "fewer than 6 clear earlier images"}

    earlier = earlier_images[0]
    differences, references = align_references(image, clear, earlier_images[:5], window)
    earlier_differences, earlier_references = align_references(
        earlier["image"], earlier["clear"], earlier_images[1:], window
    )
    recovery_rms = max(
        recover_20m(values[band])[0] for values in (image, earlier["image"]) for band in SWIR_INDEX
    )
    description |= {
        "blank_day": earlier["day"],
        "blank_satellite": earlier["satellite"],
        "blank_sza": earlier["sun_zenith"],
        "blank_vza": earlier["view_zenith"],
        "ref_days": " ".join(candidate["day"] for candidate in earlier_images),
        "src_row": float(source[0]),
        "src_col": float(source[1]),
        "rms": float(recovery_rms),
    }
    similarity_defined = np.isfinite(differences + earlier_differences).all()
    if recovery_rms > MAX_RECOVERY_RMS or not similarity_defined:
        return description | {"excluded": "20 m grid not recovered or similarity undefined"}

    unfinished = file.with_suffix(".part.npz")
    np.savez(
        unfinished,
        target=image,
        cloudmask=(~clear).astype(np.uint8),
        refs=references,
        difference=differences,
        blank=earlier["image"],
        blank_cloudmask=(~earlier["clear"]).astype(np.uint8),
        blank_refs=earlier_references,
        blank_difference=earlier_differences,
        info=json.dumps(description),
    )
    unfinished.rename(file)
    return description


def days_with_cataloged_plume(overpass, catalog):
    """Days with any plume within about 3 km. They are never a reference."""
    degrees = 0.03
    near = (catalog.lat - overpass.lat).abs() < degrees
    longitude_difference = (catalog.lon - overpass.lon).abs() * np.cos(np.radians(overpass.lat))
    return set(catalog[near & (longitude_difference < degrees)].day)


def prepare_all(overpasses, catalog):
    PREPARED.mkdir(parents=True, exist_ok=True)
    rows = []
    readers = ThreadPoolExecutor(FILE_READERS)
    with readers, ThreadPoolExecutor(OVERPASSES_AT_ONCE) as threads:
        jobs = {}
        for overpass in overpasses.itertuples():
            days = days_with_cataloged_plume(overpass, catalog)
            jobs[threads.submit(prepare_overpass, overpass, days, readers)] = overpass.code
        for number, job in enumerate(as_completed(jobs), 1):
            try:
                rows.append(job.result())
            except Exception as error:  # one failed download must not stop the others
                rows.append({"code": jobs[job], "excluded": "error " + repr(error)[:100]})
            print(f"{number} of {len(jobs)} overpasses", flush=True)
    return pd.DataFrame(rows).sort_values("code")


# ---------------------------------------------------------------- wind and other plumes nearby
def direction_of_outline(overpasses, catalog):
    """Direction from the source to the middle of the cataloged outline, in degrees from north."""
    outlines = catalog.set_index("plume_id").plume_bounds.reindex(overpasses.plume_id)
    west, south, east, north = np.array([json.loads(bounds) for bounds in outlines], float).T
    eastward = ((west + east) / 2 - overpasses.lon) * np.cos(np.radians(overpasses.lat))
    northward = (south + north) / 2 - overpasses.lat
    return np.degrees(np.arctan2(eastward, northward))


def fill_wind(overpasses, catalog):
    """Fill gaps in the cataloged wind.

    A missing direction is taken from the outline of the plume.
    """
    outline = direction_of_outline(overpasses, catalog)
    no_speed, no_direction = overpasses.wind.isna(), overpasses.wind_from.isna()
    speed_text = np.where(no_speed, "speed ", "")
    direction_text = np.where(no_direction, "direction", "")
    overpasses["wind_filled"] = pd.Series(speed_text, overpasses.index) + direction_text
    overpasses["wind_from"] = overpasses.wind_from.fillna((outline + 180) % 360)
    overpasses["wind"] = overpasses.wind.fillna(ASSUMED_WIND_SPEED_M_S)
    turned = overpasses.wind_from + 180 - outline
    overpasses["wind_off"] = np.abs((turned + 180) % 360 - 180)
    return overpasses


def count_plumes_nearby(overpasses, catalog):
    """Other plumes of the same time in the image, and days with a plume at the place."""
    others, days = [], []
    for overpass, plume_time in zip(
        overpasses.itertuples(), pd.to_datetime(overpasses.t, utc=True, format="mixed")
    ):
        north_km = (catalog.lat - overpass.lat) * KM_PER_DEGREE
        east_km = (catalog.lon - overpass.lon) * KM_PER_DEGREE * np.cos(np.radians(overpass.lat))
        in_image = (north_km.abs() < 1) & (east_km.abs() < 1)
        same_time = (catalog.t - plume_time).abs() < pd.Timedelta("6h")
        other_plume = catalog.plume_id != overpass.plume_id
        others.append(int((in_image & same_time & other_plume).sum()))
        days.append(int(catalog.day[np.hypot(north_km, east_km) < 1].nunique()))
    return overpasses.assign(others_in_chip=others, plume_days=days)


# ---------------------------------------------------------------- published counts
def write_counts(overpasses):
    """Numbers of usable overpasses by rate and by country; they show no row of the catalog."""
    usable = overpasses[overpasses.excluded == ""]
    rate_class = pd.cut(
        usable.kgh,
        [1000, 2000, 3000, 5000, np.inf],
        labels=["1-2 t/h", "2-3 t/h", "3-5 t/h", "above 5 t/h"],
        right=False,
    )
    by_rate = rate_class.value_counts(sort=False).rename_axis("rate_class").rename("overpasses")
    by_rate.to_csv(IMAGE_LISTS / "cataloged_by_rate.csv")
    by_country = usable.groupby("country").agg(
        overpasses=("code", "size"), places=("place", "nunique")
    )
    by_country.to_csv(IMAGE_LISTS / "cataloged_by_country.csv")


def main():
    catalog = load_catalog()
    if not OVERPASS_LIST.exists():  # an interrupted run continues with the same list
        overpasses, counts = list_overpasses(catalog)
        overpasses.to_csv(OVERPASS_LIST, index=False)
        counts.to_csv(IMAGE_LISTS / "selection_cataloged.csv", index=False)
    overpasses = pd.read_csv(OVERPASS_LIST)

    prepared = prepare_all(overpasses, catalog)
    overpasses = overpasses.merge(prepared, on="code")
    overpasses = count_plumes_nearby(fill_wind(overpasses, catalog), catalog)
    overpasses.to_csv(FOLDER / "overpasses.csv", index=False)
    write_counts(overpasses)
    if overpasses.excluded.str.startswith("error").any():
        print("Some downloads failed. Run the script again; finished overpasses are kept.")


if __name__ == "__main__":
    main()
