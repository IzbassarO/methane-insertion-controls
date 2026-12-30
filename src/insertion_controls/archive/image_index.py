"""The index of the MARS-S2L archive and the distances between its sites (SI, Section "Samples").

The index has one row per image. Its column names are kept; two columns are added: `day`
(YYYY-MM-DD) and `s2` (True for Sentinel-2, False for Landsat).
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

from insertion_controls.archive.download import fetch_archive_file

EARTH_RADIUS_KM = 6371
MIN_SITE_DISTANCE_KM = 3.0  # from every place that was used before
MIN_IMAGE_DISTANCE_KM = 2.83  # diagonal of a 2 km image: two images farther apart share no pixel

# Sites with metered releases in the archive, with their campaigns (padded by some weeks).
METERED_SITES = {
    "Standford_controlled_releases_2021": ("2021-10-01", "2021-11-30"),
    "Standford_controlled_releases": ("2022-10-01", "2022-12-15"),
}


def load_image_index():
    index = pd.read_csv(fetch_archive_file("validated_images_all.csv"), low_memory=False)
    index["day"] = index.tile_date.str[:10]
    index["s2"] = index.satellite.str.startswith("S2")
    return index


def one_row_per_site(index):
    """Table with one row per site, indexed by id_location."""
    return index.drop_duplicates("id_location").set_index("id_location")


def sites_seen_by_network(index):
    """Sites of the training and validation splits of the published network."""
    return set(index[index.split_name.isin(["train_2023", "val_2023"])].id_location)


def offshore_sites(index):
    # The column mixes booleans and text, so it is compared as text.
    return set(index[index.offshore.astype(str) == "True"].id_location)


def clear_images_without_plume(index):
    """Images that may be a target or a reference, one per site and day.

    They are from Sentinel-2, logged as clear and without a plume, and at least 95 % clear.
    """
    usable = (
        index.s2
        & ~index.isplume
        & (index.observability == "clear")
        & (index.percentage_clear >= 95)
    )
    images = index[usable].sort_values(["id_location", "day", "tile"])
    return images.drop_duplicates(["id_location", "day"])


def unit_vectors(places):
    """Positions on a sphere in km, for a table with the columns lat and lon."""
    latitude = np.radians(places.lat.to_numpy(float))
    longitude = np.radians(places.lon.to_numpy(float))
    return EARTH_RADIUS_KM * np.c_[
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ]


def distance_km(places, others):
    """Distance from every place to the nearest of the other places."""
    return cKDTree(unit_vectors(others)).query(unit_vectors(places))[0]


def spatial_groups(sites, km=50):
    """Group number of every site.

    Sites belong together if a chain of steps shorter than `km` joins them.
    """
    return fcluster(linkage(unit_vectors(sites), "single"), km, "distance")
