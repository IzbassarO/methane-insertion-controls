"""Steps shared by the selections of sites from the archive (SI, Table S1)."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

from insertion_controls.archive.image_index import (
    MIN_IMAGE_DISTANCE_KM,
    distance_km,
    offshore_sites,
    one_row_per_site,
    sites_seen_by_network,
    unit_vectors,
)
from insertion_controls.paths import IMAGE_LISTS

# Sites of earlier work of this project. Their images had been seen, so no new sample may use them.
EARLIER_WORK = ("development set A", "development set B", "development set C", "pilot", "audit")
ALL_EARLIER_WORK = (*EARLIER_WORK, "calibration of band ratios")


def sites_of_earlier_work(samples=EARLIER_WORK):
    earlier = pd.read_csv(IMAGE_LISTS / "earlier_sites.csv")
    return set(earlier[earlier["sample"].isin(samples)].archive_site_id)


def describe_sites(index, used):
    """One row per site with its distance to used sites and to training sites of the network."""
    sites = one_row_per_site(index)
    seen = sites_seen_by_network(index)
    known = sites.index.isin(list(seen))
    sites["km_to_used_site"] = distance_km(sites, sites.loc[sorted(used)])
    distance_to_seen = cKDTree(unit_vectors(sites.loc[sorted(seen)])).query(unit_vectors(sites))[0]
    sites["km_to_training_site"] = np.where(known, 0, distance_to_seen)
    sites["new_to_network"] = ~known & (sites.km_to_training_site >= MIN_IMAGE_DISTANCE_KM)
    return sites


def groups_without_common_pixels(sites):
    """Sites whose images may overlap get the same number."""
    return fcluster(linkage(unit_vectors(sites), "single"), MIN_IMAGE_DISTANCE_KM, "distance")


def one_site_per_group(sites, random):
    """Keep one site, in random order, of every group whose images may overlap."""
    order = random.permutation(sorted(sites.index))
    group = pd.Series(groups_without_common_pixels(sites.loc[order]), order)
    return group.drop_duplicates().index


def onshore_sites_of_2024(index, funnel):
    """The images of 2024 are the test split of the archive."""
    images = index[(index.split_name == "test_2023") & index.s2]
    remaining = funnel.record("Sentinel-2 sites of 2024", images.id_location.unique())
    return funnel.record("onshore", remaining - offshore_sites(index))


class Funnel:
    """Counts the sites that remain after each criterion."""

    def __init__(self, sites):
        self.sites = sites
        self.rows = []

    def record(self, step, remaining):
        rows = self.sites.loc[sorted(remaining)]
        self.rows.append(
            {
                "step": step,
                "sites": len(rows),
                "new_to_network": int(rows.new_to_network.sum()),
                "countries": rows.country.nunique(),
            }
        )
        return set(remaining)

    def table(self):
        return pd.DataFrame(self.rows)


def day_numbers(images):
    return images.date.to_numpy().astype("datetime64[D]").astype(int)


def count_earlier_images(images, days):
    """For every image of one site: number of its other images in the `days` days before it."""
    day = day_numbers(images)
    age = day[:, None] - day[None]
    return pd.Series(((age > 0) & (age <= days)).sum(1), index=images.index)


def candidate_row(name, attempt, image, site, new_to_network):
    """Row of a table of candidate images.

    `image` is a row of the index and `site` of one_row_per_site.
    """
    return {
        "site": name,
        "attempt": attempt,
        "archive_site_id": image.id_location,
        "country": site.country,
        "lat": site.lat,
        "lon": site.lon,
        "new_to_network": bool(new_to_network),
        "date": image.day,
        "satellite": image.satellite,
        "sun_zenith_deg": image.sza,
        "view_zenith_deg": image.vza,
        "archive_wind_u_m_s": image.wind_u,
        "archive_wind_v_m_s": image.wind_v,
        "tile": image.tile,
        "image_path": image.s2path,
        "cloud_mask_path": image.cloudmaskpath,
    }


def reference_rows(name, references):
    """Rows of a table of references.

    `references` has the columns of the index and days_from_target.
    """
    return [
        {
            "site": name,
            "reference_number": number,
            "tile": reference.tile,
            "days_from_target": reference.days_from_target,
            "satellite": reference.satellite,
            "image_path": reference.s2path,
            "cloud_mask_path": reference.cloudmaskpath,
        }
        for number, reference in enumerate(references.itertuples())
    ]


def nearest_earlier_images(images, date, number, days):
    """The `number` latest images of a site in the `days` days before a date."""
    images = images.assign(days_from_target=(images.date - date).dt.days)
    earlier = images[(images.days_from_target < 0) & (images.days_from_target >= -days)]
    return earlier.sort_values("days_from_target", ascending=False).head(number)
