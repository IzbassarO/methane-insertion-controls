"""Prepares the images of the 374 sites from the published list, without repeating their selection.

Use this script if you want to insert plumes or run a network. 1_select_sites.py and the two
selection scripts of experiment 09 do the same after drawing the sites, but need more input.
Usage   python experiments/01_injection_pathways/prepare_listed_sites.py [examples | site ...]
        Without a name: all 374 sites. "examples": the five sites of Figures 1, 4 and S5.
Reads   data/image_lists/injection_sites.csv and references_209_sites.csv.gz; index and images of
        the MARS-S2L archive, which are downloaded if they are missing
Writes  work/01_injection_pathways/prepared_images/<site>.npz. The script stops if the images differ
        from those of the study (digests in injection_sites.csv).
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from insertion_controls.archive.image_index import clear_images_without_plume, load_image_index
from insertion_controls.archive.prepare_images import prepare_image
from insertion_controls.archive.site_selection import nearest_earlier_images, reference_rows
from insertion_controls.injection.plumes_in_scenes import PREPARED_IMAGES, load_sites
from insertion_controls.paths import IMAGE_LISTS, results

REFERENCES = 5
# Oldest reference in days. The references of the 209 sites are in a list of their own.
WINDOW_DAYS = {"133 sites": 120, "32 further sites": 365}


def chosen_sites(names):
    sites = load_sites()
    if names == ["examples"]:
        names = pd.read_csv(results("04_texture_controls") / "example_scenes.csv").site
    elif not names:
        names = sites.site
    unknown = set(names) - set(sites.site)
    if unknown:
        sys.exit(f"not in injection_sites.csv: {', '.join(sorted(unknown))}")
    return sites[sites.site.isin(names)]


def load_clear_images():
    index = load_image_index()
    images = clear_images_without_plume(index[(index.split_name == "test_2023") & index.s2])
    return images.assign(date=pd.to_datetime(images.day))


def references_of(site, images_of_site, target, listed_references):
    if site.sample == "209 sites":
        own = listed_references[listed_references.site == site.site]
        return own.sort_values("reference_number")
    window = WINDOW_DAYS[site.sample]
    earlier = nearest_earlier_images(images_of_site, target.date, REFERENCES, window)
    return pd.DataFrame(reference_rows(site.site, earlier))


def target_of(site, image):
    """What prepare_image needs to know about the target image, as a named tuple."""
    target = {
        "site": site.site,
        "image_path": image.s2path,
        "cloud_mask_path": image.cloudmaskpath,
        "archive_wind_u_m_s": image.wind_u,
        "archive_wind_v_m_s": image.wind_v,
        # Used only in weak wind. The list holds the direction that was drawn for the study.
        "random_direction_rad": np.arctan2(site.wind_v_m_s, site.wind_u_m_s),
    }
    return next(pd.DataFrame([target]).itertuples(index=False))


def prepare_site(site, clear_images, listed_references, threads):
    own_images = clear_images[clear_images.id_location == site.archive_site_id]
    image = next(own_images[own_images.day == site.date].itertuples())
    references = references_of(site, own_images, image, listed_references)
    description, _ = prepare_image(target_of(site, image), references, PREPARED_IMAGES, threads)
    for digest in ("target_sha256", "references_sha256"):
        if description[digest] != getattr(site, digest):
            (PREPARED_IMAGES / f"{site.site}.npz").unlink()
            raise ValueError(f"{site.site}: the images differ from those of the study ({digest})")


def main():
    sites = chosen_sites(sys.argv[1:])
    PREPARED_IMAGES.mkdir(parents=True, exist_ok=True)
    clear_images = load_clear_images()
    listed_references = pd.read_csv(IMAGE_LISTS / "references_209_sites.csv.gz")
    with ThreadPoolExecutor(8) as threads:
        for number, site in enumerate(sites.itertuples(), 1):
            if not (PREPARED_IMAGES / f"{site.site}.npz").exists():
                prepare_site(site, clear_images, listed_references, threads)
            print(f"{site.site} ready, {number} of {len(sites)}", flush=True)


if __name__ == "__main__":
    main()
