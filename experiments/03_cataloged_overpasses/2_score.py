"""Score the 173 overpasses near cataloged plumes with MARS-S2L: the catalog day, an earlier day,
and that day with inserted plumes.

Reads work/03_cataloged_overpasses (overpasses.csv with rows of the Carbon Mapper catalog, which may
not be redistributed, and the images prepared from public Level-1C files) and the weights of the
published network. None of them is in the repository.
Writes work/03_cataloged_overpasses/scores/<image>.npz, the basis of Figure 3c, Table S12 and
Section S8.8.
"""
from types import SimpleNamespace

from insertion_controls.archive.cataloged import search_areas, wind_vector
from insertion_controls.archive.reference_scenes import (
    CATALOG_DAY,
    EARLIER_DAY,
    OVERPASSES,
    cataloged_key,
    load_prepared,
    load_scenes,
    score_file,
)
from insertion_controls.detectors.marss2l import score_image_list
from insertion_controls.forward.gaussian_plume import insert_gaussian_step
from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.stats.reference_sets import scores_of_five_references

# Pathway and share of the cataloged rate of the plumes inserted into the earlier image.
INSERTED_PLUMES = [
    (SENSOR_CONSISTENT, 1),
    (SENSOR_CONSISTENT, 0.5),
    (SENSOR_CONSISTENT, 2),
    (INJECTION_10M, 1),
]


def images_of_overpass(overpass):
    """Arrays to store, search areas, and images with their references for score_image_list."""
    prepared = load_prepared(OVERPASSES, overpass.image)
    wind, source = wind_vector(overpass), (overpass.source_row, overpass.source_col)
    earlier_scene = SimpleNamespace(
        satellite=overpass.earlier_satellite,
        sun_zenith_deg=overpass.earlier_sun_zenith_deg,
        view_zenith_deg=overpass.earlier_view_zenith_deg,
    )
    # The array names of the prepared images call the earlier image "blank".
    earlier, earlier_references = prepared["blank"], prepared["blank_refs"]
    earlier_clouds = prepared["blank_cloudmask"]
    images = [
        (CATALOG_DAY, prepared["target"], prepared["refs"], prepared["cloudmask"], wind),
        (EARLIER_DAY, earlier, earlier_references, earlier_clouds, wind),
    ]
    for pathway, share in INSERTED_PLUMES:
        rate = overpass.rate_kg_h * share
        image = insert_gaussian_step(earlier, rate, wind, source, earlier_scene, pathway)
        images.append((
            cataloged_key(pathway, share), image, earlier_references, earlier_clouds, wind))
    differences = {
        "difference": prepared["difference"],
        "earlier_difference": prepared["blank_difference"],
    }
    return differences, search_areas(source, wind), images


def main():
    overpasses = {overpass.image: overpass for overpass in load_scenes(OVERPASSES).itertuples()}
    folder = score_file(OVERPASSES, "any").parent
    score_image_list(
        folder,
        sorted(overpasses),
        lambda name: images_of_overpass(overpasses[name]),
        scores_of_five_references)


if __name__ == "__main__":
    main()
