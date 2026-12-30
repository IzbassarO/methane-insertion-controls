"""Score all images of the reference experiments with the MBMP detector, for the same references and
sets as with MARS-S2L.

Reads the prepared images and lists in work/09_reference_replacement and
work/03_cataloged_overpasses, the index of the MARS-S2L archive, and the Level-1C windows of the
cataloged overpasses. None of them is in the repository.
Writes work/09_reference_replacement/mbmp_scores/<sample>/<image>.npz, the basis of the MBMP rows of
Table S11 and Figures S8 to S10.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from insertion_controls.archive.cataloged import search_areas, wind_vector
from insertion_controls.archive.cataloged_windows import geometry_of_references
from insertion_controls.archive.reference_geometry import geometries_of_references, geometry_of
from insertion_controls.archive.reference_scenes import (
    CALIBRATION,
    CATALOG_DAY,
    EARLIER,
    EARLIER_DAY,
    OVERPASSES,
    SITES_133,
    SITES_209,
    WEAK_RATES,
    WIND_SPEED,
    cataloged_key,
    load_prepared,
    load_references,
    load_scenes,
    mbmp_score_file,
    plume_key,
    save_arrays,
    score_key,
)
from insertion_controls.detectors.mbmp import collect_scores, retrieval_maps, score_map
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE, SUBSETS_OF_FIVE_REFERENCES
from insertion_controls.forward.gaussian_plume import insert_gaussian_step
from insertion_controls.injection.plumes_in_scenes import with_margin
from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT

PROCESSES = 4
TEN_SINGLE_AND_SETS_OF_FIVE = [(number,) for number in range(10)] + list(SETS_OF_FIVE)


def with_plume(target, rate, wind, source, geometry, pathway):
    if rate == 0:
        return target
    satellite, sun_zenith, view_zenith = geometry
    scene = SimpleNamespace(
        satellite=satellite, sun_zenith_deg=sun_zenith, view_zenith_deg=view_zenith)
    return insert_gaussian_step(target, rate, wind, source, scene, pathway)


def scores_at_archive_site(sample, scene, references, geometries):
    """{name of the array: scores} for one image of the calibration sites, the 209 sites or the 133
    sites.
    """
    prepared = load_prepared(sample, scene.image)
    target, clouds = prepared["target"], prepared["cloudmask"]
    aligned = prepared["refs"][references.reference_number.to_numpy()]
    geometries = [geometry_of(scene), *geometries]
    if sample == CALIBRATION:
        maps = retrieval_maps(target, aligned, clouds, geometries)
        return {
            "single maps": np.array([score_map(one_map, []) for one_map in maps]),
            "mean map of five": np.array([score_map(maps.mean(0), [])]),
        }

    wind, source = prepared["uv"] * WIND_SPEED, tuple(int(v) for v in prepared["src"])
    plume, upwind, _ = prepared["masks"]
    masks = [with_margin(plume), with_margin(upwind)]
    plumes = [(SENSOR_CONSISTENT, rate) for rate in (0, *WEAK_RATES)]
    if sample == SITES_133:
        plumes.append((INJECTION_10M, 1500))
    results = {}
    for pathway, rate in plumes:
        image = with_plume(target, rate, wind, source, geometries[0], pathway)
        maps = retrieval_maps(image, aligned, clouds, geometries)
        if sample == SITES_209:
            key, sets = score_key(rate, EARLIER, pathway), TEN_SINGLE_AND_SETS_OF_FIVE
        else:
            key, sets = plume_key(rate, pathway), SUBSETS_OF_FIVE_REFERENCES
        results[key] = collect_scores(maps, masks, sets)
    return results


def scores_of_overpass(overpass, geometries):
    """The same for one overpass near a cataloged plume."""
    prepared = load_prepared(OVERPASSES, overpass.image)
    wind, source = wind_vector(overpass), (overpass.source_row, overpass.source_col)
    near, _, shifted_upwind, *_ = search_areas(source, wind)
    masks = [near, shifted_upwind]

    maps = retrieval_maps(
        prepared["target"], prepared["refs"], prepared["cloudmask"],
        [geometry_of(overpass), *geometries[:5]])
    results = {CATALOG_DAY: collect_scores(maps, masks, SUBSETS_OF_FIVE_REFERENCES)}

    earlier_geometry = geometry_of(overpass, "earlier_")
    for key, rate, pathway in (
        (EARLIER_DAY, 0, None),
        (cataloged_key(INJECTION_10M), overpass.rate_kg_h, INJECTION_10M),
        (cataloged_key(SENSOR_CONSISTENT), overpass.rate_kg_h, SENSOR_CONSISTENT),
    ):
        image = with_plume(
            prepared["blank"], rate, wind, source, earlier_geometry, pathway)
        maps = retrieval_maps(
            image, prepared["blank_refs"], prepared["blank_cloudmask"],
            [earlier_geometry, *geometries[1:]])
        results[key] = collect_scores(maps, masks, SUBSETS_OF_FIVE_REFERENCES)
    return results


def score_and_save(sample, scene, references, geometries):
    if sample == OVERPASSES:
        results = scores_of_overpass(scene, geometries)
    else:
        results = scores_at_archive_site(sample, scene, references, geometries)
    save_arrays(mbmp_score_file(sample, scene.image), results)


def unfinished_images(sample):
    """Arguments of score_and_save for the images without scores."""
    scenes = load_scenes(sample)
    if sample != OVERPASSES:
        chosen = geometries_of_references(sample, scenes, load_references(sample))
    for row in scenes.itertuples(index=False):
        if mbmp_score_file(sample, row.image).exists():
            continue
        # Rows of itertuples cannot be sent to other processes.
        scene = SimpleNamespace(**row._asdict())
        if sample == OVERPASSES:
            yield sample, scene, None, geometry_of_references(scene)
        else:
            yield sample, scene, *chosen[row.image]


def main():
    with ProcessPoolExecutor(PROCESSES, mp_context=get_context("spawn")) as pool:
        for sample in (CALIBRATION, SITES_209, SITES_133, OVERPASSES):
            tasks = [
                pool.submit(score_and_save, *arguments) for arguments in unfinished_images(sample)
            ]
            for task in tasks:
                task.result()
            print(sample, len(tasks), "images scored", flush=True)


if __name__ == "__main__":
    main()
