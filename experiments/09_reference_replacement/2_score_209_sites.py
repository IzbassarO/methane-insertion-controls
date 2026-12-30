"""Score the images of the 94 calibration sites and of the 209 sites with MARS-S2L, once for every
one of ten references.

Reads work/09_reference_replacement/209_sites (image lists and prepared images of
1_select_209_sites.py, made from the MARS-S2L archive) and the weights of the published network.
None of them is in the repository; the archive and the weights can be downloaded.
Writes 209_sites/scores_calibration/<image>.npz and 209_sites/scores_test/<image>.npz in the same
folder. They are the basis of Table S11, Figure S8, and the rows for 209 sites in Table S13.
"""
import numpy as np

from insertion_controls.archive.reference_scenes import (
    ANY_DATE,
    CALIBRATION,
    EARLIER,
    SITES_209,
    WEAK_RATES,
    WIND_SPEED,
    load_prepared,
    load_references,
    load_scenes,
    score_file,
    score_key,
)
from insertion_controls.detectors.marss2l import score_image_list
from insertion_controls.forward.gaussian_plume import insert_gaussian_step
from insertion_controls.injection.plumes_in_scenes import with_margin
from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.stats.reference_sets import scores_of_ten_references

COLUMN_OF_REFERENCES = {
    ANY_DATE: "among_ten_nearest",
    EARLIER: "among_ten_nearest_earlier",
}


def planned_images(sample):
    """(pathway, rate in kg/h, choice of ten references) of all images of one scene."""
    planned = [(SENSOR_CONSISTENT, 0, references) for references in (ANY_DATE, EARLIER)]
    if sample == CALIBRATION:
        return planned
    for rate in WEAK_RATES:
        planned += [(SENSOR_CONSISTENT, rate, references) for references in (ANY_DATE, EARLIER)]
    # The comparison of the four pathways uses earlier references only.
    for rate in (1500, 3000):
        for pathway in (INJECTION_10M, RESPONSE_10M, AVERAGING_20M):
            planned.append((pathway, rate, EARLIER))
    return planned


def images_of_scene(sample, scene, references):
    """Arrays to store, masks, and images with their references for score_image_list."""
    prepared = load_prepared(sample, scene.image)
    target, source = prepared["target"], tuple(int(v) for v in prepared["src"])
    wind = prepared["uv"] * WIND_SPEED
    plume, upwind, _ = prepared["masks"]
    masks = np.stack([with_margin(plume), with_margin(upwind)])

    numbers = {
        name: references[references[column]].reference_number.to_numpy()
        for name, column in COLUMN_OF_REFERENCES.items()
    }
    images = []
    for pathway, rate, name in planned_images(sample):
        image = target
        if rate > 0:
            image = insert_gaussian_step(target, rate, wind, source, scene, pathway)
        key = score_key(rate, name, pathway)
        images.append((key, image, prepared["refs"][numbers[name]], prepared["cloudmask"], wind))
    return {"difference": references.difference.to_numpy()} | numbers, masks, images


def main():
    for sample in (CALIBRATION, SITES_209):
        scenes = {scene.image: scene for scene in load_scenes(sample).itertuples()}
        references = load_references(sample)

        def images_of(name):
            return images_of_scene(sample, scenes[name], references[name])

        folder = score_file(sample, "any").parent
        score_image_list(folder, sorted(scenes), images_of, scores_of_ten_references)


if __name__ == "__main__":
    main()
