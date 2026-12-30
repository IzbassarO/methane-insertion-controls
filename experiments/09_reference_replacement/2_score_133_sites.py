"""Score the images of 133 further sites with MARS-S2L, for every subset of their five earlier
references.

Reads work/09_reference_replacement/133_sites (image lists and prepared images of
1_select_133_sites.py, made from the MARS-S2L archive) and the weights of the published network.
None of them is in the repository; the archive and the weights can be downloaded.
Writes 133_sites/scores/<image>.npz in the same folder. They are the basis of the hypotheses for 133
sites in Table S6 and of the rows for 133 sites in Table S13.
"""
import numpy as np

from insertion_controls.archive.reference_scenes import (
    RATES,
    SITES_133,
    WIND_SPEED,
    load_prepared,
    load_references,
    load_scenes,
    plume_key,
    score_file,
)
from insertion_controls.detectors.marss2l import score_image_list
from insertion_controls.forward.gaussian_plume import insert_gaussian_step
from insertion_controls.injection.plumes_in_scenes import with_margin
from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.stats.reference_sets import scores_of_five_references


def main():
    scenes = {scene.image: scene for scene in load_scenes(SITES_133).itertuples()}
    references = load_references(SITES_133)
    plumes = [(SENSOR_CONSISTENT, rate) for rate in RATES] + [(INJECTION_10M, 1500)]

    def images_of(name):
        prepared = load_prepared(SITES_133, name)
        target, source = prepared["target"], tuple(int(v) for v in prepared["src"])
        wind = prepared["uv"] * WIND_SPEED
        plume, upwind, _ = prepared["masks"]
        images = []
        for pathway, rate in plumes:
            image = target
            if rate > 0:
                image = insert_gaussian_step(target, rate, wind, source, scenes[name], pathway)
            images.append((
                plume_key(rate, pathway), image, prepared["refs"], prepared["cloudmask"], wind))
        masks = np.stack([with_margin(plume), with_margin(upwind)])
        return {"difference": references[name].difference.to_numpy()}, masks, images

    folder = score_file(SITES_133, "any").parent
    score_image_list(folder, sorted(scenes), images_of, scores_of_five_references)


if __name__ == "__main__":
    main()
