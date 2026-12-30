"""Score the nine trained networks; the decisions follow in 5_analyse.py.

Run with one of the names textures, annotated_plumes, metered_releases, or without a name for all
three. Reads the weights of 3_train.py, the prepared images of experiments 01 and 02, and the
test images of 1_download_images.py. Writes to data/results/08_training/: scores_textures.csv.gz
(373 images, eight conditions), scores_annotated_plumes.csv.gz (4073 images) and
metered_releases_scores.npz (129 overpasses). They are the source of Tables S14, S19 and S20 and
of Figure 5c, d.
"""

import sys

import numpy as np
import pandas as pd

from insertion_controls.detectors.regions import scores_of_mean_maps, scores_of_single_maps
from insertion_controls.detectors.scoring_jobs import (
    HELPER_PROCESSES,
    MeteredOverpasses,
    score_conditions,
    texture_images,
)
from insertion_controls.detectors.trained_networks import (
    load_trained_networks,
    score_annotated_images,
)
from insertion_controls.detectors.training_runs import final_weights, overpasses_with_ten_references
from insertion_controls.forward.instrument import insert_plume
from insertion_controls.injection.plumes_in_scenes import MAIN_RATE_KG_H
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
    SHIFTED_TEXTURE,
)
from insertion_controls.paths import results
from insertion_controls.projection.grid import SWIR_INDEX
from insertion_controls.projection.textures import TEXTURE_OUTSIDE_BOTH_GRIDS
from insertion_controls.stats.finite import finite, limit_threads, worker_pool

CONDITIONS = (
    NOTHING_ADDED,
    COMPATIBLE_TEXTURE,
    SHIFTED_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    TEXTURE_OUTSIDE_BOTH_GRIDS,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)


def main():
    programs = {
        "textures": score_textures,
        "annotated_plumes": score_annotated_plumes,
        "metered_releases": score_metered_releases,
    }
    for name in sys.argv[1:] or programs:
        programs[name](final_weights())


def score_textures(weights):
    """Textures without methane and inserted plumes of 1.5 t/h, one image per site."""
    run_network = load_trained_networks(weights)
    rows = []
    with worker_pool(HELPER_PROCESSES) as pool:
        for number, image in enumerate(texture_images(), 1):
            rows += score_textures_in_image(run_network, weights, pool, image)
            if number % 50 == 0:
                print(f"{number} images", flush=True)
    save(pd.DataFrame(rows).rename(columns={"network": "run"}), "scores_textures.csv.gz")


def score_textures_in_image(run_network, runs, pool, image):
    changes = image.plumes | image.textures | {RESPONSE_10M: change_by_10m_response(image)}
    head = {
        "site": image.site.site,
        "spatial_group": image.site.spatial_group,
        "wind_regime": image.design.wind_regime,
    }
    chosen = {condition: changes[condition] for condition in CONDITIONS}
    return score_conditions(run_network, runs, pool, head, chosen, image)


def change_by_10m_response(image):
    column = image.column_at_1_kg_h * MAIN_RATE_KG_H
    with_plume = insert_plume(image.target, column, image.site, RESPONSE_10M)
    return image.target[SWIR_INDEX].astype(float) - with_plume[SWIR_INDEX]


def score_annotated_plumes(weights):
    save(score_annotated_images("test", weights), "scores_annotated_plumes.csv.gz")


def save(table, name):
    finite(table, name)
    table.to_csv(results("08_training") / name, index=False)


def score_metered_releases(weights):
    """Each overpass with its ten earlier references, for all sets of five.

    The arrays have the axes overpass, run, reference (10) or set of five (252), and in the last
    one the score and the share of the strongest region within 500 m of the release point.
    """
    run_network = load_trained_networks(weights)
    overpasses = MeteredOverpasses()
    scored = overpasses_with_ten_references()
    differences, single_scores, mean_map_scores = [], [], []
    with worker_pool(HELPER_PROCESSES) as pool, limit_threads(4) as threads:
        for row in scored.itertuples():
            overpass = overpasses.overpass(row.data_source, row.overpass)
            references = overpasses.earlier_references(row.data_source, overpass)
            images = overpasses.prepare(row.data_source, overpass, references, threads)
            single, of_means = score_overpass(run_network, weights, pool, overpass, images)
            differences.append(images.differences)
            single_scores.append(single)
            mean_map_scores.append(of_means)
            print(row.overpass, flush=True)
    scores = {
        "difference": np.array(differences),
        "one": np.array(single_scores),
        "five": np.array(mean_map_scores),
    }
    finite(scores, "scores of metered releases")
    np.savez_compressed(
        results("08_training") / "metered_releases_scores.npz",
        runs=np.array(list(weights)),
        events=scored.overpass.to_numpy(str),
        **scores,
    )


def score_overpass(run_network, runs, pool, overpass, images):
    """Scores of the ten single maps and of the 252 mean maps for every run."""
    wind = (overpass.wind_u_m_s, overpass.wind_v_m_s)
    near_release = images.near_release[None]
    waiting = []
    for run in runs:
        maps = np.concatenate(
            [
                run_network(run, images.target[None], reference, images.cloud_mask, wind)
                for reference in images.references
            ]
        )
        single = pool.apply_async(scores_of_single_maps, (maps, near_release))
        of_means = pool.apply_async(scores_of_mean_maps, (maps, 5, near_release))
        waiting.append((single, of_means))
    return [single.get() for single, _ in waiting], [of_means.get() for _, of_means in waiting]


if __name__ == "__main__":
    main()
