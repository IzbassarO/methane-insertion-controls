"""Test whether the MBMP results depend on methane enhancements beyond the absorption table of the
detector package.

The table ends near 6480 ppb above background. Beyond it the detector continues the curve with a
spline; here it is a straight line.
Reads the image lists, prepared images and scores in work/09_reference_replacement, which are not in
the repository.
Writes data/results/09_reference_replacement/range_of_absorption_table.csv (numbers in Section
S6.2).
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd

from insertion_controls.archive.reference_scenes import (
    CALIBRATION,
    EARLIER,
    SITES_209,
    WEAK_RATES,
    WIND_SPEED,
    load_prepared,
    load_references,
    load_scenes,
    mbmp_score_file,
    score_file,
    score_key,
)
from insertion_controls.archive.reference_geometry import geometries_of_references, geometry_of
from insertion_controls.detectors.mbmp import (
    ENHANCEMENT_STEP_PPB,
    LARGEST_ENHANCEMENT_PPB,
    enhancement_curve,
    scale_by_scene_noise,
    score_map,
    single_date_retrieval,
    valid_pixels,
)
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE
from insertion_controls.forward.gaussian_plume import insert_gaussian_step
from insertion_controls.names import NOTHING_ADDED, SENSOR_CONSISTENT
from insertion_controls.paths import results
from insertion_controls.stats.reference_replacement import (
    WEAK_PLUMES,
    apply_rule,
    calibration_scores,
    changed_by_replacement,
    equal_alert_thresholds,
)
from insertion_controls.stats.reference_sets import BEST_REFERENCE, MEAN_OF_SCORES

PROCESSES = 3
END_OF_TABLE_PPB = 6470.0  # last step of the curve inside the table for every air mass
RATES = (0, *WEAK_RATES)
RULES = (BEST_REFERENCE, MEAN_OF_SCORES)
# Columns of calibration_scores() that belong to MBMP with these two rules.
MBMP_COLUMNS = (2, 3)


def continue_as_line(enhancement, geometry):
    """Replace enhancements beyond the table by those of a straight line with the last slope inside
    the table.
    """
    curve, steps = enhancement_curve(*geometry)
    last = int(END_OF_TABLE_PPB / ENHANCEMENT_STEP_PPB)
    beyond_curve = np.maximum(enhancement - LARGEST_ENHANCEMENT_PPB, 0)
    deviation = (
        np.interp(enhancement, steps, curve)
        + beyond_curve * (curve[-1] - curve[-2]) / ENHANCEMENT_STEP_PPB)
    slope = ENHANCEMENT_STEP_PPB / (curve[last] - curve[last - 1])
    inside = np.minimum(enhancement, END_OF_TABLE_PPB)
    return inside + np.maximum(0.0, deviation - curve[last]) * slope


def score_with_line(target, reference, cloud_mask, target_geometry, reference_geometry):
    """Score, and shares of valid pixels above the table, above the end of the curve, and below zero
    in either image.
    """
    valid = valid_pixels(target, reference, cloud_mask)
    in_target = single_date_retrieval(target, valid, target_geometry)
    in_reference = single_date_retrieval(reference, valid, reference_geometry)
    change = (
        continue_as_line(in_target, target_geometry)
        - continue_as_line(in_reference, reference_geometry))
    score = score_map(scale_by_scene_noise(change, valid), [])[0]
    larger = np.maximum(in_target, in_reference)[valid]
    smaller = np.minimum(in_target, in_reference)[valid]
    return [
        score,
        np.mean(larger > END_OF_TABLE_PPB),
        np.mean(larger > LARGEST_ENHANCEMENT_PPB),
        np.mean(smaller < 0),
    ]


def scores_of_scene(sample, scene, references, geometries):
    """Rate x reference x the four values of score_with_line. Calibration images are used without
    added plumes.
    """
    prepared = load_prepared(sample, scene.image)
    source, wind = tuple(int(v) for v in prepared["src"]), prepared["uv"] * WIND_SPEED
    target_geometry = geometry_of(scene)
    aligned = prepared["refs"][references.reference_number.to_numpy()]
    scores = []
    for rate in (0,) if sample == CALIBRATION else RATES:
        image = prepared["target"]
        if rate > 0:
            image = insert_gaussian_step(image, rate, wind, source, scene, SENSOR_CONSISTENT)
        scores.append([
            score_with_line(image, reference, prepared["cloudmask"], target_geometry, geometry)
            for reference, geometry in zip(aligned, geometries, strict=True)
        ])
    return np.array(scores)


def scores_of_sample(sample, scenes, pool):
    """Image x rate x reference x the four values of score_with_line."""
    references = load_references(sample)
    all_geometries = geometries_of_references(sample, scenes, references)
    tasks = []
    for row in scenes.itertuples(index=False):
        own_references, geometries = all_geometries[row.image]
        scene = SimpleNamespace(**row._asdict())
        tasks.append(pool.submit(scores_of_scene, sample, scene, own_references, geometries))
    return np.stack([task.result() for task in tasks])


def stored_differences(sample, scenes):
    """Image x earlier reference."""
    differences = []
    for image in scenes.image:
        stored = np.load(score_file(sample, image))
        differences.append(stored["difference"][stored[EARLIER]])
    return np.array(differences)


def thresholds_with_table_and_line(pool):
    """Calibrated MBMP thresholds of the two rules: with the original curve and with the straight
    line.
    """
    scenes, scores = calibration_scores()
    weights = 1 / scenes.groupby("site").image.transform("size").to_numpy()
    original = equal_alert_thresholds(scores, weights)[list(MBMP_COLUMNS)]

    single_scores = scores_of_sample(CALIBRATION, scenes, pool)[:, 0, :, 0]
    most_similar = stored_differences(CALIBRATION, scenes)[:, :5].argmin(1)
    scores[:, MBMP_COLUMNS[0]] = single_scores[np.arange(len(scenes)), most_similar]
    scores[:, MBMP_COLUMNS[1]] = single_scores.mean(1)
    with_line = equal_alert_thresholds(scores, weights)[list(MBMP_COLUMNS)]
    return original, with_line


def main():
    with ProcessPoolExecutor(PROCESSES, mp_context=get_context("spawn")) as pool:
        original_thresholds, line_thresholds = thresholds_with_table_and_line(pool)
        scenes = load_scenes(SITES_209)
        with_line = scores_of_sample(SITES_209, scenes, pool)
    original = np.array([
        [np.load(mbmp_score_file(SITES_209, image))[score_key(rate, EARLIER)][:10, 0]
         for rate in RATES]
        for image in scenes.image
    ])
    differences = stored_differences(SITES_209, scenes)

    rows = []
    for condition, rates in ((NOTHING_ADDED, slice(0, 1)), (WEAK_PLUMES, slice(1, None))):
        for number, rule in enumerate(RULES):
            def alerts(scores, thresholds):
                by_set = apply_rule(scores[:, rates], differences, SETS_OF_FIVE, rule)
                return by_set > thresholds[number]

            line_alerts = alerts(with_line[..., 0], line_thresholds)
            original_alerts = alerts(original, original_thresholds)
            rows.append({
                "sample": SITES_209,
                "condition": condition,
                "rule": rule,
                "share_above_6470": with_line[:, rates, :, 1].mean(),
                "share_above_16000": with_line[:, rates, :, 2].mean(),
                "share_negative": with_line[:, rates, :, 3].mean(),
                "threshold": line_thresholds[number],
                "decisions_changed": (line_alerts != original_alerts).mean(),
                "changed_decisions": changed_by_replacement(line_alerts).mean(),
                "changed_decisions_original": changed_by_replacement(original_alerts).mean(),
            })
    output = results("09_reference_replacement") / "range_of_absorption_table.csv"
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
