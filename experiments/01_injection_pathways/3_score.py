"""Injection experiment, step 3: inserts the plumes and scores every image with MARS-S2L.

Reads   data/results/01_injection_pathways/design.csv.gz, data/image_lists/injection_sites.csv,
        prepared images and plume fields in work/01_injection_pathways
Writes  work/01_injection_pathways/scores/<site>.npz (one file per site; finished sites are
        skipped after a restart) and data/results/01_injection_pathways/scores.csv.gz
Gives   the scores behind Figure 2; about 331,000 network runs. Step 4 makes the tables.
"""
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd

from insertion_controls.forward.instrument import insert_plume
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    PREPARED_IMAGES,
    SCORE_THRESHOLD,
    SMALLEST_SHARE_IN_MASK,
    column_of_plume,
    enough_of_plume_is_clear,
    load_scene,
    load_sites,
    measure_maps,
    plume_mask,
    start_mars_s2l,
    wind_of_plume,
    with_margin,
)
from insertion_controls.paths import results, work

RESULTS = results("01_injection_pathways")
SCORES = work("01_injection_pathways") / "scores"
HELPERS = 7
NUMBERS_PER_IMAGE = 7


def as_objects(table):
    """Rows of a table as plain objects, which can be sent to a helper process."""
    return [SimpleNamespace(**row) for row in table.to_dict("records")]


def insert_one_plume(job):
    """All images of one scene that share a plume field and a source position.

    Runs in a helper process. Returns (run, image, wind, mask) for every image; the image is None
    if clouds hide too much of the plume.
    """
    scene, rows = job
    with np.load(PREPARED_IMAGES / f"{scene.site}.npz") as prepared:
        target, clear = prepared["target"], prepared["common"]
    offset = (rows[0].offset_row, rows[0].offset_col)
    column, transport_speed = column_of_plume(rows[0].field, scene, offset, target)
    mask, whole_plume = plume_mask(column * MAIN_RATE_KG_H, clear)
    usable = enough_of_plume_is_clear(mask, whole_plume)
    wind = wind_of_plume(scene, transport_speed)

    images = []
    for row in rows:
        image = None
        if usable:
            image = insert_plume(
                target, column * row.rate_kg_h, scene, row.pathway, row.absorption_scenario,
                row.response_width_factor, row.extra_20m_averaging,
            )
        images.append((row.run, image, wind, with_margin(mask)))
    return images


def score_site(scene, design_of_site, probability_maps, pool):
    """Scores all images of one site and stores them in one file."""
    prepared, references, best = load_scene(scene)
    jobs = []
    for _, group in design_of_site.groupby(["field", "offset_row", "offset_col"]):
        jobs.append((scene, as_objects(group)))

    measured, left_out = {}, []
    for images in pool.imap(insert_one_plume, jobs):
        for run, image, wind, mask in images:
            if image is None:
                left_out.append(run)
                continue
            maps = probability_maps(image, references, prepared["cloudmask"], wind)
            measured[run] = pool.apply_async(measure_maps, (maps, mask, best))

    runs = sorted(measured)
    values = np.array([measured[run].get() for run in runs]).reshape(len(runs), NUMBERS_PER_IMAGE)
    assert np.isfinite(values).all()
    # Written under another name first, so that an interrupted run leaves no half-written file.
    unfinished = SCORES / f"{scene.site}.part.npz"
    np.savez_compressed(unfinished, run=np.array(runs, int), values=values,
                        skipped=np.array(sorted(left_out), int))
    unfinished.rename(SCORES / f"{scene.site}.npz")


def score_all_sites(sites, design):
    SCORES.mkdir(parents=True, exist_ok=True)
    unfinished = [s for s in as_objects(sites) if not (SCORES / f"{s.site}.npz").exists()]
    if not unfinished:
        return
    rows_of_site = dict(list(design.groupby("site")))
    probability_maps = start_mars_s2l()
    with get_context("spawn").Pool(HELPERS) as pool:
        for number, scene in enumerate(unfinished, 1):
            score_site(scene, rows_of_site[scene.site], probability_maps, pool)
            print(f"{number} of {len(unfinished)} sites", flush=True)


def collect_scores(sites, design):
    """Table of all scored images with the decisions of the article and three other definitions."""
    parts = []
    for scene in sites.itertuples():
        with np.load(SCORES / f"{scene.site}.npz") as stored:
            values, runs = stored["values"], stored["run"]
        best = int(np.argmin([float(d) for d in scene.reference_differences.split()]))
        parts.append(pd.DataFrame({
            "run": runs,
            "score_best_reference": values[:, best],
            "mean_of_five_scores": values[:, :5].mean(1),
            "share_in_mask": values[:, 5],
            "share_in_mask_best_reference": values[:, 6],
        }))
    scores = design.merge(pd.concat(parts), on="run").merge(sites[["site", "sample"]], on="site")

    alert = scores["score_best_reference"] > SCORE_THRESHOLD
    alert_of_mean = scores["mean_of_five_scores"] > SCORE_THRESHOLD
    in_mask = scores["share_in_mask"] >= SMALLEST_SHARE_IN_MASK
    best_map_in_mask = scores["share_in_mask_best_reference"] >= SMALLEST_SHARE_IN_MASK
    scores["alert"] = alert.astype(float)
    scores["localized"] = (alert & in_mask).astype(float)
    scores["localized_best_reference_map"] = (alert & best_map_in_mask).astype(float)
    scores["localized_mean_of_five"] = (alert_of_mean & in_mask).astype(float)
    return scores


def main():
    sites = load_sites()
    design = pd.read_csv(RESULTS / "design.csv.gz")
    score_all_sites(sites, design)
    scores = collect_scores(sites, design)
    scores.to_csv(RESULTS / "scores.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    print(f"{len(scores)} of {len(design)} images scored; the others were hidden by clouds")


if __name__ == "__main__":
    main()
