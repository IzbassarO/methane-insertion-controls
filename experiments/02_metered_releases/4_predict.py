"""Scores of plumes inserted at the points of metered releases.

For each of 80 releases, plumes of the metered rate are put into up to five images of the same place
without a recorded release. Reads data/image_lists/release_insertions.csv and the images in
work/02_metered_releases/. Writes images_without_release.csv and scores_inserted_plumes.csv in
data/results/02_metered_releases/. 5_compare.py turns them into Table S17 and Figure 3a,b. The
network runs 23,280 times (776 plumes, three pathways, ten references).
"""

from collections import deque

import numpy as np
import pandas as pd

from insertion_controls.archive.metered_releases import near_release_point
from insertion_controls.detectors.marss2l import probability_maps, start_network
from insertion_controls.detectors.regions import scores_of_mean_maps, scores_of_single_maps
from insertion_controls.detectors.scoring_jobs import (
    HELPER_PROCESSES,
    MeteredOverpasses,
    largest_column,
    share_of_mass_above,
)
from insertion_controls.forward.instrument import SWIR_INDEX, insert_plume, place_field
from insertion_controls.injection.plumes_in_scenes import PLUME_FIELDS
from insertion_controls.names import INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.projection.grid import recover_20m_pixels
from insertion_controls.stats.finite import finite, limit_threads, worker_pool
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    MIN_SHARE_IN_MASK,
    scores_by_rule,
)

FOLDER = results("02_metered_releases")
PATHWAYS = [INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT]
IMAGE_KEYS = ["data_source", "image_without_release"]
SCORE_THRESHOLD = 0.5
LARGEST_CHANGE_OF_OBSERVED_SHARES = 0.01
MAPS_WAITING = 3 * HELPER_PROCESSES  # limits the memory for maps that helpers have not measured yet


def describe_images(overpasses, insertions):
    """Table of the images without a release that receive plumes, and a check that all are usable.
    """
    rows = []
    for (source, name), plumes in insertions.groupby(IMAGE_KEYS, sort=False):
        overpass = overpasses.overpass(source, name)
        _, load = overpasses.sources[source]
        image, clear = load(overpass)
        clear_near_release = clear.values.squeeze()[near_release_point(overpass)]
        rows.append(
            {
                "data_source": source,
                "image_without_release": name,
                "site": overpass.site,
                "satellite": overpass.satellite,
                "sun_zenith_deg": overpass.sun_zenith_deg,
                "view_zenith_deg": overpass.view_zenith_deg,
                "clear_share_at_release_point": float(clear_near_release.mean()),
                "recovery_rms_dn": max(
                    recover_20m_pixels(image.values[band])[0] for band in SWIR_INDEX
                ),
                "earlier_dates": len(overpasses.earlier_references(source, overpass)),
                "overpasses_served": plumes.release.nunique(),
            }
        )
    table = pd.DataFrame(rows)
    usable = (
        (table.clear_share_at_release_point > 0.9)
        & (table.earlier_dates == overpasses.NUMBER_OF_REFERENCES)
        & (table.recovery_rms_dn < 0.35)  # rounding alone leaves about 0.25
    )
    if not usable.all():
        raise ValueError("an image without a release does not meet the conditions of the plan")
    return table


def column_at_release_point(field, wind, overpass):
    """Column of a plume of 1 kg/h on the fine grid, blown along `wind`, with its source at the
    release point.
    """
    fields = np.load(PLUME_FIELDS)
    plume = pd.read_csv(IMAGE_LISTS / "plume_fields.csv").set_index("field").loc[field]
    wind_u, wind_v = wind
    direction = np.arctan2(wind_v, wind_u) - np.radians(plume.rotation_deg)
    # Pixel 0 is counted at its center, metres from the edge of the image.
    position_m = (overpass.source_row + 0.5) * 10, (overpass.source_col + 0.5) * 10
    return place_field(
        fields[str(field)].astype(float),
        plume.cell_m,
        (plume.source_row, plume.source_col),
        (np.cos(direction), np.sin(direction)),
        position_m,
    )


def shares_of_reference_sets(single_maps, mean_maps, differences):
    """Shares of the 252 sets with an alert, and with an alert near the release point.

    The score is that of the most similar reference of the set, the place that of the mean map of
    the set.
    """
    scores = scores_by_rule(single_maps[None, :, 0], differences[None], mean_maps[None, :, 0])
    alert = scores[BEST_REFERENCE][0] > SCORE_THRESHOLD
    near_release = mean_maps[:, 1] >= MIN_SHARE_IN_MASK
    return {"alert": float(alert.mean()), "localized": float((alert & near_release).mean())}


class MapQueue:
    """Hands maps to helper processes and collects the rows in order, while the network runs on."""

    def __init__(self, pool):
        self.pool = pool
        self.waiting = deque()
        self.rows = []

    def add(self, head, maps, prepared):
        near_release = prepared.near_release[None]
        finite(maps, "output of the network")
        single = self.pool.apply_async(scores_of_single_maps, (maps, near_release))
        means = self.pool.apply_async(scores_of_mean_maps, (maps, 5, near_release))
        self.waiting.append((head, single, means, prepared.differences))
        while len(self.waiting) > MAPS_WAITING:
            self._collect_oldest()

    def _collect_oldest(self):
        head, single, means, differences = self.waiting.popleft()
        self.rows.append(head | shares_of_reference_sets(single.get(), means.get(), differences))

    def finish(self):
        while self.waiting:
            self._collect_oldest()
        return self.rows


def score_observed_again(overpasses, insertions, pool, threads):
    """The 80 observed images through this program, to compare with the stored shares."""
    queue = MapQueue(pool)
    for release in insertions.drop_duplicates("release").itertuples():
        overpass = overpasses.overpass(release.data_source, release.release)
        references = overpasses.earlier_references(release.data_source, overpass)
        prepared = overpasses.prepare(release.data_source, overpass, references, threads)
        wind = (release.wind_u_m_s, release.wind_v_m_s)
        maps = probability_maps(prepared.target, prepared.references, prepared.cloud_mask, wind)
        queue.add({"overpass": release.release}, maps, prepared)
    return pd.DataFrame(queue.finish()).set_index("overpass")


def check_observed_shares(scored_again):
    """Stop if this program does not return the observed shares with which the prediction is
    compared.
    """
    stored = pd.read_csv(FOLDER / "scores_metered_overpasses.csv", low_memory=False)
    rule = (
        (stored.references == "earlier references only")
        & (stored.rule == BEST_REFERENCE)
        & (stored.threshold_type == "threshold 0.5")
    )
    stored = stored[rule].set_index("overpass").loc[scored_again.index]
    measures = ["alert", "localized"]
    largest = float((scored_again[measures] - stored[measures]).abs().to_numpy().max())
    print(f"Largest difference to the observed shares: {largest:.6f}")
    if largest > LARGEST_CHANGE_OF_OBSERVED_SHARES:
        raise ValueError("the observed shares did not come back")


def score_plumes_in_image(overpass, prepared, plumes, queue):
    """All plumes of one image without a release, in the three pathways."""
    limit = largest_column()
    for plume in plumes.itertuples():
        wind = (plume.wind_u_m_s, plume.wind_v_m_s)
        column = column_at_release_point(plume.field, wind, overpass) * plume.rate_kg_h
        within_table = np.minimum(column, limit)
        for pathway in PATHWAYS:
            head = {
                "data_source": plume.data_source,
                "site": plume.site,
                "overpass": plume.release,
                "rate_kg_h": plume.rate_kg_h,
                "image_without_release": plume.image_without_release,
                "field": plume.field,
                "pathway": pathway,
                "largest_column_mol_m2": float(column.max()),
                "cells_cut": int((column > limit).sum()),
                "share_of_mass_cut": share_of_mass_above(column, limit),
            }
            image = insert_plume(prepared.target, within_table, overpass, pathway)
            maps = probability_maps(image, prepared.references, prepared.cloud_mask, wind)
            queue.add(head, maps, prepared)


def score_inserted_plumes(overpasses, insertions, pool, threads):
    queue = MapQueue(pool)
    for (source, name), plumes in insertions.groupby(IMAGE_KEYS, sort=False):
        overpass = overpasses.overpass(source, name)
        references = overpasses.earlier_references(source, overpass)
        prepared = overpasses.prepare(source, overpass, references, threads)
        score_plumes_in_image(overpass, prepared, plumes, queue)
        print(source, name, len(plumes), "plumes", flush=True)
    return pd.DataFrame(queue.finish())


def main():
    insertions = pd.read_csv(IMAGE_LISTS / "release_insertions.csv")
    overpasses = MeteredOverpasses()
    describe_images(overpasses, insertions).to_csv(
        FOLDER / "images_without_release.csv", index=False
    )
    start_network()
    with worker_pool(HELPER_PROCESSES) as pool, limit_threads(4) as threads:
        check_observed_shares(score_observed_again(overpasses, insertions, pool, threads))
        scores = score_inserted_plumes(overpasses, insertions, pool, threads)
    finite(scores, "scores of inserted plumes")
    scores.to_csv(FOLDER / "scores_inserted_plumes.csv", index=False)


if __name__ == "__main__":
    main()
