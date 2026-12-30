"""Decisions of two detectors when the reference images are replaced (Sections S6.2, S6.3, S7.2 and
S8.5 to S8.7 of the SI).

For every image the scores of MARS-S2L and of the MBMP detector are stored for each reference and
for the mean map of each set of references. From them this module derives the decision of a rule,
its thresholds, the share of changed decisions D (equation in Section S8.5) and other measures per
image, and resamples sites or spatial groups. The stored scores are not in the repository.
"""
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd

from insertion_controls.archive.cataloged import WITH_10M_INJECTION, WITH_SENSOR_CONSISTENT
from insertion_controls.archive.image_index import spatial_groups
from insertion_controls.archive.reference_scenes import (
    CALIBRATION,
    CATALOG_DAY,
    EARLIER,
    EARLIER_DAY,
    OVERPASSES,
    OVERPASSES_WITH_TEN,
    SITES_133,
    SITES_209,
    TEN_REFERENCES,
    WEAK_RATES,
    load_scenes,
    mbmp_score_file,
    plume_key,
    score_file,
    score_key,
)
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE, SUBSETS_OF_FIVE_REFERENCES
from insertion_controls.names import INJECTION_10M, NOTHING_ADDED, PUBLISHED_NETWORK
from insertion_controls.stats.reference_sets import (
    BEST_REFERENCE,
    MEAN_OF_SCORES,
    MIN_SHARE_IN_MASK,
    THRESHOLDS,
)

MBMP = "MBMP"
DETECTORS = (PUBLISHED_NETWORK, MBMP)
MEAN_OF_MAPS = "mean of five maps"

DRAWS = 10_000
SEED = 72631
# Each sample has its own random numbers.
SEED_STEP = {CALIBRATION: 0, SITES_209: 1, SITES_133: 2, OVERPASSES: 3, OVERPASSES_WITH_TEN: 4}

WEAK_PLUMES = "simulated plumes, 1-3 t/h"
SENSOR_CONSISTENT_1500 = "sensor-consistent, 1.5 t/h"
INJECTION_10M_1500 = "10 m injection, 1.5 t/h"

# Rows of SUBSETS_OF_FIVE_REFERENCES and of the ten single references and 252 sets of five.
_TRIPLES = np.array([subset for subset in SUBSETS_OF_FIVE_REFERENCES if len(subset) == 3])
_ROWS_OF_TRIPLES = slice(15, 25)
_ROW_OF_ALL_FIVE = 30
_ROWS_OF_SETS_OF_FIVE = slice(10, None)
_PAIRS = np.array(list(combinations(range(5), 2)))
_DISJOINT_PAIRS = np.array([
    (first, second)
    for first, second in combinations(range(len(_PAIRS)), 2)
    if not set(_PAIRS[first]) & set(_PAIRS[second])
])


# ---------------------------------------------------------------- stored scores
def _has_ten_references(sample):
    return sample in (SITES_209, OVERPASSES_WITH_TEN)


def _score_keys(sample):
    """{condition: names of the stored arrays, one per emission rate}"""
    if sample == SITES_209:
        return {
            WEAK_PLUMES: [score_key(rate, EARLIER) for rate in WEAK_RATES],
            NOTHING_ADDED: [score_key(0, EARLIER)],
        }
    if sample == SITES_133:
        return {
            WEAK_PLUMES: [plume_key(rate) for rate in WEAK_RATES],
            SENSOR_CONSISTENT_1500: [plume_key(1500)],
            INJECTION_10M_1500: [plume_key(1500, INJECTION_10M)],
        }
    if sample == OVERPASSES_WITH_TEN:
        return {CATALOG_DAY: [CATALOG_DAY]}
    images = (CATALOG_DAY, EARLIER_DAY, WITH_10M_INJECTION, WITH_SENSOR_CONSISTENT)
    return {image: [image] for image in images}


# Columns of the stored network scores: score, share in the plume mask, share in the mask or circle
# shifted upwind.
_NETWORK_COLUMNS = {OVERPASSES: [0, 1, 3]}


def _files_of_detectors(sample, image):
    if sample == OVERPASSES_WITH_TEN:
        return [TEN_REFERENCES / detector / f"{image}.npz" for detector in DETECTORS]
    return [score_file(sample, image), mbmp_score_file(sample, image)]


class SampleScores(NamedTuple):
    """scores[condition]: image x rate x detector x set x (score, share in the plume mask, share in
    the shifted mask).
    """

    sample: str
    scenes: pd.DataFrame
    scores: dict
    differences: dict

    def of(self, condition, detector):
        return self.scores[condition][:, :, DETECTORS.index(detector)]


def load_sample(sample):
    scenes = load_scenes(OVERPASSES if sample == OVERPASSES_WITH_TEN else sample)
    if sample == OVERPASSES_WITH_TEN:
        complete = [_files_of_detectors(sample, image)[1].exists() for image in scenes.image]
        scenes = scenes[complete].reset_index(drop=True)
    # Sites are ordered as text; the order decides which random weight a site gets.
    scenes["site"] = scenes.site.astype(str)
    conditions = _score_keys(sample)
    scores = {condition: [] for condition in conditions}
    differences = {condition: [] for condition in conditions}
    for image in scenes.image:
        network, mbmp = (np.load(file) for file in _files_of_detectors(sample, image))
        columns = _NETWORK_COLUMNS.get(sample, [0, 1, 2])
        for condition, keys in conditions.items():
            by_rate = [[network[key][:, columns], mbmp[key]] for key in keys]
            scores[condition].append(by_rate)
            differences[condition].append(_reference_differences(sample, network, condition))
    return SampleScores(
        sample,
        scenes,
        {condition: np.array(values) for condition, values in scores.items()},
        {condition: np.array(values) for condition, values in differences.items()},
    )


def _reference_differences(sample, stored, condition):
    if sample == SITES_209:
        return stored["difference"][stored[EARLIER]]
    if sample == OVERPASSES and condition != CATALOG_DAY:
        return stored["earlier_difference"]
    return stored["difference"]


# ---------------------------------------------------------------- resampling
def _site_numbers(scenes):
    """Site number of every image and number of images of every site, sites in sorted order."""
    _, site, images_of_site = np.unique(scenes.site, return_inverse=True, return_counts=True)
    return site, images_of_site


def group_of_site(scenes):
    """Spatial group of every site in sorted order, numbered by first appearance."""
    sites = scenes.drop_duplicates("site").sort_values("site")
    return pd.factorize(spatial_groups(sites, km=50))[0]


def resampling_weights(scenes, seed, by_group=False):
    """Weights of the images, one row per draw of whole sites or spatial groups. Row 0 is the sample
    itself.
    """
    site, images_of_site = _site_numbers(scenes)
    cluster_of_site = group_of_site(scenes) if by_group else np.arange(len(images_of_site))
    clusters = cluster_of_site.max() + 1
    random = np.random.default_rng(seed + (100 if by_group else 0))
    counts = random.multinomial(clusters, np.full(clusters, 1 / clusters), DRAWS)
    counts = np.vstack([np.ones(clusters), counts])
    weights = counts[:, cluster_of_site[site]] / images_of_site[site]
    return weights / weights.sum(1, keepdims=True)


def both_resamplings(scenes, seed):
    """Rows for resampled sites, followed by the same number of rows for resampled spatial groups.
    """
    return np.concatenate([
        resampling_weights(scenes, seed),
        resampling_weights(scenes, seed, by_group=True),
    ])


def estimate_and_interval(draws):
    low, high = np.quantile(draws[1:], [.025, .975])
    return float(draws[0]), float(low), float(high)


def mean_of_sites(scenes, values):
    """Mean over the images of every site."""
    site, images_of_site = _site_numbers(scenes)
    return np.bincount(site, weights=values) / images_of_site


def summary(scenes, draws, values):
    """Estimate with both intervals, and how far it depends on single sites and on the largest
    spatial group.

    draws: means from both_resamplings; values: one value per image.
    """
    estimate, low, high = estimate_and_interval(draws[:DRAWS + 1])
    _, group_low, group_high = estimate_and_interval(draws[DRAWS + 1:])
    by_site = mean_of_sites(scenes, values)
    without_one = (by_site.sum() - by_site) / (len(by_site) - 1)
    group = group_of_site(scenes)
    outside_largest = group != np.bincount(group).argmax()
    return {
        "estimate": estimate,
        "low": low,
        "high": high,
        "group_low": group_low,
        "group_high": group_high,
        "leave_one_site_out_min": float(without_one.min()),
        "leave_one_site_out_max": float(without_one.max()),
        "without_largest_group": float(by_site[outside_largest].mean()),
    }


# ---------------------------------------------------------------- thresholds
def calibration_scores():
    """Images x five columns: best reference and mean of five for each detector, and the MBMP mean
    map.

    Images without added plumes at the 94 calibration sites, five most recent earlier references.
    """
    scenes = load_scenes(CALIBRATION)
    rows = []
    for image in scenes.image:
        network = np.load(score_file(CALIBRATION, image))
        mbmp = np.load(mbmp_score_file(CALIBRATION, image))
        most_similar = np.argmin(network["difference"][network[EARLIER]][:5])
        network_scores = network[score_key(0, EARLIER)][:5, 0]
        mbmp_scores = mbmp["single maps"][:, 0]
        rows.append([
            network_scores[most_similar],
            network_scores.mean(),
            mbmp_scores[most_similar],
            mbmp_scores.mean(),
            mbmp["mean map of five"][0, 0],
        ])
    return scenes, np.array(rows)


def equal_alert_thresholds(scores, weights):
    """Smallest thresholds at which every column raises no more alerts than the first column at 0.5.

    scores: columns of calibration_scores(). The threshold of the network's mean is taken from the
    grid of THRESHOLDS, those of MBMP from the scores themselves, because MBMP scores have no upper
    limit.
    """
    allowed = weights @ (scores[:, 0] > .5)
    thresholds = [.5]
    for column in range(1, scores.shape[1]):
        values = scores[:, column]
        candidates = THRESHOLDS if column == 1 else np.unique(np.r_[0., values])
        order = np.argsort(values)
        weight_from_here_up = np.r_[np.cumsum(weights[order][::-1])[::-1], 0.]
        alerts = weight_from_here_up[np.searchsorted(values[order], candidates, side="right")]
        thresholds.append(float(candidates[np.flatnonzero(alerts <= allowed + 1e-9)[0]]))
    return np.array(thresholds)


def resampled_thresholds(scenes, scores):
    """The same thresholds for every row of both_resamplings(scenes), draws x columns."""
    weights = both_resamplings(scenes, SEED + SEED_STEP[CALIBRATION])
    allowed = weights @ (scores[:, 0] > .5)
    thresholds = [np.full(len(weights), .5)]
    for column in range(1, scores.shape[1]):
        # From the highest score downward: the first image that would exceed the allowed rate sets
        # the threshold.
        order = np.argsort(scores[:, column])[::-1]
        too_many = np.cumsum(weights[:, order], axis=1) > allowed[:, None] + 1e-10
        values = np.where(allowed >= 1, 0., scores[order[too_many.argmax(1)], column])
        if column == 1:
            values = np.ceil(values * 500) / 500
        thresholds.append(values)
    return np.stack(thresholds, 1)


class DetectorThresholds(NamedTuple):
    """One value per draw: for the best single reference, the mean of five scores, and the mean of
    five maps.
    """

    best_reference: np.ndarray
    mean_of_scores: np.ndarray
    mean_of_maps: np.ndarray | None


def thresholds_of_detectors(thresholds):
    """{detector: DetectorThresholds} from the columns of resampled_thresholds or
    equal_alert_thresholds.
    """
    return {
        PUBLISHED_NETWORK: DetectorThresholds(thresholds[..., 0], thresholds[..., 1], None),
        MBMP: DetectorThresholds(thresholds[..., 2], thresholds[..., 3], thresholds[..., 4]),
    }


# ---------------------------------------------------------------- decisions
def apply_rule(scores, differences, sets, rule):
    """Scene score of a rule. scores: image x rate x reference; result: image x rate x set."""
    if rule == MEAN_OF_SCORES:
        return scores[:, :, sets].mean(-1)
    most_similar = sets[np.arange(len(sets))[None, :], np.argmin(differences[:, sets], axis=2)]
    return np.take_along_axis(scores, most_similar[:, None, :], axis=2)


@dataclass
class RuleScores:
    """What a rule needs for its decisions. `newest` refers to the five most recent references; sets
    are the 252 choices of five out of ten references, or the ten choices of three out of five where
    only five references exist.
    """

    has_ten_references: bool
    newest: np.ndarray
    newest_in_plume: np.ndarray
    newest_in_own_map: np.ndarray
    newest_in_shifted_mask: np.ndarray
    sets: np.ndarray
    sets_in_plume: np.ndarray
    pairs: np.ndarray | None = None


def scores_of_rule(data, condition, detector, rule):
    """RuleScores of one detector. A response near a cataloged plume is localized if the region
    touches the circle around the source.
    """
    scores = data.of(condition, detector)
    differences = data.differences[condition]
    near_cataloged_plume = data.sample in (OVERPASSES, OVERPASSES_WITH_TEN)
    in_mask = scores[..., 1:] > 0 if near_cataloged_plume else scores[..., 1:] >= MIN_SHARE_IN_MASK
    in_plume, in_shifted_mask = in_mask[..., 0], in_mask[..., 1]

    has_ten = _has_ten_references(data.sample)
    single_scores = scores[:, :, :10 if has_ten else 5, 0]
    sets = SETS_OF_FIVE if has_ten else _TRIPLES
    rows_of_sets = _ROWS_OF_SETS_OF_FIVE if has_ten else _ROWS_OF_TRIPLES
    row_of_newest = 10 if has_ten else _ROW_OF_ALL_FIVE
    combine = partial(apply_rule, single_scores, differences, rule=rule)

    if rule == MEAN_OF_MAPS:
        newest, set_scores = scores[:, :, row_of_newest, 0], scores[:, :, rows_of_sets, 0]
        pairs = None
    else:
        newest = combine(sets=np.arange(5)[None])[:, :, 0]
        set_scores = combine(sets=sets)
        pairs = None if has_ten else combine(sets=_PAIRS)

    newest_in_plume = in_plume[:, :, row_of_newest]
    newest_in_own_map = newest_in_plume
    if rule == BEST_REFERENCE:
        most_similar = differences[:, :5].argmin(1)[:, None, None]
        newest_in_own_map = np.take_along_axis(in_plume[:, :, :5], most_similar, axis=2)[:, :, 0]
    return RuleScores(
        has_ten_references=has_ten,
        newest=newest,
        newest_in_plume=newest_in_plume,
        newest_in_own_map=newest_in_own_map,
        newest_in_shifted_mask=in_shifted_mask[:, :, row_of_newest],
        sets=set_scores,
        sets_in_plume=in_plume[:, :, rows_of_sets],
        pairs=pairs,
    )


def changed_by_replacement(decisions):
    """Share of the 126 divisions of ten references in which both halves decide differently (D)."""
    # The complement of set number i is set number 251 - i, so reversing the order pairs the halves.
    return (decisions != decisions[..., ::-1]).mean(-1)


def measures_at(rule_scores, threshold):
    """{measure: one value per image, mean over the emission rates}"""
    alert = rule_scores.newest > threshold
    localized = alert & rule_scores.newest_in_plume
    alert_sets = rule_scores.sets > threshold
    localized_sets = alert_sets & rule_scores.sets_in_plume
    ten = rule_scores.has_ten_references

    measures = {
        "alert": alert,
        "localized": localized,
        "localized in the map of the best reference": alert & rule_scores.newest_in_own_map,
        "response in the shifted circle": alert & rule_scores.newest_in_shifted_mask,
        "changed decisions": (
            changed_by_replacement(alert_sets) if ten
            else (alert_sets != alert[:, :, None]).mean(2)),
        "never localized with any set": ~localized_sets.any(2),
        "localized with every set": localized_sets.all(2),
        "localized, mean over sets": localized_sets.mean(2),
        "alert, mean over sets": alert_sets.mean(2),
        "no alert with any set": ~alert_sets.any(2),
        "alert with every set": alert_sets.all(2),
    }
    if ten:
        measures["changed decisions, five newest and five oldest"] = (
            alert_sets[:, :, 0] != alert_sets[:, :, -1])
        measures["changed localized decisions"] = changed_by_replacement(localized_sets)
    elif rule_scores.pairs is not None:
        alert_pairs = rule_scores.pairs > threshold
        first, second = _DISJOINT_PAIRS.T
        measures["changed decisions, disjoint pairs"] = (
            alert_pairs[:, :, first] != alert_pairs[:, :, second]).mean(2)
        measures["changed localized decisions"] = (
            localized_sets != localized[:, :, None]).mean(2)
    return {name: values.mean(1) for name, values in measures.items()}


class Effect(NamedTuple):
    """Resampled means of a measure, and its values per image without resampling."""

    draws: np.ndarray
    values: np.ndarray

    def __sub__(self, other):
        return Effect(self.draws - other.draws, self.values - other.values)


def resampled_effects(rule_scores, weights, thresholds):
    """{measure: Effect}. Every draw of images uses the threshold from the same draw of calibration
    sites.
    """
    without_resampling = measures_at(rule_scores, thresholds[0])
    draws = np.empty((len(weights), len(without_resampling)))
    for threshold in np.unique(thresholds):
        same = thresholds == threshold
        values = measures_at(rule_scores, threshold)
        draws[same] = weights[same] @ np.column_stack(list(values.values()))
    return {
        name: Effect(column, values)
        for (name, values), column in zip(without_resampling.items(), draws.T)
    }


def effects_difference(first, second, measures=None):
    """{measure: first - second}"""
    return {name: first[name] - second[name] for name in measures or first}
