"""Decision rules for sets of five out of ten reference images, calibrated thresholds and the
bootstrap over sites.

Implements Sections S6.1, S6.3 and S7.2 of the SI and the share of changed decisions D of Section
S8.5. The unit is the site: the sets of one image are averaged first and never counted as
observations. Every draw resamples the calibration sites and the evaluated sites and repeats the
choice of the thresholds. The scores that are read here are not in the repository
(archive/reference_scenes.py).
"""
from itertools import combinations

import numpy as np
import pandas as pd

from insertion_controls.archive.reference_scenes import (
    CALIBRATION,
    EARLIER,
    SITES_133,
    SITES_209,
    load_scenes,
    score_file,
    score_key,
)
from insertion_controls.detectors.reference_subsets import SETS_OF_FIVE, SUBSETS_OF_FIVE_REFERENCES
from insertion_controls.detectors.regions import (
    score_and_place,
    scores_of_mean_maps,
    scores_of_single_maps,
)
from insertion_controls.names import SENSOR_CONSISTENT

DRAWS = 20_000
SEED = 251228

# In this order the complement of set number i is set number 251 - i. The first 126 sets all contain
# reference 0.
OPPOSITE_SETS = np.array([(number, 251 - number) for number in range(126)])

THRESHOLDS = np.round(np.arange(0, 1.0001, .002), 3)
PUBLISHED_INDEX = int(np.flatnonzero(THRESHOLDS == .5)[0])
MIN_SHARE_IN_MASK = .5

# Rows of the 31 subsets of five references in the score files of the 133 sites.
_TRIPLES = np.array(list(combinations(range(5), 3)))
_ROWS_OF_TRIPLES = slice(15, 25)
_ROW_OF_ALL_FIVE = 30

BEST_REFERENCE = "best single reference"
MEAN_OF_SCORES = "mean of five scores"
RULES = (
    BEST_REFERENCE,
    MEAN_OF_SCORES,
    "median of five scores",
    "weighted mean of five scores",
    "largest of five scores",
    "mean of five maps",
    "random single reference",
)
NEVER_LOCALIZED = "never localized with any set"
CHANGED_BY_LOSS = "changed decisions after losing two of five references"
# The random member of every set was drawn once for all images.
_RANDOM_MEMBER = np.random.default_rng(SEED).integers(5, size=len(SETS_OF_FIVE))


def scores_of_ten_references(maps, masks):
    """Score and place of the strongest region for ten single maps, then for the mean maps of the
    252 sets of five.
    """
    return np.concatenate([scores_of_single_maps(maps, masks), scores_of_mean_maps(maps, 5, masks)])


def scores_of_five_references(maps, masks):
    """The same for the mean map of each of the 31 subsets of five references."""
    subsets = [list(subset) for subset in SUBSETS_OF_FIVE_REFERENCES]
    means = (maps[subset].mean(0) if len(subset) > 1 else maps[subset[0]] for subset in subsets)
    return np.array([score_and_place(one_map, masks) for one_map in means])


def scores_by_rule(single_scores, differences, mean_map_scores):
    """Scene score of every rule for every set of five.

    single_scores and differences: images x 10 references; mean_map_scores: images x 252 sets, score
    of the mean map of the set. The difference of a reference to the target is measured before any
    plume is added.
    """
    scores = single_scores[:, SETS_OF_FIVE]
    set_differences = differences[:, SETS_OF_FIVE]
    most_similar = set_differences.argmin(2)[:, :, None]
    similarity = 1 / set_differences
    rules = (
        np.take_along_axis(scores, most_similar, 2)[:, :, 0],
        scores.mean(2),
        np.median(scores, 2),
        (similarity * scores).sum(2) / similarity.sum(2),
        scores.max(2),
        mean_map_scores,
        scores[:, np.arange(len(SETS_OF_FIVE)), _RANDOM_MEMBER],
    )
    return dict(zip(RULES, rules))


def _thresholds_below(scores):
    """How many of THRESHOLDS lie below each score."""
    return np.searchsorted(THRESHOLDS, scores, side="left")


def shares_above_thresholds(set_scores, localized=None):
    """Images x thresholds: share of the sets with an alert or, if `localized` is given, with a
    localized detection.
    """
    shares = np.empty((len(set_scores), len(THRESHOLDS)))
    for image, scores in enumerate(set_scores):
        weights = np.ones(scores.shape) if localized is None else localized[image].astype(float)
        counts = np.bincount(_thresholds_below(scores), weights, len(THRESHOLDS) + 1)
        shares[image] = (counts.sum() - np.cumsum(counts)[:len(THRESHOLDS)]) / len(scores)
    return shares


def changed_decisions(set_scores):
    """Images x thresholds: share of the 126 divisions of ten references in which the two halves
    disagree (D).
    """
    below = _thresholds_below(set_scores)
    first, second = below[:, OPPOSITE_SETS[:, 0]], below[:, OPPOSITE_SETS[:, 1]]
    both_alert = _share_of_divisions_above(np.minimum(first, second))
    one_alerts = _share_of_divisions_above(np.maximum(first, second))
    return one_alerts - both_alert


def _share_of_divisions_above(thresholds_below):
    shares = []
    for counts in thresholds_below:
        at_most = np.cumsum(np.bincount(counts, minlength=len(THRESHOLDS) + 1))
        shares.append(1 - at_most[:len(THRESHOLDS)] / len(OPPOSITE_SETS))
    return np.stack(shares)


def bootstrap_weights(clusters, draws, seed):
    """Weights of the units, one row per draw of whole clusters with replacement. Row 0 is the
    sample itself.
    """
    names, cluster_of_unit = np.unique(np.asarray(clusters), return_inverse=True)
    equal = np.full(len(names), 1 / len(names))
    counts = np.random.default_rng(seed).multinomial(len(names), equal, size=draws)
    return np.vstack([np.ones(len(cluster_of_unit)), counts[:, cluster_of_unit].astype(float)])


def weighted_means(weights, values):
    """draws x columns of `values`."""
    return weights @ values / weights.sum(1)[:, None]


def means_at_thresholds(values, threshold_index, weights):
    """One mean per draw, each at the threshold of its draw. values: units x thresholds."""
    means = np.empty(len(weights))
    for index in np.unique(threshold_index):
        same = threshold_index == index
        means[same] = weights[same] @ values[:, index] / weights[same].sum(1)
    return means


def first_threshold(alert_rates, targets):
    """Index of the first threshold at which the alert rate does not exceed the target, for every
    draw.
    """
    return (alert_rates <= targets[:, None] + 1e-12).argmax(1)


def percentile_interval(means):
    """Estimate (row 0), 95% interval, standard error and two-sided p value for zero."""
    estimate, resampled = means[0], means[1:]
    low, high = np.percentile(resampled, [2.5, 97.5])
    smaller_tail = min((resampled <= 0).sum(), (resampled >= 0).sum())
    return {
        "estimate": estimate,
        "low": low,
        "high": high,
        "standard_error": resampled.std(),
        "p": min(1.0, 2 * (smaller_tail + 1) / (len(resampled) + 1)),
    }


def mean_over_images_of_sites(values, sites):
    """Sites x columns, sites in sorted order."""
    return pd.DataFrame(values).groupby(np.asarray(sites)).mean().to_numpy()


def _load_images(sample, references, insertion, rate_kg_h):
    """Images of a sample in sorted order with their single-map scores, mean-map scores and
    reference differences.
    """
    scenes = load_scenes(sample).sort_values("image").reset_index(drop=True)
    single, mean_maps, differences = [], [], []
    for image in scenes.image:
        scores = np.load(score_file(sample, image))
        rows = scores[score_key(rate_kg_h, references, insertion)]
        single.append(rows[:10])
        mean_maps.append(rows[10:])
        differences.append(scores["difference"][scores[references]])
    return scenes, np.stack(single), np.stack(mean_maps), np.stack(differences)


def false_alerts_of_94_sites(references):
    """{rule: calibration sites x thresholds}: share of sets of five with an alert in images without
    an added plume.
    """
    scenes, single, mean_maps, differences = _load_images(
        CALIBRATION, references, SENSOR_CONSISTENT, 0)
    scores = scores_by_rule(single[:, :, 0], differences, mean_maps[:, :, 0])
    return {
        rule: mean_over_images_of_sites(shares_above_thresholds(values), scenes.site)
        for rule, values in scores.items()
    }


def calibrated_thresholds(references, draws=DRAWS):
    """Threshold of every rule, as an index into THRESHOLDS, for each draw of calibration sites.

    Each rule may raise alerts in no more plume-free calibration images than the best single
    reference at the published threshold.
    """
    false_alerts = false_alerts_of_94_sites(references)
    sites = len(false_alerts[BEST_REFERENCE])
    weights = bootstrap_weights(np.arange(sites), draws, SEED + 1)
    thresholds = {
        rule: calibrated_threshold(false_alerts, weights, rule) for rule in false_alerts}
    thresholds[BEST_REFERENCE] = published_threshold(draws)
    return thresholds


def calibrated_threshold(false_alerts, weights, rule=MEAN_OF_SCORES):
    """Threshold index per draw at which a rule raises no more alerts than the best reference at
    0.5.

    false_alerts: {rule: sites x thresholds}; weights: draws x sites.
    """
    target = weighted_means(weights, false_alerts[BEST_REFERENCE])[:, PUBLISHED_INDEX]
    return first_threshold(weighted_means(weights, false_alerts[rule]), target)


def published_threshold(draws=DRAWS):
    return np.full(draws + 1, PUBLISHED_INDEX)


def measures_of_209_sites(references, rate_kg_h, insertion=SENSOR_CONSISTENT):
    """{(measure, rule): sites x thresholds} for the best single reference and the mean of five
    scores.

    A detection is localized if at least half of the strongest region of the mean map of the set
    lies in the plume mask.
    """
    _, single, mean_maps, differences = _load_images(SITES_209, references, insertion, rate_kg_h)
    localized = mean_maps[:, :, 1] >= MIN_SHARE_IN_MASK
    rules = scores_by_rule(single[:, :, 0], differences, mean_maps[:, :, 0])
    measures = {}
    for rule in (BEST_REFERENCE, MEAN_OF_SCORES):
        shares = shares_above_thresholds(rules[rule], localized)
        measures["alert", rule] = shares_above_thresholds(rules[rule])
        measures["localized", rule] = shares
        measures["changed decisions", rule] = changed_decisions(rules[rule])
        measures[NEVER_LOCALIZED, rule] = (shares == 0).astype(float)
    return measures


def false_alerts_of_303_sites():
    """{rule: sites x thresholds}: alerts in plume-free images with the five most recent earlier
    references.

    The 94 calibration sites and the 209 sites together calibrate the experiments that have five
    references only.
    """
    alerts = {BEST_REFERENCE: [], MEAN_OF_SCORES: []}
    sites = []
    for sample, prefix in ((CALIBRATION, "calibration "), (SITES_209, "evaluation ")):
        scenes, single, _, differences = _load_images(sample, EARLIER, SENSOR_CONSISTENT, 0)
        five_scores, five_differences = single[:, :5, 0], differences[:, :5]
        for scores, difference in zip(five_scores, five_differences):
            alerts[BEST_REFERENCE].append(scores[difference.argmin()] > THRESHOLDS)
            alerts[MEAN_OF_SCORES].append(scores.mean() > THRESHOLDS)
        sites.extend(prefix + scenes.site)
    return {
        rule: mean_over_images_of_sites(np.array(values, float), sites)
        for rule, values in alerts.items()
    }


def measures_of_133_sites(key):
    """{(measure, rule): sites x thresholds} at the 133 sites, which have five references. key:
    plume_key(...).

    "Losing two of five references" means that the rule is applied to each of the ten choices of
    three.
    """
    scenes = load_scenes(SITES_133).sort_values("image")
    by_image = {}
    for image in scenes.image:
        stored = np.load(score_file(SITES_133, image))
        for name, values in _measures_with_five(stored[key], stored["difference"]).items():
            by_image.setdefault(name, []).append(values)
    return {
        name: mean_over_images_of_sites(np.array(values, float), scenes.site)
        for name, values in by_image.items()
    }


def _measures_with_five(scores, differences):
    """Values at every threshold for one image. scores: 31 subsets x (score, share in the plume
    mask, ...).
    """
    single_scores = scores[:5, 0]
    in_plume = scores[_ROW_OF_ALL_FIVE, 1] >= MIN_SHARE_IN_MASK
    triples_in_plume = scores[_ROWS_OF_TRIPLES, 1][:, None] >= MIN_SHARE_IN_MASK
    most_similar_of_three = _TRIPLES[np.arange(len(_TRIPLES)), differences[_TRIPLES].argmin(1)]
    scores_with_five_and_three = {
        BEST_REFERENCE: (single_scores[differences.argmin()], single_scores[most_similar_of_three]),
        MEAN_OF_SCORES: (single_scores.mean(), single_scores[_TRIPLES].mean(1)),
    }
    measures = {}
    for rule, (with_five, with_three) in scores_with_five_and_three.items():
        alert = with_five > THRESHOLDS
        alert_with_three = with_three[:, None] > THRESHOLDS
        measures["alert", rule] = alert
        measures["localized", rule] = alert & in_plume
        measures[CHANGED_BY_LOSS, rule] = (alert_with_three != alert).mean(0)
        measures[NEVER_LOCALIZED, rule] = ~(alert_with_three & triples_in_plume).any(0)
    return measures
