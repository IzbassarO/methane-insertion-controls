"""Checks of the training experiment that were added after its scores were known (exploratory).

Reads the stored scores in data/results/08_training/ and 05_grid_shift/ and writes to
08_training/: later_checks.csv (is there a response to texture below the threshold of 0.5?) and
equal_false_alarms.csv (comparison of the trained networks at equal false alarms and without any
threshold). It also prints H4-H6 with the three training seeds held fixed. Source of the values
"calculated after the scores" in the article, last section of the Results, and in the Supporting
Information, Section "Training experiment".
"""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd

from insertion_controls.detectors.training_runs import RUNS, SEEDS, run_name
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    INSERTION_10M,
    INSERTION_20M_GRID,
    MARS_S2L_WITHOUT_SIMULATION,
    NO_INSERTION,
    NOTHING_ADDED,
    PUBLISHED_NETWORK,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
    SHIFTED_TEXTURE,
    TRAINING_VARIANTS,
)
from insertion_controls.paths import REGISTERED, results
from insertion_controls.stats.registered_rules import (
    MIN_SHARE_IN_MASK,
    SCORE_THRESHOLD,
    SEED,
    group_weights,
    plumes_found_at,
    decide_hypotheses,
    weighted_mean,
)
from insertion_controls.stats.spatial_groups import registered_group_numbers

TABLES = results("08_training")
OUTSIDE_BOTH_GRIDS = "texture outside both grids"
TEXTURES = (COMPATIBLE_TEXTURE, SHIFTED_TEXTURE, INCOMPATIBLE_TEXTURE, OUTSIDE_BOTH_GRIDS)
ALL_CHANGES = (*TEXTURES, SENSOR_CONSISTENT, RESPONSE_10M, INJECTION_10M)

# Runs as columns of the arrays below: three seeds of one variant, then the next variant.
RUN_COLUMNS = [run_name(training, seed) for training in TRAINING_VARIANTS for seed in SEEDS]
COLUMNS_OF_VARIANT = {
    training: slice(3 * position, 3 * position + 3)
    for position, training in enumerate(TRAINING_VARIANTS)
}
COMPARISONS = {
    **{training: (training, None) for training in TRAINING_VARIANTS},
    f"{INSERTION_10M} - {NO_INSERTION}": (INSERTION_10M, NO_INSERTION),
    f"{INSERTION_20M_GRID} - {NO_INSERTION}": (INSERTION_20M_GRID, NO_INSERTION),
    f"{INSERTION_10M} - {INSERTION_20M_GRID}": (INSERTION_10M, INSERTION_20M_GRID),
}

DRAWS = 20_000
DRAWS_AT_ONCE = 1000  # all draws together would not fit into memory
GROUP_SEED = 5151
TRAINING_SEED_SEED = 77
ONE_IN = 20  # 5% false alarms
FIXED_SEED_REPETITIONS = 10


def main():
    later_checks().to_csv(TABLES / "later_checks.csv", index=False)
    textures, annotated = load_textures(), load_annotated_plumes()
    equal_false_alarms(textures, annotated).round(5).to_csv(
        TABLES / "equal_false_alarms.csv", index=False
    )
    print(hypotheses_with_fixed_seeds(textures, annotated).to_string(index=False))


# ---------------------------------------------------------------- response below the threshold
def later_checks():
    """Every change against nothing added, for the eleven networks."""
    trained = pd.read_csv(TABLES / "scores_textures.csv.gz")
    released = pd.read_csv(results("05_grid_shift") / "scores.csv.gz").rename(
        columns={"network": "run"}
    )
    released = released[
        released.run.isin([PUBLISHED_NETWORK, MARS_S2L_WITHOUT_SIMULATION])
        & released.condition.isin(trained.condition.unique())
    ]
    scores = pd.concat([trained, released]).pivot(
        index="site", columns=["run", "condition"], values="score"
    )
    quantities = {
        "mean change of the logit against nothing added": (mean_change_of_logit, ALL_CHANGES),
        "largest change of the score against nothing added": (largest_change, TEXTURES),
        "number of the 373 decisions (score > 0.5) that differ from nothing": (
            changed_decisions,
            TEXTURES,
        ),
        "area under the ROC curve against nothing added": (area_against_nothing, ALL_CHANGES),
    }
    rows = []
    for quantity, (calculate, conditions) in quantities.items():
        for run in (PUBLISHED_NETWORK, MARS_S2L_WITHOUT_SIMULATION, *RUNS):
            for condition in conditions:
                value = (
                    np.nan
                )  # the released networks were not run on the 10 m response in this experiment
                if (run, condition) in scores:
                    unchanged = scores[run, NOTHING_ADDED].to_numpy()
                    value = calculate(scores[run, condition].to_numpy(), unchanged)
                rows.append(
                    {"run": run, "condition": condition, "value": value, "quantity": quantity}
                )
    return pd.DataFrame(rows)


def logit(scores):
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def mean_change_of_logit(scores, unchanged):
    return (logit(scores) - logit(unchanged)).mean()


def largest_change(scores, unchanged):
    return np.abs(scores - unchanged).max()


def changed_decisions(scores, unchanged):
    return ((scores > SCORE_THRESHOLD) != (unchanged > SCORE_THRESHOLD)).sum()


def area_against_nothing(scores, unchanged):
    ranks = pd.Series(np.append(scores, unchanged)).rank().to_numpy()[: len(scores)]
    smallest_sum = len(scores) * (len(scores) + 1) / 2
    return (ranks.sum() - smallest_sum) / len(scores) / len(unchanged)


# ---------------------------------------------------------------- input as arrays
def load_textures():
    """scores and localized regions as {condition: images x runs}; group holds 0, 1, 2 ...

    for every image.
    """
    table = pd.read_csv(TABLES / "scores_textures.csv.gz")
    sites = table.site.drop_duplicates()
    groups = registered_group_numbers(table.drop_duplicates("site").spatial_group)
    group, names = pd.factorize(groups.to_numpy(), sort=True)
    scores, in_mask = {}, {}
    # Contiguous arrays, because the last digits of single-precision sums depend on the order in
    # memory.
    for condition, rows in table.groupby("condition"):
        by_run = rows.pivot(index="site", columns="run", values=["score", "share_in_mask"]).loc[
            sites
        ]
        scores[condition] = np.ascontiguousarray(by_run["score"][RUN_COLUMNS])
        in_mask[condition] = (
            np.ascontiguousarray(by_run["share_in_mask"][RUN_COLUMNS]) >= MIN_SHARE_IN_MASK
        )
    return SimpleNamespace(scores=scores, in_mask=in_mask, group=group, groups=len(names))


def load_annotated_plumes():
    """scores as images x runs, plume and new_site for every image, group as for the textures."""
    table = pd.read_csv(TABLES / "scores_annotated_plumes.csv.gz")
    scores = table.pivot(index="archive_image_id", columns="run", values="score")[RUN_COLUMNS]
    listed = (
        pd.read_csv(REGISTERED / "task10/results/lists/test.csv")
        .set_index("id_loc_image")
        .loc[scores.index]
    )
    group, names = pd.factorize(listed.group.to_numpy(), sort=True)
    return SimpleNamespace(
        scores=scores.to_numpy(),
        plume=listed.isplume.to_numpy(bool),
        new_site=listed.new_site.to_numpy(bool),
        group=group,
        groups=len(names),
    )


# ---------------------------------------------------------------- equal false alarms
def equal_false_alarms(textures, annotated):
    """Every measure for each variant and each difference of variants, in percentage points."""
    each_group_once = (
        np.ones((1, textures.groups), np.int32),
        np.ones((1, annotated.groups), np.int32),
    )
    estimates = all_measures(textures, annotated, *each_group_once)

    random = np.random.default_rng(GROUP_SEED)
    parts = []
    for _ in range(DRAWS // DRAWS_AT_ONCE):
        texture_groups = draw_groups(random, textures.groups)
        annotated_groups = draw_groups(random, annotated.groups)
        parts.append(all_measures(textures, annotated, texture_groups, annotated_groups))

    rows = []
    for (measure, threshold, condition), estimate in estimates.items():
        draws = np.concatenate([part[measure, threshold, condition] for part in parts])
        for name, (first, second) in COMPARISONS.items():
            row = {
                "measure": measure,
                "threshold": threshold,
                "condition": condition,
                "training": name,
            }
            rows.append(
                row
                | intervals(
                    of_variants(estimate, first, second)[0], of_variants(draws, first, second)
                )
            )
    return pd.DataFrame(rows)


def draw_groups(random, number):
    """How often each spatial group is drawn; draws x groups."""
    return random.multinomial(number, np.full(number, 1 / number), size=DRAWS_AT_ONCE).astype(
        np.int32
    )


def of_variants(values, first, second):
    """Values of the three runs of one variant, or their differences to another variant."""
    chosen = values[:, COLUMNS_OF_VARIANT[first]]
    if second is not None:
        chosen = chosen - values[:, COLUMNS_OF_VARIANT[second]]
    return chosen


def all_measures(textures, annotated, texture_groups, annotated_groups):
    """{(measure, threshold, condition): draws x runs} for the drawn groups."""
    without_plume = ~annotated.plume
    unchanged = textures.scores[NOTHING_ADDED]
    thresholds = {
        "0.5": np.full((len(texture_groups), len(RUN_COLUMNS)), SCORE_THRESHOLD),
        "5% of images without a plume": thresholds_with_false_alarms(
            annotated_groups, annotated.scores[without_plume], annotated.group[without_plume]
        ),
        "5% of the 373 unchanged images": thresholds_with_false_alarms(
            texture_groups, unchanged, textures.group
        ),
    }
    weights = texture_groups[:, textures.group].astype(np.float32)
    weights /= weights.sum(1, keepdims=True)

    measures = {}
    for name, threshold in thresholds.items():
        for condition in (NOTHING_ADDED, INJECTION_10M, SENSOR_CONSISTENT, INCOMPATIBLE_TEXTURE):
            alert = textures.scores[condition][None] > threshold[:, None, :]
            localized = alert & textures.in_mask[condition][None]
            measures["alert", name, condition] = np.einsum("ij,ijk->ik", weights, alert)
            measures["localized", name, condition] = np.einsum("ij,ijk->ik", weights, localized)

    area = "area under the ROC curve"
    for condition in (INJECTION_10M, SENSOR_CONSISTENT, INCOMPATIBLE_TEXTURE):
        changed = textures.scores[condition]
        measures[area, "none: against nothing added", condition] = area_under_curve(
            texture_groups, changed, textures.group, unchanged, textures.group
        )
        higher = (changed > unchanged) + 0.5 * (changed == unchanged)
        measures[area, "none: same scene, share above nothing added", condition] = np.einsum(
            "ij,jk->ik", weights, higher
        )

    new_site = annotated.new_site
    image_choices = {
        "real, all": (annotated.plume, without_plume),
        "real, new sites, all negatives": (annotated.plume & new_site, without_plume),
        "real, new sites only": (annotated.plume & new_site, without_plume & new_site),
    }
    for name, (with_plume, without) in image_choices.items():
        measures[area, name, ""] = area_under_curve(
            annotated_groups,
            annotated.scores[with_plume],
            annotated.group[with_plume],
            annotated.scores[without],
            annotated.group[without],
        )
    return measures


def thresholds_with_false_alarms(drawn_groups, scores, group):
    """For every draw and run the smallest score that at most 5% of the drawn images exceed.

    The counts are whole numbers, so that a share of exactly 5% is recognized.
    """
    thresholds = np.empty((len(drawn_groups), scores.shape[1]))
    for run in range(scores.shape[1]):
        from_highest = np.argsort(-scores[:, run], kind="stable")
        counted = np.cumsum(drawn_groups[:, group[from_highest]], 1, dtype=np.int64)
        first_beyond = (ONE_IN * counted > counted[:, -1:]).argmax(1)
        thresholds[:, run] = scores[from_highest, run][first_beyond]
    return thresholds


def area_under_curve(drawn_groups, scores, group, reference_scores, reference_group):
    """Probability to score above a reference image, ties as one half; draws x runs."""
    areas = np.empty((len(drawn_groups), scores.shape[1]))
    weights = drawn_groups[:, group].astype(float)
    for run in range(scores.shape[1]):
        order = np.argsort(reference_scores[:, run])
        reference_weights = np.cumsum(drawn_groups[:, reference_group[order]], 1, dtype=float)
        below = np.concatenate([np.zeros((len(drawn_groups), 1)), reference_weights], 1)
        sorted_scores = reference_scores[order, run]
        strictly_below = below[:, np.searchsorted(sorted_scores, scores[:, run], "left")]
        below_or_equal = below[:, np.searchsorted(sorted_scores, scores[:, run], "right")]
        pairs = weights.sum(1) * below[:, -1]
        areas[:, run] = (weights * (strictly_below + below_or_equal)).sum(1) / 2 / pairs
    return areas


def intervals(estimates, draws):
    """Mean of three seeds in percentage points with 95% intervals.

    estimates: 3 seeds; draws: draws x 3 seeds.

    low, high: groups and seeds drawn. low_exact, high_exact: all 27 draws of three seeds instead
    of a random one. low_groups, high_groups: seeds held fixed.
    """
    random = np.random.default_rng(TRAINING_SEED_SEED)
    drawn_seeds = random.integers(3, size=(len(draws), 3))
    all_seed_draws = np.array(list(product(range(3), repeat=3)))
    kinds = {
        "": np.take_along_axis(draws, drawn_seeds, 1).mean(1),
        "_exact": draws[:, all_seed_draws].mean(2),
        "_groups": draws.mean(1),
    }
    row = {"estimate": estimates.mean() * 100}
    for kind, means in kinds.items():
        row[f"low{kind}"], row[f"high{kind}"] = np.percentile(means, [2.5, 97.5]) * 100
    for seed, estimate in zip(SEEDS, estimates):
        row[f"seed_{seed}"] = estimate * 100
    return row


# ---------------------------------------------------------------- hypotheses with fixed seeds
def hypotheses_with_fixed_seeds(textures, annotated):
    """H4-H6 if only spatial groups are resampled. The registered plan resamples the seeds as well.

    The p value of H6 is small, so ten times the usual number of draws is used.
    """
    localized = textures.in_mask[INCOMPATIBLE_TEXTURE] & (
        textures.scores[INCOMPATIBLE_TEXTURE] > SCORE_THRESHOLD
    )
    texture, found = [], []
    for repetition in range(FIXED_SEED_REPETITIONS):
        weights = group_weights(textures.group, seed=SEED + repetition)
        texture.append(np.stack([weighted_mean(weights, run) for run in localized.T], 1))
        weights = group_weights(annotated.group, seed=SEED + repetition)
        found.append(
            np.stack(
                [plumes_found_at(weights, run, annotated.plume) for run in annotated.scores.T], 1
            )
        )

    def mean_difference(repetitions, first, second):
        differences = [of_variants(values, first, second).mean(1) for values in repetitions]
        # Row 0 of every repetition is the estimate itself; it is kept once.
        return np.concatenate([differences[0], *(values[1:] for values in differences[1:])])

    return decide_hypotheses(
        [
            {
                "hypothesis": "H4",
                "means": mean_difference(texture, INSERTION_10M, INSERTION_20M_GRID),
                "margin": 0.30,
                "expected": "above",
            },
            {
                "hypothesis": "H5",
                "means": mean_difference(found, INSERTION_20M_GRID, INSERTION_10M),
                "margin": -0.05,
                "expected": "above",
            },
            {
                "hypothesis": "H6",
                "means": mean_difference(found, INSERTION_20M_GRID, NO_INSERTION),
                "margin": 0.0,
                "expected": "above",
            },
        ]
    )


if __name__ == "__main__":
    main()
