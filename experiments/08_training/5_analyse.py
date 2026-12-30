"""Tables of the training experiment, calculated from the stored scores (no images needed).

Reads from data/results/08_training/ the scores of 4_score.py, the registered list of test images
and the rates of the metered releases. Writes to the same folder hypotheses.csv (H4-H6, Table
S14), runs.csv and hypotheses_by_run.csv (Table S19), textures_means_of_seeds.csv and
annotated_plumes_means_of_seeds.csv (Table S20 and Figure 5c, d), textures_by_run.csv, and
metered_releases.csv (Section "Training experiment").
"""

import numpy as np
import pandas as pd

from insertion_controls.detectors.training_runs import RUNS, SEEDS, overpasses_with_ten_references
from insertion_controls.names import (
    INSERTION_10M,
    INSERTION_20M_GRID,
    NO_INSERTION,
    TRAINING_VARIANTS,
)
from insertion_controls.paths import REGISTERED, results
from insertion_controls.stats.finite import finite
from insertion_controls.stats.reference_sets import SETS_OF_FIVE
from insertion_controls.stats.registered_rules import (
    DRAWS,
    MIN_SHARE_IN_MASK,
    RATE_CLASSES_KG_H,
    SCORE_THRESHOLD,
    SEED,
    average_precision,
    group_weights,
    plumes_found_at,
    summary_row,
    training_hypotheses,
    weighted_mean,
)
from insertion_controls.stats.spatial_groups import registered_group_numbers

TABLES = results("08_training")
FALSE_ALARM_RATE = 0.05
OWN_THRESHOLD = "5% false alarms"
FIXED_THRESHOLD = "0.5"

# Rows of the tables of means: a variant, or the first variant minus the second.
COMPARISONS = {
    **{training: (training, None) for training in TRAINING_VARIANTS},
    **{
        f"{first} - {second}": (first, second)
        for first, second in (
            (INSERTION_10M, INSERTION_20M_GRID),
            (INSERTION_10M, NO_INSERTION),
            (INSERTION_20M_GRID, NO_INSERTION),
        )
    },
}


def main():
    annotated = load_annotated_scores()
    textures = load_texture_scores()
    runs, found = analyse_annotated_plumes(annotated)
    own_thresholds = runs.set_index("run").threshold_5_percent_false_alarms
    decisions = decide_textures(textures, own_thresholds)
    by_run, texture_means = analyse_textures(decisions)

    at_fixed_threshold = decisions[decisions.threshold == FIXED_THRESHOLD]
    hypotheses, hypotheses_by_run = training_hypotheses(at_fixed_threshold, annotated)
    save(hypotheses, "hypotheses")
    save(hypotheses_by_run, "hypotheses_by_run")
    save(add_localized_shares(runs, by_run), "runs")
    save(by_run, "textures_by_run")
    save(texture_means, "textures_means_of_seeds")
    save(annotated_means(found), "annotated_plumes_means_of_seeds")
    save(analyse_metered_releases(own_thresholds), "metered_releases")
    print(
        hypotheses[["hypothesis", "estimate", "low", "high", "p_holm", "verdict"]].to_string(
            index=False
        )
    )


def save(table, name):
    finite(table, name)
    table.to_csv(TABLES / f"{name}.csv", index=False)


# ---------------------------------------------------------------- input
def add_training_and_seed(scores):
    settings = pd.DataFrame.from_dict(RUNS, orient="index")
    return scores.join(settings, on="run")


def load_annotated_scores():
    """Scores of the 4073 test images with spatial group and whether the site is new."""
    test_images = pd.read_csv(REGISTERED / "task10/results/lists/test.csv").set_index(
        "id_loc_image"
    )
    scores = pd.read_csv(TABLES / "scores_annotated_plumes.csv.gz")
    scores["spatial_group"] = scores.archive_image_id.map(test_images.group)
    scores["new_site"] = scores.archive_image_id.map(test_images.new_site).astype(bool)
    return add_training_and_seed(finite(scores, "scores of annotated plumes"))


def load_texture_scores():
    scores = pd.read_csv(TABLES / "scores_textures.csv.gz")
    scores["spatial_group"] = registered_group_numbers(scores.spatial_group)
    return add_training_and_seed(finite(scores, "scores of textures"))


# ---------------------------------------------------------------- means over the seeds
def seeds_in_draws():
    """Weight of each seed in every bootstrap draw, the same draws as in `training_hypotheses`."""
    random = np.random.default_rng(SEED + 1)
    number = len(SEEDS)
    times_drawn = random.multinomial(number, np.full(number, 1 / number), size=DRAWS)
    return np.vstack([np.ones(number), times_drawn]) / number


def mean_over_seeds(draws_of_run, seed_weights, first, second):
    """Estimate and interval of one variant, or of the difference of two.

    draws_of_run: {(training, seed): draws}.
    """
    total = 0
    for position, seed in enumerate(SEEDS):
        value = draws_of_run[first, seed]
        if second is not None:
            value = value - draws_of_run[second, seed]
        total = total + seed_weights[:, position] * value
    return interval(total)


def interval(draws):
    row = summary_row(draws)
    return {name: row[name] for name in ("estimate", "low", "high")}


# ---------------------------------------------------------------- annotated real plumes
def analyse_annotated_plumes(annotated):
    """One row per run, and the draws of plumes found as {sites: {(training, seed): draws}}."""
    table = annotated.pivot(
        index=["archive_image_id", "spatial_group", "plume", "new_site"],
        columns="run",
        values="score",
    )
    finite(table, "scores of annotated plumes by run")
    plume = table.index.get_level_values("plume").to_numpy(bool)
    new_site = table.index.get_level_values("new_site").to_numpy(bool)
    weights = group_weights(table.index.get_level_values("spatial_group"))
    # For new sites only their plumes count, but the threshold still comes from all images without a
    # plume.
    new_plumes_and_all_others = ~plume | new_site

    rows, found = [], {"all sites": {}, "new sites": {}}
    for run, settings in RUNS.items():
        scores = table[run].to_numpy()
        key = settings["training"], settings["seed"]
        found["all sites"][key] = plumes_found_at(weights, scores, plume, FALSE_ALARM_RATE)
        found["new sites"][key] = plumes_found_at(
            weights[:, new_plumes_and_all_others],
            scores[new_plumes_and_all_others],
            plume[new_plumes_and_all_others],
            FALSE_ALARM_RATE,
        )
        all_sites, new_sites = interval(found["all sites"][key]), interval(found["new sites"][key])
        rows.append(
            {
                "run": run,
                **settings,
                "threshold_5_percent_false_alarms": threshold_with_false_alarms(scores[~plume]),
                "average_precision": average_precision(plume, scores),
                "real_plumes_found": all_sites["estimate"],
                "real_plumes_found_low": all_sites["low"],
                "real_plumes_found_high": all_sites["high"],
                "average_precision_new_sites": average_precision(plume[new_site], scores[new_site]),
                "real_plumes_found_new_sites": new_sites["estimate"],
                "real_plumes_found_new_sites_low": new_sites["low"],
                "real_plumes_found_new_sites_high": new_sites["high"],
                "plumes": int(plume.sum()),
                "plumes_new_sites": int((plume & new_site).sum()),
                "real_plumes_found_at_0.5": float((scores[plume] > SCORE_THRESHOLD).mean()),
                "false_alarms_at_0.5": float((scores[~plume] > SCORE_THRESHOLD).mean()),
            }
        )
    return pd.DataFrame(rows), found


def threshold_with_false_alarms(scores_without_plume):
    """Score that 5% of the images without a plume exceed (`plumes_found_at` without draws)."""
    from_highest = np.sort(scores_without_plume)[::-1]
    may_pass = int(np.floor(FALSE_ALARM_RATE * len(from_highest) + 1e-9))
    return float(from_highest[may_pass])


def annotated_means(found):
    seed_weights = seeds_in_draws()
    rows = []
    for sites, draws_of_run in found.items():
        for name, (first, second) in COMPARISONS.items():
            row = mean_over_seeds(draws_of_run, seed_weights, first, second)
            rows.append({"sites": sites, "training": name} | row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- textures and inserted plumes
def decide_textures(textures, own_thresholds):
    """Alerts and localized detections at the threshold 0.5 and at the threshold of each run."""
    thresholds = {FIXED_THRESHOLD: SCORE_THRESHOLD, OWN_THRESHOLD: textures.run.map(own_thresholds)}
    parts = []
    for name, threshold in thresholds.items():
        alert = textures.score > threshold
        localized = alert & (textures.share_in_mask >= MIN_SHARE_IN_MASK)
        parts.append(textures.assign(threshold=name, alert=alert, localized=localized))
    return pd.concat(parts, ignore_index=True)


def analyse_textures(decisions):
    """Shares of alerts and localized detections of every run, and their means over the seeds."""
    seed_weights = seeds_in_draws()
    conditions = decisions.condition.unique()
    by_run, means = [], []
    for threshold, at_threshold in decisions.groupby("threshold", sort=False):
        for measure in ("localized", "alert"):
            table = at_threshold.pivot(
                index=["site", "spatial_group"],
                columns=["condition", "run"],
                values=measure,
            ).astype(float)
            weights = group_weights(table.index.get_level_values("spatial_group"))
            for condition in conditions:
                labels = {"threshold": threshold, "measure": measure, "condition": condition}
                draws_of_run = {}
                for run, settings in RUNS.items():
                    hits = table[condition, run]
                    draws = weighted_mean(weights, hits)
                    draws_of_run[settings["training"], settings["seed"]] = draws
                    counts = {"run": run, "images": len(hits), "count": int(hits.sum())}
                    by_run.append(labels | counts | interval(draws))
                for name, (first, second) in COMPARISONS.items():
                    row = mean_over_seeds(draws_of_run, seed_weights, first, second)
                    means.append(labels | {"training": name} | row)
    return pd.DataFrame(by_run), pd.DataFrame(means)


def add_localized_shares(runs, by_run):
    chosen = by_run[(by_run.threshold == FIXED_THRESHOLD) & (by_run.measure == "localized")]
    shares = chosen.pivot(index="run", columns="condition", values="estimate").add_prefix(
        "localized: "
    )
    return runs.merge(shares.reset_index(), on="run")


# ---------------------------------------------------------------- metered releases
def analyse_metered_releases(own_thresholds):
    """Shares of alerts and of localized detections, mean over sets of five and overpasses."""
    with np.load(TABLES / "metered_releases_scores.npz") as stored:
        scores = dict(stored)
    overpasses = overpasses_with_ten_references().set_index("overpass").loc[scores["events"]]
    no_release = (overpasses.status == "no release").to_numpy()
    rate = overpasses.rate_kg_h.to_numpy()
    subsets = {
        "no release": (no_release, True),
        "release": (~no_release, True),
    }
    for name, (above, up_to) in RATE_CLASSES_KG_H.items():
        subsets[f"release, {name}"] = ((rate > above) & (rate <= up_to), False)

    rows = []
    for position, run in enumerate(scores["runs"].tolist()):
        for threshold_name, threshold in (
            (FIXED_THRESHOLD, SCORE_THRESHOLD),
            (OWN_THRESHOLD, own_thresholds[run]),
        ):
            alert, localized = shares_over_reference_sets(scores, position, threshold)
            for subset, (chosen, with_alerts) in subsets.items():
                measures = {"localized within 500 m of the release": localized}
                if with_alerts:
                    measures = {"any alert": alert} | measures
                for measure, shares in measures.items():
                    labels = {
                        "run": run,
                        "threshold": threshold_name,
                        "overpasses_used": subset,
                        "measure": measure,
                    }
                    rows.append(
                        labels
                        | {"overpasses": int(chosen.sum())}
                        | mean_of_overpasses(shares[chosen])
                    )
    return pd.DataFrame(rows)


def shares_over_reference_sets(scores, run_position, threshold):
    """For every overpass: share of the sets of five with an alert, and with a localized detection.

    The score is that of the most similar reference of a set. The place is taken from the mean of
    its five maps.
    """
    alert_shares, localized_shares = [], []
    for overpass, differences in enumerate(scores["difference"]):
        most_similar = SETS_OF_FIVE[
            np.arange(len(SETS_OF_FIVE)), differences[SETS_OF_FIVE].argmin(1)
        ]
        alert = scores["one"][overpass, run_position, most_similar, 0] > threshold
        near_release = scores["five"][overpass, run_position, :, 1] >= MIN_SHARE_IN_MASK
        alert_shares.append(alert.mean())
        localized_shares.append((alert & near_release).mean())
    return np.array(alert_shares), np.array(localized_shares)


def mean_of_overpasses(shares):
    """Mean with an interval from resampling overpasses."""
    drawn = np.random.default_rng(SEED + 2).integers(len(shares), size=(DRAWS, len(shares)))
    return interval(np.append(shares.mean(), shares[drawn].mean(1)))


if __name__ == "__main__":
    main()
