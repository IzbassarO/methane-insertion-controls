"""Intervals, tests and readings of the registered experiments (Sections S7.3 and S9 of the SI).

Shares and differences come with 95% intervals from resampling spatial groups. The hypotheses H1-H3
and H4-H6 are two families with a one-sided level of 0.025 each and Holm correction. Tables of
decisions have one row per image, network and condition.
"""

import numpy as np
import pandas as pd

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
    SENSOR_CONSISTENT,
    TRAINING_VARIANTS,
)
from insertion_controls.stats.finite import finite
from insertion_controls.stats.holm import holm

DRAWS = 20_000
SEED = 20261228
FAMILY_LEVEL = 0.025
SCORE_THRESHOLD = 0.5
MIN_SHARE_IN_MASK = 0.5

# Reading of the shifted texture: difference of shares of localized detections.
NOTICES_GRID_ABOVE = 0.20
FINE_RIPPLE_BELOW = 0.05
PATTERN_MATTERS_ABOVE = 0.10

# H4 is read only if training with 10 m insertion taught the network to find such plumes.
MIN_RISE_TO_READ_H4 = 0.10

RATE_CLASSES_KG_H = {"0.5-1.0 t/h": (500, 1000), "1.0-1.7 t/h": (1000, 1700)}


# Shares and intervals


def group_weights(groups, draws=DRAWS, seed=SEED):
    """Weight of every image in every bootstrap draw.

    Row 0 counts each image once and gives the estimate itself.
    """
    names, group_of_image = np.unique(np.asarray(groups), return_inverse=True)
    number = len(names)
    random = np.random.default_rng(seed)
    times_drawn = random.multinomial(number, np.full(number, 1 / number), size=draws)
    all_draws = np.vstack([np.ones(number, int), times_drawn])
    return all_draws[:, group_of_image].astype(np.float32)


def weighted_mean(weights, values):
    """Mean of `values` in every draw.

    einsum replaces `weights @ values`: for float32 matrices this product returned stray NaN on
    macOS (numpy with Accelerate).
    """
    return np.einsum("ij,j->i", weights, np.asarray(values, float)) / weights.sum(1, dtype=float)


def summary_row(means, margin=0.0, expected="above"):
    """Estimate, 95% interval and one-sided p for "the value is above (or below) the margin".
    means[0] is the estimate.
    """
    finite(means, "means of the bootstrap draws")
    estimate, drawn = float(means[0]), means[1:]
    low, high = np.percentile(drawn, [2.5, 97.5])
    beyond_margin = drawn - margin if expected == "above" else margin - drawn
    p = ((beyond_margin <= 0).sum() + 1) / (len(drawn) + 1)
    return {
        "estimate": estimate,
        "low": float(low),
        "high": float(high),
        "margin": margin,
        "p": float(p),
    }


def interval_of_mean(weights, values):
    """Only estimate, low and high of `summary_row`."""
    row = summary_row(weighted_mean(weights, values))
    return {name: row[name] for name in ("estimate", "low", "high")}


def add_decisions(scores):
    """Add the columns alert (score above 0.5) and localized (also: half of the strongest region
    lies in the plume mask).
    """
    alert = scores.score > SCORE_THRESHOLD
    return scores.assign(alert=alert, localized=alert & (scores.share_in_mask >= MIN_SHARE_IN_MASK))


def decisions_by_image(decisions, measure):
    """One row per image, one column per network and condition, and the bootstrap weights of the
    images.
    """
    table = decisions.pivot(
        index=["site", "spatial_group"], columns=["network", "condition"], values=measure
    ).astype(float)
    finite(table, measure)
    return table, group_weights(table.index.get_level_values("spatial_group"))


def table_of_shares(decisions):
    """Share of localized detections and of alerts for every network and condition."""
    rows = []
    for measure in ("localized", "alert"):
        table, weights = decisions_by_image(decisions, measure)
        groups = table.index.get_level_values("spatial_group").nunique()
        for (network, condition), scores in decisions.groupby(
            ["network", "condition"], sort=False
        ).score:
            values = table[network, condition]
            row = {"measure": measure, "network": network, "condition": condition}
            row |= {"images": len(table), "groups": groups, "count": int(values.sum())}
            row |= interval_of_mean(weights, values)
            rows.append(row | {"median_score": float(scores.median())})
    return pd.DataFrame(rows)


# Shift of the 20 m grid


def _side_of_limits(difference):
    if difference > NOTICES_GRID_ABOVE:
        return "high"
    if difference < FINE_RIPPLE_BELOW:
        return "low"
    return "between"


def grid_shift_reading(difference):
    """Registered reading of shifted minus compatible texture.

    It is firm if the whole interval lies on the same side.
    """
    readings = {"high": "grid violation", "low": "fine ripple", "between": "undecided"}
    side = _side_of_limits(difference["estimate"])
    if side == "high":
        firm = difference["low"] > NOTICES_GRID_ABOVE
    elif side == "low":
        firm = difference["high"] < FINE_RIPPLE_BELOW
    else:
        firm = difference["low"] >= FINE_RIPPLE_BELOW and difference["high"] <= NOTICES_GRID_ABOVE
    return difference | {"reading": readings[side], "firm": bool(firm)}


NOTICES_AT_EQUAL_STRENGTH = (
    "the network notices the shifted grid at equal strength outside the grid"
)
STRENGTH_DOES_NOT_EXPLAIN = (
    "a small strength outside the grid does not explain the weak response to the shifted texture"
)
STRONG_TEXTURE_IS_ENOUGH = "a strong texture on the grid is enough for a response"


def amplified_pair_reading(
    shifted_minus_compatible, compatible_minus_nothing, incompatible_minus_shifted
):
    """Registered reading of the pair in which the shifted texture violates the grid as strongly as
    the incompatible one.
    """
    side = _side_of_limits(shifted_minus_compatible["estimate"])
    responds_on_grid = compatible_minus_nothing["estimate"] > NOTICES_GRID_ABOVE
    if side == "high":
        reading = NOTICES_AT_EQUAL_STRENGTH
    elif side == "between":
        reading = "undecided"
    else:
        reading = STRONG_TEXTURE_IS_ENOUGH if responds_on_grid else STRENGTH_DOES_NOT_EXPLAIN

    limits = ("low", "high")
    firm = all(_side_of_limits(shifted_minus_compatible[limit]) == side for limit in limits)
    if side == "low":  # only then does the reading depend on the amplified compatible texture
        same = [
            (compatible_minus_nothing[limit] > NOTICES_GRID_ABOVE) == responds_on_grid
            for limit in limits
        ]
        firm = firm and all(same)
    return {
        "reading": reading,
        "firm": bool(firm),
        "texture_on_the_grid_responds": bool(responds_on_grid),
        "pattern_matters_too": bool(incompatible_minus_shifted["estimate"] > PATTERN_MATTERS_ABOVE),
    }


def combined_grid_reading(first, pair):
    """Conclusion from both readings. It is firm only if both are."""
    first_reading, pair_reading = first["reading"], pair["reading"]
    if pair_reading == NOTICES_AT_EQUAL_STRENGTH:
        conclusion = "grid violation"
        if first_reading != "grid violation":
            conclusion += ", if it is strong enough"
    elif pair_reading == "undecided":
        conclusion = first_reading + "; whether the strength outside the grid matters stays open"
    elif first_reading == "grid violation":
        conclusion = "undecided: the two rules disagree"
    elif first_reading == "undecided":
        conclusion = "undecided"
    elif pair_reading == STRENGTH_DOES_NOT_EXPLAIN:
        conclusion = "fine ripple; the strength outside the grid does not explain it"
    else:
        conclusion = "fine ripple; a strong texture on the grid causes a part of the response too"
    return {"conclusion": conclusion, "firm": first["firm"] and pair["firm"]}


# Hypotheses


def decide_hypotheses(tests):
    """Table of a family of tests. tests: list of {"hypothesis", "means", "margin", "expected"}.

    A hypothesis is confirmed if its Holm-corrected p is at most 0.025 and its whole interval lies
    beyond the margin.
    """
    rows = []
    for test in tests:
        row = {"hypothesis": test["hypothesis"]}
        rows.append(row | summary_row(test["means"], test["margin"], test["expected"]))
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p)
    expected_above = np.array([test["expected"] == "above" for test in tests])
    interval_beyond_margin = np.where(
        expected_above, table.low > table.margin, table.high < table.margin
    )
    table["confirmed"] = (table.p_holm <= FAMILY_LEVEL) & interval_beyond_margin
    return table


def other_sites_hypotheses(decisions):
    """H1-H3 (Table S14). Needs the column spatial_group."""
    table, weights = decisions_by_image(decisions, "localized")
    published = table[PUBLISHED_NETWORK]
    without_simulation = table[MARS_S2L_WITHOUT_SIMULATION]
    return decide_hypotheses(
        [
            {
                "hypothesis": "H1: incompatible texture - compatible texture > 50 points",
                "means": weighted_mean(
                    weights, published[INCOMPATIBLE_TEXTURE] - published[COMPATIBLE_TEXTURE]
                ),
                "margin": 0.50,
                "expected": "above",
            },
            {
                "hypothesis": "H2: 10 m injection - sensor-consistent > 10 points",
                "means": weighted_mean(
                    weights, published[INJECTION_10M] - published[SENSOR_CONSISTENT]
                ),
                "margin": 0.10,
                "expected": "above",
            },
            {
                "hypothesis": (
                    "H3: trained without simulated plumes, "
                    "incompatible texture - nothing added < 10 points"
                ),
                "means": weighted_mean(
                    weights,
                    without_simulation[INCOMPATIBLE_TEXTURE] - without_simulation[NOTHING_ADDED],
                ),
                "margin": 0.10,
                "expected": "below",
            },
        ]
    )


def plumes_found_at(weights, scores, plume, false_alarm_rate=0.05):
    """Share of plume images above the threshold that lets 5% of the images without a plume through,
    in every draw.

    The threshold is chosen again in every draw, so its uncertainty is part of the interval.
    """
    without_plume, with_plume = np.flatnonzero(~plume), np.flatnonzero(plume)
    from_highest = without_plume[np.argsort(-scores[without_plume], kind="stable")]
    sorted_scores = scores[from_highest]
    found = np.empty(len(weights))
    for start in range(
        0, len(weights), 1000
    ):  # in parts, because the whole matrix needs too much memory
        part = weights[start : start + 1000]
        counted = np.cumsum(part[:, from_highest], 1)
        may_pass = (counted <= false_alarm_rate * counted[:, -1:]).sum(1)
        last = len(sorted_scores) - 1
        threshold = np.where(may_pass <= last, sorted_scores[np.minimum(may_pass, last)], -np.inf)
        above = scores[with_plume][None] > threshold[:, None]
        plume_weights = part[:, with_plume]
        found[start : start + 1000] = (plume_weights * above).sum(1) / np.maximum(
            plume_weights.sum(1), 1
        )
    return found


def _seed_weights(number_of_seeds):
    """The three seeds are drawn too, independently of the spatial groups, so that three runs do not
    count as more than three.
    """
    random = np.random.default_rng(SEED + 1)
    times_drawn = random.multinomial(
        number_of_seeds, np.full(number_of_seeds, 1 / number_of_seeds), size=DRAWS
    )
    return np.vstack([np.ones(number_of_seeds), times_drawn]) / number_of_seeds


def _localized_by_run(textures):
    table = textures.pivot_table(
        index=["site", "spatial_group"],
        columns=["condition", "training", "seed"],
        values="localized",
        aggfunc="first",
    ).astype(float)
    finite(table, "localized detections of the trained networks")
    weights = group_weights(table.index.get_level_values("spatial_group"))
    return {run: weighted_mean(weights, table[run]) for run in table.columns}


def _plumes_found_by_run(real_plumes):
    table = real_plumes.pivot_table(
        index=["archive_image_id", "spatial_group", "plume"],
        columns=["training", "seed"],
        values="score",
        aggfunc="first",
    )
    finite(table, "scores of the trained networks for real images")
    weights = group_weights(table.index.get_level_values("spatial_group"))
    plume = table.index.get_level_values("plume").to_numpy(bool)
    return {run: plumes_found_at(weights, table[run].to_numpy(), plume) for run in table.columns}


def training_hypotheses(textures, real_plumes):
    """H4-H6 (Table S14) and the values of each of the nine runs.

    textures: site, spatial_group, training, seed, condition (incompatible texture, 10 m injection),
    localized at threshold 0.5. real_plumes: archive_image_id, spatial_group, plume, training, seed,
    score.
    """
    seeds = sorted(real_plumes.seed.unique())
    if len(seeds) != 3:
        raise ValueError("the plan has three seeds")
    seed_weights = _seed_weights(len(seeds))
    localized = _localized_by_run(textures)
    texture = {
        (training, seed): means
        for (condition, training, seed), means in localized.items()
        if condition == INCOMPATIBLE_TEXTURE
    }
    injection = {
        (training, seed): means
        for (condition, training, seed), means in localized.items()
        if condition == INJECTION_10M
    }
    found = _plumes_found_by_run(real_plumes)

    def mean_difference(means, first, second):
        return sum(
            seed_weights[:, position] * (means[first, seed] - means[second, seed])
            for position, seed in enumerate(seeds)
        )

    table = decide_hypotheses(
        [
            {
                "hypothesis": (
                    "H4: incompatible texture, 10 m insertion - 20 m-grid insertion > 30 points"
                ),
                "means": mean_difference(texture, INSERTION_10M, INSERTION_20M_GRID),
                "margin": 0.30,
                "expected": "above",
            },
            {
                "hypothesis": (
                    "H5: real plumes found, 20 m-grid insertion - 10 m insertion > -5 points"
                ),
                "means": mean_difference(found, INSERTION_20M_GRID, INSERTION_10M),
                "margin": -0.05,
                "expected": "above",
            },
            {
                "hypothesis": "H6: real plumes found, 20 m-grid insertion - no insertion > 0",
                "means": mean_difference(found, INSERTION_20M_GRID, NO_INSERTION),
                "margin": 0.0,
                "expected": "above",
            },
        ]
    )
    rise = float(mean_difference(injection, INSERTION_10M, NO_INSERTION)[0])
    table["verdict"] = np.where(table.confirmed, "confirmed", "not confirmed")
    if rise <= MIN_RISE_TO_READ_H4:
        table.loc[0, "verdict"] = (
            "undecided: training with 10 m insertion did not raise the localization of such plumes"
        )
    table["rise_after_10m_insertion"] = rise
    for column, training in (
        ("texture_response_10m_insertion", INSERTION_10M),
        ("texture_response_20m_grid_insertion", INSERTION_20M_GRID),
    ):
        response = float(mean_difference(texture, training, NO_INSERTION)[0])
        table[column] = response > MIN_RISE_TO_READ_H4

    runs = [
        {
            "training": training,
            "seed": seed,
            "localized_incompatible_texture": texture[training, seed][0],
            "localized_10m_injection": injection[training, seed][0],
            "real_plumes_found": found[training, seed][0],
        }
        for training in TRAINING_VARIANTS
        for seed in seeds
    ]
    return table, pd.DataFrame(runs)


# Choices made before the training runs


def average_precision(plume, scores):
    """Area under precision against recall, with one step per distinct score."""
    plume, scores = np.asarray(plume, bool), np.asarray(scores, float)
    from_highest = np.argsort(-scores, kind="stable")
    last_of_equal_scores = np.append(np.diff(scores[from_highest]) != 0, True)
    true_alarms = np.cumsum(plume[from_highest])[last_of_equal_scores]
    alarms = np.flatnonzero(last_of_equal_scores) + 1
    recall_steps = np.diff(np.append(0, true_alarms)) / plume.sum()
    return float((recall_steps * true_alarms / alarms).sum())


def choose_learning_rate(average_precision_of_rate):
    """The largest learning rate whose average precision on the validation images is at most 0.01
    below the best.
    """
    best = max(average_precision_of_rate.values())
    return max(
        rate for rate, precision in average_precision_of_rate.items() if precision >= best - 0.01
    )


def number_of_epochs(hours_spent, hours_per_epoch, reserve_hours=3.0, limit_hours=48.0, most=10):
    """Epochs for all nine runs, from the time that remains for the other eight after the first run.
    """
    hours_left = limit_hours - reserve_hours - hours_spent
    return int(min(most, np.floor(hours_left / (8 * hours_per_epoch) + 1e-9)))


# Metered releases


def compare_releases(predicted, observed, rate_kg_h, seed=SEED + 2):
    """Predicted and observed shares in the two registered classes of emission rate, one value per
    overpass.

    Intervals come from resampling overpasses; prediction and observation of one overpass stay
    together.
    """
    predicted, observed, rate_kg_h = (
        np.asarray(values, float) for values in (predicted, observed, rate_kg_h)
    )
    rows = []
    for name, (above, up_to) in RATE_CLASSES_KG_H.items():
        in_class = (rate_kg_h > above) & (rate_kg_h <= up_to)
        number = int(in_class.sum())
        drawn = np.random.default_rng(seed).integers(number, size=(DRAWS, number))
        shares = {"predicted": predicted[in_class], "observed": observed[in_class]}
        difference = shares["predicted"] - shares["observed"]
        summary = summary_row(np.append(difference.mean(), difference[drawn].mean(1)))
        if summary["low"] > 0:
            reading = "too high"
        elif summary["high"] < 0:
            reading = "too low"
        else:
            reading = "no difference established"
        row = {"rate_class": name, "overpasses": number}
        row |= {kind: values.mean() for kind, values in shares.items()}
        row |= {
            "difference": summary["estimate"],
            "low": summary["low"],
            "high": summary["high"],
            "reading": reading,
        }
        for kind, values in shares.items():
            row[f"{kind}_low"], row[f"{kind}_high"] = np.percentile(
                values[drawn].mean(1), [2.5, 97.5]
            )
        rows.append(row)
    return pd.DataFrame(rows)
