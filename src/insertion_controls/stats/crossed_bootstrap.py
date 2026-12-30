"""Bootstrap over two crossed factors, spatial groups of sites and wind regimes (Section S7.1).

The same plume fields are used at many sites and the same sites in many wind regimes. Both factors
are therefore drawn with replacement, independently of each other and always as a whole. The unit of
analysis is a site in one wind regime; all units have equal weight. With only a few regimes the
percentile interval is too narrow, so an interval from the t distribution is computed as well and
the wider limit is reported on each side.
"""
import numpy as np
import pandas as pd
from scipy import stats

from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.stats.spatial_groups import registered_group_numbers

SEED = 270104
DRAWS = 20_000
SHARE_SEED = 9
SHARE_DRAWS = 4000

SITE_COLUMNS = ["site", "spatial_group", "satellite", "country", "new_to_network",
                "median_b12_reflectance", "surface_texture"]


def load_sites():
    """The 374 sites. Spatial groups get the numbers with which the random draws were made."""
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv")
    sites["spatial_group"] = registered_group_numbers(sites["spatial_group"]).to_numpy()
    return sites


def load_scores():
    """Scores and decisions of the injection experiment, one row per image, with site properties."""
    scores = pd.read_csv(results("01_injection_pathways") / "scores.csv.gz")
    return scores.merge(load_sites()[SITE_COLUMNS], on="site")


def site_by_regime(scores, pathway, measure):
    """Table sites x wind regimes for one pathway. Several images of one cell are averaged."""
    chosen = scores[scores["pathway"] == pathway]
    return chosen.pivot_table(
        index="site", columns="wind_regime", values=measure, aggfunc="mean"
    )


def groups_of_sites(scores, sites):
    """Spatial group of each site, in the order of `sites`."""
    one_row_per_site = scores.drop_duplicates("site").set_index("site")
    return one_row_per_site["spatial_group"].reindex(sites)


def bootstrap_means(cells, groups, seed=SEED, draws=DRAWS, resample_regimes=True):
    """Means of several tables sites x regimes for the same random draws.

    cells: list of arrays of equal shape; NaN marks an image that was left out.
    Returns one array per table. Entry 0 is the estimate, the others are the bootstrap means.
    """
    random = np.random.default_rng(seed)
    site_count, regime_count = cells[0].shape
    names, group_of_site = np.unique(np.asarray(groups), return_inverse=True)

    equal_chance = np.full(len(names), 1 / len(names))
    times_drawn = random.multinomial(len(names), equal_chance, size=draws)
    site_weights = times_drawn[:, group_of_site].astype(float)
    if resample_regimes and regime_count > 1:
        equal_chance = np.full(regime_count, 1 / regime_count)
        regime_weights = random.multinomial(regime_count, equal_chance, size=draws).astype(float)
    else:
        regime_weights = np.ones((draws, regime_count))
    site_weights = np.vstack([np.ones(site_count), site_weights])
    regime_weights = np.vstack([np.ones(regime_count), regime_weights])

    means = []
    for table in cells:
        present = np.isfinite(table)
        values = np.where(present, table, 0)
        weighted_sum = ((site_weights @ values) * regime_weights).sum(1)
        weight = ((site_weights @ present.astype(float)) * regime_weights).sum(1)
        undefined = np.full(draws + 1, np.nan)
        means.append(np.divide(weighted_sum, weight, out=undefined, where=weight > 0))
    return means


def interval(means, regimes, limit=0.0):
    """Estimate, 95% interval and one-sided p value for "mean > limit".

    means: one array from bootstrap_means. regimes: number of wind regimes that were resampled.
    """
    estimate = means[0]
    resampled = means[1:][np.isfinite(means[1:])]
    percentile_low, percentile_high = np.percentile(resampled, [2.5, 97.5])
    p_value = ((resampled <= limit).sum() + 1) / (len(resampled) + 1)
    if regimes == 1:
        return {
            "estimate": estimate,
            "low": percentile_low,
            "high": percentile_high,
            "wind_regimes": regimes,
            "p_one_sided": p_value,
        }

    standard_error = resampled.std() * np.sqrt(regimes / (regimes - 1))
    half_width = stats.t.ppf(0.975, regimes - 1) * standard_error
    if standard_error > 0:
        t_value = (estimate - limit) / standard_error
        p_value = max(p_value, stats.t.sf(t_value, regimes - 1))
    return {
        "estimate": estimate,
        "low": min(percentile_low, estimate - half_width),
        "high": max(percentile_high, estimate + half_width),
        "wind_regimes": regimes,
        "percentile_low": percentile_low,
        "percentile_high": percentile_high,
        "p_one_sided": p_value,
    }


def paired_difference(scores, first, second, measure, limit=0.0):
    """Difference between two pathways in the same sites and wind regimes, with its interval."""
    first_table, second_table = site_by_regime(scores, first, measure).align(
        site_by_regime(scores, second, measure), join="inner"
    )
    groups = groups_of_sites(scores, first_table.index)
    difference = (first_table - second_table).to_numpy()
    means = bootstrap_means([difference], groups)[0]
    present = np.isfinite(difference)
    return {
        "contrast": f"{first} - {second}",
        "measure": measure,
        "first": np.nanmean(np.where(present, first_table, np.nan)),
        "second": np.nanmean(np.where(present, second_table, np.nan)),
        "sites": len(difference),
        "groups": groups.nunique(),
        "site_regime_pairs": int(present.sum()),
        **interval(means, difference.shape[1], limit),
    }


def share_with_interval(cells, groups, seed=SHARE_SEED, draws=SHARE_DRAWS):
    """Mean of one table sites x regimes with its 95% interval: the shares shown in the figures.

    Same rule as above. The article's intervals of single shares were drawn with this separate
    generator, which draws the numbers of groups and regimes instead of their weights.
    """
    random = np.random.default_rng(seed)
    values = cells.to_numpy(float)
    groups = np.asarray(groups)
    present = np.isfinite(values)
    names = np.unique(groups)
    sums = np.array(
        [np.where(present[groups == name], values[groups == name], 0).sum(0) for name in names]
    )
    counts = np.array([present[groups == name].sum(0) for name in names])

    group_count, regime_count = sums.shape
    drawn_groups = random.integers(0, group_count, (draws, group_count))
    drawn_regimes = random.integers(0, regime_count, (draws, regime_count))
    resampled = np.empty(draws)
    for number, (rows, columns) in enumerate(zip(drawn_groups, drawn_regimes)):
        resampled[number] = sums[rows][:, columns].sum() / counts[rows][:, columns].sum()

    estimate = np.nanmean(values)
    low, high = np.percentile(resampled, [2.5, 97.5])
    if regime_count > 1:
        standard_error = resampled.std() * np.sqrt(regime_count / (regime_count - 1))
        half_width = stats.t.ppf(0.975, regime_count - 1) * standard_error
        low = min(low, estimate - half_width)
        high = max(high, estimate + half_width)
    return {"estimate": estimate, "low": low, "high": high}
