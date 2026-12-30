"""Calculations behind numbers of the text that are not a single cell of a stored table.

Every function takes the selected rows (one table for each part of the filter) and the column
names of a row of numbers_in_text.csv, and returns one number.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

RESAMPLES = 20_000


def values(parts, columns):
    """All values of the named columns in all selected rows."""
    return np.concatenate([part[column].to_numpy() for part in parts for column in columns])


def single_value(parts, columns):
    found = values(parts, columns)
    if len(found) != 1:
        raise ValueError(f"expected one value, found {len(found)}")
    return found[0]


def count(parts, columns):
    """Number of selected rows."""
    return sum(len(part) for part in parts)


def distinct(parts, columns):
    return len(set(values(parts, columns)))


def shared(parts, columns):
    """Number of values that occur in both parts; the parts may name their column differently."""
    first, second = parts
    return len(set(first[columns[0]]) & set(second[columns[-1]]))


def total(parts, columns):
    return values(parts, columns).sum()


def smallest(parts, columns):
    return values(parts, columns).min()


def largest(parts, columns):
    return values(parts, columns).max()


def largest_absolute(parts, columns):
    return np.abs(values(parts, columns)).max()


def average(parts, columns):
    return values(parts, columns).mean()


def average_loss(parts, columns):
    """What is missing to one, on average."""
    return 1 - average(parts, columns)


def median(parts, columns):
    return np.median(values(parts, columns))


def percentile_5(parts, columns):
    return np.quantile(values(parts, columns), 0.05)


def percentile_95(parts, columns):
    return np.quantile(values(parts, columns), 0.95)


def difference(parts, columns):
    """Average of the first part minus average of the second."""
    first, second = parts
    return average([first], columns) - average([second], columns)


def ratio(parts, columns):
    """Sum of the first column divided by the sum of the second, or the same column in two parts."""
    return total(parts[:1], columns[:1]) / total(parts[-1:], columns[-1:])


def largest_deviation_from_one(parts, columns):
    return np.abs(values(parts, columns) - 1).max()


def largest_group(parts, columns):
    """Number of rows that share the most frequent value."""
    return pd.Series(values(parts, columns)).value_counts().iloc[0]


def groups_of_largest_size(parts, columns):
    """Number of different values that occur as often as the most frequent one."""
    sizes = pd.Series(values(parts, columns)).value_counts()
    return (sizes == sizes.max()).sum()


def smallest_group_average(parts, columns):
    """Smallest average of the first column over the groups given by the other columns."""
    return parts[0].groupby(columns[1:])[columns[0]].mean().min()


def largest_group_loss(parts, columns):
    return 1 - smallest_group_average(parts, columns)


def rank_correlation(parts, columns):
    first, second = columns
    return spearmanr(parts[0][first], parts[0][second]).statistic


def rank_correlation_limits(parts, columns):
    """95% interval of the rank correlation from resampling the rows."""
    first, second = (parts[0][column].to_numpy() for column in columns)
    random = np.random.default_rng(0)
    draws = random.integers(0, len(first), (RESAMPLES, len(first)))
    correlations = [
        np.corrcoef(rankdata(first[draw]), rankdata(second[draw]))[0, 1] for draw in draws
    ]
    return np.nanquantile(correlations, [0.025, 0.975])


def rank_correlation_low(parts, columns):
    return rank_correlation_limits(parts, columns)[0]


def rank_correlation_high(parts, columns):
    return rank_correlation_limits(parts, columns)[1]


def images_needed(parts, columns):
    """Clear images without an alert that exclude a source with 95% confidence.

    The share is the chance that one image finds the source.
    """
    share = single_value(parts, columns)
    return np.ceil(np.log(0.05) / np.log(1 - share))


def upper_limit_without_events(parts, columns):
    """Exact upper limit (97.5%) of a share when none of n cases shows the event."""
    return 1 - 0.025 ** (1 / single_value(parts, columns))


def first_day_of_month(parts, columns):
    return int(min(values(parts, columns))[-2:])


def last_day_of_month(parts, columns):
    return int(max(values(parts, columns))[-2:])


FORMULAS = {
    function.__name__: function
    for function in (
        single_value,
        count,
        distinct,
        shared,
        total,
        smallest,
        largest,
        largest_absolute,
        average,
        average_loss,
        median,
        percentile_5,
        percentile_95,
        difference,
        ratio,
        largest_deviation_from_one,
        largest_group,
        groups_of_largest_size,
        smallest_group_average,
        largest_group_loss,
        rank_correlation,
        rank_correlation_low,
        rank_correlation_high,
        images_needed,
        upper_limit_without_events,
        first_day_of_month,
        last_day_of_month,
    )
}
