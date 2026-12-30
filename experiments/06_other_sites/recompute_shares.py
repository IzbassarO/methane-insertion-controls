"""Checks the shares and differences at the 302 other sites against the public table of decisions.

Reads decisions.csv.gz, shares.csv and differences.csv in data/results/06_other_sites/. Writes
nothing; it stops if a number differs. Supports Table S16 and Figure 5b.

Only the rows for all 302 sites can be checked. The public table does not say which sites are
cataloged places and does not hold the spatial groups, so that places of the Carbon Mapper catalog
cannot be located. Shares by type of place, all intervals, the p values of H1-H3 and the median
scores cannot be recomputed from it.
"""

import pandas as pd

from insertion_controls.paths import results

FOLDER = results("06_other_sites")
ROUNDING = 5.1e-7  # the stored tables have six decimals


def rows_for_all_sites(name):
    table = pd.read_csv(FOLDER / name)
    return table[table.places == "all"]


def check_shares(decisions):
    stored = rows_for_all_sites("shares.csv")
    for row in stored.itertuples():
        of_row = (decisions.network == row.network) & (decisions.condition == row.condition)
        values = decisions[of_row][row.measure]
        same_counts = len(values) == row.images and values.sum() == row.count
        if not same_counts or abs(values.mean() - row.estimate) > ROUNDING:
            raise ValueError(f"other share: {row.measure}, {row.network}, {row.condition}")
    return len(stored)


def check_differences(decisions):
    localized = decisions.pivot(index="site", columns=["network", "condition"], values="localized")
    stored = rows_for_all_sites("differences.csv")
    for row in stored.itertuples():
        first, second = row.difference.split(" - ")
        change = localized[row.network, first] - localized[row.network, second]
        if abs(change.mean() - row.estimate) > ROUNDING:
            raise ValueError(f"other difference: {row.network}, {row.difference}")
    return len(stored)


def main():
    decisions = pd.read_csv(FOLDER / "decisions.csv.gz")
    print(check_shares(decisions), "shares and their counts agree with the stored table")
    print(check_differences(decisions), "differences agree with the stored table")
    print("Not checked: intervals, p values, median scores and shares by type of place.")


if __name__ == "__main__":
    main()
