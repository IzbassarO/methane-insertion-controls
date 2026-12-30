"""Cells and files shared by all tables: rounding, intervals, section headings and the CSV format.

A builder returns the column names and the rows of one table in the printed order. A cell with a
result keeps the stored values (in printed units) next to the rounded text, so that
check_numbers.py can show both.
"""

import csv
from typing import NamedTuple

import pandas as pd

from insertion_controls.names import (
    CH4NET_WITH_SIMULATION,
    CH4NET_WITHOUT_SIMULATION,
    MARS_S2L_WITHOUT_SIMULATION,
    PUBLISHED_NETWORK,
)
from insertion_controls.paths import results

NETWORK_COLUMNS = {
    PUBLISHED_NETWORK: "MARS-S2L, with",
    MARS_S2L_WITHOUT_SIMULATION: "MARS-S2L, without",
    CH4NET_WITH_SIMULATION: "CH4Net, with",
    CH4NET_WITHOUT_SIMULATION: "CH4Net, without",
}


class Cell(NamedTuple):
    text: str
    stored: tuple = ()


def read_results(experiment, table):
    return pd.read_csv(results(experiment) / f"{table}.csv")


def rounded(value, decimals=1):
    """Text of a number. Resampling can return a zero as -2e-6, which would be printed as -0.0."""
    if abs(value) < 1e-5:
        value = 0.0
    return f"{value:.{decimals}f}"


def number(value, decimals=1):
    return Cell(rounded(value, decimals), (float(value),))


def count(value):
    return Cell(str(int(value)), (float(value),))


def percent(share, decimals=1):
    return number(100 * share, decimals)


def percent_interval(low, high):
    low, high = 100 * low, 100 * high
    return Cell(f"[{rounded(low)}, {rounded(high)}]", (low, high))


def percent_with_interval(estimate, low, high):
    share, limits = percent(estimate), percent_interval(low, high)
    return Cell(f"{share.text} {limits.text}", share.stored + limits.stored)


def estimate_with_interval(row):
    return percent_with_interval(row["estimate"], row["low"], row["high"])


def section(title, columns):
    """Heading inside a table: the title in the first column, the other columns empty."""
    return [title] + [""] * (columns - 1)


def cell_text(cell):
    return cell.text if isinstance(cell, Cell) else cell


def write_table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            writer.writerow([cell_text(cell) for cell in row])
