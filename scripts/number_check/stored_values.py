"""Finds the stored value for a row of numbers_in_text.csv and compares it with the article."""

import re
from functools import cache

import pandas as pd

from insertion_controls.paths import REPO
from number_check.formulas import FORMULAS

CONDITION = re.compile(r"\s*([^=<>!~]+?)\s*(>=|<=|!=|=|<|>|~)\s*(.*?)\s*")


@cache
def read_table(path):
    if path.endswith(".jsonl"):
        return pd.read_json(REPO / path, lines=True)
    return pd.read_csv(REPO / path, low_memory=False)


def matches(column, sign, wanted):
    """Rows that fulfil one condition; "~" means that the text contains the given words."""
    if sign == "~":
        return column.astype(str).str.contains(wanted, regex=False)
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        wanted = float(wanted)
    else:
        column = column.astype(str)
    comparisons = {
        "=": column.eq,
        "!=": column.ne,
        "<": column.lt,
        ">": column.gt,
        "<=": column.le,
        ">=": column.ge,
    }
    return comparisons[sign](wanted)


def selected_rows(table, conditions):
    """Rows that fulfil all conditions of a text like "measure=localized; rate_kg_h>=1000"."""
    for text in filter(None, (part.strip() for part in conditions.split(";"))):
        column, sign, wanted = CONDITION.fullmatch(text).groups()
        table = table[matches(table[column], sign, wanted)]
    return table


def stored_value(row):
    """Stored number in the unit of the text.

    " | " separates the two parts that some formulas need.
    """
    tables, filters = row["table"].split(" | "), row["filter"].split(" | ")
    tables = tables * (len(filters) if len(tables) == 1 else 1)
    parts = [
        selected_rows(read_table(path), conditions)
        for path, conditions in zip(tables, filters, strict=True)
    ]
    if any(part.empty for part in parts) and row["formula"] != "count":
        raise ValueError("no row of the table fits the filter")
    columns = [column.strip() for column in row["column"].split(",")]
    formula = FORMULAS[row["formula"] or "single_value"]
    return float(formula(parts, columns)) * float(row["scale"] or 1)


def number_of_decimals(printed):
    return len(printed.split(".")[1]) if "." in printed else 0


def compare(printed, stored):
    """Return "matched", "mismatch" or "rounding tie" (stored exactly halfway)."""
    value = float(printed.replace(",", ""))
    if "e" in printed:
        return "matched" if abs(value - stored) < 1e-6 * abs(value) else "mismatch"
    half_step = 0.5 * 10 ** -number_of_decimals(printed)
    distance = abs(value - stored)
    if abs(distance - half_step) < 1e-7:
        return "rounding tie"
    return "matched" if distance < half_step else "mismatch"
