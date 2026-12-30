"""Compares the cells of the printed tables with the tables rebuilt from the stored results."""

import re
from itertools import zip_longest
from typing import NamedTuple

from number_check.article_text import numbers_in
from number_check.stored_values import compare
from tables.layout import Cell, cell_text

# Footnote marks are typeset as superscripts in the article and are lost when its text is read.
FOOTNOTE_MARK = re.compile(r" \([ab]\)$")


class TableNumber(NamedTuple):
    table: str
    row: str
    column: str
    printed: str
    rebuilt: str
    stored: float | None
    outcome: str


def stored_behind(rebuilt_numbers, cell):
    """Stored value of every number in a rebuilt cell; None for numbers of labels and settings."""
    remaining = list(cell.stored) if isinstance(cell, Cell) else []
    stored = []
    for text in rebuilt_numbers:
        fitting = remaining and compare(text, remaining[0]) != "mismatch"
        stored.append(remaining.pop(0) if fitting else None)
    return stored


def compare_cell(printed, cell):
    """List of (printed number, rebuilt number, stored value, outcome) for one cell."""
    printed_numbers = [found.printed for found in numbers_in(printed)]
    rebuilt_numbers = [found.printed for found in numbers_in(cell_text(cell))]
    stored_values = stored_behind(rebuilt_numbers, cell)
    compared = []
    for in_article, rebuilt, stored in zip_longest(printed_numbers, rebuilt_numbers, stored_values):
        if in_article is None or rebuilt is None:
            outcome = "mismatch"
        elif stored is None:
            outcome = "same label" if in_article == rebuilt else "mismatch"
        else:
            outcome = compare(in_article, stored)
        compared.append((in_article or "missing", rebuilt or "missing", stored, outcome))
    return compared


def words_differ(printed, rebuilt):
    """True if the words of a cell differ. An empty cell held only a citation, which is not read."""
    without_mark = FOOTNOTE_MARK.sub("", rebuilt)
    number = r"-?\d[\d.,]*"
    return bool(printed) and re.sub(number, "", printed) != re.sub(number, "", without_mark)


def compare_table(name, printed_rows, header, rebuilt_rows):
    """Return the compared numbers of one table and the cells whose words differ."""
    numbers, wording = [], []
    for printed_row, rebuilt_row in zip_longest(printed_rows, rebuilt_rows, fillvalue=[]):
        label = cell_text(rebuilt_row[0]) if rebuilt_row else "row missing in the rebuilt table"
        cells = zip_longest(header, printed_row, rebuilt_row, fillvalue="")
        for column, printed, rebuilt in cells:
            for result in compare_cell(printed, rebuilt):
                numbers.append(TableNumber(name, label, column, *result))
            if words_differ(printed, cell_text(rebuilt)):
                wording.append((name, printed, cell_text(rebuilt)))
    return numbers, wording


def compare_all_tables(printed_tables, builders):
    numbers, wording = [], []
    for name, build in builders.items():
        header, rows = build()
        found_numbers, found_wording = compare_table(
            name, printed_tables.get(name, []), header, rows
        )
        numbers += found_numbers
        wording += found_wording
    return numbers, wording
