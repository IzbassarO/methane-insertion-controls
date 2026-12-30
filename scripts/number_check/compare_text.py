"""Compares the numbers in prose, captions, table headings and notes with numbers_in_text.csv."""

from difflib import SequenceMatcher
from itertools import groupby
from typing import NamedTuple

from number_check.article_text import numbers_in
from number_check.stored_values import compare, stored_value


class CheckedNumber(NamedTuple):
    document: str
    section: str
    printed: str
    kind: str
    outcome: str
    stored: float | None
    source: str


def source_of(row):
    """Table, filter and column of a stored value, or the note of a number without one."""
    if not row["table"]:
        return row["note"]
    filters = f" ({row['filter']})" if row["filter"] else ""
    formula = f", {row['formula']}" if row["formula"] else ""
    column = f", {row['column']}" if row["column"] else ""
    return f"{row['table']}{filters}{column}{formula}"


def check_row(row, printed):
    """Compare the number that the article prints at the place of a listed row."""
    stored = stored_value(row) if row["table"] else None
    if stored is not None:
        outcome = compare(printed, stored)
    else:
        outcome = "not compared" if printed == row["printed"] else "changed in the article"
    return CheckedNumber(
        row["document"], row["section"], printed, row["kind"], outcome, stored, source_of(row)
    )


def without_row(document, section, number):
    return CheckedNumber(document, section, number.printed, "", "no row", None, number.context)


def missing_in_article(row):
    return CheckedNumber(
        row["document"],
        row["section"],
        row["printed"],
        row["kind"],
        "not in the article",
        None,
        source_of(row),
    )


def compare_section(document, section, text, rows):
    """Lay the listed numbers over the numbers of the section; both are in the order of the text."""
    found = numbers_in(text)
    listed = [row["printed"] for row in rows]
    matcher = SequenceMatcher(None, listed, [number.printed for number in found], autojunk=False)
    checked = []
    for _, row_start, row_end, start, end in matcher.get_opcodes():
        # Numbers that were changed in the article stand opposite each other, so they are compared
        # with the stored value of the old row.
        pairs = min(row_end - row_start, end - start)
        for row, number in zip(rows[row_start:row_end], found[start:end]):
            checked.append(check_row(row, number.printed))
        checked += [missing_in_article(row) for row in rows[row_start + pairs : row_end]]
        checked += [without_row(document, section, number) for number in found[start + pairs : end]]
    return checked


def compare_all_sections(texts, rows):
    """`texts` is {(document, section): plain text}; `rows` are the rows of numbers_in_text.csv."""
    listed = {
        place: list(group)
        for place, group in groupby(rows, key=lambda row: (row["document"], row["section"]))
    }
    checked = []
    for place in list(texts) + [place for place in listed if place not in texts]:
        checked += compare_section(*place, texts.get(place, ""), listed.get(place, []))
    return checked
