"""Writes the result of the comparison as a Markdown page."""

from collections import Counter

NOT_READ = """Not read: citations, links, file digests, display equations, title page and authors,
numbers written as words, digits in names (Sentinel-2, B12, H1), column headings of the rebuilt
tables as cells (their numbers are checked as text), and numbers drawn inside the figures."""

RULE = """A stored value matches if it differs from the printed number by less than half a unit of
the last printed digit. If it lies exactly between two printed values, it is a rounding tie."""

RANDOM_LIMITS = """The limits of the rank correlations in the text are drawn again with a fixed
random seed. All other intervals are read from the stored tables."""


def shown(value):
    """Four decimals; small values, such as p values, with four significant digits."""
    if value is None:
        return ""
    return f"{value:.4f}" if abs(value) >= 0.01 else f"{value:.4g}"


def markdown_table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    cells = [[str(cell).replace("|", "\\|") for cell in line] for line in lines]
    return "\n".join(f"| {' | '.join(line)} |" for line in cells) + "\n"


def place_of(number):
    document = "Article" if number.document == "main.tex" else "SI"
    return f"{document}, {number.section}"


def summary(table_numbers, text_numbers):
    in_tables = Counter(number.outcome for number in table_numbers)
    in_text = Counter(number.outcome for number in text_numbers)
    kinds = Counter(number.kind for number in text_numbers if number.outcome == "not compared")
    rows = [
        ["compared with a stored value: equal", in_tables["matched"], in_text["matched"]],
        [
            "compared with a stored value: rounding tie",
            in_tables["rounding tie"],
            in_text["rounding tie"],
        ],
        ["compared with a stored value: mismatch", in_tables["mismatch"], in_text["mismatch"]],
        ["number in a row label or fixed text: equal", in_tables["same label"], "-"],
        ["setting, listed with a note", "-", kinds["setting"]],
        ["cited value, listed with its source", "-", kinds["cited value"]],
        ["cannot be checked from the repository", "-", kinds["not in repository"]],
        ["changed in the article since the list was made", "-", in_text["changed in the article"]],
        ["in the article but not in the list", "-", in_text["no row"]],
        ["in the list but no longer in the article", "-", in_text["not in the article"]],
        ["all", len(table_numbers), len(text_numbers)],
    ]
    return markdown_table(["", "cells of tables", "text, captions, notes"], rows)


def table_mismatches(table_numbers):
    rows = [
        [n.table, n.row, n.column, n.printed, n.rebuilt, shown(n.stored), n.outcome]
        for n in table_numbers
        if n.outcome in ("mismatch", "rounding tie")
    ]
    header = ["table", "row", "column", "printed", "rebuilt", "stored value", "outcome"]
    return markdown_table(header, rows) if rows else "None.\n"


def text_mismatches(text_numbers):
    rows = [
        [place_of(n), n.printed, shown(n.stored), n.outcome, n.source]
        for n in text_numbers
        if n.outcome not in ("matched", "not compared", "no row")
    ]
    header = ["place", "printed", "stored value", "outcome", "source"]
    return markdown_table(header, rows) if rows else "None.\n"


def numbers_without_row(text_numbers):
    # The words around the number are printed on the screen only: this page must not repeat
    # sentences of the article.
    rows = [[place_of(n), n.printed] for n in text_numbers if n.outcome == "no row"]
    return markdown_table(["place", "printed"], rows) if rows else "None.\n"


def cannot_be_checked(text_numbers):
    rows = [
        [place_of(n), n.printed, n.source] for n in text_numbers if n.kind == "not in repository"
    ]
    return markdown_table(["place", "printed", "reason"], rows)


def counts_by_place(places, outcomes, compared):
    """One row per place: numbers compared with a stored value, and how many of them are equal."""
    all_numbers = Counter(places)
    in_comparison = Counter(p for p, o in zip(places, outcomes) if o in compared)
    equal = Counter(p for p, o in zip(places, outcomes) if o == "matched")
    return [[p, all_numbers[p], in_comparison[p], equal[p]] for p in all_numbers]


def matched_by_place(table_numbers, text_numbers):
    compared = ("matched", "rounding tie", "mismatch")
    header = ["numbers", "compared with a stored value", "equal"]
    tables = counts_by_place(
        [n.table for n in table_numbers], [n.outcome for n in table_numbers], compared
    )
    texts = counts_by_place(
        [place_of(n) for n in text_numbers], [n.outcome for n in text_numbers], compared
    )
    return (
        markdown_table(["table (cells)", *header], tables)
        + "\n"
        + markdown_table(["section, caption or note", *header], texts)
    )


def write_report(path, table_numbers, wording, text_numbers):
    differing = [[table, printed, rebuilt] for table, printed, rebuilt in wording]
    header = ["table", "printed", "rebuilt"]
    parts = [
        "# Numbers of the article compared with the stored results\n",
        "Written by `scripts/check_numbers.py`. Do not edit by hand.\n",
        f"{RULE}\n",
        "## Summary\n",
        summary(table_numbers, text_numbers),
        "## Mismatches and rounding ties in tables\n",
        table_mismatches(table_numbers),
        "## Mismatches, rounding ties and changes in the text\n",
        text_mismatches(text_numbers),
        "## Numbers of the text without a row in numbers_in_text.csv\n",
        numbers_without_row(text_numbers),
        "## Table cells whose words differ\n",
        markdown_table(header, differing) if differing else "None.\n",
        "## Numbers that cannot be checked from the repository\n",
        cannot_be_checked(text_numbers),
        "## Compared numbers by table and section\n",
        matched_by_place(table_numbers, text_numbers),
        "## Limits of this check\n",
        f"{NOT_READ}\n",
        RANDOM_LIMITS,
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
