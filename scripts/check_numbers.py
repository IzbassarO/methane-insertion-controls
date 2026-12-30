"""Compare the numbers printed in the article with the stored results.

Reads main.tex and supporting_information.tex from a folder that you name (the article is not part
of this repository), the tables rebuilt by make_tables.py, and scripts/numbers_in_text.csv, which
gives the source of every number in the prose, the captions and the notes. Covers all tables and
captions. Writes docs/NUMBERS_REPORT.md.

Run: python scripts/check_numbers.py --article FOLDER
"""

import argparse
import csv
from pathlib import Path

from insertion_controls.paths import REPO
from make_tables import TABLES
from number_check.article_text import read_article_file
from number_check.compare_tables import compare_all_tables
from number_check.compare_text import compare_all_sections
from number_check.report import write_report

DOCUMENTS = ("main.tex", "supporting_information.tex")
NUMBERS_IN_TEXT = REPO / "scripts" / "numbers_in_text.csv"
REPORT = REPO / "docs" / "NUMBERS_REPORT.md"


def read_article(folder):
    """Text of all sections and cells of all rebuilt tables, from both files of the article."""
    texts, printed_tables = {}, {}
    for document in DOCUMENTS:
        tex = (folder / document).read_text(encoding="utf-8")
        sections, cells = read_article_file(document, tex, TABLES)
        texts.update({(document, name): text for name, text in sections.items()})
        printed_tables.update(cells)
    return texts, printed_tables


def print_problems(table_numbers, text_numbers):
    for number in table_numbers:
        if number.outcome in ("mismatch", "rounding tie"):
            print(
                f"{number.outcome}: {number.table}, {number.row}: printed {number.printed}, "
                f"stored {number.stored}"
            )
    for number in text_numbers:
        if number.outcome not in ("matched", "not compared"):
            print(
                f"{number.outcome}: {number.section}: {number.printed}, "
                f"stored {number.stored}; {number.source}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--article",
        type=Path,
        required=True,
        metavar="FOLDER",
        help="folder with main.tex and supporting_information.tex",
    )
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    options = parser.parse_args()

    texts, printed_tables = read_article(options.article)
    with open(NUMBERS_IN_TEXT, newline="", encoding="utf-8") as file:
        listed = list(csv.DictReader(file))
    table_numbers, wording = compare_all_tables(printed_tables, TABLES)
    text_numbers = compare_all_sections(texts, listed)
    write_report(options.report, table_numbers, wording, text_numbers)
    print_problems(table_numbers, text_numbers)
    print(
        f"{len(table_numbers)} numbers in tables, {len(text_numbers)} in the text; "
        f"see {options.report}"
    )


if __name__ == "__main__":
    main()
