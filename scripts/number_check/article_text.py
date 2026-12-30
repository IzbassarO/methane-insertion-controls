"""Reads the LaTeX files of the article: numbers in the text and cells of the tables.

Display equations, citations, links, file digests and the pages before the abstract (or before
Section S1) are left out. Digits that belong to a name (Sentinel-2, B12, H1, Table S3) and the
numbers of list items are not numbers here.
"""

import re
from typing import NamedTuple

NAMES_WITH_DIGITS = re.compile(
    r"MARS-S2L|CH4Net|Sentinel-2[AB]?|Level-1[BC]|HITRAN2024|TSIS-1|ERA5|SHA-256|MARSS2L\w*|marss2l"
    r"|qh001qt3946|c26b1d7e31a0|\bB\d\d\b|\bH\d(?:[–-]H\d)?"
    r"|\(\d\)(?= [A-Z])|\b(?:Tables?|Figures?|Sections?) S?\d+(?:\.\d+)?[a-d]?(?:[–-]S?\d+)?"
)
NUMBER = re.compile(r"(?:(?<![\w.)\]])-)?(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)*(?:e-?\d+)?")
ENVIRONMENTS_WITHOUT_NUMBERS = ("equation", "align", "tocentry")
# Commands whose argument is not shown in the text.
HIDDEN_ARGUMENT = (
    r"\\(?:cite[tp]?|citenum|citep|citet|ref|eqref|label|url|texttt|includegraphics|begin|end"
    r"|cmidrule|vspace|setcounter|renewcommand|graphicspath|bibliography)\*?(?:\([a-z]*\))?(?:\[[^\]]*\])*\{[^{}]*\}"
)


class TextNumber(NamedTuple):
    printed: str
    context: str


def plain_text(tex):
    """Readable text of a piece of LaTeX; minus signs become "-" and ranges get an en dash."""
    text = re.sub(r"(?<!\\)%.*", "", tex)
    for name in ENVIRONMENTS_WITHOUT_NUMBERS:
        text = re.sub(rf"\\begin\{{{name}\}}.*?\\end\{{{name}\}}", " ", text, flags=re.S)
    text = re.sub(r"\\texttt\{(?:\\_|[^{}])*\}", " ", text)
    text = re.sub(r"\\renewcommand\{\\\w+\}\{[^{}]*\}", " ", text)
    text = re.sub(HIDDEN_ARGUMENT, " ", text)
    text = re.sub(r"\\multicolumn\{\d+\}\{(?:@\{\})?\w\}", " ", text)
    text = re.sub(r"\\makecell\[\w\]", " ", text)
    text = text.replace(r"\tph", " t/h")
    text = re.sub(r"t~h\$\^\{-1\}\$", "t/h", text)
    text = re.sub(r"\\times\s*10\^\{(-?\d+)\}", r"e\1", text)
    text = text.replace("---", "—").replace("--", "–").replace("$-$", "-")
    text = text.replace(r"\times", "×")
    text = re.sub(r"\^\{[^{}]*\}|\^\\?\w+|_\{[^{}]*\}", "", text)
    text = text.replace(r"\\", " ").replace(r"\%", "%").replace("~", " ").replace("$", "")
    text = re.sub(r"\\[A-Za-z]+\*?|\\.|[{}]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def numbers_in(text):
    """Numbers of a plain text in their order, each with the words around it."""
    masked = NAMES_WITH_DIGITS.sub(lambda name: "#" * len(name[0]), text)
    found = []
    for match in NUMBER.finditer(masked):
        start, end = match.span()
        context = f"{text[max(0, start - 60) : start]}[{match[0]}]{text[end : end + 40]}"
        found.append(TextNumber(match[0], context))
    return found


def split_cells(row):
    return [plain_text(cell) for cell in re.split(r"(?<!\\)&", row)]


def table_body(tex):
    """Rows of a table below its first rule; \\makecell keeps its line breaks inside one cell."""
    body = tex[tex.index(r"\midrule") + len(r"\midrule") : tex.index(r"\bottomrule")]
    body = re.sub(r"\\addlinespace|\\midrule", "", body)
    rows = [split_cells(row) for row in re.split(r"\\\\", body)]
    return [row for row in rows if any(row)]


def without_table_body(tex):
    """Caption, column headings and notes of a table."""
    caption = tex[tex.index(r"\caption") : tex.index(r"\begin{tabular}")]
    heading = tex[tex.index(r"\toprule") : tex.index(r"\midrule")]
    return caption + heading + tex[tex.index(r"\end{tabular}") :]


def article_part(document, tex):
    if document == "main.tex":
        return tex[tex.index(r"\begin{abstract}") : tex.index(r"\bibliography{")]
    return tex[tex.index(r"\section{Samples}") : tex.index(r"\bibliography{")]


def read_article_file(document, tex, rebuilt_tables):
    """Return {section: plain text} and {table name: rows of cells}.

    Figure captions are sections of their own. Of a rebuilt table only the caption, the headings
    and the notes go to the text; its body is returned as cells. All other tables are treated as
    text.
    """
    prefix = "" if document == "main.tex" else "S"
    pieces = re.split(
        r"(\\begin\{(?:table|figure)\}.*?\\end\{(?:table|figure)\}|\\(?:sub)?section\*?\{[^{}]*\})",
        article_part(document, tex),
        flags=re.S,
    )
    texts, cells = {}, {}
    counters = {"section": 0, "subsection": 0, "table": 0, "figure": 0}
    section = "Abstract"
    for piece in pieces:
        heading = re.fullmatch(r"\\((?:sub)?section)\*?\{([^{}]*)\}", piece)
        block = re.match(r"\\begin\{(table|figure)\}", piece)
        if heading:
            counters[heading[1]] += 1
            if heading[1] == "section":
                counters["subsection"] = 0
            section = heading[2].replace("~", " ")
            if prefix:
                parts = [counters["section"]] + [counters["subsection"]] * (
                    heading[1] == "subsection"
                )
                section = f"S{'.'.join(map(str, parts))} {section}"
            texts.setdefault(section, "")
        elif block:
            counters[block[1]] += 1
            name = f"{block[1].capitalize()} {prefix}{counters[block[1]]}"
            if name in rebuilt_tables:
                cells[name] = table_body(piece)
                piece = without_table_body(piece)
            texts[name] = plain_text(
                re.sub(r"\\begin\{tabular\}.*\n|\\begin\{(table|figure)\}(\[\w+\])?", "", piece)
            )
        else:
            texts[section] = (texts.get(section, "") + " " + plain_text(piece)).strip()
    return texts, cells
