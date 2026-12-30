"""Shared look of the figures: sizes, fonts, colors, and a few drawing functions.

All figures use Arial at 8 points and four main colors. Symbols also differ in shape or filling, so
that they can be told apart without color. Every figure is saved to work/figures, and the numbers it
shows to data/source_data.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from insertion_controls.paths import SOURCE_DATA, WORK

FIGURES = WORK / "figures"

NAVY = "#183552"
BLUE = "#2369AD"
ORANGE = "#C45620"
GREY = "#65758B"
LIGHT = "#D5DBE2"
SEQUENTIAL = LinearSegmentedColormap.from_list("sequential", ["#FFFFFF", "#BFD5E8", BLUE, NAVY])
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", [NAVY, "#7FA3C7", "#FFFFFF", "#F0C4AB", "#DB7A48"])

FULL_WIDTH = 7.0  # inches
DASHED = (0, (4, 3))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.2,
    "hatch.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "legend.borderaxespad": 0,
    # Type 42 keeps the text in the PDF as text; journals do not accept Type 3 fonts.
    "pdf.fonttype": 42,
    # Matplotlib also reads this PostScript setting when it divides the fonts of a PDF into parts.
    "ps.fonttype": 42,
})


def save_figure(figure, number):
    """Save a figure under its printed number; without dates, equal figures give equal files."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"Figure_{number}.pdf",
                   metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def save_source_data(table, panel):
    """Save the numbers of one panel, for example "3a"."""
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    table.to_csv(SOURCE_DATA / f"Figure_{panel}.csv", index=False)


def in_percent(table, names):
    """Columns of `table` that hold shares, renamed and converted to percent for the source data.

    names: old column name -> new column name.
    """
    return (100 * table[list(names)]).round(4).rename(columns=names)


def interval_in_percent(table, name="localized", unit="percent"):
    """Estimate and both ends of its 95% interval; unit is "percent" or "percentage_points"."""
    return in_percent(table, {
        "estimate": f"{name}_{unit}", "low": f"low_{unit}", "high": f"high_{unit}"})


def panel_letter(axes, letter, right=0, up=0):
    """Write "(a)" at a distance in points from the upper left corner of the axes."""
    axes.annotate(
        f"({letter})", (0, 1), (right, up), xycoords="axes fraction", textcoords="offset points",
        fontweight="bold", fontsize=9, va="bottom", ha="left", annotation_clip=False)


def light_grid(axes, direction):
    """Pale grid lines behind the data; direction is "x" or "y"."""
    axes.grid(axis=direction, color=LIGHT, lw=0.5, zorder=0)
    axes.set_axisbelow(True)


def point_with_interval(axes, height, row, color, marker="o", filled=True, size=5, line_width=1.4,
                        limits=(-float("inf"), float("inf")), clip_marker=True):
    """Draw a share or a difference as a symbol on a horizontal bar, in percent.

    row: estimate, low and high as fractions of one.
    limits: percentages at which the bar is cut; an interval of a share can pass 0 or 100%.
    clip_marker: False lets a symbol at 0 or 100% extend over the edge of the axes.
    """
    low = max(100 * row["low"], limits[0])
    high = min(100 * row["high"], limits[1])
    axes.plot([low, high], [height, height], color=color, lw=line_width, solid_capstyle="butt",
              zorder=2)
    axes.plot([100 * row["estimate"]], [height], marker, color=color,
              mfc=color if filled else "white", mec=color, mew=1, ms=size, zorder=3,
              clip_on=clip_marker)


def write_beside(axes, height, text, distance=1.03, **options):
    """Write a value to the right of the axes at the height of its row."""
    axes.text(distance, height, text, transform=axes.get_yaxis_transform(), va="center", **options)


def write_group_name(axes, height, text, distance=-0.02, **options):
    """Write the heading of a group of rows among the labels on the left."""
    axes.text(distance, height, text, transform=axes.get_yaxis_transform(), ha="right",
              va="center", **options)


def label_rows(axes, labels):
    """Name the rows from top to bottom; None leaves a row without a label."""
    top = len(labels) - 1
    named = [(top - position, label) for position, label in enumerate(labels) if label is not None]
    axes.set(yticks=[height for height, _ in named], yticklabels=[label for _, label in named],
             ylim=(-0.6, top + 0.6))
    axes.tick_params(axis="y", length=0)


def color_bar(figure, image, box, label, ticks, vertical=False, distance=1):
    """Color bar in its own axes; box is left, bottom, width, height as fractions of the figure."""
    bar = figure.colorbar(image, cax=figure.add_axes(box), ticks=ticks,
                          orientation="vertical" if vertical else "horizontal")
    bar.outline.set_linewidth(0.5)
    bar.set_label(label, labelpad=distance)


def symbol(marker, color, size, **options):
    """Symbol for a legend."""
    return plt.Line2D([], [], marker=marker, color=color, ms=size, **options)


def select(table, **wanted):
    """Rows of a table in which every named column has the wanted value."""
    for column, value in wanted.items():
        table = table[table[column] == value]
    return table


def select_one(table, **wanted):
    """The single row that has all wanted values."""
    rows = select(table, **wanted)
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows instead of one for {wanted}")
    return rows.iloc[0]
