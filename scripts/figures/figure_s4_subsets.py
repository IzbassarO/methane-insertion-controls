"""Figure S4: 10 m minus sensor-consistent injection in subsets and under other assumptions.

Reads data/results/01_injection_pathways/differences.csv. Writes work/figures/Figure_S4.pdf and
data/source_data/Figure_S4.csv.
"""
import pandas as pd

import style
from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.paths import results
from style import GREY, NAVY, ORANGE, select, select_one


def read_rows():
    """Rows from top to bottom; None leaves a gap between groups."""
    table = pd.read_csv(results("01_injection_pathways") / "differences.csv")
    table = select(table, contrast=f"{INJECTION_10M} - {SENSOR_CONSISTENT}", measure="localized")

    def all_sites(experiment, rate=1500):
        return select_one(table, experiment=experiment, rate_kg_h=rate, subset_type="all")

    def subset(name):
        return select_one(table, experiment="main", rate_kg_h=1500, subset_type="subset",
                          subset=name)

    five_regimes = select_one(table, experiment="main", rate_kg_h=1500, subset_type="five regimes")
    return [
        ("Primary analysis, 10 wind regimes", all_sites("main")),
        None,
        ("Without the largest 50 km group", subset("without the largest 50 km group")),
        ("Largest group only (Permian Basin)", subset("largest 50 km group")),
        ("New to the network", subset("not seen in network training")),
        ("Known to the network or close", subset("seen or next to seen")),
        ("Sites never analyzed before", subset("32 further sites")),
        ("Sentinel-2A", subset("Sentinel-2A")),
        ("Sentinel-2B", subset("Sentinel-2B")),
        ("Bright surface", subset("bright surface")),
        ("Dark surface", subset("dark surface")),
        ("Smooth surface", subset("smooth surface")),
        ("Textured surface", subset("mottled surface")),
        None,
        # The other absorption assumptions were run with five wind regimes.
        ("Five regimes, reference", five_regimes),
        # A weaker or stronger absorption acts like a lower or higher rate than 1.5 t/h.
        ("Absorption × 0.8", all_sites("absorption x0.8", rate=1200)),
        ("Absorption × 1.2", all_sites("absorption x1.2", rate=1800)),
        ("Whole-column absorption", all_sites("absorption, whole column")),
    ]


def draw(axes, rows):
    top = len(rows) - 1
    for position, row in enumerate(rows):
        if row is None:
            continue
        height = top - position
        _, values = row
        style.point_with_interval(axes, height, values, ORANGE if position == 0 else NAVY)
        text = (f"{100 * values.estimate:.1f} [{100 * values.low:.1f}, {100 * values.high:.1f}], "
                f"n = {values.sites}")
        style.write_beside(axes, height, text, 1.04)
    axes.axvline(10, color=GREY, lw=0.8, ls=style.DASHED)
    axes.set(xlim=(0, 85), xlabel="10 m injection − sensor-consistent\n(percentage points)")
    style.label_rows(axes, [row and row[0] for row in rows])
    style.light_grid(axes, "x")


def save_table(rows):
    rows = [row for row in rows if row is not None]
    values = pd.DataFrame([values for _, values in rows]).reset_index(drop=True)
    source = pd.DataFrame({"subset_or_assumption": [label for label, _ in rows],
                           "sites": values.sites,
                           "pairs_of_site_and_regime": values.site_regime_pairs})
    shares = style.in_percent(values, {"first": "localized_10m_injection_percent",
                                       "second": "localized_sensor_consistent_percent"})
    interval = style.interval_in_percent(values, "difference", "percentage_points")
    style.save_source_data(source.join(shares).join(interval), "S4")


def main():
    rows = read_rows()
    figure = style.plt.figure(figsize=(6.2, 4.4))
    draw(figure.add_axes((0.36, 0.115, 0.36, 0.87)), rows)
    save_table(rows)
    style.save_figure(figure, "S4")


if __name__ == "__main__":
    main()
