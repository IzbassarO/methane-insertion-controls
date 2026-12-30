"""Figure S2: absorption by added methane.

Reads the absorption table of this study (absorption_table.npz) and its comparison with the lookup
table distributed with the detector, both in data/results/01_injection_pathways. Writes
work/figures/Figure_S2.pdf and data/source_data/Figure_S2a.csv and Figure_S2b.csv.
"""
import numpy as np
import pandas as pd

import style
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, NAVY, select

FOLDER = results("01_injection_pathways")
AIR_MASS_FACTOR = 2.2
SATELLITES = {
    "S2A": {"color": NAVY, "line": "-", "marker": "o"},
    "S2B": {"color": BLUE, "line": "--", "marker": "s"},
}
BAND_LINE_WIDTHS = {"B12": 1.5, "B11": 0.8}
SOLAR_ZENITH_ANGLES = (20, 60)


def draw_losses(axes, table):
    """Panel a: loss of radiance against the added column."""
    nearest = int(np.abs(table["amf"] - AIR_MASS_FACTOR).argmin())
    added = table["extra"]
    curves = []
    for satellite, look in SATELLITES.items():
        for band, line_width in BAND_LINE_WIDTHS.items():
            loss = 100 * table[f"{satellite}_{band}_low"][nearest]
            axes.plot(added, loss, ls=look["line"], color=look["color"], lw=line_width,
                      label=f"{satellite}, {band}")
            curves.append(pd.DataFrame({
                "satellite": satellite, "band": band,
                "air_mass_factor": table["amf"][nearest], "added_methane_mol_m2": added,
                "reduction_of_radiance_percent": loss}))
    axes.set(xlabel="Added CH$_4$ (mol m$^{-2}$)", ylabel="Reduction of band radiance (%)",
             xlim=(0, 4), ylim=(0, 20), xticks=range(5), yticks=range(0, 21, 5))
    axes.legend(loc="upper left", handlelength=2.2)
    style.save_source_data(pd.concat(curves).round(5), "S2a")


def draw_ratios(axes, comparison):
    """Panel b: published lookup table divided by the values of this study, B12."""
    for satellite, look in SATELLITES.items():
        for angle in SOLAR_ZENITH_ANGLES:
            rows = select(comparison, satellite=satellite, sun_zenith_deg=angle)
            face = "white" if angle == 20 else look["color"]
            axes.plot(rows.added_methane_mol_m2, rows.package_to_this_study_b12, "-",
                      color=look["color"], marker=look["marker"], mfc=face, lw=0.9, ms=4.5,
                      label=f"{satellite}, {angle}°")
    axes.axhline(1, color=GREY, lw=0.7, ls=style.DASHED)
    axes.set(xscale="log", xlabel="Added CH$_4$ (mol m$^{-2}$)",
             ylabel="Published table / this calculation, B12", ylim=(0.9, 1.06))
    axes.legend(loc="lower center", ncols=2, columnspacing=1, title="Satellite, solar zenith angle",
                title_fontsize=8)
    drawn = comparison[comparison.satellite.isin(list(SATELLITES))
                       & comparison.sun_zenith_deg.isin(SOLAR_ZENITH_ANGLES)]
    columns = ["satellite", "sun_zenith_deg", "added_methane_mol_m2", "package_to_this_study_b12"]
    names = {"sun_zenith_deg": "solar_zenith_angle_deg",
             "package_to_this_study_b12": "published_table_to_this_study_b12"}
    style.save_source_data(drawn[columns].rename(columns=names), "S2b")


def main():
    figure = style.plt.figure(figsize=(FULL_WIDTH, 2.75))
    losses = figure.add_axes((0.08, 0.19, 0.38, 0.68))
    ratios = figure.add_axes((0.6, 0.19, 0.38, 0.68))
    draw_losses(losses, np.load(FOLDER / "absorption_table.npz"))
    draw_ratios(ratios, pd.read_csv(FOLDER / "absorption_against_package_table.csv"))
    style.light_grid(losses, "y")
    style.light_grid(ratios, "y")
    style.panel_letter(losses, "a", -32, 5)
    style.panel_letter(ratios, "b", -38, 5)
    style.save_figure(figure, "S2")


if __name__ == "__main__":
    main()
