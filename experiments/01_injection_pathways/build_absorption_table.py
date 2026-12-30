"""Absorption of B11 and B12 by added methane, computed line by line from HITRAN.

Reads   work/01_injection_pathways: hitran/, standard_atmosphere/, solar_spectrum/,
        spectral_response/; and the lookup table inside the package marss2l
Writes  data/results/01_injection_pathways: absorption_table.npz (used for every inserted plume),
        absorption_after_doubling_methane.csv, absorption_against_package_table.csv
Gives   Figure S2 and the numbers of Section S3
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from insertion_controls.forward.absorption import (
    SATELLITES,
    band_absorption,
    package_absorption,
    rectangular_response,
    spectral_response,
)
from insertion_controls.forward.line_by_line import compute_spectra
from insertion_controls.paths import results, work

RESULTS = results("01_injection_pathways")
SPECTRA = work("01_injection_pathways") / "spectra"

# The first setting is used in the study. The others show how much the choices matter.
SETTINGS = {
    "reference": {},
    "step 0.005 cm-1": {"step": 0.005},
    "wings 10 cm-1": {"wing": 10.0},
    "surface 850 hPa": {"surface_hpa": 850.0},
    "CO2 330 ppm": {"co2_ppm": 330.0},
}
PLACEMENTS = ("low", "column")  # lowest 500 m, whole column

# Grid of absorption_table.npz.
AIR_MASSES = np.round(np.arange(2.0, 5.01, 0.2), 2)
ADDED_COLUMNS = np.r_[0, np.geomspace(0.001, 60, 60)]  # mol/m2

# About one background column, for comparison with Varon et al. (2021), who state the loss of B12
# at a solar zenith angle of 40 degrees and use rectangular bands.
DOUBLING_COLUMN = 0.65  # mol/m2
AIR_MASS_40_DEG = 1 + 1 / np.cos(np.radians(40))
VARON_B12_ABSORPTION = {"S2A": 0.035, "S2B": 0.027}
VARON_BANDS_NM = {
    ("S2A", "B11"): (1568.2, 1659.2),
    ("S2A", "B12"): (2114.9, 2289.9),
    ("S2B", "B11"): (1563.4, 1657.4),
    ("S2B", "B12"): (2093.2, 2278.2),
}


def load_or_compute_spectra(setting, band):
    """The line-by-line sum takes minutes, so its result is kept in work/."""
    path = SPECTRA / f"{band}_{setting.replace(' ', '_')}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **compute_spectra(band, **SETTINGS[setting]))
    return dict(np.load(path))


def all_spectra():
    jobs = [(setting, band) for setting in SETTINGS for band in ("B12", "B11")]
    with ProcessPoolExecutor(5) as pool:
        running = [pool.submit(load_or_compute_spectra, *job) for job in jobs]
        return {job: result.result() for job, result in zip(jobs, running)}


# ---------------------------------------------------------------- doubling of methane
def absorption_after_doubling(spectra):
    """Absorption by 0.65 mol/m2 in every setting, in percent of the band radiance."""
    rows = []
    for (setting, band), band_spectra in spectra.items():
        for satellite in SATELLITES:
            absorbed = doubling_scenarios(band_spectra, satellite, band)
            if setting == "reference":
                absorbed |= reference_scenarios(band_spectra, satellite, band)
            for scenario, share in absorbed.items():
                rows.append({"setting": setting, "band": band, "satellite": satellite,
                             "scenario": scenario, "radiance_loss_percent": 100 * float(share)})
    return pd.DataFrame(rows)


def absorbed_after_doubling(band_spectra, response, **options):
    return band_absorption(
        band_spectra, response, AIR_MASS_40_DEG, DOUBLING_COLUMN, **options)[0]


def doubling_scenarios(band_spectra, satellite, band):
    response = spectral_response(satellite, band)
    return {
        "added to the lowest 500 m": absorbed_after_doubling(band_spectra, response),
        "whole column scaled": absorbed_after_doubling(
            band_spectra, response, placement="column"),
    }


def reference_scenarios(band_spectra, satellite, band):
    """Simplifications and published values, only for the reference setting."""
    response = spectral_response(satellite, band)
    absorbed = {
        "lowest 500 m, no solar weighting": absorbed_after_doubling(
            band_spectra, response, solar_weighting=False),
        "lowest 500 m, methane only": absorbed_after_doubling(
            band_spectra, response, background=False),
        "package table, same mass": package_absorption(
            satellite, band, AIR_MASS_40_DEG, DOUBLING_COLUMN),
    }
    if (satellite, band) in VARON_BANDS_NM:
        rectangle = rectangular_response(*VARON_BANDS_NM[satellite, band])
        absorbed["lowest 500 m, rectangular window"] = absorbed_after_doubling(
            band_spectra, rectangle)
        absorbed["whole column scaled, rectangular window"] = absorbed_after_doubling(
            band_spectra, rectangle, placement="column")
    if band == "B12" and satellite in VARON_B12_ABSORPTION:
        absorbed["Varon et al. 2021, as printed"] = VARON_B12_ABSORPTION[satellite]
    return absorbed


# ---------------------------------------------------------------- table for the forward model
def absorption_table(reference):
    """Absorbed share for every satellite, band and placement: air mass x added column."""
    table = {"amf": AIR_MASSES, "extra": ADDED_COLUMNS}
    for satellite in SATELLITES:
        for band in ("B11", "B12"):
            response = spectral_response(satellite, band)
            for placement in PLACEMENTS:
                table[f"{satellite}_{band}_{placement}"] = np.array([
                    band_absorption(reference[band], response, air_mass, ADDED_COLUMNS, placement)
                    for air_mass in AIR_MASSES])
    return table


def comparison_with_package(reference):
    """Ratio of the package table to this study for columns that occur in plumes."""
    rows = []
    for satellite in SATELLITES:
        for sun_zenith in (20, 40, 60):
            air_mass = 1 + 1 / np.cos(np.radians(sun_zenith))
            for added_column in (0.02, 0.1, 0.3, 1, 3):
                rows.append({"satellite": satellite, "sun_zenith_deg": sun_zenith,
                             "added_methane_mol_m2": added_column}
                            | compare_with_package(reference, satellite, air_mass, added_column))
    return pd.DataFrame(rows)


def compare_with_package(reference, satellite, air_mass, added_column):
    def this_study(band, placement):
        response = spectral_response(satellite, band)
        return band_absorption(reference[band], response, air_mass, added_column, placement)[0]

    b11, b12 = this_study("B11", "low"), this_study("B12", "low")
    package_b11 = float(package_absorption(satellite, "B11", air_mass, added_column))
    package_b12 = float(package_absorption(satellite, "B12", air_mass, added_column))
    return {
        "this_study_b12": b12,
        "this_study_b11": b11,
        "package_b12": package_b12,
        "package_b11": package_b11,
        "package_to_this_study_b12": package_b12 / b12,
        "package_to_this_study_b11": package_b11 / b11,
        "package_to_whole_column_b12": package_b12 / this_study("B12", "column"),
    }


def main():
    spectra = all_spectra()
    reference = {band: spectra["reference", band] for band in ("B11", "B12")}
    absorption_after_doubling(spectra).round(4).to_csv(
        RESULTS / "absorption_after_doubling_methane.csv", index=False)
    np.savez(RESULTS / "absorption_table.npz", **absorption_table(reference))
    comparison_with_package(reference).round(5).to_csv(
        RESULTS / "absorption_against_package_table.csv", index=False)


if __name__ == "__main__":
    main()
