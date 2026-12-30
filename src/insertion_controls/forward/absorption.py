"""Absorption of a Sentinel-2 band by added methane, from spectra to the band (Section S3).

band_absorption() is one minus the transmittance tau(q) of the equation in Section S3.
package_absorption() gives the same quantity from the lookup table of the package marss2l, with
which it is compared in Figure S2.
"""
import json
import warnings
from importlib.resources import files

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from insertion_controls.forward.line_by_line import AVOGADRO, DOWNLOADS

SATELLITES = ("S2A", "S2B", "S2C")
SPECTRAL_RESPONSE_FILE = (
    DOWNLOADS / "spectral_response/sentinel-2-spectral-response-functions-v5.xlsx")

# The package counts 1 ppb of methane as 1e-9 of the air in a layer of 8000 m with 22.4 L per mol.
PACKAGE_MOL_M2_PER_PPB = 8000 / 0.0224 * 1e-9
PACKAGE_BACKGROUND_PPB = 1800


def spectral_response(satellite, band):
    """Wavelength in nm and spectral response of a band, published by ESA (version 5.0)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # openpyxl complains about the style of this file
        table = pd.read_excel(SPECTRAL_RESPONSE_FILE,
                              sheet_name=f"Spectral Responses ({satellite})")
    wavelength = table.iloc[:, 0].to_numpy(float)
    return wavelength, table[f"{satellite}_SR_AV_{band}"].to_numpy(float)


def rectangular_response(shortest_nm, longest_nm):
    """Response of an ideal band between two wavelengths."""
    wavelength = np.arange(shortest_nm - 1, longest_nm + 1.001, 0.1)
    inside = (wavelength >= shortest_nm) & (wavelength <= longest_nm)
    return wavelength, inside.astype(float)


def band_absorption(spectra, response, air_mass, added_columns, placement="low",
                    solar_weighting=True, background=True):
    """Absorbed share of the band radiance for each added column in mol/m2.

    spectra: from line_by_line.compute_spectra(). air_mass: sec(sun zenith) + sec(view zenith).
    placement: "low" for methane in the lowest 500 m, "column" for the whole atmosphere.
    The surface is uniform and scattering is not modelled.
    """
    weight = np.interp(spectra["nm"], *response, left=0, right=0)
    in_band = weight > 0
    # Without solar weighting the spectrum is flat per nm, which is wavelength^2 per cm-1.
    sun = spectra["sun"][in_band] if solar_weighting else spectra["nm"][in_band] ** 2
    clean_air = np.exp(-spectra["tau"][in_band] * air_mass) if background else 1
    weight = weight[in_band] * sun * clean_air
    optical_depth_per_mol = spectra[placement][in_band] * AVOGADRO / 1e4 * air_mass

    absorbed = []
    for column in np.atleast_1d(added_columns):
        transmitted = (weight * np.exp(-optical_depth_per_mol * column)).sum()
        absorbed.append(1 - transmitted / weight.sum())
    return np.array(absorbed)


def package_absorption(satellite, band, air_mass, added_column):
    """Absorbed share for an added column in mol/m2, from the lookup table of marss2l."""
    path = files("marss2l") / "mars_sentinel2/integrated_transmittances.json"
    table = json.loads(path.read_text())

    def at_air_mass(values):
        return CubicSpline(table["amf_arr"], np.array(values), axis=0)(air_mass)

    methane_ppb = at_air_mass(table["mr_ch4_arr"])
    transmittance = CubicSpline(
        methane_ppb, at_air_mass(table[satellite][f"transmittance_{band.lower()}"]))
    with_plume = PACKAGE_BACKGROUND_PPB + np.asarray(added_column) / PACKAGE_MOL_M2_PER_PPB
    return 1 - transmittance(with_plume) / transmittance(PACKAGE_BACKGROUND_PPB)
