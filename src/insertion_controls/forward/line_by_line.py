"""Line-by-line absorption cross sections and the clean atmosphere (Section S3).

Cross sections come from the HITRAN line lists with Voigt profiles, air and self broadening and
pressure shift. The atmosphere is the U.S. Standard Atmosphere with H2O, CO2, N2O and CH4.
Downloaded files are expected in work/01_injection_pathways: hitran/ (line lists and partition
sums), standard_atmosphere/ and solar_spectrum/.
"""
from typing import NamedTuple

import numpy as np
from scipy.special import wofz

from insertion_controls.paths import work

DOWNLOADS = work("01_injection_pathways")
HITRAN = DOWNLOADS / "hitran"
STANDARD_ATMOSPHERE = DOWNLOADS / "standard_atmosphere"
SOLAR_SPECTRUM = DOWNLOADS / "solar_spectrum"

SECOND_RADIATION_CONSTANT = 1.4387769  # cm K
BOLTZMANN = 1.380649e-23  # J/K
ATOMIC_MASS_KG = 1.66053907e-27
LIGHT_SPEED = 2.99792458e8  # m/s
AVOGADRO = 6.02214076e23
REFERENCE_TEMPERATURE = 296.0  # K, of the HITRAN intensities
REFERENCE_PRESSURE = 101325.0  # Pa

STEP = 0.0025  # cm-1
WING = 25.0  # cm-1, a line is cut at this distance from its centre
LINE_CORE = 1.0  # cm-1, the Voigt profile is computed within this distance
WING_STEP = 0.05  # cm-1
WEAKEST_LINE = 1e-29  # cm-1 / (molecule cm-2)

SPECTRAL_RANGE = {
    "B11": {"wavenumber": (5870.0, 6540.0), "solar_file": "tsis1_hsrs_p025nm_1500_1720.csv"},
    "B12": {"wavenumber": (4260.0, 4870.0), "solar_file": "tsis1_hsrs_p025nm_2050_2350.csv"},
}
MOLAR_MASS = {"CH4": 16.04, "H2O": 18.015, "CO2": 43.99, "N2O": 44.01}  # g/mol

# Global number of each isotopologue in HITRAN, which names its file of partition sums.
ISOTOPOLOGUE_NUMBERS = {
    "CH4": {1: 32, 2: 33, 3: 34},
    "H2O": {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 129},
    "CO2": {1: 7, 2: 8, 3: 9, 4: 10, 5: 11, 6: 12, 7: 13, 8: 14, 9: 121, 0: 15},
    "N2O": {1: 21, 2: 22, 3: 23, 4: 24, 5: 25},
}


class Line(NamedTuple):
    """One absorption line of HITRAN."""
    molecule: int
    isotopologue: int
    position: float  # cm-1
    intensity: float  # cm-1 / (molecule cm-2) at 296 K
    air_width: float  # cm-1/atm
    self_width: float  # cm-1/atm
    lower_energy: float  # cm-1
    temperature_exponent: float
    pressure_shift: float  # cm-1/atm


# ---------------------------------------------------------------- lines
def read_lines(gas, lowest, highest, weakest=0.0):
    """Lines of one gas between two wavenumbers, as {quantity: array}, sorted by position."""
    lines = set()
    for path in sorted(HITRAN.glob(f"{gas}_*.par")):
        with open(path) as records:
            for record in records:
                line = _parse_record(record)
                if lowest <= line.position <= highest and line.intensity >= weakest:
                    lines.add(line)
    assert lines, f"no lines of {gas} between {lowest} and {highest}"
    table = np.array(sorted(lines, key=lambda line: line.position))
    return dict(zip(Line._fields, table.T))


def _parse_record(record):
    """Fixed columns of the HITRAN format with 160 characters."""
    return Line(
        molecule=int(record[:2]),
        isotopologue=int(record[2], 36),
        position=float(record[3:15]),
        intensity=float(record[15:25]),
        air_width=float(record[35:40]),
        self_width=float(record[40:45]),
        lower_energy=float(record[45:55]),
        temperature_exponent=float(record[55:59]),
        pressure_shift=float(record[59:67]),
    )


def _partition_ratio(gas, isotopologue, temperature):
    """Partition sum at 296 K divided by that at `temperature`."""
    numbers = ISOTOPOLOGUE_NUMBERS[gas]
    path = HITRAN / f"q{numbers.get(isotopologue, 0)}.txt"
    if not path.exists():
        # Rare isotopologue without a file: the ratio of the main isotopologue is used.
        path = HITRAN / f"q{numbers[1]}.txt"
    temperatures, sums = np.loadtxt(path).T
    at_reference = np.interp(REFERENCE_TEMPERATURE, temperatures, sums)
    return at_reference / np.interp(temperature, temperatures, sums)


def _intensity_at(lines, gas, temperature):
    partition_ratio = np.ones(len(lines["position"]))
    for isotopologue in np.unique(lines["isotopologue"]):
        same = lines["isotopologue"] == isotopologue
        partition_ratio[same] = _partition_ratio(gas, int(isotopologue), temperature)
    energy, position = lines["lower_energy"], lines["position"]
    boltzmann_factor = np.exp(-SECOND_RADIATION_CONSTANT * energy
                              * (1 / temperature - 1 / REFERENCE_TEMPERATURE))
    emission = 1 - np.exp(-SECOND_RADIATION_CONSTANT * position / temperature)
    emission_at_reference = 1 - np.exp(
        -SECOND_RADIATION_CONSTANT * position / REFERENCE_TEMPERATURE)
    return (lines["intensity"] * partition_ratio * boltzmann_factor
            * emission / emission_at_reference)


def cross_section(lines, gas, wavenumber, pressure, temperature, mixing_ratio, wing=WING):
    """Absorption cross section in cm2 per molecule on a uniform wavenumber grid.

    The core of each line is a Voigt profile on that grid. Its wings are computed as a Lorentz
    profile on a coarser grid, to save time.
    """
    intensity = _intensity_at(lines, gas, temperature)
    width_per_atm = (lines["air_width"] * (1 - mixing_ratio)
                     + lines["self_width"] * mixing_ratio)
    cooling = (REFERENCE_TEMPERATURE / temperature) ** lines["temperature_exponent"]
    lorentz_width = cooling * width_per_atm * pressure / REFERENCE_PRESSURE
    centre = lines["position"] + lines["pressure_shift"] * pressure / REFERENCE_PRESSURE
    molecule_kg = MOLAR_MASS[gas] * ATOMIC_MASS_KG
    doppler_width = (lines["position"] * np.sqrt(BOLTZMANN * temperature / molecule_kg)
                     / LIGHT_SPEED)

    total = np.zeros(len(wavenumber))
    wing_wavenumber = np.arange(wavenumber[0], wavenumber[-1] + WING_STEP, WING_STEP)
    wing_total = np.zeros(len(wing_wavenumber))
    for line in zip(centre, intensity, lorentz_width, doppler_width):
        _add_core(total, wavenumber, *line)
        _add_wings(wing_total, wing_wavenumber, *line[:3], wing)
    return total + np.interp(wavenumber, wing_wavenumber, wing_total)


def _add_core(total, wavenumber, centre, intensity, lorentz_width, doppler_width):
    start, stop = np.searchsorted(wavenumber, (centre - LINE_CORE, centre + LINE_CORE))
    if stop > start:
        distance = wavenumber[start:stop] - centre
        argument = (distance + 1j * lorentz_width) / (doppler_width * np.sqrt(2))
        total[start:stop] += (intensity * wofz(argument).real
                              / (doppler_width * np.sqrt(2 * np.pi)))


def _add_wings(total, wavenumber, centre, intensity, lorentz_width, wing):
    left = (centre - wing, centre - LINE_CORE)
    right = (centre + LINE_CORE, centre + wing)
    for side in (left, right):
        start, stop = np.searchsorted(wavenumber, side)
        if stop > start:
            distance = wavenumber[start:stop] - centre
            total[start:stop] += (intensity * lorentz_width / np.pi
                                  / (distance ** 2 + lorentz_width * lorentz_width))


# ---------------------------------------------------------------- atmosphere
def standard_atmosphere(methane_column=0.65, co2_ppm=410.0, top_km=70.0, surface_hpa=None):
    """Layers of the U.S. Standard Atmosphere, from the surface up.

    Each layer has pressure (Pa), temperature (K) and the moles per m2 of air and of each gas.
    Methane is scaled to a total of `methane_column` mol/m2. surface_hpa removes the air below the
    level with that pressure, as at an elevated site.
    """
    profile = np.loadtxt(STANDARD_ATMOSPHERE / "afglus.dat")[::-1]
    altitude, pressure_hpa = profile[:, 0], profile[:, 1]
    edges = np.r_[np.arange(0, 5.01, 0.5), np.arange(6, 25.1, 1), np.arange(27.5, 50.1, 2.5),
                  np.arange(55, top_km + 0.1, 5)]
    if surface_hpa:
        surface_km = np.interp(-surface_hpa, -pressure_hpa, altitude)
        edges = np.r_[surface_km, edges[edges > surface_km + 0.25]]

    trace_gases = {
        gas: np.loadtxt(STANDARD_ATMOSPHERE / f"afglus_{gas.lower()}_vmr.dat")[::-1]
        for gas in ("CH4", "N2O")}
    layers = [_mean_layer(profile, trace_gases, bottom, top, co2_ppm)
              for bottom, top in zip(edges[:-1], edges[1:])]
    scale = methane_column / sum(layer["CH4"] for layer in layers)
    for layer in layers:
        layer["CH4"] *= scale
    return layers


def _mean_layer(profile, trace_gases, bottom_km, top_km, co2_ppm):
    """Means over one layer, weighted with the density of the air."""
    altitude = profile[:, 0]
    levels = np.linspace(bottom_km, top_km, 21)

    def interpolate_logarithm(values):
        return np.exp(np.interp(levels, altitude, np.log(values)))

    pressure = interpolate_logarithm(profile[:, 1]) * 100
    temperature = np.interp(levels, altitude, profile[:, 2])
    air_density = interpolate_logarithm(profile[:, 3])  # molecules per cm3
    mixing_ratios = {
        "H2O": interpolate_logarithm(profile[:, 6]) / air_density,
        "CO2": np.full(21, co2_ppm * 1e-6),
    }
    for gas, values in trace_gases.items():
        mixing_ratios[gas] = np.interp(levels, values[:, 0], values[:, 1])

    weight = air_density / air_density.sum()
    air = air_density.mean() * 1e6 * (top_km - bottom_km) * 1000 / AVOGADRO  # mol/m2
    layer = {"pressure": (weight * pressure).sum(),
             "temperature": (weight * temperature).sum(),
             "air": air}
    for gas, mixing_ratio in mixing_ratios.items():
        layer[gas] = air * (weight * mixing_ratio).sum()
    return layer


# ---------------------------------------------------------------- spectra of one band
def compute_spectra(band, step=STEP, wing=WING, **atmosphere):
    """Everything that does not depend on the plume, on the wavenumber grid of one band.

    grid (cm-1), nm: wavenumber and wavelength.
    tau: vertical optical depth of the clean atmosphere.
    low, column: methane cross section (cm2) of the lowest layer (500 m), and its mean over the
    whole column weighted with methane.
    sun: solar irradiance per wavenumber, up to a constant factor.
    """
    lowest, highest = SPECTRAL_RANGE[band]["wavenumber"]
    wavenumber = np.arange(lowest, highest, step)
    layers = standard_atmosphere(**atmosphere)
    lines = {gas: read_lines(gas, lowest - wing, highest + wing, WEAKEST_LINE)
             for gas in MOLAR_MASS}
    methane_total = sum(layer["CH4"] for layer in layers)

    optical_depth = np.zeros(len(wavenumber))
    methane_mean = np.zeros(len(wavenumber))
    methane_lowest = None
    for layer in layers:
        for gas in MOLAR_MASS:
            section = cross_section(lines[gas], gas, wavenumber, layer["pressure"],
                                    layer["temperature"], layer[gas] / layer["air"], wing)
            optical_depth += section * layer[gas] * AVOGADRO / 1e4
            if gas == "CH4":
                methane_mean += section * layer[gas] / methane_total
                if methane_lowest is None:
                    methane_lowest = section

    solar = np.loadtxt(SOLAR_SPECTRUM / SPECTRAL_RANGE[band]["solar_file"],
                       delimiter=",", skiprows=1)
    wavelength = 1e7 / wavenumber
    # The spectrum is given per nm; the factor wavelength^2 converts it to per cm-1.
    sun = np.interp(wavelength, solar[:, 0], solar[:, 1]) * wavelength ** 2
    return {"grid": wavenumber, "nm": wavelength, "tau": optical_depth,
            "low": methane_lowest, "column": methane_mean, "sun": sun}
