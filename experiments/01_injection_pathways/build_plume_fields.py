"""Selects the simulated plumes of the injection experiment and puts them into one format.

All fields become columns of methane in mol/m2 at a rate of 1 kg/h, on 5 m cells, with the wind
towards increasing columns. None of them is blurred to the size of a satellite pixel.
Reads   work/plume_fields: methanet/, microhh/, wrf_les/ (downloads)
Writes  data/image_lists/plume_fields.csv, work/01_injection_pathways/plume_fields.npz
Gives   Table S3
"""
import io
import zipfile

import h5py
import numpy as np
import pandas as pd
from rasterio.io import MemoryFile
from scipy.ndimage import map_coordinates
from scipy.special import erf

from insertion_controls.forward.instrument import METHANE_KG_PER_MOL
from insertion_controls.forward.plume_fields import FIELD_ARRAYS, FIELD_TABLE
from insertion_controls.paths import WORK

SIMULATIONS = WORK / "plume_fields"
METHANET_FILE = SIMULATIONS / "methanet/LES_original_MethaNet.h5"
MICROHH_FOLDER = SIMULATIONS / "microhh"
WRF_ARCHIVE = SIMULATIONS / "wrf_les/methaneset-bank-les.tacozip"
WRF_TABLE = SIMULATIONS / "wrf_les/level0.parquet"

SEED = 270101
CELL_M = 5.0
TAPER_CELLS = 20  # 100 m
MAIN_RATE_KG_H = 1500

METHANET_REGIMES = 10
METHANET_SCENES = 700  # per regime
METHANET_FIELDS_PER_REGIME = 12
METHANET_RATE_KG_H = 20.3

MICROHH_TIMES_PER_RELEASE = 6
MICROHH_SPIN_UP_S = 75 * 60  # the release starts this long after the start of the simulation
MICROHH_TAPER_CELLS = 10
MICROHH_RADIUS_M = 350  # used to find the direction and speed of the plume

WRF_CUBES_PER_WIND = 3
WRF_RATE_KG_H = 3000
AIR_MOL_M2 = 3.6055e5  # air column with which the data set converts ppb to moles


# ---------------------------------------------------------------- shared steps
def taper(shape, cells, edges):
    """Factor that fades to 0 at the given edges, so that no plume ends in a straight line."""
    row_factor, column_factor = np.ones(shape[0]), np.ones(shape[1])
    rise = 0.5 - 0.5 * np.cos(np.pi * (np.arange(cells) + 0.5) / cells)
    if "top" in edges:
        row_factor[:cells] = rise
    if "bottom" in edges:
        row_factor[-cells:] = rise[::-1]
    if "right" in edges:
        column_factor[-cells:] = rise[::-1]
    if "left" in edges:
        column_factor[:cells] = rise
    return row_factor[:, None] * column_factor


def transport_speed(column, source_col, nearest_m=100, farthest_m=500):
    """Wind speed in m/s that carries 1 kg/h through the mean cross-section of the plume."""
    first = int(source_col + nearest_m / CELL_M)
    last = int(source_col + farthest_m / CELL_M)
    kg_per_m = column[:, first:last].sum(0).mean() * CELL_M * METHANE_KG_PER_MOL
    return 1 / 3600 / kg_per_m


def least_similar(patterns, count, random):
    """Indices of `count` patterns that resemble each other little, and their largest correlation.

    Starts from a random pattern. Each further one has the lowest maximum correlation with those
    already chosen.
    """
    normalised = patterns - patterns.mean(0)
    normalised /= np.sqrt((normalised * normalised).sum(1))[:, None]
    chosen = [int(random.integers(len(normalised)))]
    highest_correlation = normalised @ normalised[chosen[0]]
    while len(chosen) < count:
        chosen.append(int(highest_correlation.argmin()))
        with_newest = normalised @ normalised[chosen[-1]]
        highest_correlation = np.maximum(highest_correlation, with_newest)
        highest_correlation[chosen] = 9  # above any correlation, so that none is chosen twice
    correlations = normalised[chosen] @ normalised[chosen].T
    different = ~np.eye(count, dtype=bool)
    return chosen, float(correlations[different].max())


# ---------------------------------------------------------------- MethaNet
def methanet_fields():
    """Large-eddy simulations with 5 m cells: 12 scenes from each of ten wind regimes.

    The file labels axes 2 and 3 of `images` the wrong way round: downwind is axis 3. The mean
    plume of a regime departs from this axis by up to 10.5 degrees and is not turned back.
    """
    random = np.random.default_rng(SEED)
    with h5py.File(METHANET_FILE) as file:
        for index in range(METHANET_REGIMES):
            yield from methanet_regime(file["images"][index], index + 1, random)


def methanet_regime(kg_m2, regime, random):
    # The speed is that of the mean plume, because a single scene is too noisy.
    mean_column = kg_m2.mean(0) / METHANE_KG_PER_MOL / METHANET_RATE_KG_H
    speed = transport_speed(mean_column, source_col=146)

    # Scenes are compared near the plume, as means over 50 m x 50 m.
    near_plume = kg_m2[:, 50:250, 146:286]
    blocks = near_plume.reshape(METHANET_SCENES, 20, 10, 14, 10).mean((2, 4))
    patterns = blocks.reshape(METHANET_SCENES, -1)
    scenes, correlation = least_similar(patterns, METHANET_FIELDS_PER_REGIME, random)

    for scene in scenes:
        column = kg_m2[scene] / METHANE_KG_PER_MOL / METHANET_RATE_KG_H
        information = {
            "plume_source": "MethaNet LES",
            "wind_regime": f"L{regime:02d}",
            "source_item": scene,
            "forcing": regime,
            "transport_speed_m_s": speed,
            "source_row": 156.5,
            "source_col": 146.5,
            "largest_correlation_with_other_field": correlation,
        }
        yield information, column * taper(column.shape, TAPER_CELLS, ("top", "bottom", "right"))


# ---------------------------------------------------------------- MicroHH
def microhh_fields():
    """Simulations of four real releases with 1 m cells, averaged to 5 m, at six times each."""
    for path in sorted(MICROHH_FOLDER.glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            yield from microhh_release(archive, path.stem)


def read_member(archive, ending):
    """One file from the folder with vertical columns."""
    name = next(name for name in archive.namelist() if "_vcd/" in name and name.endswith(ending))
    return io.BytesIO(archive.read(name))


def microhh_release(archive, name):
    """`name` is like release_20240918_133000_290kgh."""
    sources = h5py.File(read_member(archive, "sources_compressed.nc"))
    simulation = h5py.File(read_member(archive, "ch4_path.xy_compressed.nc"))
    release = pd.read_csv(read_member(archive, "case_info_compressed.csv"))
    rate_kg_h = float(name.split("_")[-1].removesuffix("kgh"))
    source_y_m, source_x_m = float(sources["source_y0"][0]), float(sources["source_x0"][0])
    time_s = simulation["time"][:]

    for index in microhh_times(time_s, release):
        column = microhh_column(simulation["ch4_path"][index], rate_kg_h)
        source = (len(column) - source_y_m / CELL_M, source_x_m / CELL_M)
        rotation_deg, speed = direction_and_speed(column, source)
        information = {
            # The field is not resampled here. Its direction is kept as an angle, and the field is
            # turned when the plume is placed in an image.
            "rotation_deg": rotation_deg,
            "plume_source": "MicroHH",
            "wind_regime": name[8:21],
            "source_item": int(time_s[index]),
            "forcing": np.nan,
            "transport_speed_m_s": speed,
            "source_row": source[0],
            "source_col": source[1],
        }
        every_edge = ("top", "bottom", "right", "left")
        yield information, column * taper(column.shape, MICROHH_TAPER_CELLS, every_edge)


def microhh_times(time_s, release):
    """Six evenly spaced times, from 10 min after the start of the release to its end."""
    start = pd.to_datetime(release["Release Start (UTC)"][0])
    end = pd.to_datetime(release["Release End (UTC)"][0])
    first = MICROHH_SPIN_UP_S + 600
    last = MICROHH_SPIN_UP_S + (end - start).total_seconds()
    during = np.flatnonzero((time_s >= first) & (time_s <= last))
    evenly = np.linspace(during[0], during[-1], MICROHH_TIMES_PER_RELEASE)
    return np.unique(evenly.round().astype(int))


def microhh_column(kg_m2, rate_kg_h):
    """1 m cells averaged to 5 m. In the file y grows northward; here row 0 is the north."""
    cells = np.nan_to_num(kg_m2.astype(float))[:1020, :1020]
    averaged = cells.reshape(204, 5, 204, 5).mean((1, 3)).clip(0)
    return (averaged / METHANE_KG_PER_MOL / rate_kg_h)[::-1]


def direction_and_speed(column, source):
    """Angle of the plume in degrees, towards row 0, and its transport speed in m/s."""
    rows, columns = np.mgrid[:204, :204] + 0.5
    southward, eastward = rows - source[0], columns - source[1]
    distance_m = np.hypot(southward, eastward) * CELL_M
    ring = (distance_m > 30) & (distance_m < MICROHH_RADIUS_M)
    north_moment = -(southward * column)[ring].sum()
    east_moment = (eastward * column)[ring].sum()
    rotation_deg = np.degrees(np.arctan2(north_moment, east_moment))
    # At 1 kg/h, the mass within the radius equals the time in hours that methane stays there.
    within_radius = column[distance_m < MICROHH_RADIUS_M].sum()
    mass_kg = within_radius * 25 * METHANE_KG_PER_MOL
    return rotation_deg, MICROHH_RADIUS_M / 3600 / mass_kg


# ---------------------------------------------------------------- WRF-LES
def wrf_fields():
    """Large-eddy simulations with 20 m cells: three plumes for each of eleven wind speeds."""
    random = np.random.default_rng(SEED + 1)
    table = pd.read_parquet(WRF_TABLE)
    point_sources = table[(table["methane:sim_type"] == "multi") & table["criteria:passes"]]
    with zipfile.ZipFile(WRF_ARCHIVE) as archive:
        for wind, cubes in point_sources.groupby("methane:wind_speed"):
            shuffled = cubes.sort_values("id").iloc[random.permutation(len(cubes))]
            different_times = shuffled.drop_duplicates("methane:snapshot_index")
            yield from wrf_wind(archive, wind, different_times.head(WRF_CUBES_PER_WIND)["id"])


def wrf_wind(archive, wind, names):
    plumes = [read_wrf_plume(archive, name) for name in names]
    # Averaging 1 / speed averages the mass per metre of the three plumes; one is too noisy.
    speed = 1 / np.mean([1 / transport_speed(column, source_col)
                         for column, _, source_col in plumes])
    for name, (column, source_row, source_col) in zip(names, plumes):
        information = {
            "plume_source": "WRF-LES",
            "wind_regime": f"W{wind:04.1f}",
            "source_item": name,
            "forcing": wind,
            "transport_speed_m_s": speed,
            "source_row": source_row,
            "source_col": source_col,
        }
        yield information, column * taper(column.shape, TAPER_CELLS, ("top", "bottom", "right"))


def read_wrf_plume(archive, name):
    """Column on 5 m cells, and the row and column of the source in these cells."""
    with MemoryFile(archive.read("DATA/" + name)) as memory, memory.open() as file:
        ppb = file.read().astype(float).sum(0)
        transform = file.transform
    # The outer five cells are blended with the coarser parent simulation.
    inner = ppb[5:85, 5:115] * 1e-9 * AIR_MOL_M2 / WRF_RATE_KG_H
    # Coordinates in the file are metres from the source.
    source_row = -transform.f / transform.e - 5
    source_col = -transform.c / transform.a - 5
    positions = np.mgrid[:320, :440] / 4 + 0.125 - 0.5
    column = map_coordinates(inner, positions, order=1, mode="nearest").clip(0)
    return column, source_row * 4, source_col * 4


# ---------------------------------------------------------------- Gaussian plume
def gaussian_field(speed=4.0):
    """One steady Gaussian plume, with the spread of Briggs for neutral air over open country."""
    downwind_m = (np.arange(400) - 20 + 0.5) * CELL_M
    row_edges_m = (np.arange(301) - 150.5) * CELL_M
    distance_m = np.maximum(downwind_m, 0)
    source_width_m = 2.0
    width_m = np.hypot(0.08 * distance_m / np.sqrt(1 + 1e-4 * distance_m), source_width_m)
    cumulative = erf(row_edges_m[:, None] / width_m / 2 ** 0.5)
    crosswind_per_m = np.diff(cumulative, axis=0) / 2 / CELL_M * (downwind_m > 0)
    information = {
        "plume_source": "Gaussian plume",
        "wind_regime": "G",
        "source_item": 0,
        "forcing": speed,
        "transport_speed_m_s": speed,
        "source_row": 150.5,
        "source_col": 20.0,
    }
    yield information, crosswind_per_m / 3600 / speed / METHANE_KG_PER_MOL


# ---------------------------------------------------------------- table and arrays
TABLE_COLUMNS = [
    "field", "rotation_deg", "plume_source", "wind_regime", "source_item", "forcing",
    "transport_speed_m_s", "cell_m", "source_row", "source_col",
    "largest_correlation_with_other_field", "peak_column_mol_m2_at_1p5_t_h",
    "mass_kg_at_1p5_t_h",
]


def main():
    rows, arrays = [], {}
    for fields_of_one_source in (methanet_fields, microhh_fields, wrf_fields, gaussian_field):
        for information, column in fields_of_one_source():
            assert np.isfinite(column).all() and column.min() >= 0
            number = len(rows)
            arrays[str(number)] = column.astype(np.float32)
            mass_kg = column.sum() * CELL_M ** 2 * METHANE_KG_PER_MOL * MAIN_RATE_KG_H
            row = {"field": number, "rotation_deg": 0.0, "cell_m": CELL_M}
            row |= information
            row["peak_column_mol_m2_at_1p5_t_h"] = column.max() * MAIN_RATE_KG_H
            row["mass_kg_at_1p5_t_h"] = mass_kg
            rows.append(row)
    np.savez_compressed(FIELD_ARRAYS, **arrays)
    pd.DataFrame(rows)[TABLE_COLUMNS].round(5).to_csv(FIELD_TABLE, index=False)


if __name__ == "__main__":
    main()
