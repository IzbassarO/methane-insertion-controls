"""Share of the inserted change outside the 20 m grid: four pathways and the detector's routine.

The insertion routine released with MARS-S2L turns a methane map to the wind of the scene and
multiplies its transmittance onto the stored 10 m bands. It is run here at 40 sites with maps that
have the smoothing of the sensor-consistent pathway and a peak of 3000 ppb. No network is run.
Reads   design.csv.gz of experiment 01, injection_sites.csv, prepared images in work/
Writes  share_outside_grid_by_site.csv, share_outside_grid.csv in data/results/04_texture_controls
Gives   Figure S7b and the shares quoted in Section "Controls without Methane".
"""
import numpy as np
import pandas as pd
from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator

from insertion_controls.forward.instrument import SWIR_BANDS, SWIR_INDEX
from insertion_controls.injection.changes import share_outside_grid, unrounded_change
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    column_of_plume,
    load_scene,
    load_sites,
    plume_mask,
)
from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results
from insertion_controls.projection.textures import apply_change

RESULTS = results("04_texture_controls")
SITES = 40
WIND_REGIME = "L05"
PEAK_PPB = 3000.0
WIND_SPEED_M_S = 3
ROTATION_DEG = 35
IMAGE_CENTRE = (100, 100)
B12 = 1  # position in a change of B11 and B12

ROTATED = "insertion routine of the detector, plume rotated"
NOT_ROTATED = "insertion routine of the detector, not rotated"
PATHWAY_ORDER = [INJECTION_10M, AVERAGING_20M, SENSOR_CONSISTENT, RESPONSE_10M]


def turned(wind, degrees):
    angle = np.radians(degrees)
    east, north = wind
    return (
        east * np.cos(angle) - north * np.sin(angle),
        east * np.sin(angle) + north * np.cos(angle),
    )


def rounded_change(target, image):
    return target[SWIR_INDEX].astype(float) - np.round(np.asarray(image)[SWIR_INDEX].astype(float))


def insert_with_routine(simulator, target, methane_ppb, mask, scene, map_wind, image_wind):
    """Image made by the routine; it turns the map from `map_wind` to `image_wind`."""
    result = simulator.simulate_plume(
        ch4=methane_ppb.copy(),
        plume_mask=mask.copy(),
        wind_vector_ch4=map_wind,
        wind_vector_image=image_wind,
        image=target.astype(np.float32),
        b11_index=SWIR_BANDS["B11"],
        b12_index=SWIR_BANDS["B12"],
        satellite=scene.satellite,
        vza=scene.view_zenith_deg,
        sza=scene.sun_zenith_deg,
        loc_injection=IMAGE_CENTRE,
        plume_source=(int(scene.source_row), int(scene.source_col)),
        smooth_ch4=True,
    )
    return result["image"]


def shares_of_scene(scene, design, simulator):
    prepared, _, _ = load_scene(scene)
    target = prepared["target"]
    offset = (design.offset_row, design.offset_col)
    column, _ = column_of_plume(int(design.field), scene, offset, target)
    column = column * MAIN_RATE_KG_H
    mask, _ = plume_mask(column, prepared["common"])
    changes = {name: unrounded_change(target, column, scene, name) for name in PATHWAY_ORDER}

    # A map with the shape of the sensor-consistent reduction of B12, as a retrieval would give it.
    methane = changes[SENSOR_CONSISTENT][B12] / np.maximum(target[SWIR_BANDS["B12"]], 1.0)
    methane_ppb = methane / methane.max() * PEAK_PPB
    map_wind = (scene.wind_u_m_s * WIND_SPEED_M_S, scene.wind_v_m_s * WIND_SPEED_M_S)
    image_winds = {ROTATED: turned(map_wind, ROTATION_DEG), NOT_ROTATED: map_wind}

    rows = []
    for name, image_wind in image_winds.items():
        image = insert_with_routine(
            simulator, target, methane_ppb, mask, scene, map_wind, image_wind
        )
        share = share_outside_grid(rounded_change(target, image), target)
        rows.append({"insertion": name, "share_outside_grid": share})
    for name in PATHWAY_ORDER:
        image = apply_change(target, changes[name])
        share = share_outside_grid(rounded_change(target, image), target)
        rows.append({"insertion": name, "share_outside_grid": share})
    return rows


def main():
    sites = load_sites()
    chosen = sites.iloc[np.linspace(0, len(sites) - 1, SITES).round().astype(int)]
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    design = design[(design["experiment"] == "main") & (design["wind_regime"] == WIND_REGIME)]
    design = design.drop_duplicates("site").set_index("site")
    simulator = PlumeSimulator()

    rows = []
    for scene in chosen.itertuples():
        rows += shares_of_scene(scene, design.loc[scene.site], simulator)
    by_site = pd.DataFrame(rows)
    by_site.to_csv(RESULTS / "share_outside_grid_by_site.csv", index=False)

    summary = by_site.groupby("insertion", sort=False)["share_outside_grid"]
    summary = summary.agg(["size", "mean", "min", "max"])
    summary = summary.loc[[*PATHWAY_ORDER, NOT_ROTATED, ROTATED]]
    summary = summary.rename(columns={"size": "sites"}).reset_index()
    summary.to_csv(RESULTS / "share_outside_grid.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
