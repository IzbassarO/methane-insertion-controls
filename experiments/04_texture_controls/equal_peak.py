"""Absorption peak or texture: plumes with equal peaks, and textures alone, at 76 sites.

10 m injection gives a deeper absorption peak and a grid-incompatible texture. Here the change
made by one pathway is multiplied by a constant so that its peak equals that of another pathway,
and textures are added to sensor-consistent plumes or used alone. One wind regime, 1.5 t/h.
Reads   design.csv.gz of experiment 01, injection_sites.csv, prepared images in work/
Writes  equal_peak_scores.csv, equal_peak_shares.csv, equal_peak_differences.csv in
        data/results/04_texture_controls. With the word "tables" after the name of the script
        the network is not run and the last two are made from the stored scores.
Gives   Figure S7a and Section S8.3.
"""
import sys

import numpy as np
import pandas as pd

from insertion_controls.forward.instrument import SWIR_BANDS, SWIR_INDEX
from insertion_controls.injection.changes import share_outside_grid, unrounded_change
from insertion_controls.injection.plumes_in_scenes import (
    REFERENCES_PER_SCENE,
    MAIN_RATE_KG_H,
    column_of_plume,
    decide,
    load_scene,
    load_sites,
    measure_maps,
    plume_mask,
    start_mars_s2l,
    wind_of_plume,
    with_margin,
)
from insertion_controls.names import (
    AVERAGING_20M,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    PATHWAYS,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
    compatible_part_label,
    incompatible_part_label,
)
from insertion_controls.paths import results
from insertion_controls.projection.grid import IMAGE_SIZE, compatible_part
from insertion_controls.projection.textures import apply_change
from insertion_controls.stats.crossed_bootstrap import load_sites as load_sites_with_numbers

RESULTS = results("04_texture_controls")
SITES = 76
WIND_REGIME = "L05"
FIRST_SEED = 1000
PEAK_PIXELS = 4
B12 = 1  # position in a change of B11 and B12

INJECTION_ON_GRID = compatible_part_label(INJECTION_10M)
RESPONSE_ON_GRID = compatible_part_label(RESPONSE_10M)
INJECTION_RESIDUE = incompatible_part_label(INJECTION_10M)
RESPONSE_RESIDUE = incompatible_part_label(RESPONSE_10M)

DRAWS = 20_000
# The stored intervals were drawn after those of the metered releases (experiment 02) from one
# generator with seed 20261226. This is its state at that point, so that they can be repeated.
RANDOM_STATE = {
    "bit_generator": "PCG64",
    "state": {
        "state": 336154852443922884209310925093236539560,
        "inc": 198685622141887780724997606510415845739,
    },
    "has_uint32": 0,
    "uinteger": 2227467946,
}


def with_peak_of(image, source):
    return f"{image}, peak of {source}"


DIFFERENCES = [
    (INJECTION_10M, SENSOR_CONSISTENT),
    (with_peak_of(INJECTION_10M, SENSOR_CONSISTENT), SENSOR_CONSISTENT),
    (INJECTION_10M, with_peak_of(SENSOR_CONSISTENT, INJECTION_10M)),
    (INJECTION_10M, with_peak_of(INJECTION_ON_GRID, INJECTION_10M)),
    (RESPONSE_10M, SENSOR_CONSISTENT),
    (RESPONSE_10M, with_peak_of(SENSOR_CONSISTENT, RESPONSE_10M)),
    (RESPONSE_RESIDUE, NOTHING_ADDED),
    (INJECTION_RESIDUE, NOTHING_ADDED),
]


# ---------------------------------------------------------------- changes of the images
def peak_reduction(change, target):
    """Relative reduction of B12, mean of the four strongest pixels."""
    relative = change[B12] / np.maximum(target[SWIR_BANDS["B12"]], 1.0)
    return float(np.sort(relative.ravel())[-PEAK_PIXELS:].mean())


def random_textures(target, mask_with_margin, residue, random):
    """(incompatible, compatible) random texture with the amplitude of `residue` in each band.

    The pattern is the same in both bands and proportional to the brightness of B12.
    """
    noise = random.standard_normal((IMAGE_SIZE, IMAGE_SIZE))
    noise = noise * mask_with_margin * target[SWIR_BANDS["B12"]]
    noise = np.array([noise, noise])

    def scaled(texture):
        bands = []
        for band, reference in zip(texture, residue):
            bands.append(band * np.sqrt((reference ** 2).sum() / (band ** 2).sum()))
        return np.array(bands)

    compatible = compatible_part(noise, target)
    return scaled(noise - compatible), scaled(compatible)


def changes_of_scene(target, column, scene, mask_with_margin, random):
    """Name of an image -> change of B11 and B12."""
    plume = {name: unrounded_change(target, column, scene, name) for name in PATHWAYS}
    injection, response = plume[INJECTION_10M], plume[RESPONSE_10M]
    averaging, consistent = plume[AVERAGING_20M], plume[SENSOR_CONSISTENT]
    injection_on_grid = compatible_part(injection, target)
    response_on_grid = compatible_part(response, target)
    injection_residue = injection - injection_on_grid
    response_residue = response - response_on_grid
    incompatible, compatible = random_textures(
        target, mask_with_margin, injection_residue, random
    )

    def scale_to_peak(change, reference):
        return change * (peak_reduction(reference, target) / peak_reduction(change, target))

    return {
        INJECTION_10M: injection,
        AVERAGING_20M: averaging,
        SENSOR_CONSISTENT: consistent,
        RESPONSE_10M: response,
        INJECTION_ON_GRID: injection_on_grid,
        RESPONSE_ON_GRID: response_on_grid,
        with_peak_of(INJECTION_ON_GRID, INJECTION_10M): scale_to_peak(injection_on_grid, injection),
        with_peak_of(RESPONSE_ON_GRID, RESPONSE_10M): scale_to_peak(response_on_grid, response),
        with_peak_of(SENSOR_CONSISTENT, INJECTION_10M): scale_to_peak(consistent, injection),
        with_peak_of(SENSOR_CONSISTENT, RESPONSE_10M): scale_to_peak(consistent, response),
        with_peak_of(AVERAGING_20M, RESPONSE_10M): scale_to_peak(averaging, response),
        with_peak_of(RESPONSE_10M, SENSOR_CONSISTENT): scale_to_peak(response, consistent),
        with_peak_of(INJECTION_10M, SENSOR_CONSISTENT): scale_to_peak(injection, consistent),
        f"{SENSOR_CONSISTENT} + {RESPONSE_RESIDUE}": consistent + response_residue,
        f"{SENSOR_CONSISTENT} + {INJECTION_RESIDUE}": consistent + injection_residue,
        f"{SENSOR_CONSISTENT} + {INCOMPATIBLE_TEXTURE}": consistent + incompatible,
        f"{SENSOR_CONSISTENT} + {COMPATIBLE_TEXTURE}": consistent + compatible,
        NOTHING_ADDED: 0 * injection,
        INCOMPATIBLE_TEXTURE: incompatible,
        RESPONSE_RESIDUE: response_residue,
        INJECTION_RESIDUE: injection_residue,
    }


# ---------------------------------------------------------------- scores
def rms_outside_grid(band_pair, target, mask):
    """Amplitude of the incompatible part of B12 inside the plume mask, in digital numbers."""
    outside = band_pair - compatible_part(band_pair, target)
    return np.sqrt((outside[B12][mask] ** 2).mean())


def score_scene(scene, design, probability_maps, random):
    prepared, references, best = load_scene(scene)
    target = prepared["target"]
    offset = (design.offset_row, design.offset_col)
    column, transport_speed = column_of_plume(int(design.field), scene, offset, target)
    column = column * MAIN_RATE_KG_H
    mask, _ = plume_mask(column, prepared["common"])
    wind = wind_of_plume(scene, transport_speed)
    original = target[SWIR_INDEX].astype(float)

    rows = []
    changes = changes_of_scene(target, column, scene, with_margin(mask), random)
    for name, change in changes.items():
        image = apply_change(target, change)
        maps = probability_maps(image, references, prepared["cloudmask"], wind)
        measured = measure_maps(maps, with_margin(mask), best)
        alert, localized = decide(measured, best)
        rounded_change = original - image[SWIR_INDEX]
        rows.append({
            "site": scene.site,
            "spatial_group": scene.spatial_group,
            "image": name,
            "score_best_reference": measured[best],
            "share_in_mask": measured[REFERENCES_PER_SCENE],
            "alert": alert,
            "localized": localized,
            "mean_of_five_scores": float(np.mean(measured[:REFERENCES_PER_SCENE])),
            "peak_reduction_b12_percent": 100 * peak_reduction(change, target),
            "summed_reduction_b12_dn": change[B12].sum(),
            "rms_outside_grid_dn": rms_outside_grid(rounded_change, target, mask),
            "share_outside_grid": share_outside_grid(rounded_change, target),
        })
    # The unchanged scene itself, for comparison: only rounding lies outside its grid.
    rows[-1]["rms_rounding_dn"] = rms_outside_grid(original, target, mask)
    return rows


def score_sites():
    sites = load_sites()
    chosen = sites.iloc[np.linspace(0, len(sites) - 1, SITES).round().astype(int)]
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    design = design[(design["experiment"] == "main") & (design["wind_regime"] == WIND_REGIME)]
    design = design.drop_duplicates("site").set_index("site")
    probability_maps = start_mars_s2l()
    rows = []
    for number, scene in enumerate(chosen.itertuples()):
        random = np.random.default_rng(FIRST_SEED + number)
        rows += score_scene(scene, design.loc[scene.site], probability_maps, random)
        print(f"{number + 1} of {SITES} sites", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "equal_peak_scores.csv", index=False)


# ---------------------------------------------------------------- tables
def group_weights(sites):
    """How often each site is drawn when whole spatial groups are drawn with replacement."""
    group_of_site = load_sites_with_numbers().set_index("site")["spatial_group"]
    names, group_number = np.unique(group_of_site[sites], return_inverse=True)
    random = np.random.default_rng()
    random.bit_generator.state = RANDOM_STATE
    equal_chance = np.full(len(names), 1 / len(names))
    return random.multinomial(len(names), equal_chance, DRAWS)[:, group_number]


def interval(values, weights):
    means = (weights * values.to_numpy()).sum(1) / weights.sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"low": low, "high": high}


def make_tables():
    scores = pd.read_csv(RESULTS / "equal_peak_scores.csv")
    localized = scores.pivot(index="site", columns="image", values="localized").astype(float)
    weights = group_weights(localized.index)
    strength = scores.groupby("image")[["peak_reduction_b12_percent", "share_outside_grid"]].mean()

    shares = []
    for name in scores["image"].unique():
        shares.append({
            "image": name,
            "localized": int(localized[name].sum()),
            "images": len(localized),
            "share": localized[name].mean(),
            **interval(localized[name], weights),
            **strength.loc[name],
        })
    differences = []
    for first, second in DIFFERENCES:
        difference = localized[first] - localized[second]
        differences.append({
            "first": first,
            "second": second,
            "difference": difference.mean(),
            **interval(difference, weights),
        })
    pd.DataFrame(shares).to_csv(RESULTS / "equal_peak_shares.csv", index=False)
    pd.DataFrame(differences).to_csv(RESULTS / "equal_peak_differences.csv", index=False)
    print(pd.DataFrame(differences).round(3).to_string(index=False))


if __name__ == "__main__":
    if "tables" not in sys.argv[1:]:
        score_sites()
    make_tables()
