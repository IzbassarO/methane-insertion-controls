"""Texture controls, step 1: changes the texture of images and scores them with MARS-S2L.

Removes the grid-incompatible part from inserted plumes, adds it to sensor-consistent ones, and
puts textures without methane into the same scenes (Section "Controls without Methane").
Three of the ten wind regimes per site for plumes, one per site for textures, 1.5 t/h.
Reads   design.csv.gz of experiment 01, injection_sites.csv, prepared images in work/
Writes  data/results/04_texture_controls/decisions.csv
Gives   Figure S6 and, with step 2, Figure 4c-d and Table S9.
"""
import numpy as np
import pandas as pd

from insertion_controls.forward.instrument import SWIR_INDEX, insert_plume
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    column_of_plume,
    decide,
    enough_of_plume_is_clear,
    load_scene,
    load_sites,
    measure_maps,
    plume_mask,
    start_mars_s2l,
    wind_of_plume,
    with_margin,
)
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
    compatible_part_label,
    incompatible_part_label,
)
from insertion_controls.paths import results
from insertion_controls.projection.grid import compatible_part
from insertion_controls.projection.textures import apply_change, make_textures

SEED = 270107
WIND_REGIMES = 10
# The regimes of a site are its number in the list plus these steps, so all are used equally often.
STEPS_BETWEEN_REGIMES = (0, 3, 7)
B12 = 1  # position in a change of B11 and B12


def plumes_without_and_with_texture(target, column, scene):
    """Change made by 10 m injection, and the three plumes with exchanged texture."""
    original = target[SWIR_INDEX].astype(float)
    change = {}
    for pathway in (INJECTION_10M, SENSOR_CONSISTENT, RESPONSE_10M):
        changed_image = insert_plume(target, column * MAIN_RATE_KG_H, scene, pathway)
        change[pathway] = original - changed_image[SWIR_INDEX]

    compatible_injection = compatible_part(change[INJECTION_10M], target)
    incompatible_injection = change[INJECTION_10M] - compatible_injection
    consistent_plus_texture = f"{SENSOR_CONSISTENT} + {incompatible_part_label(INJECTION_10M)}"
    plumes = {
        compatible_part_label(INJECTION_10M): compatible_injection,
        compatible_part_label(RESPONSE_10M): compatible_part(change[RESPONSE_10M], target),
        consistent_plus_texture: change[SENSOR_CONSISTENT] + incompatible_injection,
    }
    return change[INJECTION_10M], plumes


def textures_without_methane(target, mask_with_margin, injected_change, random):
    textures = make_textures(target, mask_with_margin, injected_change, random)
    residue = injected_change - compatible_part(injected_change, target)
    return {
        incompatible_part_label(INJECTION_10M): residue,
        INCOMPATIBLE_TEXTURE: textures[INCOMPATIBLE_TEXTURE],
        COMPATIBLE_TEXTURE: textures[COMPATIBLE_TEXTURE],
    }


def describe_change(change, injected_change, target):
    """Strength of a change: peak reduction, sum relative to 10 m injection, incompatible part."""
    b12 = np.maximum(target[SWIR_INDEX[B12]], 1)
    rounded = np.round(change)
    incompatible = rounded - compatible_part(rounded, target)
    injected_sum = max(injected_change[B12].sum(), 1)
    return {
        "peak_reduction_b12_percent": 100 * float((change[B12] / b12).max()),
        "absorbed_signal_relative_to_10m_injection": float(change[B12].sum() / injected_sum),
        "rms_outside_grid_dn": float(np.sqrt((incompatible[B12] ** 2).mean())),
    }


def score_scene(number, scene, designs, probability_maps, random):
    """Rows of decisions.csv for one site. designs: its ten 10 m injections of the main run."""
    prepared, references, best = load_scene(scene)
    target = prepared["target"]
    rows = []
    for step in STEPS_BETWEEN_REGIMES:
        design = designs.loc[(number + step) % WIND_REGIMES]
        offset = (design.offset_row, design.offset_col)
        column, transport_speed = column_of_plume(design.field, scene, offset, target)
        mask, whole_plume = plume_mask(column * MAIN_RATE_KG_H, prepared["common"])
        if not enough_of_plume_is_clear(mask, whole_plume):
            continue
        mask = with_margin(mask)
        injected_change, changes = plumes_without_and_with_texture(target, column, scene)
        if step == 0:
            changes |= textures_without_methane(target, mask, injected_change, random)

        for name, change in changes.items():
            image = apply_change(target, change)
            wind = wind_of_plume(scene, transport_speed)
            maps = probability_maps(image, references, prepared["cloudmask"], wind)
            alert, localized = decide(measure_maps(maps, mask, best), best)
            rows.append({
                "site": scene.site,
                "spatial_group": scene.spatial_group,
                "wind_regime": design.wind_regime,
                "image": name,
                "alert": alert,
                "localized": localized,
                **describe_change(change, injected_change, target),
            })
    return rows


def main():
    sites = load_sites()
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    is_main = design["experiment"] == "main"
    design = design[is_main & (design["pathway"] == INJECTION_10M)]
    probability_maps = start_mars_s2l()
    random = np.random.default_rng(SEED)

    rows = []
    for number, scene in enumerate(sites.itertuples()):
        designs = design[design["site"] == scene.site].reset_index(drop=True)
        rows += score_scene(number, scene, designs, probability_maps, random)
        print(f"{number + 1} of {len(sites)} sites", flush=True)
    folder = results("04_texture_controls")
    pd.DataFrame(rows).to_csv(folder / "decisions.csv", index=False)


if __name__ == "__main__":
    main()
