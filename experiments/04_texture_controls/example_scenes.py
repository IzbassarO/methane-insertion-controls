"""Example scenes: the images, changes and network maps behind the picture panels.

Rule without a manual choice: sites that follow the majority outcome in their first wind regime
and have a cloud-free image are ordered by the strength of the incompatible part of the 10 m
injection; the 10th, 30th, 50th, 70th and 90th percentiles are taken.
Reads   scores.csv.gz and design.csv.gz of experiment 01, decisions.csv, prepared images in work/
Writes  work/04_texture_controls/example_<percentile>.npz (they contain pixels of the archive and
        are not in the repository) and data/results/04_texture_controls/example_scenes.csv
Gives   Figures 1, 4a-b (50th percentile) and S5 (the others).
"""
import numpy as np
import pandas as pd

from insertion_controls.forward.instrument import SWIR_BANDS, SWIR_INDEX, absorption, insert_plume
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
    RESPONSE_10M,
    SENSOR_CONSISTENT,
    compatible_part_label,
    incompatible_part_label,
)
from insertion_controls.paths import results, work
from insertion_controls.projection.grid import IMAGE_SIZE, compatible_part
from insertion_controls.projection.textures import apply_change, make_textures

RESULTS = results("04_texture_controls")
PERCENTILES = (10, 30, 50, 70, 90)
WIND_REGIMES = 10
TEXTURE_SEED = 270107  # as in 1_score.py
B12 = 1  # position in a change of B11 and B12

PATHWAY_ORDER = (INJECTION_10M, AVERAGING_20M, RESPONSE_10M, SENSOR_CONSISTENT)
# Repeated runs of the network on the graphics processor can differ in the fourth digit.
SCORE_TOLERANCE = 2e-4


# ---------------------------------------------------------------- choice of the scenes
def load_first_regime():
    """Tables site x image with the decisions and scores in the first wind regime of each site.

    Textures without methane were scored in this regime only.
    """
    sites = load_sites()
    first_regime = {}
    for number, site in enumerate(sites["site"]):
        first_regime[site] = f"L{number % WIND_REGIMES + 1:02d}"

    controls = pd.read_csv(RESULTS / "decisions.csv")
    controls = controls[controls["wind_regime"] == controls["site"].map(first_regime)]
    scores = pd.read_csv(results("01_injection_pathways") / "scores.csv.gz", low_memory=False)
    scores = scores[scores["wind_regime"] == scores["site"].map(first_regime)]
    plumes = scores[scores["experiment"] == "main"].rename(columns={"pathway": "image"})
    unchanged = scores[scores["experiment"] == "nothing added"].assign(image=NOTHING_ADDED)
    return sites, controls, pd.concat([plumes, unchanged])


def sites_with_majority_outcome(sites, controls, scores):
    """Cloud-free sites with the typical response, ordered by the strength of the texture."""
    texture = controls.pivot(index="site", columns="image", values="localized")
    texture = texture[texture[INCOMPATIBLE_TEXTURE].notna()].astype(bool)
    plume = scores.pivot(index="site", columns="image", values="localized").reindex(texture.index)
    clear_share = sites.set_index("site")["clear_share"].reindex(texture.index)
    follows_majority = (
        texture[INCOMPATIBLE_TEXTURE]
        & ~texture[COMPATIBLE_TEXTURE]
        & (plume[INJECTION_10M] == 1)
        & (plume[SENSOR_CONSISTENT] == 0)
        & (plume[NOTHING_ADDED] == 0)
        & (clear_share == 1)
    )
    chosen = texture.index[follows_majority]
    # The random texture is scaled to the amplitude of the incompatible part.
    strength = controls[(controls["image"] == INCOMPATIBLE_TEXTURE)
                        & controls["site"].isin(chosen)]
    return list(strength.sort_values("rms_outside_grid_dn")["site"])


def random_generator_of_site(site, sites, controls):
    """Generator in the state in which step 1 reached this site: one draw for each site before."""
    drawn = set(controls.loc[controls["image"] == INCOMPATIBLE_TEXTURE, "site"])
    random = np.random.default_rng(TEXTURE_SEED)
    for earlier in sites["site"]:
        if earlier == site:
            return random
        if earlier in drawn:
            random.standard_normal((2, IMAGE_SIZE, IMAGE_SIZE))
    raise ValueError(f"unknown site: {site}")


# ---------------------------------------------------------------- one scene
def changes_of_scene(target, column, scene, mask_with_margin, random):
    """Name of an image -> change of B11 and B12."""
    original = target[SWIR_INDEX].astype(float)
    plume = {}
    for pathway in PATHWAY_ORDER:
        plume[pathway] = original - insert_plume(target, column, scene, pathway)[SWIR_INDEX]
    injection = plume[INJECTION_10M]
    injection_on_grid = compatible_part(injection, target)
    textures = make_textures(target, mask_with_margin, injection, random)
    return {
        NOTHING_ADDED: textures[NOTHING_ADDED],
        **plume,
        compatible_part_label(INJECTION_10M): injection_on_grid,
        incompatible_part_label(INJECTION_10M): injection - injection_on_grid,
        INCOMPATIBLE_TEXTURE: textures[INCOMPATIBLE_TEXTURE],
        COMPATIBLE_TEXTURE: textures[COMPATIBLE_TEXTURE],
    }


def check_against_stored(site, name, row, controls, scores):
    """The picture must show what was counted: same score or decision as in the experiment."""
    stored_scores = scores[(scores["site"] == site) & (scores["image"] == name)]
    if len(stored_scores):
        difference = stored_scores["score_best_reference"].iloc[0] - row["score_best_reference"]
        same = abs(difference) < SCORE_TOLERANCE
    else:
        stored = controls[(controls["site"] == site) & (controls["image"] == name)].iloc[0]
        same = bool(stored["localized"]) == row["localized"]
    if not same:
        raise RuntimeError(f"{site}, {name}: result differs from the stored one")


def example_scene(scene, design, random, probability_maps):
    """(rows of the table, arrays of the picture) for one scene."""
    prepared, references, best = load_scene(scene)
    target = prepared["target"]
    offset = (design.offset_row, design.offset_col)
    column, transport_speed = column_of_plume(design.field, scene, offset, target)
    column = column * MAIN_RATE_KG_H
    mask, _ = plume_mask(column, prepared["common"])
    mask = with_margin(mask)
    wind = wind_of_plume(scene, transport_speed)
    b12 = target[SWIR_BANDS["B12"]]

    fine_absorption = absorption(
        column, scene.satellite, "B12", scene.sun_zenith_deg, scene.view_zenith_deg
    )
    arrays = {
        "b12": b12,
        "column": column.astype(np.float32),
        "fine": fine_absorption.astype(np.float32),
        "rim": mask,
        "src": np.array([scene.source_row, scene.source_col]),
        "wind": np.array([scene.wind_u_m_s, scene.wind_v_m_s]),
    }
    rows = []
    for name, change in changes_of_scene(target, column, scene, mask, random).items():
        image = apply_change(target, change)
        maps = probability_maps(image, references, prepared["cloudmask"], wind)
        measured = measure_maps(maps, mask, best)
        relative = change[B12] / b12
        rows.append({
            "image": name,
            "score_best_reference": measured[best],
            "share_in_mask": measured[REFERENCES_PER_SCENE],
            "localized": decide(measured, best)[1],
            "peak_reduction_b12_percent": 100 * float(relative.max()),
            "rms_change_in_mask_percent": 100 * float(np.sqrt((relative[mask] ** 2).mean())),
        })
        arrays[f"loss_{name}"] = (relative * 100).astype(np.float32)
        arrays[f"map_{name}"] = maps[best].astype(np.float32)
    return rows, arrays


def main():
    sites, controls, scores = load_first_regime()
    ordered = sites_with_majority_outcome(sites, controls, scores)
    print(f"{len(ordered)} sites follow the majority outcome")
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    is_main = design["experiment"] == "main"
    design = design[is_main & (design["pathway"] == INJECTION_10M)]
    probability_maps = start_mars_s2l()
    folder = work("04_texture_controls")
    folder.mkdir(parents=True, exist_ok=True)

    table = []
    for percentile in PERCENTILES:
        site = ordered[int(percentile / 100 * len(ordered))]
        number = int(sites.index[sites["site"] == site][0])
        scene = next(sites.iloc[[number]].itertuples())
        designs = design[design["site"] == site].reset_index(drop=True)
        random = random_generator_of_site(site, sites, controls)
        rows, arrays = example_scene(
            scene, designs.loc[number % WIND_REGIMES], random, probability_maps
        )
        for row in rows:
            check_against_stored(site, row["image"], row, controls, scores)
            table.append({"quantile": percentile / 100, "site": site, **row})
        np.savez_compressed(folder / f"example_{percentile}.npz", **arrays)
    pd.DataFrame(table).round(4).to_csv(RESULTS / "example_scenes.csv", index=False)


if __name__ == "__main__":
    main()
