"""The wide Gaussian plume of an earlier experiment, with and without its texture.

An earlier experiment at 133 sites used a wider Gaussian plume (1.5 t/h, 4 m/s) and an earlier
forward model. Its 10 m injection is repeated here, once as it was and once without the
grid-incompatible part, and compared with its sensor-consistent insertion.
Reads   data/image_lists/injection_sites.csv and prepared images in work/
Writes  data/results/04_texture_controls/wide_gaussian_plume_differences.csv
Gives   the wide Gaussian plume in Figure 4d.
"""
import numpy as np
import pandas as pd

from insertion_controls.forward.gaussian_plume import insert_gaussian_step
from insertion_controls.forward.instrument import SWIR_INDEX
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    decide,
    load_scene,
    measure_maps,
    start_mars_s2l,
    with_margin,
)
from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT, compatible_part_label
from insertion_controls.paths import results
from insertion_controls.projection.grid import compatible_part
from insertion_controls.projection.textures import apply_change
from insertion_controls.stats.crossed_bootstrap import bootstrap_means, interval, load_sites

WIND_SPEED_M_S = 4.0
INJECTION_ON_GRID = compatible_part_label(INJECTION_10M)
DIFFERENCES = [
    (INJECTION_10M, SENSOR_CONSISTENT),
    (INJECTION_ON_GRID, SENSOR_CONSISTENT),
    (INJECTION_10M, INJECTION_ON_GRID),
]


def images_of_scene(target, wind, source, scene):
    images = {}
    for pathway in (INJECTION_10M, SENSOR_CONSISTENT):
        images[pathway] = insert_gaussian_step(
            target, MAIN_RATE_KG_H, wind, source, scene, pathway
        )
    change = target[SWIR_INDEX].astype(float) - images[INJECTION_10M][SWIR_INDEX]
    images[INJECTION_ON_GRID] = apply_change(target, compatible_part(change, target))
    return images


def score_scene(scene, probability_maps):
    """Name of an image -> localized or not."""
    prepared, references, best = load_scene(scene)
    wind = prepared["uv"] * WIND_SPEED_M_S
    source = tuple(int(pixel) for pixel in prepared["src"])
    # The first of the stored masks is that of the plume in this experiment.
    mask = with_margin(prepared["masks"][0])
    localized = {}
    for name, image in images_of_scene(prepared["target"], wind, source, scene).items():
        maps = probability_maps(image, references, prepared["cloudmask"], wind)
        localized[name] = decide(measure_maps(maps, mask, best), best)[1]
    return localized


def difference_table(localized, groups):
    rows = []
    for first, second in DIFFERENCES:
        difference = (localized[first] - localized[second]).to_numpy()
        # One wind speed only: a table with a single column, so only sites are resampled.
        means = bootstrap_means([difference[:, np.newaxis]], groups)[0]
        rows.append({"contrast": f"{first} - {second}", **interval(means, regimes=1)})
    return pd.DataFrame(rows)


def main():
    sites = load_sites()
    sites = sites[sites["sample"] == "133 sites"]
    probability_maps = start_mars_s2l()
    localized = {}
    for scene in sites.itertuples():
        localized[scene.site] = score_scene(scene, probability_maps)
        print(f"{len(localized)} of {len(sites)} sites", flush=True)
    localized = pd.DataFrame.from_dict(localized, orient="index").astype(float).sort_index()
    groups = sites.set_index("site")["spatial_group"].reindex(localized.index)
    table = difference_table(localized, groups).round(5)
    folder = results("04_texture_controls")
    table.to_csv(folder / "wide_gaussian_plume_differences.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
