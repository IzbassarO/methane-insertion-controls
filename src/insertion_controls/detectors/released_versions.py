"""The four released network versions and the images on which they are compared.

See Section "Network Versions and Training Experiment" of the article.

MARS-S2L and CH4Net were each released in a version trained with simulated plumes and one trained
without. The images are one per site, for 373 sites and ten wind regimes in rotation. They hold
plumes of 1.5 t/h, or textures without methane that are as strong as the grid-incompatible part of
the 10 m injection.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from insertion_controls.archive.download import fetch_weights
from insertion_controls.detectors.marss2l import (
    BATCH_SIZE,
    DEVICE,
    as_network_input,
    with_georeference,
)
from insertion_controls.detectors.regions import score_and_place
from insertion_controls.forward.instrument import IMAGE_SIZE, SWIR_INDEX, insert_plume
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    column_of_plume,
    enough_of_plume_is_clear,
    load_scene,
    plume_mask,
    wind_of_plume,
    with_margin,
)
from insertion_controls.names import (
    CH4NET_WITH_SIMULATION,
    CH4NET_WITHOUT_SIMULATION,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    MARS_S2L_WITHOUT_SIMULATION,
    NOTHING_ADDED,
    PUBLISHED_NETWORK,
    SENSOR_CONSISTENT,
    incompatible_part_label,
)
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.projection.grid import compatible_part
from insertion_controls.projection.textures import apply_change, rms

SEED = 270107
AMPLIFICATIONS = (2, 4, 8)
TEXTURE_IN_DISK = f"{INCOMPATIBLE_TEXTURE} in a disk"
TEXTURE_IN_B12 = f"{INCOMPATIBLE_TEXTURE} in B12 only"

# CH4Net sees only the target image; MARS-S2L also a reference image, the wind and the cloud mask.
NETWORKS = {
    PUBLISHED_NETWORK: {"weights": "IMEO_UNEP_MARS-S2L.ckpt", "uses_reference": True},
    MARS_S2L_WITHOUT_SIMULATION: {"weights": "MARSS2Lnosim_20250605.ckpt", "uses_reference": True},
    CH4NET_WITH_SIMULATION: {"weights": "CH4Netsim_20250605.ckpt", "uses_reference": False},
    CH4NET_WITHOUT_SIMULATION: {"weights": "CH4Net_20250329.ckpt", "uses_reference": False},
}


def load_version(weights, uses_reference):
    from marss2l.mars_sentinel2.plume_detection_model import MODELS, MARSS2LModel

    settings = MODELS["MARS-S2L"]
    version = MARSS2LModel(
        device=torch.device("cpu"),
        weights=str(fetch_weights(weights)),
        bands=settings["bands"],
        multipass=uses_reference,
        wind=uses_reference,
        cloud_mask=uses_reference,
        cat_mbmp=uses_reference,
        norm_wind=settings["norm_wind"],
        norm_data=settings["norm_data"],
        architecture=settings.get("architecture"),
        corregister=False,  # the references are aligned already
    )
    version.model.to(DEVICE).eval()
    return version


def load_released_networks():
    """A function (network, images, reference, cloud_mask, wind) -> one map (0 to 1) per image."""
    versions = {network: load_version(**settings) for network, settings in NETWORKS.items()}

    def run_network(network, images, reference, cloud_mask, wind):
        other_inputs = {}
        if NETWORKS[network]["uses_reference"]:
            other_inputs = {
                "background_image": as_network_input(reference),
                "wind_vector": np.array(wind, np.float32),
                "validmask": with_georeference(cloud_mask == 0, False),
            }
        version = versions[network]
        inputs = np.stack(
            [
                np.asarray(version.tensor_to_predict(as_network_input(image), **other_inputs))
                for image in images
            ]
        )
        maps = []
        with torch.no_grad():
            for batch in torch.tensor(inputs, device=DEVICE).split(BATCH_SIZE):
                maps.append(torch.sigmoid(version.model({"y_context_ls0_0": batch})))
        return torch.cat(maps).cpu().numpy().reshape(-1, IMAGE_SIZE, IMAGE_SIZE)

    return run_network


def disk_with_area_of(mask):
    """A disk around the center of the mask with as many pixels (more if distances are equal)."""
    row, col = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    center_row, center_col = np.argwhere(mask).mean(0)
    squared_distance = (row - center_row) ** 2 + (col - center_col) ** 2
    return squared_distance <= np.sort(squared_distance, axis=None)[mask.sum() - 1]


def make_changes(target, column, scene, mask, random):
    """{name of the image: change of B11 and B12}, and the disk used by one of the textures."""
    original = target[SWIR_INDEX].astype(float)

    def change_by(pathway):
        with_plume = insert_plume(target, column * MAIN_RATE_KG_H, scene, pathway)
        return original - with_plume[SWIR_INDEX]

    injection = change_by(INJECTION_10M)
    incompatible_change = injection - compatible_part(injection, target)

    def scaled(texture):
        return texture / rms(texture) * rms(incompatible_change)

    noise = random.standard_normal((2, IMAGE_SIZE, IMAGE_SIZE))
    noise_in_mask = noise * mask
    compatible_noise = compatible_part(noise_in_mask, target)
    compatible_texture = scaled(compatible_noise)
    incompatible_texture = scaled(noise_in_mask - compatible_noise)

    disk = disk_with_area_of(mask)
    # The mirrored noise serves as a second pattern without another random draw.
    noise_in_disk = noise[:, ::-1, ::-1] * disk
    noise_in_disk = noise_in_disk - compatible_part(noise_in_disk, target)

    only_b12 = np.array([0, 1])[:, None, None]
    changes = {
        NOTHING_ADDED: 0 * injection,
        INJECTION_10M: injection,
        SENSOR_CONSISTENT: change_by(SENSOR_CONSISTENT),
        incompatible_part_label(INJECTION_10M): incompatible_change,
        INCOMPATIBLE_TEXTURE: incompatible_texture,
        COMPATIBLE_TEXTURE: compatible_texture,
    }
    for factor in AMPLIFICATIONS:
        changes[f"{COMPATIBLE_TEXTURE}, amplitude x{factor}"] = factor * compatible_texture
    changes[TEXTURE_IN_DISK] = scaled(noise_in_disk)
    changes[TEXTURE_IN_B12] = incompatible_texture * only_b12
    return changes, disk


def images_of_373_sites():
    """The compared images, site by site.

    One of the 374 sites is left out, because too few pixels under its plume are clear.
    Yields objects with: site (row of injection_sites.csv), wind_regime, images {name: image},
    reference, cloud_mask, wind, masks {name: mask in which a localized region must lie}.
    """
    random = np.random.default_rng(SEED)
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    design = design[(design.experiment == "main") & (design.pathway == INJECTION_10M)]
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv")
    for number, site in enumerate(sites.itertuples()):
        prepared, references, best = load_scene(site)
        target = prepared["target"]
        plume = design[design.site == site.site].iloc[number % 10]
        offset = (plume.offset_row, plume.offset_col)
        column, transport_speed = column_of_plume(plume.field, site, offset, target)
        mask, full_mask = plume_mask(column * MAIN_RATE_KG_H, prepared["common"])
        if not enough_of_plume_is_clear(mask, full_mask):
            continue
        mask = with_margin(mask)
        changes, disk = make_changes(target, column, site, mask, random)
        yield SimpleNamespace(
            site=site,
            wind_regime=plume.wind_regime,
            images={name: apply_change(target, change) for name, change in changes.items()},
            reference=references[best],
            cloud_mask=prepared["cloudmask"],
            wind=wind_of_plume(site, transport_speed),
            masks={name: disk if name == TEXTURE_IN_DISK else mask for name in changes},
        )


def one_scoring_job(map_and_mask):
    """Score and share in the mask; takes one argument, as needed by Pool.map."""
    one_map, mask = map_and_mask
    return score_and_place(one_map, [mask])
