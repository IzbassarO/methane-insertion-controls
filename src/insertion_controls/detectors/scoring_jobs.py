"""Steps shared by the programs that score the registered experiments.

experiments/05_grid_shift, 06_other_sites, 08_training and 10_other_network score textures and
plumes in single images. experiments/02_metered_releases scores an overpass with ten earlier
reference images.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from insertion_controls.archive import metered_releases
from insertion_controls.detectors.regions import score_and_place
from insertion_controls.forward.instrument import load_absorption_table
from insertion_controls.injection.plumes_in_scenes import (
    MAIN_RATE_KG_H,
    enough_of_plume_is_clear,
    load_scene,
    plume_mask,
    wind_of_plume,
    with_margin,
)
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.projection.textures import (
    apply_change,
    insert_registered_plumes,
    make_textures,
)
from insertion_controls.stats.finite import finite

TEXTURE_SEED = 270107
HELPER_PROCESSES = 5
OTHER_SITES_CONDITIONS = (
    NOTHING_ADDED,
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    SENSOR_CONSISTENT,
    INJECTION_10M,
)


# Textures and plumes in single images


def make_changes(scene, design, target, clear, random):
    """All plumes and textures for one image, or None if clouds hide too much of the plume.

    `design` is a row with field, offset_row and offset_col. The result has plumes and textures
    ({name: change}), mask_with_margin, wind and column_at_1_kg_h.
    """
    plumes, transport_speed, column = insert_registered_plumes(target, design, scene)
    mask, whole_plume = plume_mask(column * MAIN_RATE_KG_H, clear)
    if not enough_of_plume_is_clear(mask, whole_plume):
        return None
    mask = with_margin(mask)
    return SimpleNamespace(
        plumes=plumes,
        textures=make_textures(target, mask, plumes[INJECTION_10M], random),
        mask_with_margin=mask,
        wind=wind_of_plume(scene, transport_speed),
        column_at_1_kg_h=column,
    )


def texture_images():
    """The 373 images of the shifted grid: one per site, with the ten wind regimes in rotation.

    Images, masks and random patterns are those with which the released network versions were
    compared. Yields the result of `make_changes` with, in addition, site (row of
    injection_sites.csv), design, target, reference (the most similar of the five) and cloud_mask.
    """
    random = np.random.default_rng(TEXTURE_SEED)
    design = pd.read_csv(results("01_injection_pathways") / "design.csv.gz")
    design = design[(design.experiment == "main") & (design.pathway == INJECTION_10M)]
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv")
    for number, site in enumerate(sites.itertuples()):
        prepared, references, best = load_scene(site)
        design_row = design[design.site == site.site].iloc[number % 10]
        image = make_changes(site, design_row, prepared["target"], prepared["common"], random)
        if image is None:
            continue
        image.site = site
        image.design = design_row
        image.target = prepared["target"]
        image.reference = references[best]
        image.cloud_mask = prepared["cloudmask"]
        yield image


def score_one_map(map_and_mask):
    """Score, and share of the strongest region in the mask. One argument, as Pool.map needs it."""
    probability_map, mask = map_and_mask
    return score_and_place(finite(probability_map, "output of the network"), [mask])


def score_conditions(run_network, networks, pool, head, changes, image):
    """One row per network and condition, for the changes {condition: change} of one image.

    `image` needs target, reference, cloud_mask, wind and mask_with_margin. `head` holds the first
    columns of every row.
    """
    finite(changes, "changes of the image")
    changed = np.stack([apply_change(image.target, change) for change in changes.values()])
    rows = []
    for network in networks:
        maps = run_network(network, changed, image.reference, image.cloud_mask, image.wind)
        jobs = [(one_map, image.mask_with_margin) for one_map in maps]
        for condition, (score, share) in zip(changes, pool.map(score_one_map, jobs)):
            row = {"network": network, "condition": condition}
            rows.append(head | row | {"score": score, "share_in_mask": share})
    return rows


def score_other_site(run_network, networks, pool, row, image, random, wind=None):
    """Five conditions in one image of experiments/06_other_sites. `row` holds the design of the
    image.

    Without `wind` the networks get the wind of the inserted plume.
    """
    made = make_changes(image.scene, row, image.target, image.clear, random)
    if made is None:
        raise ValueError(f"clouds hide the plume in {row.site}, which is listed as used")
    image.mask_with_margin = made.mask_with_margin
    image.wind = made.wind if wind is None else wind
    available = made.plumes | made.textures
    changes = {name: available[name] for name in OTHER_SITES_CONDITIONS}
    columns = ("sample", "site", "spatial_group", "new_to_network", "wind_regime")
    head = {name: getattr(row, name) for name in columns}
    return score_conditions(run_network, networks, pool, head, changes, image)


# Range of the absorption table


def largest_column():
    """Largest column in mol/m2 for which the absorption table holds. Larger ones are cut to it."""
    square_roots = np.linspace(0, load_absorption_table()["extra"][-1] ** 0.5, 4000)
    return float((square_roots**2)[-1])


def share_of_mass_above(column, limit):
    return float(np.maximum(column - limit, 0).sum() / column.sum())


# Metered releases


class MeteredOverpasses:
    """Overpasses of both sources ("2024-2025", "2021-2022") and their reference images."""

    NUMBER_OF_REFERENCES = 10

    def __init__(self):
        self.sources = {
            "2024-2025": metered_releases.stanford_overpasses(),
            "2021-2022": metered_releases.archive_overpasses(),
        }

    def overpass(self, source, name):
        table, _ = self.sources[source]
        found = table[table.overpass == name]
        if len(found) != 1:
            raise ValueError(f"no single overpass is named {name}")
        row = next(found.itertuples())
        needed = (row.sun_zenith_deg, row.view_zenith_deg, row.source_row, row.source_col)
        finite(needed, f"angles and release point of {name}")
        return row

    def possible_references(self, source, overpass):
        """Clear images of the site without a release, at most 120 days before or after the
        overpass.

        The column days_from_overpass is negative for earlier images.
        """
        table, _ = self.sources[source]
        usable = (
            (table.site == overpass.site)
            & (table.status == metered_releases.NO_RELEASE)
            & (table.clear_share >= metered_releases.MIN_REFERENCE_CLEAR_SHARE)
            & (table.date != overpass.date)
        )
        images = table[usable].copy()
        days = (pd.to_datetime(images.date) - pd.Timestamp(overpass.date)).dt.days
        images["days_from_overpass"] = days
        return images[days.abs() <= metered_releases.REFERENCE_WINDOW_DAYS]

    def earlier_references(self, source, overpass):
        """The ten newest earlier references."""
        images = self.possible_references(source, overpass)
        earlier = images[images.days_from_overpass < 0]
        newest_first = earlier.sort_values("days_from_overpass", ascending=False)
        return newest_first.head(self.NUMBER_OF_REFERENCES)

    def prepare(self, source, overpass, references, threads):
        """Image of an overpass and its aligned references.

        Differences are taken before any insertion.
        """
        from insertion_controls.archive.prepare_images import compare_with_reference

        _, load = self.sources[source]
        target, target_clear = load(overpass)

        def compare(reference):
            image, image_clear = load(reference)
            difference, aligned, _ = compare_with_reference(
                target, target_clear, image, image_clear
            )
            return difference, aligned

        compared = list(threads.map(compare, references.itertuples()))
        clear = target_clear.values.squeeze().astype(bool)
        prepared = {
            "target": target.values,
            "clear": clear,
            "cloud_mask": (~clear).astype(np.uint8),
            "differences": np.array([difference for difference, _ in compared]),
            "references": np.stack([aligned for _, aligned in compared]),
            "near_release": metered_releases.near_release_point(overpass),
        }
        return SimpleNamespace(**finite(prepared, f"images of overpass {overpass.overpass}"))
