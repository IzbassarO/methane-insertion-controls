"""Tables S10, S15 and S16: textures and plumes scored with four sets of released weights."""

from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    PUBLISHED_NETWORK,
    SENSOR_CONSISTENT,
    SHIFTED_TEXTURE,
    incompatible_part_label,
)
from tables.layout import NETWORK_COLUMNS, estimate_with_interval, percent, read_results, section

HEADER = ["images"] + list(NETWORK_COLUMNS.values())

RELEASED_VERSIONS = {
    INJECTION_10M: "10 m injection",
    SENSOR_CONSISTENT: "sensor-consistent",
    incompatible_part_label(INJECTION_10M): "incompatible part of 10 m injection",
    INCOMPATIBLE_TEXTURE: "incompatible texture",
    f"{INCOMPATIBLE_TEXTURE} in a disk": "incompatible texture in a disk",
    f"{INCOMPATIBLE_TEXTURE} in B12 only": "incompatible texture in B12 only",
    COMPATIBLE_TEXTURE: "compatible texture",
    f"{COMPATIBLE_TEXTURE}, amplitude x2": "compatible texture, amplitude ×2",
    f"{COMPATIBLE_TEXTURE}, amplitude x4": "compatible texture, amplitude ×4",
    f"{COMPATIBLE_TEXTURE}, amplitude x8": "compatible texture, amplitude ×8",
    NOTHING_ADDED: "nothing added",
}
RELEASED_DIFFERENCES = {
    f"{INJECTION_10M} - {SENSOR_CONSISTENT}": "10 m injection - sensor-consistent",
    f"{INCOMPATIBLE_TEXTURE} - {COMPATIBLE_TEXTURE}": "incompatible - compatible texture",
}

GRID_SHIFT = {
    NOTHING_ADDED: "nothing added",
    COMPATIBLE_TEXTURE: "compatible texture",
    f"{COMPATIBLE_TEXTURE}, amplified": "compatible texture, amplified",
    SHIFTED_TEXTURE: "shifted texture",
    f"{SHIFTED_TEXTURE}, amplified": "shifted texture, amplified",
    INCOMPATIBLE_TEXTURE: "incompatible texture",
    "texture outside both grids": "texture outside both grids",
    SENSOR_CONSISTENT: "sensor-consistent plume",
    f"{SENSOR_CONSISTENT}, shifted 20 m grid": "sensor-consistent plume, grid shifted",
    INJECTION_10M: "10 m injection",
}
GRID_SHIFT_DIFFERENCES = {
    f"{SHIFTED_TEXTURE} - {COMPATIBLE_TEXTURE}": "shifted - compatible",
    f"{SHIFTED_TEXTURE}, amplified - {COMPATIBLE_TEXTURE}, amplified": "the same, amplified pair",
    f"{COMPATIBLE_TEXTURE}, amplified - {NOTHING_ADDED}": "compatible, amplified - nothing",
    f"{INCOMPATIBLE_TEXTURE} - {SHIFTED_TEXTURE}, amplified": "incompatible - shifted, amplified",
    f"{SENSOR_CONSISTENT}, shifted 20 m grid - {SENSOR_CONSISTENT}": (
        "plume, grid shifted - not shifted"
    ),
}

OTHER_SITES = {
    NOTHING_ADDED: "nothing added",
    COMPATIBLE_TEXTURE: "compatible texture",
    INCOMPATIBLE_TEXTURE: "incompatible texture",
    SENSOR_CONSISTENT: "sensor-consistent plume",
    INJECTION_10M: "10 m injection",
}
PARTS_OF_OTHER_SITES = {
    "cataloged places": "locations of cataloged plumes",
    "archive sites": "sites of the test split",
    "archive sites new to the network": "sites of the test split that are new to the network",
}


def rows_with_intervals(stored, labels, column):
    """One row per image and one column per network.

    `column` names the images or differences in the stored table.
    """
    indexed = stored.set_index([column, "network"])
    rows = []
    for image, label in labels.items():
        rows.append(
            [label]
            + [estimate_with_interval(indexed.loc[(image, network)]) for network in NETWORK_COLUMNS]
        )
    return rows


def rows_without_intervals(stored, labels, column):
    indexed = stored.set_index([column, "network"]).estimate
    rows = []
    for image, label in labels.items():
        rows.append([label] + [percent(indexed[(image, network)]) for network in NETWORK_COLUMNS])
    return rows


def table_s10():
    stored = read_results("07_released_versions", "shares_and_differences")
    localized = stored[stored.measure == "localized"]
    rows = [section("Localized detections (%)", 5)]
    rows += rows_with_intervals(localized, RELEASED_VERSIONS, "image")
    rows += [section("Any alert in the scene (%)", 5)]
    rows += rows_without_intervals(stored[stored.measure == "alert"], RELEASED_VERSIONS, "image")
    rows += [section("Difference of localized detections (points)", 5)]
    rows += rows_with_intervals(localized, RELEASED_DIFFERENCES, "image")
    return HEADER, rows


def table_s15():
    shares = read_results("05_grid_shift", "shares")
    differences = read_results("05_grid_shift", "differences")
    rows = [section("Localized detections (%)", 5)]
    rows += rows_with_intervals(shares[shares.measure == "localized"], GRID_SHIFT, "condition")
    rows += [section("Any alert in the scene (%)", 5)]
    rows += rows_without_intervals(shares[shares.measure == "alert"], GRID_SHIFT, "condition")
    rows += [section("Difference of localized detections (points)", 5)]
    rows += rows_with_intervals(differences, GRID_SHIFT_DIFFERENCES, "difference")
    return HEADER, rows


def table_s16():
    shares = read_results("06_other_sites", "shares")
    everywhere = shares[shares.places == "all"]
    rows = [section("Localized detections, all 302 images (%)", 5)]
    rows += rows_with_intervals(
        everywhere[everywhere.measure == "localized"], OTHER_SITES, "condition"
    )
    rows += [section("Any alert in the scene, all 302 images (%)", 5)]
    rows += rows_without_intervals(
        everywhere[everywhere.measure == "alert"], OTHER_SITES, "condition"
    )
    for places, description in PARTS_OF_OTHER_SITES.items():
        part = shares[(shares.places == places) & (shares.measure == "localized")]
        images = part[part.network == PUBLISHED_NETWORK].images.iloc[0]
        rows += [section(f"Localized detections, {images} {description} (%)", 5)]
        rows += rows_with_intervals(part, OTHER_SITES, "condition")
    return HEADER, rows
