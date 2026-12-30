"""Tables S4, S5, S7 and S9: injected mass, main contrast, and texture controls."""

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
from tables.layout import (
    count,
    percent,
    percent_interval,
    percent_with_interval,
    read_results,
    section,
)

INJECTION = "01_injection_pathways"
MAIN_CONTRAST = f"{INJECTION_10M} - {SENSOR_CONSISTENT}"

CONDITIONS = [
    {"label": "main analysis, 1.5 t/h", "experiment": "main", "rate_kg_h": 1500},
    {"label": "1 t/h", "experiment": "emission rate", "rate_kg_h": 1000},
    {"label": "2 t/h", "experiment": "emission rate", "rate_kg_h": 2000},
    {"label": "3 t/h", "experiment": "emission rate", "rate_kg_h": 3000},
    {"label": "5 t/h", "experiment": "emission rate", "rate_kg_h": 5000},
    {"label": "absorption ×0.8", "experiment": "absorption x0.8"},
    {"label": "absorption ×1.2", "experiment": "absorption x1.2"},
    {"label": "methane added to the whole column", "experiment": "absorption, whole column"},
    {"label": "MicroHH fields", "experiment": "MicroHH"},
    {"label": "WRF-LES fields", "experiment": "WRF-LES"},
    {"label": "Gaussian plume (a)", "experiment": "Gaussian plume"},
]

SUBSETS = {
    "199 sites new to the network": "not seen in network training",
    "175 sites known to the network or close to such sites": "seen or next to seen",
    "without the largest group (Permian Basin)": "without the largest 50 km group",
    "largest group only (b)": "largest 50 km group",
    "32 sites not used in earlier work": "32 further sites",
    "United States": "United States",
    "other countries": "other countries",
    "Sentinel-2A": "Sentinel-2A",
    "Sentinel-2B": "Sentinel-2B",
    "brighter half of the scenes": "bright surface",
    "darker half": "dark surface",
    "smoother half": "smooth surface",
    "more textured half": "mottled surface",
}

DEFINITIONS = {
    "localized detection (main text)": "localized",
    "alert only, no localization": "alert",
    "localization on the map of the best reference": "localized in the map of the best reference",
    "mean of five scores, threshold 0.5": "localized with the mean of five scores",
}

ADDED_RESIDUE = f"{SENSOR_CONSISTENT} + {incompatible_part_label(INJECTION_10M)}"
IMAGE_LABELS = {
    INJECTION_10M: INJECTION_10M,
    compatible_part_label(INJECTION_10M): compatible_part_label(INJECTION_10M),
    RESPONSE_10M: RESPONSE_10M,
    compatible_part_label(RESPONSE_10M): compatible_part_label(RESPONSE_10M),
    AVERAGING_20M: AVERAGING_20M,
    SENSOR_CONSISTENT: SENSOR_CONSISTENT,
    ADDED_RESIDUE: ADDED_RESIDUE,
    incompatible_part_label(INJECTION_10M): f"no methane: {incompatible_part_label(INJECTION_10M)}",
    INCOMPATIBLE_TEXTURE: "no methane: random incompatible texture",
    COMPATIBLE_TEXTURE: "no methane: random compatible texture",
    NOTHING_ADDED: NOTHING_ADDED,
}


def table_s4():
    mass = read_results(INJECTION, "recovered_mass")
    by_pathway = mass.groupby(["plume_source", "rate_kg_h", "pathway"])
    peak = by_pathway.peak_reduction_b12.mean()
    mean_mass = by_pathway.recovered_mass_share.mean()
    lowest_mass = by_pathway.recovered_mass_share.min()

    header = ["fields", "pathway"]
    for rate in ("1.5 t/h", "5 t/h"):
        header += [f"peak loss (%), {rate}", f"mass, mean (%), {rate}", f"mass, lowest (%), {rate}"]
    rows = [["", "", "1.5 t/h", "5 t/h"]]
    for source in ("MethaNet LES", "MicroHH", "WRF-LES", "Gaussian plume"):
        for pathway in (INJECTION_10M, AVERAGING_20M, RESPONSE_10M, SENSOR_CONSISTENT):
            first = source.removesuffix(" plume") if pathway == INJECTION_10M else ""
            row = [first, pathway]
            for rate in (1500, 5000):
                key = (source, rate, pathway)
                row += [percent(peak[key]), percent(mean_mass[key]), percent(lowest_mass[key])]
            rows.append(row)
    return header, rows


def main_contrasts():
    differences = read_results(INJECTION, "differences")
    return differences[differences.contrast == MAIN_CONTRAST]


def table_s5():
    contrasts = main_contrasts()
    main = contrasts[(contrasts.experiment == "main") & (contrasts.subset_type == "all")].set_index(
        "measure"
    )
    header = [
        "definition",
        "10 m (%)",
        "sensor-consistent (%)",
        "difference (points)",
        "95% interval",
    ]
    rows = []
    for label, measure in DEFINITIONS.items():
        row = main.loc[measure]
        rows.append(
            [
                label,
                percent(row["first"]),
                percent(row["second"]),
                percent(row.estimate),
                percent_interval(row.low, row.high),
            ]
        )
    return header, rows


def contrast_row(label, row):
    return [
        label,
        count(row.site_regime_pairs),
        percent(row["first"]),
        percent(row["second"]),
        percent(row.estimate),
        percent_interval(row.low, row.high),
    ]


def table_s7():
    localized = main_contrasts().query("measure == 'localized'")
    whole = localized[localized.subset_type == "all"]
    subsets = localized[
        (localized.experiment == "main") & (localized.subset_type == "subset")
    ].set_index("subset")

    header = [
        "condition",
        "images",
        "10 m (%)",
        "sensor-consistent (%)",
        "difference (points)",
        "95% interval",
    ]
    rows = [section("Emission rate, plume source, and absorption", 6)]
    for condition in CONDITIONS:
        chosen = whole[whole.experiment == condition["experiment"]]
        if "rate_kg_h" in condition:
            chosen = chosen[chosen.rate_kg_h == condition["rate_kg_h"]]
        rows.append(contrast_row(condition["label"], chosen.squeeze()))
    rows.append(section("Subsets of the main analysis", 6))
    for label, subset in SUBSETS.items():
        rows.append(contrast_row(label, subsets.loc[subset]))
    return header, rows


def difference_label(difference):
    first, second = difference.split(" - ")
    return f"{IMAGE_LABELS[first]} - {IMAGE_LABELS[second]}"


def table_s9():
    stored = read_results("04_texture_controls", "shares_and_differences").query(
        "measure == 'localized'"
    )
    shares = stored[stored.kind == "share"].set_index("image")
    rows = [section("Localized detections", 3)]
    for image, label in IMAGE_LABELS.items():
        rows.append([label, count(shares.images[image]), percent(shares.estimate[image])])
    rows.append(section("Paired differences (points) with 95% interval", 3))
    for row in stored[stored.kind == "difference"].itertuples():
        value = percent_with_interval(row.estimate, row.low, row.high)
        rows.append([difference_label(row.image), count(row.images), value])
    return ["images", "number", "value (%)"], rows
