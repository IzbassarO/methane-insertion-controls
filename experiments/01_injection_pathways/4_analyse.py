"""Injection experiment, step 4: shares of localized plumes, differences between pathways, tests.

Reads   data/results/01_injection_pathways/scores.csv.gz and design.csv.gz,
        data/image_lists/injection_sites.csv and plume_fields.csv
Writes  differences.csv, hypotheses.csv, shares.csv, nothing_added.csv,
        instrument_response_checks.csv, images_left_out.csv in data/results/01_injection_pathways
Gives   Figures 2, S3 and S4, Tables S5 and S7, the first part of Table S6, and the numbers of
        Sections S5 and S8.1.
"""
import numpy as np
import pandas as pd

from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    NOTHING_ADDED,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.stats.crossed_bootstrap import (
    bootstrap_means,
    groups_of_sites,
    interval,
    load_scores,
    paired_difference,
    share_with_interval,
    site_by_regime,
)
from insertion_controls.stats.detection_curves import REGIMES as FIVE_REGIMES
from insertion_controls.stats.holm import holm

RESULTS = results("01_injection_pathways")

# Smallest difference that the primary hypothesis claims, and the one-sided level of all tests.
PRIMARY_MARGIN = 0.10
LEVEL = 0.025

LOCALIZED = "localized"
# Column of scores.csv.gz -> name in the tables. The first is the measure of the article.
MEASURES = {
    LOCALIZED: "localized",
    "alert": "alert",
    "localized_best_reference_map": "localized in the map of the best reference",
    "localized_mean_of_five": "localized with the mean of five scores",
}
PAIRS = [
    (INJECTION_10M, SENSOR_CONSISTENT),
    (INJECTION_10M, RESPONSE_10M),
    (INJECTION_10M, AVERAGING_20M),
    (RESPONSE_10M, SENSOR_CONSISTENT),
    (AVERAGING_20M, SENSOR_CONSISTENT),
]
MAIN_PAIR = PAIRS[:1]

# The conditions below were run in five of the ten wind regimes only.
ABSORPTION_SCENARIOS = ["absorption x0.8", "absorption x1.2", "absorption, whole column"]
RESPONSE_CHECKS = [
    "instrument response, width x0.85",
    "instrument response, width x1.15",
    "instrument response and 20 m averaging twice",
]
# Experiments with at least two pathways, in the order of the tables.
COMPARED_EXPERIMENTS = [
    "absorption, whole column",
    "absorption x0.8",
    "absorption x1.2",
    "emission rate",
    "Gaussian plume",
    "main",
    "MicroHH",
    "source offset",
    "WRF-LES",
]


def compare_pathways(scores, subset_type, subset, pairs, measures=(LOCALIZED,)):
    """Rows of differences.csv for one selection of images."""
    available = set(scores["pathway"])
    rows = []
    for first, second in pairs:
        if not {first, second} <= available:
            continue
        for measure in measures:
            row = {
                "experiment": scores["experiment"].iloc[0],
                "rate_kg_h": scores["rate_kg_h"].iloc[0],
                "subset_type": subset_type,
                "subset": subset,
            }
            row.update(paired_difference(scores, first, second, measure))
            row["measure"] = MEASURES[measure]
            rows.append(row)
    return rows


def subsets_of_sites(scores):
    """Name of a subset -> rows of the main experiment that belong to it."""
    sites = scores.drop_duplicates("site")
    largest_group = sites["spatial_group"].value_counts().idxmax()
    in_largest_group = scores["spatial_group"] == largest_group
    new_to_network = scores["new_to_network"].astype(bool)
    in_united_states = scores["country"] == "United States of America"
    bright = scores["median_b12_reflectance"] > sites["median_b12_reflectance"].median()
    mottled = scores["surface_texture"] > sites["surface_texture"].median()
    return {
        "all sites": scores["run"] >= 0,
        "209 sites of an earlier experiment": scores["sample"] == "209 sites",
        "133 sites of an earlier experiment": scores["sample"] == "133 sites",
        "32 further sites": scores["sample"] == "32 further sites",
        "without the largest 50 km group": ~in_largest_group,
        "largest 50 km group": in_largest_group,
        "Sentinel-2A": scores["satellite"] == "S2A",
        "Sentinel-2B": scores["satellite"] == "S2B",
        "not seen in network training": new_to_network,
        "seen or next to seen": ~new_to_network,
        "United States": in_united_states,
        "other countries": ~in_united_states,
        "bright surface": bright,
        "dark surface": ~bright,
        "mottled surface": mottled,
        "smooth surface": ~mottled,
    }


def compare_source_positions(scores, subset_type):
    """10 m minus sensor-consistent injection for each position of the source in a 20 m pixel."""
    rows = []
    for (row_m, column_m), images in scores.groupby(["offset_row", "offset_col"]):
        position = f"{row_m:g} m, {column_m:g} m"
        rows += compare_pathways(images, subset_type, position, MAIN_PAIR)
    return rows


def difference_table(scores):
    rows = []
    for experiment in COMPARED_EXPERIMENTS:
        for _, images in scores[scores["experiment"] == experiment].groupby("rate_kg_h"):
            rows += compare_pathways(images, "all", "", PAIRS, MEASURES)
            if images["wind_regime"].nunique() > 1:
                for regime, images_of_regime in images.groupby("wind_regime"):
                    rows += compare_pathways(images_of_regime, "regime", regime, PAIRS)

    main = scores[scores["experiment"] == "main"]
    for name, selected in subsets_of_sites(main).items():
        rows += compare_pathways(main[selected], "subset", name, PAIRS)
    rows += compare_source_positions(scores[scores["experiment"] == "source offset"], "phase")
    rows += compare_source_positions(main, "offset")
    five_regimes = main[main["wind_regime"].isin(FIVE_REGIMES)]
    rows += compare_pathways(
        five_regimes, "five regimes", "reference for the sensitivity runs", MAIN_PAIR, MEASURES
    )

    table = pd.DataFrame(rows)
    several_regimes = table["wind_regimes"] > 1
    table["interval_covers"] = np.where(several_regimes, "sites and fields", "sites only")
    fields = pd.read_csv(IMAGE_LISTS / "plume_fields.csv")
    speed = fields.groupby("wind_regime")["transport_speed_m_s"].mean()
    is_one_regime = table["subset_type"] == "regime"
    table["transport_speed_m_s"] = table["subset"].where(is_one_regime).map(speed)
    return table


def response_minus_sampling(main):
    """Secondary hypothesis S3: does the instrument response cost more than 20 m sampling?"""
    injection = site_by_regime(main, INJECTION_10M, LOCALIZED)
    response = site_by_regime(main, RESPONSE_10M, LOCALIZED).to_numpy()
    consistent = site_by_regime(main, SENSOR_CONSISTENT, LOCALIZED).to_numpy()
    effect_of_response = injection.to_numpy() - response
    effect_of_sampling = response - consistent
    excess = effect_of_response - effect_of_sampling
    means = bootstrap_means([excess], groups_of_sites(main, injection.index))[0]
    return {
        "contrast": f"({INJECTION_10M} - {RESPONSE_10M}) - ({RESPONSE_10M} - {SENSOR_CONSISTENT})",
        "measure": LOCALIZED,
        "site_regime_pairs": int(np.isfinite(excess).sum()),
        **interval(means, excess.shape[1]),
    }


def weakest_absorption_scenario(scores):
    """S5 claims a difference in all three scenarios, so the one with the largest p value counts."""
    rows = []
    for scenario in ABSORPTION_SCENARIOS:
        images = scores[scores["experiment"] == scenario]
        row = paired_difference(images, INJECTION_10M, SENSOR_CONSISTENT, LOCALIZED)
        rows.append({**row, "note": scenario})
    return max(rows, key=lambda row: row["p_one_sided"])


def hypothesis_table(scores):
    """The primary hypothesis and the five secondary ones with Holm correction."""
    main = scores[scores["experiment"] == "main"]
    microhh = scores[scores["experiment"] == "MicroHH"]
    primary = paired_difference(
        main, INJECTION_10M, SENSOR_CONSISTENT, LOCALIZED, limit=PRIMARY_MARGIN
    )
    primary = {
        "hypothesis": "H1",
        "limit": PRIMARY_MARGIN,
        **primary,
        "p_holm": primary["p_one_sided"],
        "confirmed": primary["low"] > PRIMARY_MARGIN,
        "direction_reproduced": primary["low"] > 0,
    }

    secondary = {
        "S1": paired_difference(main, INJECTION_10M, RESPONSE_10M, LOCALIZED),
        "S2": paired_difference(main, INJECTION_10M, AVERAGING_20M, LOCALIZED),
        "S3": response_minus_sampling(main),
        "S4": paired_difference(microhh, INJECTION_10M, SENSOR_CONSISTENT, LOCALIZED),
        "S5": weakest_absorption_scenario(scores),
    }
    adjusted = holm([row["p_one_sided"] for row in secondary.values()])
    rows = [primary]
    for (name, row), p_holm in zip(secondary.items(), adjusted):
        decision = {"p_holm": p_holm, "confirmed": p_holm < LEVEL}
        rows.append({"hypothesis": name, "limit": 0.0, **row, **decision})
    return pd.DataFrame(rows)


def response_check_table(scores):
    """10 m injection of the main experiment minus sensor-consistent with a changed response."""
    in_five_regimes = scores["wind_regime"].isin(FIVE_REGIMES)
    main = scores[(scores["experiment"] == "main") & in_five_regimes]
    injection = site_by_regime(main, INJECTION_10M, LOCALIZED)
    rows = []
    for experiment in ["main", *RESPONSE_CHECKS]:
        images = main if experiment == "main" else scores[scores["experiment"] == experiment]
        reference, changed = injection.align(
            site_by_regime(images, SENSOR_CONSISTENT, LOCALIZED), join="inner"
        )
        difference = (reference - changed).to_numpy()
        means = bootstrap_means([difference], groups_of_sites(main, reference.index))[0]
        row = interval(means, difference.shape[1])
        row = {"difference_to_main" if k == "estimate" else k: v for k, v in row.items()}
        share = np.nanmean(changed)
        rows.append({"experiment": experiment, "localized_sensor_consistent": share, **row})
    return pd.DataFrame(rows)


def nothing_added_table(scores):
    unchanged = scores[scores["experiment"] == "nothing added"]
    rows = []
    for measure, name in MEASURES.items():
        # Unchanged images are listed under 10 m injection with a rate of 0 kg/h.
        table = site_by_regime(unchanged, INJECTION_10M, measure)
        means = bootstrap_means([table.to_numpy()], groups_of_sites(unchanged, table.index))[0]
        rows.append({"measure": name, **interval(means, table.shape[1])})
    return pd.DataFrame(rows)


def share_table(scores):
    """Share of localized plumes for each pathway alone, with intervals for the figures."""
    order = [INJECTION_10M, AVERAGING_20M, SENSOR_CONSISTENT, RESPONSE_10M]
    main = scores[scores["experiment"] == "main"]
    selections = [("all", main)]
    for experiment in ["MicroHH", "WRF-LES", "Gaussian plume"]:
        selections.append(("all", scores[scores["experiment"] == experiment]))
    selections.append(("five regimes", main[main["wind_regime"].isin(FIVE_REGIMES)]))
    for _, images in scores[scores["experiment"] == "emission rate"].groupby("rate_kg_h"):
        selections.append(("all", images))

    rows = []
    for subset, images in selections:
        for pathway in order:
            if pathway in set(images["pathway"]):
                rows.append(share_row(images, subset, pathway, pathway, LOCALIZED))
    unchanged = scores[scores["experiment"] == "nothing added"]
    for measure in [LOCALIZED, "alert"]:
        rows.append(share_row(unchanged, "all", INJECTION_10M, NOTHING_ADDED, measure))
    return pd.DataFrame(rows)


def share_row(images, subset, pathway, name, measure):
    table = site_by_regime(images, pathway, measure)
    return {
        "experiment": images["experiment"].iloc[0],
        "rate_kg_h": images["rate_kg_h"].iloc[0],
        "subset": subset,
        "pathway": name,
        "measure": measure,
        **share_with_interval(table, groups_of_sites(images, table.index)),
    }


def left_out_table(scores):
    """Images that were planned but not scored, because clouds covered too much of the plume."""
    design = pd.read_csv(RESULTS / "design.csv.gz")
    left_out = design[~design["run"].isin(scores["run"])]
    counts = left_out.groupby(["experiment", "wind_regime"]).size()
    table = counts.rename("images_left_out").reset_index()
    return table.sort_values("experiment", key=lambda names: names.str.lower(), kind="stable")


def interval_with_fixed_regimes(scores):
    """Primary contrast if the ten wind regimes are taken as fixed and only sites are resampled."""
    main = scores[scores["experiment"] == "main"]
    injection = site_by_regime(main, INJECTION_10M, LOCALIZED)
    difference = (injection - site_by_regime(main, SENSOR_CONSISTENT, LOCALIZED)).to_numpy()
    groups = groups_of_sites(main, injection.index)
    means = bootstrap_means([difference], groups, resample_regimes=False)[0]
    return np.percentile(means[1:], [2.5, 97.5])


def main():
    scores = load_scores()
    tables = {
        "differences.csv": difference_table(scores),
        "hypotheses.csv": hypothesis_table(scores),
        "instrument_response_checks.csv": response_check_table(scores),
        "nothing_added.csv": nothing_added_table(scores),
        "shares.csv": share_table(scores),
        "images_left_out.csv": left_out_table(scores),
    }
    for name, table in tables.items():
        table.round(6).to_csv(RESULTS / name, index=False)
        print(f"{name}: {len(table)} rows")
    low, high = interval_with_fixed_regimes(scores)
    print(f"primary contrast, wind regimes fixed: {100 * low:.1f} to {100 * high:.1f} points")


if __name__ == "__main__":
    main()
