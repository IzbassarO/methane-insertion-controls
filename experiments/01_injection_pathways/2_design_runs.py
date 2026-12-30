"""Injection experiment, step 2: list of all images to be scored.

One row of the list is one image: a site, a plume field, an emission rate and a pathway. All
random choices are made here, before any image is scored.
Reads   data/image_lists/injection_sites.csv and plume_fields.csv
Writes  data/results/01_injection_pathways/design.csv.gz
Used by step 3 and by experiment 04; supports Section "Simulated Plumes and Injection Pathways".
"""
import numpy as np
import pandas as pd

from insertion_controls.injection.plumes_in_scenes import MAIN_RATE_KG_H, load_sites
from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import IMAGE_LISTS, results
from insertion_controls.stats.detection_curves import REGIMES as FIVE_REGIMES

SEED = 270103

ALL_PATHWAYS = [INJECTION_10M, AVERAGING_20M, SENSOR_CONSISTENT, RESPONSE_10M]
MAIN_PAIR = [INJECTION_10M, SENSOR_CONSISTENT]

# Positions of the source inside a 20 m pixel, in metres down and right from its corner.
STEPS_M = (2.5, 7.5, 12.5, 17.5)
OFFSETS = [(down, right) for down in STEPS_M for right in STEPS_M]
CORNER_OFFSETS = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
REGIMES_WITH_CORNER_OFFSETS = ["L03", "L07"]

OTHER_RATES_KG_H = [1000, 2000, 3000, 5000]
# Each site gets three of the eleven WRF winds; the choice moves on by one from site to site.
STEPS_BETWEEN_WRF_WINDS = (0, 4, 8)


def balanced_choice(items, count, random):
    """`count` items in random order; the numbers of uses differ by one at most."""
    rounds = count // len(items) + 1
    return np.concatenate([random.permutation(items) for _ in range(rounds)])[:count]


def choose_fields_and_offsets(fields, site_count):
    """For every wind regime: the plume field and the source position used at each site."""
    random = np.random.default_rng(SEED)
    field = {}
    for regime, members in fields.groupby("wind_regime"):
        field[regime] = balanced_choice(members["field"].to_numpy(), site_count, random)
    offset = {}
    for regime in field:
        numbers = balanced_choice(np.arange(len(OFFSETS)), site_count, random)
        offset[regime] = [OFFSETS[number] for number in numbers]
    return field, offset


def regimes_of_source(fields, plume_source):
    return sorted(fields.loc[fields["plume_source"] == plume_source, "wind_regime"].unique())


def plan_site(number, fields, chosen_field, chosen_offset):
    """All images of one site, as a list of rows without the name of the site."""
    rows = []

    def add(experiment, regime, rate, pathways, offset=None, **changed_settings):
        down, right = chosen_offset[regime][number] if offset is None else offset
        for pathway in pathways:
            row = {
                "experiment": experiment,
                "wind_regime": regime,
                "field": int(chosen_field[regime][number]),
                "rate_kg_h": rate,
                "pathway": pathway,
                "offset_row": down,
                "offset_col": right,
                "absorption_scenario": "lowest 500 m",
                "response_width_factor": 1.0,
                "extra_20m_averaging": 0.0,
            }
            rows.append({**row, **changed_settings})

    main_rate = MAIN_RATE_KG_H
    for regime in regimes_of_source(fields, "MethaNet LES"):
        add("main", regime, main_rate, ALL_PATHWAYS)
        # Without methane all pathways give the same image, so it is listed once.
        add("nothing added", regime, 0, [INJECTION_10M])

    for regime in FIVE_REGIMES:
        for rate in OTHER_RATES_KG_H:
            add("emission rate", regime, rate, MAIN_PAIR)
        # The absorption depends on cross-section x column, so a stronger or weaker absorption is
        # the same as a changed emission rate.
        for factor in (0.8, 1.2):
            add(f"absorption x{factor}", regime, main_rate * factor, MAIN_PAIR)
        add("absorption, whole column", regime, main_rate, MAIN_PAIR,
            absorption_scenario="whole column")
        for factor in (0.85, 1.15):
            add(f"instrument response, width x{factor}", regime, main_rate, [SENSOR_CONSISTENT],
                response_width_factor=factor)
        add("instrument response and 20 m averaging twice", regime, main_rate,
            [SENSOR_CONSISTENT], extra_20m_averaging=20.0)

    for regime in REGIMES_WITH_CORNER_OFFSETS:
        for offset in CORNER_OFFSETS:
            add("source offset", regime, main_rate, MAIN_PAIR, offset=offset)

    for regime in regimes_of_source(fields, "MicroHH"):
        add("MicroHH", regime, main_rate, ALL_PATHWAYS)

    wrf_winds = regimes_of_source(fields, "WRF-LES")
    for step in STEPS_BETWEEN_WRF_WINDS:
        add("WRF-LES", wrf_winds[(number + step) % len(wrf_winds)], main_rate, MAIN_PAIR)

    for regime in regimes_of_source(fields, "Gaussian plume"):
        add("Gaussian plume", regime, main_rate, ALL_PATHWAYS)
    return rows


def main():
    sites = load_sites()
    fields = pd.read_csv(IMAGE_LISTS / "plume_fields.csv")
    chosen_field, chosen_offset = choose_fields_and_offsets(fields, len(sites))

    rows = []
    for number, site in enumerate(sites["site"]):
        for row in plan_site(number, fields, chosen_field, chosen_offset):
            rows.append({"run": len(rows), "site": site, **row})
    design = pd.DataFrame(rows)

    # Without a time stamp in the gzip header the file is the same in every run.
    compression = {"method": "gzip", "mtime": 0}
    design.to_csv(results("01_injection_pathways") / "design.csv.gz", index=False,
                  compression=compression)
    counts = design.groupby(["experiment", "pathway"]).size().unstack(fill_value=0)
    print(counts, f"\n{len(design)} images, five network runs each")


if __name__ == "__main__":
    main()
