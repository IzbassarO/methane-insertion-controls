"""Tables S1 to S3: selection of sites, countries, and methane fields."""

import pandas as pd

from insertion_controls.paths import IMAGE_LISTS
from tables.layout import Cell, count, number, rounded, section

ARCHIVE_STEPS = [
    "Sentinel-2 sites with images in 2024",
    "onshore",
    "not used in earlier work of this project",
    "at least 3 km from every site used before",
]
STEPS_209_SITES = ARCHIVE_STEPS + [
    "a date with at least 10 references within 120 days",
    "a date with at least 10 earlier references",
    "one site per group closer than 2.83 km",
]
STEPS_133_SITES = ARCHIVE_STEPS + [
    "a date with at least 5 earlier references",
    "one site per group closer than 2.83 km",
]
STEPS_CATALOGED = [
    "plumes of at least 1 t/h cataloged since 2017",
    "Sentinel-2 Level-1C image within 60 min",
    "tile cloud cover below 40%",
    "at least 2.83 km from training and validation sites",
    "at least 3 km from all sites used above",
    "strongest plume per overpass, up to 3 overpasses per location",
]

SHORT_COUNTRY_NAMES = {
    "People's Republic of China": "China",
    "United States of America": "United States",
    "Iran (Islamic Republic of)": "Iran",
    "Syrian Arab Republic": "Syria",
}

FIELD_SOURCES = [
    {"source": "MethaNet LES", "reference": "MethaNetData", "cell_m": 5, "unit": "wind regimes"},
    {"source": "MicroHH", "reference": "MicroHHData", "cell_m": 1, "unit": "releases"},
    {"source": "WRF-LES", "reference": "WRFData", "cell_m": 20, "unit": "wind speeds"},
    {"source": "Gaussian plume", "reference": "own code", "cell_m": 5, "unit": "shape"},
]


def selection_rows(steps, table, first, second):
    # The list for the 209 sites has one more row, the calibration sites, which the article does
    # not print here.
    stored = pd.read_csv(IMAGE_LISTS / f"{table}.csv").head(len(steps))
    rows = []
    for step, places, areas in zip(steps, stored[first], stored[second], strict=True):
        rows.append([step, count(places), "" if pd.isna(areas) else count(areas)])
    return rows


def table_s1():
    header = ["criterion, applied in this order", "sites or plumes", "countries or locations"]
    rows = [section("Sample 1 (209 sites after image checks)", 3)]
    rows += selection_rows(STEPS_209_SITES, "selection_209_sites", "sites", "countries")
    rows += [section("Sample 2 (133 sites after image checks)", 3)]
    rows += selection_rows(STEPS_133_SITES, "selection_133_sites", "sites", "countries")
    title = "Field sample: plumes, locations (173 overpasses, 153 locations after image checks)"
    rows += [section(title, 3)]
    rows += selection_rows(STEPS_CATALOGED, "selection_cataloged", "plumes", "places")
    return header, rows


def table_s2():
    sites = (
        pd.read_csv(IMAGE_LISTS / "injection_sites.csv")
        .country.replace(SHORT_COUNTRY_NAMES)
        .value_counts()
    )
    cataloged = pd.read_csv(IMAGE_LISTS / "cataloged_by_country.csv")
    cataloged = cataloged.assign(country=cataloged.country.replace(SHORT_COUNTRY_NAMES)).set_index(
        "country"
    )
    countries = pd.DataFrame(
        {"sites": sites, "locations": cataloged.places, "overpasses": cataloged.overpasses}
    )
    countries = countries.fillna(0).astype(int).sort_values(["sites", "locations"], ascending=False)

    cells = []
    for country, row in countries.iterrows():
        cells.append([country, count(row.sites), count(row.locations), count(row.overpasses)])
    half = (len(cells) + 1) // 2
    right = cells[half:] + [[""] * 4] * (2 * half - len(cells))
    columns = [
        "country",
        "sites",
        "locations with cataloged plumes",
        "overpasses near cataloged plumes",
    ]
    return columns * 2, [a + b for a, b in zip(cells[:half], right)]


def table_s3():
    fields = pd.read_csv(IMAGE_LISTS / "plume_fields.csv")
    header = [
        "source",
        "reference",
        "cell (m)",
        "independent units",
        "fields used",
        "transport speed (m/s)",
    ]
    rows = []
    for source in FIELD_SOURCES:
        chosen = fields[fields.plume_source == source["source"]]
        units = chosen.wind_regime.nunique()
        slowest, fastest = chosen.transport_speed_m_s.min(), chosen.transport_speed_m_s.max()
        speed = number(slowest, 2)
        if fastest > slowest:
            speed = Cell(f"{rounded(slowest, 2)}–{rounded(fastest, 2)}", (slowest, fastest))
        rows.append(
            [
                source["source"].removesuffix(" plume"),
                source["reference"],
                str(source["cell_m"]),
                Cell(f"{units} {source['unit']}", (units,)),
                count(len(chosen)),
                speed,
            ]
        )
    return header, rows
