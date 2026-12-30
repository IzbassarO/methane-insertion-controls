"""Tables S19 and S20: the nine training runs and the means of three seeds."""

from insertion_controls.names import (
    INSERTION_10M,
    INSERTION_20M_GRID,
    NO_INSERTION,
    TRAINING_VARIANTS,
)
from tables.layout import estimate_with_interval, number, percent, read_results, section

RUN_COLUMNS = {
    "localized: nothing added": "nothing added",
    "localized: incompatible texture": "incompatible texture",
    "localized: sensor-consistent": "sensor-consistent",
    "localized: 10 m injection": "10 m injection",
    "real_plumes_found": "real plumes, all sites",
    "real_plumes_found_new_sites": "real plumes, new sites",
}
CONDITIONS = {
    "nothing added": "nothing added",
    "compatible texture": "compatible texture",
    "shifted texture": "shifted texture",
    "incompatible texture": "incompatible texture",
    "texture outside both grids": "texture outside both grids",
    "sensor-consistent": "sensor-consistent plume",
    "10 m response": "10 m response",
    "10 m injection": "10 m injection",
}
PLUMES = {"all sites": "all 1073 plumes", "new sites": "112 plumes at new sites"}
MEANS_AND_DIFFERENCES = {
    NO_INSERTION: "no insertion (N)",
    INSERTION_10M: "10 m insertion (T)",
    INSERTION_20M_GRID: "20 m-grid insertion (S)",
    f"{INSERTION_10M} - {NO_INSERTION}": "T - N",
    f"{INSERTION_20M_GRID} - {NO_INSERTION}": "S - N",
    f"{INSERTION_10M} - {INSERTION_20M_GRID}": "T - S",
}


def table_s19():
    runs = read_results("08_training", "runs")
    header = ["insertion in training", "seed"] + list(RUN_COLUMNS.values())
    header += ["average precision", "threshold", "false alarms at 0.5"]
    rows = []
    for training in TRAINING_VARIANTS:
        for _, run in runs[runs.training == training].sort_values("seed").iterrows():
            row = [training, str(run.seed)] + [percent(run[column]) for column in RUN_COLUMNS]
            row += [
                number(run.average_precision, 3),
                number(run.threshold_5_percent_false_alarms, 2),
            ]
            rows.append(row + [percent(run["false_alarms_at_0.5"])])
    return header, rows


def rows_of_means(stored, labels, column):
    indexed = stored.set_index([column, "training"])
    rows = []
    for name, label in labels.items():
        rows.append(
            [label]
            + [estimate_with_interval(indexed.loc[(name, item)]) for item in MEANS_AND_DIFFERENCES]
        )
    return rows


def table_s20():
    textures = read_results("08_training", "textures_means_of_seeds")
    textures = textures[(textures.measure == "localized") & (textures.threshold == "0.5")]
    rows = [section("Localized detections in 373 images, threshold 0.5", 7)]
    rows += rows_of_means(textures, CONDITIONS, "condition")
    rows += [section("Annotated real plumes found at 5% false alarms", 7)]
    rows += rows_of_means(
        read_results("08_training", "annotated_plumes_means_of_seeds"), PLUMES, "sites"
    )
    return [""] + list(MEANS_AND_DIFFERENCES.values()), rows
