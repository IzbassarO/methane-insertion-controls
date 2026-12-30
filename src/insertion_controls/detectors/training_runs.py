"""Names and files of the nine runs of the training experiment.

One run is one variant of insertion with one seed. This module needs neither torch nor marss2l,
so that the stored scores can be analysed without them.
"""

import json

import pandas as pd

from insertion_controls.names import TRAINING_VARIANTS
from insertion_controls.paths import results, work

SEEDS = (101, 102, 103)
RUNS_FOLDER = work("08_training") / "runs"


def run_name(training, seed):
    """Name of a run in the tables, for example "10 m insertion, seed 101"."""
    return f"{training}, seed {seed}"


# In the order of the training: all variants of one seed, then the next seed.
RUNS = {
    run_name(training, seed): {"training": training, "seed": seed}
    for seed in SEEDS
    for training in TRAINING_VARIANTS
}


def epochs_of_all_runs():
    """Length of the training in epochs of 20,000 examples.

    The registered plan derived it from the computing time (`number_of_epochs` in
    stats/registered_rules.py). The stored result is used here, so that a repetition on another
    computer trains equally long.
    """
    return json.loads((results("08_training") / "number_of_epochs.json").read_text())["epochs"]


def run_folder(run):
    return RUNS_FOLDER / run.replace(",", "").replace(" ", "_")


def weights_after_epoch(run, epoch):
    return run_folder(run) / f"epoch_{epoch:02d}.ckpt"


def final_weights():
    """{run: weights after the last epoch}.

    Stops if a run is not finished: none was scored before all were.
    """
    epochs = epochs_of_all_runs()
    files = {run: weights_after_epoch(run, epochs) for run in RUNS}
    missing = [run for run, file in files.items() if not file.exists()]
    if missing:
        raise FileNotFoundError(
            f"not trained yet: {'; '.join(missing)}. Run experiments/08_training/3_train.py"
        )
    return files


def overpasses_with_ten_references():
    """The 80 overpasses with a release and 49 without one that have ten earlier references."""
    table = pd.read_csv(
        results("02_metered_releases") / "scores_metered_overpasses.csv", low_memory=False
    )
    # The table repeats each overpass for several rules and thresholds; one row of each is enough
    # here.
    scored = table[
        table.skipped.isna()
        & (table.references == "earlier references only")
        & (table.rule == "best single reference")
        & (table.threshold_type == "threshold 0.5")
    ]
    overpasses = scored[["data_source", "overpass", "site", "date", "status", "rate_kg_h"]]
    return overpasses.fillna({"rate_kg_h": 0.0}).reset_index(drop=True)
