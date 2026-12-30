"""Train the nine networks of the training experiment (about 30 hours on the computer of the study).

First the learning rate is chosen on the validation images from three short runs without
insertion. Then the three variants (no insertion, 10 m insertion, 20 m-grid insertion) are
trained with three seeds each. Reads the images of 1_download_images.py. Writes to
work/08_training/: the weights after every epoch, training_log.jsonl, learning_rate.csv and
learning_rate_scores.csv; the tables of the study are in data/results/08_training/. If the
program is interrupted, start it again: it continues after the last finished epoch. Supports the
Supporting Information, Section "Training experiment" and Table S18.
"""

import json
import time
from collections import Counter

import pandas as pd
import torch
from marss2l.loss import DeltaXCH4Loss
from torch.utils.data import DataLoader

from insertion_controls.archive.training_images import load_images, load_plumes
from insertion_controls.detectors.marss2l import DEVICE
from insertion_controls.detectors.trained_networks import (
    STARTING_WEIGHTS,
    load_for_training,
    score_annotated_images,
)
from insertion_controls.detectors.training_runs import (
    RUNS,
    epochs_of_all_runs,
    run_folder,
    weights_after_epoch,
)
from insertion_controls.injection.training_insertion import EXAMPLE_KINDS, TrainingImages
from insertion_controls.names import NO_INSERTION
from insertion_controls.paths import work
from insertion_controls.stats.finite import finite
from insertion_controls.stats.registered_rules import average_precision, choose_learning_rate

OUTPUT = work("08_training")
EXAMPLES_PER_EPOCH = 20_000
BATCH_SIZE = 16
STEPS_PER_EPOCH = EXAMPLES_PER_EPOCH // BATCH_SIZE

LEARNING_RATES = (5e-5, 1.5e-4, 5e-4)
LEARNING_RATE_SEED = 100
LEARNING_RATE_EPOCHS = 2


def main():
    images = load_images("train")
    plumes = load_plumes(images)
    learning_rate = learning_rate_from_validation(images, plumes)
    for run, settings in RUNS.items():
        train(
            run,
            settings["training"],
            settings["seed"],
            learning_rate,
            epochs_of_all_runs(),
            images,
            plumes,
        )


def learning_rate_from_validation(images, plumes):
    """Largest of the three rates whose average precision is at most 0.01 below the best."""
    trials = {}
    for rate in LEARNING_RATES:
        run = f"learning rate {rate:g}"
        train(run, NO_INSERTION, LEARNING_RATE_SEED, rate, LEARNING_RATE_EPOCHS, images, plumes)
        trials[rate] = weights_after_epoch(run, LEARNING_RATE_EPOCHS)

    score_file = OUTPUT / "learning_rate_scores.csv"
    if not score_file.exists():
        scores = score_annotated_images("val", trials)
        scores.rename(columns={"run": "learning_rate_run"}).to_csv(score_file, index=False)
    scores = pd.read_csv(score_file)

    precision = {
        rate: average_precision(trial.plume, trial.score)
        for rate, trial in scores.groupby("learning_rate_run")
    }
    chosen = choose_learning_rate(precision)
    table = pd.DataFrame(
        {
            "learning_rate": list(precision),
            "images": len(scores) // len(precision),
            "average_precision": list(precision.values()),
        }
    )
    table["chosen"] = table.learning_rate == chosen
    table.to_csv(OUTPUT / "learning_rate.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return chosen


def train(run, training, seed, learning_rate, epochs, images, plumes):
    """Train one network and save it after every epoch.

    A number that is not finite in an example, in the loss or in the weights stops the program.
    """
    network = load_for_training(STARTING_WEIGHTS)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    finished_epochs = continue_from_last_epoch(run, network, optimizer)
    if finished_epochs >= epochs:
        return
    print(f"{run}: epochs {finished_epochs + 1} to {epochs}", flush=True)

    examples = TrainingImages(training, seed, images, plumes, examples=epochs * EXAMPLES_PER_EPOCH)
    # No shuffling: the content of an example is random already and follows from its number.
    numbers = range(finished_epochs * EXAMPLES_PER_EPOCH, epochs * EXAMPLES_PER_EPOCH)
    batches = iter(
        DataLoader(
            examples, batch_size=BATCH_SIZE, sampler=numbers, num_workers=3, prefetch_factor=4
        )
    )
    loss_function = DeltaXCH4Loss(weight_by_ch4=True, pos_weight=10.0, device=DEVICE)
    network.train()
    for epoch in range(finished_epochs + 1, epochs + 1):
        start = time.time()
        mean_loss, kinds = train_one_epoch(network, optimizer, loss_function, batches)
        finite(network.state_dict(), f"weights of {run} after epoch {epoch}")
        save(run, epoch, network, optimizer)
        write_log(
            {
                "run": run,
                "seed": seed,
                "rate": learning_rate,
                "examples_per_epoch": EXAMPLES_PER_EPOCH,
                "epoch": epoch,
                "seconds": round(time.time() - start, 1),
                "mean_loss": mean_loss,
                **kinds,
            }
        )


def train_one_epoch(network, optimizer, loss_function, batches):
    """Mean loss, and how many examples of each kind were seen."""
    total_loss, kinds = 0.0, Counter()
    for _ in range(STEPS_PER_EPOCH):
        network_input, plume_mask, methane, kind = next(batches)
        loss = loss_of_batch(network, loss_function, network_input, plume_mask, methane)
        finite(loss, "training loss")
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
        kinds.update(EXAMPLE_KINDS[number] for number in kind.tolist())
    return total_loss / STEPS_PER_EPOCH, {
        name: kinds[name] for name in EXAMPLE_KINDS if kinds[name]
    }


def loss_of_batch(network, loss_function, network_input, plume_mask, methane):
    prediction = network({"y_context_ls0_0": network_input.to(DEVICE)})
    return loss_function(target=plume_mask.to(DEVICE), pred=prediction, ch4=methane.to(DEVICE))


def continue_from_last_epoch(run, network, optimizer):
    """Load the state of an interrupted run and return its number of finished epochs."""
    state_file = run_folder(run) / "state.pt"
    if not state_file.exists():
        return 0
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    network.load_state_dict(state["network"])
    optimizer.load_state_dict(state["optimizer"])
    return state["epoch"]


def save(run, epoch, network, optimizer):
    """Weights of this epoch, and the state of the optimizer to continue from here."""
    run_folder(run).mkdir(parents=True, exist_ok=True)
    weights = {name: values.detach().cpu() for name, values in network.state_dict().items()}
    write_completely({"model_state_dict": weights}, weights_after_epoch(run, epoch))
    state = {"network": weights, "optimizer": optimizer.state_dict(), "epoch": epoch}
    write_completely(state, run_folder(run) / "state.pt")


def write_completely(content, file):
    """An interruption during writing must not leave a broken file under the final name."""
    unfinished = file.with_name(file.name + ".part")
    torch.save(content, unfinished)
    unfinished.rename(file)


def write_log(entry):
    print(entry, flush=True)
    with open(OUTPUT / "training_log.jsonl", "a") as log:
        log.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
