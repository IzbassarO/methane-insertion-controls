"""Figure 5: registered experiments with textures and with training.

Reads the shares in data/results/05_grid_shift and 06_other_sites and the training runs in
data/results/08_training. Writes work/figures/Figure_5.pdf and data/source_data/Figure_5a.csv
(shift of the 20 m grid), Figure_5b.csv (302 other sites), Figure_5c.csv (textures and plumes after
training) and Figure_5d.csv (annotated real plumes found after training).
"""
import pandas as pd

import style
from insertion_controls.names import (
    COMPATIBLE_TEXTURE, INCOMPATIBLE_TEXTURE, INJECTION_10M, INSERTION_10M, INSERTION_20M_GRID,
    MARS_S2L_WITHOUT_SIMULATION, NO_INSERTION, NOTHING_ADDED, PUBLISHED_NETWORK, SENSOR_CONSISTENT,
    SHIFTED_TEXTURE)
from insertion_controls.paths import results
from style import BLUE, FULL_WIDTH, GREY, LIGHT, NAVY, ORANGE, select

TRAINING = results("08_training")
PERCENT_AXIS = {"xlim": (-2, 102), "xticks": (0, 25, 50, 75, 100)}

CONDITIONS = [
    {"label": "Nothing added", "condition": NOTHING_ADDED},
    {"label": "Compatible texture", "condition": COMPATIBLE_TEXTURE},
    {"label": "same, amplitude × 1.66", "condition": f"{COMPATIBLE_TEXTURE}, amplified"},
    {"label": "Shifted texture", "condition": SHIFTED_TEXTURE},
    {"label": "same, amplitude × 1.66", "condition": f"{SHIFTED_TEXTURE}, amplified"},
    {"label": "Incompatible texture", "condition": INCOMPATIBLE_TEXTURE},
    {"heading": "With methane, 1.5 t h$^{-1}$:"},
    {"label": "Sensor-consistent injection", "condition": SENSOR_CONSISTENT},
    {"label": "same, 20 m grid shifted", "condition": f"{SENSOR_CONSISTENT}, shifted 20 m grid"},
    {"label": "10 m injection", "condition": INJECTION_10M},
]

NETWORKS = {
    PUBLISHED_NETWORK: {"color": ORANGE, "marker": "o", "filled": True, "shift": 0.17},
    MARS_S2L_WITHOUT_SIMULATION: {"color": BLUE, "marker": "s", "filled": False, "shift": -0.17},
}

TRAINED_NETWORKS = [
    {"label": "Published network", "stored_as": PUBLISHED_NETWORK},
    {"label": "Starting network", "stored_as": MARS_S2L_WITHOUT_SIMULATION},
    {"label": "Retrained, no insertion", "training": NO_INSERTION},
    {"label": "Retrained, 10 m insertion", "training": INSERTION_10M},
    {"label": "Retrained, 20 m-grid insertion", "training": INSERTION_20M_GRID},
]

IMAGE_LOOKS = {
    INCOMPATIBLE_TEXTURE: {"color": NAVY, "marker": "o", "shift": 0.15},
    INJECTION_10M: {"color": ORANGE, "marker": "^", "shift": -0.15},
}

SITE_LOOKS = {
    "all sites": {"runs_column": "real_plumes_found", "color": BLUE, "filled": True,
                  "shift": 0.15},
    "new sites": {"runs_column": "real_plumes_found_new_sites", "color": GREY, "filled": False,
                  "shift": -0.15},
}


def draw_conditions(axes, shares, panel, with_labels):
    """Panels a and b: published network, and the version trained without simulated plumes."""
    shares = shares.set_index(["network", "condition"])
    top = len(CONDITIONS) - 1
    drawn = []
    for position, row in enumerate(CONDITIONS):
        height = top - position
        if "heading" in row:
            axes.axhline(height, color=LIGHT, lw=0.8)
            heading_height, heading = height, row["heading"]
            continue
        for network, look in NETWORKS.items():
            # Not every condition was scored at the other sites.
            if (network, row["condition"]) not in shares.index:
                continue
            values = shares.loc[(network, row["condition"])]
            style.point_with_interval(axes, height + look["shift"], values, look["color"],
                                      look["marker"], look["filled"], size=4.6, limits=(0, 100),
                                      clip_marker=False)
            drawn.append({"network": network, "condition": row["condition"], **values})
    axes.set(**PERCENT_AXIS)
    style.label_rows(axes, [row.get("label") for row in CONDITIONS])
    if with_labels:
        style.write_group_name(axes, heading_height, heading, color=GREY)
    else:
        axes.set_yticklabels([])
    axes.set_xlabel("Localized (%)")
    style.light_grid(axes, "x")

    drawn = pd.DataFrame(drawn)
    source = drawn[["network", "condition", "images"]].assign(localized_images=drawn["count"])
    style.save_source_data(source.join(style.interval_in_percent(drawn)), panel)


def draw_single_runs(axes, height, shares, marker, color, size, **options):
    axes.plot(100 * shares, [height] * len(shares), marker, mfc="none", mec=color, mew=0.6, ms=size,
              zorder=4, **options)


def run_columns(runs, column):
    """Values of single training runs as columns for the source data."""
    return {f"seed_{row.seed}_percent": round(100 * row[column], 4) for _, row in runs.iterrows()}


def draw_images_after_training(axes, grid_shift, runs):
    """Panel c: incompatible texture without methane, and 10 m injection."""
    before = grid_shift.set_index(["network", "condition"])
    means = pd.read_csv(TRAINING / "textures_means_of_seeds.csv")
    means = select(means, measure="localized", threshold="0.5").set_index(["condition", "training"])
    top = len(TRAINED_NETWORKS) - 1
    drawn = []
    for position, network in enumerate(TRAINED_NETWORKS):
        for condition, look in IMAGE_LOOKS.items():
            height = top - position + look["shift"]
            single_runs = {}
            if "stored_as" in network:
                values = before.loc[(network["stored_as"], condition)]
            else:
                values = means.loc[(condition, network["training"])]
                runs_of_training = select(runs, training=network["training"])
                column = f"localized: {condition}"
                draw_single_runs(axes, height, runs_of_training[column], look["marker"],
                                 look["color"], 3.6, alpha=0.9)
                single_runs = run_columns(runs_of_training, column)
            style.point_with_interval(axes, height, values, look["color"], look["marker"],
                                      limits=(0, 100), clip_marker=False)
            drawn.append({"network": network["label"], "condition": condition, **values,
                          **single_runs})
    save_training_panel(drawn, ["network", "condition"], "localized", "5c")
    axes.legend([style.symbol("o", NAVY, 5), style.symbol("^", ORANGE, 5)],
                ["incompatible texture, no methane", "10 m injection"], loc="lower left",
                bbox_to_anchor=(-0.02, 1.02), ncols=1, labelspacing=0.2)


def draw_real_plumes_after_training(axes, runs):
    """Panel d: annotated real plumes found at 5% false alarms."""
    means = pd.read_csv(TRAINING / "annotated_plumes_means_of_seeds.csv")
    means = means.set_index(["sites", "training"])
    top = len(TRAINED_NETWORKS) - 1
    drawn = []
    for position, network in enumerate(TRAINED_NETWORKS):
        if "training" not in network:
            continue
        runs_of_training = select(runs, training=network["training"])
        for sites, look in SITE_LOOKS.items():
            height = top - position + look["shift"]
            values = means.loc[(sites, network["training"])]
            style.point_with_interval(axes, height, values, look["color"], "s", look["filled"],
                                      limits=(0, 100), clip_marker=False)
            draw_single_runs(axes, height, runs_of_training[look["runs_column"]], "s",
                             look["color"], 3)
            drawn.append({"network": network["label"], "sites": sites, **values,
                          **run_columns(runs_of_training, look["runs_column"])})
    save_training_panel(drawn, ["network", "sites"], "real_plumes_found", "5d")
    axes.legend([style.symbol("s", BLUE, 5), style.symbol("s", GREY, 5, mfc="white")],
                ["all test sites", "sites absent from training"], loc="upper left",
                bbox_to_anchor=(0.0, 0.97), ncols=1, labelspacing=0.2)


def save_training_panel(drawn, keys, name, panel):
    drawn = pd.DataFrame(drawn)
    seeds = [column for column in drawn.columns if column.startswith("seed_")]
    source = drawn[keys].join(style.interval_in_percent(drawn, name)).join(drawn[seeds])
    style.save_source_data(source, panel)


def format_training_axes(axes, labels, x_label):
    top = len(TRAINED_NETWORKS) - 1
    axes.set(yticks=range(top, -1, -1), yticklabels=labels, ylim=(-0.6, top + 0.6), xlabel=x_label,
             **PERCENT_AXIS)
    axes.tick_params(axis="y", length=0)
    style.light_grid(axes, "x")


def main():
    grid_shift = select(pd.read_csv(results("05_grid_shift") / "shares.csv"), measure="localized")
    other_sites = pd.read_csv(results("06_other_sites") / "shares.csv")
    other_sites = select(other_sites, measure="localized", places="all")
    runs = pd.read_csv(TRAINING / "runs.csv")

    figure = style.plt.figure(figsize=(FULL_WIDTH, 5.6))
    axes_a = figure.add_axes((0.29, 0.55, 0.32, 0.375))
    axes_b = figure.add_axes((0.665, 0.55, 0.32, 0.375))
    axes_c = figure.add_axes((0.29, 0.075, 0.32, 0.31))
    axes_d = figure.add_axes((0.665, 0.075, 0.32, 0.31))

    draw_conditions(axes_a, grid_shift, "5a", with_labels=True)
    draw_conditions(axes_b, other_sites, "5b", with_labels=False)
    axes_a.set_title("Shift of the grid, 373 images", pad=4)
    axes_b.set_title("Other sites, 302 images", pad=4)
    figure.legend([style.symbol("o", ORANGE, 4.6), style.symbol("s", BLUE, 4.6, mfc="white")],
                  ["published network", "version trained without simulated plumes"],
                  loc="upper center", bbox_to_anchor=(0.64, 1.0), ncols=2, columnspacing=2)

    draw_images_after_training(axes_c, grid_shift, runs)
    draw_real_plumes_after_training(axes_d, runs)
    format_training_axes(axes_c, [network["label"] for network in TRAINED_NETWORKS],
                         "Localized (%), 373 images")
    format_training_axes(axes_d, [], "Annotated real plumes found (%)")

    style.panel_letter(axes_a, "a", -146, 4)
    style.panel_letter(axes_b, "b", -14, 4)
    style.panel_letter(axes_c, "c", -146, 4)
    style.panel_letter(axes_d, "d", -14, 4)
    style.save_figure(figure, "5")


if __name__ == "__main__":
    main()
