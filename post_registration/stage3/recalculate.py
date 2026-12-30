"""Independent recalculation of the Stage 3 tables from the raw scores only.

Written from the text of PROTOCOL_v2.md (sections 3, 8, 9) and CHOICES.md, without reading or importing the main analysis.
Added later by a reader of the main analysis, before any score of the nine runs existed: the intervals of single runs, of textures at the
own threshold (held fixed, as for the releases) and of new sites, and the order of new sites with --small. Nothing else was changed.
All shares are ratios of whole numbers and all draws are sums of whole numbers, so no floating point matrix product is used.

Usage: sh task10/run.sh task10/stage3/recalculate.py <input folder> <output folder> [--small]
       sh task10/run.sh task10/stage3/recalculate.py --check        (only the self-check with hand-calculated examples)
--small relaxes the expected numbers of rows, for the miniature files: ids from val.csv, three consecutive ids = one group,
every second id, from the first on, = a new site, and the time rule is skipped if there is no clock.json.
"""
import argparse
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [101, 102, 103]
NAMES = [f"{variant}_{seed}" for seed in SEEDS for variant in ("N", "D10", "C20")]
CONDITIONS = ["nothing", "compatible", "shifted", "incompatible", "outside both", "10 m injection", "10 m response", "sensor-consistent"]
CONTRASTS = [("N", None), ("D10", None), ("C20", None), ("D10", "C20"), ("D10", "N"), ("C20", "N")]
SETS = np.array(list(itertools.combinations(range(10), 5)))
DRAWS = 20_000
SEED = 5_081_977  # own seed, not one of the seeds of the protocol


def need(ok, message):
    if not ok:
        raise SystemExit("STOP: " + message)


# ---------------------------------------------------------------- definitions

def threshold_5(blank):
    """The score that 5 % of the images without a plume exceed: number n // 20 + 1 from the top."""
    return np.sort(blank)[::-1][len(blank) // 20]


def average_precision(score, plume):
    """Sum of (step in recall) x precision, one step per distinct score, from high to low."""
    _, step = np.unique(-score, return_inverse=True)
    found = np.cumsum(np.bincount(step[plume], minlength=step.max() + 1))
    taken = np.cumsum(np.bincount(step))
    return float(np.sum(np.diff(found, prepend=0) / found[-1] * found / taken))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return adjusted


def release_counts(difference, one, five, thresholds):
    """For each date and run: in how many of the 252 sets of five there is an alarm, and an alarm within 500 m."""
    dates = np.arange(len(difference))[:, None]
    best = SETS[np.arange(252), difference[:, SETS].argmin(2)]              # dates x 252: the most similar reference
    alarm = one[dates, :, best, 0] > thresholds                            # dates x 252 x runs
    return alarm.sum(1), (alarm & (five[:, :, :, 1].transpose(0, 2, 1) >= 0.5)).sum(1)


def choose_rate(precision):
    """The largest rate whose average precision is at most 1 point below the best one."""
    return max(rate for rate, value in precision.items() if value >= max(precision.values()) - 0.01)


def epochs_allowed(spent, epoch):
    """The largest whole E up to 10 with spent + 8 E epoch + 3 h <= 48 h."""
    return max((e for e in range(1, 11) if spent + 8 * e * epoch + 3 <= 48), default=0)


# ---------------------------------------------------------------- draws

def draw(rng, number, size=DRAWS):
    """How often each of `number` units is taken when `number` units are drawn with replacement."""
    return rng.multinomial(number, np.full(number, 1 / number), size=size)


def interval(value):
    return [float(v) for v in np.percentile(value, [2.5, 97.5])]


def drawn_found(score, plume, group, taken):
    """Plumes above the 5 % threshold of the same draw, and all plumes, for every draw. group = 0, 1, 2, ..."""
    def high_to_low(which):
        order = np.argsort(-score[which], kind="stable")
        return score[which][order], group[which][order]
    blank, blank_group = high_to_low(~plume)
    real, real_group = high_to_low(plume)
    found, total = [], []
    for start in range(0, len(taken), 500):
        block = taken[start:start + 500]
        above = np.cumsum(block[:, blank_group], axis=1)
        count = above[:, -1]
        plumes = np.cumsum(block[:, real_group], axis=1)
        need(count.min() > 0, "a draw has no image without a plume")
        threshold = blank[(above > (count // 20)[:, None]).argmax(1)]
        higher = np.searchsorted(-real, -threshold, side="left")           # number of plume images with score > threshold
        found.append(np.where(higher > 0, plumes[np.arange(len(block)), higher - 1], 0))
        total.append(plumes[:, -1])
    return np.concatenate(found), np.concatenate(total)


def contrast(value, a, b):
    """Mean over the seeds for which the runs exist. value: run name -> number."""
    seeds = [s for s in SEEDS if f"{a}_{s}" in value and (b is None or f"{b}_{s}" in value)]
    each = [value[f"{a}_{s}"] - (value[f"{b}_{s}"] if b else 0) for s in seeds]
    return (float(np.mean(each)) if each else None), len(seeds)


def drawn_contrast(hits, seeds, a, b):
    """The same for drawn groups and drawn seeds; whole numbers, to be divided by 3 x images. hits: draws x NAMES."""
    column = NAMES.index
    return sum(seeds[:, i] * (hits[:, column(f"{a}_{s}")] - (hits[:, column(f"{b}_{s}")] if b else 0)) for i, s in enumerate(SEEDS))


# ---------------------------------------------------------------- input

def read_table(path, columns, numbers):
    need(path.is_file(), f"no file {path}")
    table = pd.read_csv(path)
    need(set(columns) <= set(table.columns), f"{path.name}: columns {list(table.columns)}")
    table = table[columns]
    need(not table.isna().any().any(), f"{path.name}: empty or NaN cell")
    for name in numbers:
        need(pd.api.types.is_float_dtype(table[name]) or pd.api.types.is_integer_dtype(table[name]), f"{path.name}: {name} is not a number")
        need(table[name].between(0, 1).all(), f"{path.name}: {name} outside 0-1 or not finite")
    if "plume" in columns:
        need(table.plume.dtype == bool, f"{path.name}: plume is not True or False")
        need((table.groupby("id").plume.nunique() == 1).all(), f"{path.name}: plume differs between runs")
    return table


def cube(table, axes, value, name):
    """The table as an array; every combination of the axes must be there exactly once."""
    where = [pd.Index(order).get_indexer(table[column]) for column, order in axes.items()]
    need(all((w >= 0).all() for w in where), f"{name}: unknown run, condition or id")
    need(not table.duplicated(list(axes)).any(), f"{name}: duplicate row")
    shape = [len(order) for order in axes.values()]
    need(len(table) == math.prod(shape), f"{name}: {len(table)} rows, expected {math.prod(shape)}")
    array = np.empty(shape)
    array[tuple(where)] = table[value]
    return array


def read_json(path):
    need(path.is_file(), f"no file {path}")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- calculation

def calculate(source, small):
    def expect(number, expected, what):
        need(small or number == expected, f"{what}: {number}, expected {expected}")

    rng = np.random.default_rng(SEED)
    finished = read_json(source / "finished.json")
    failed = finished["failed"]
    need(set(finished["runs"]) | set(failed) == set(NAMES) and set(failed) <= set(NAMES), "finished.json: not the nine runs")
    need(len(set(finished["runs"])) == len(finished["runs"]), "finished.json: a run is named twice")
    runs = [r for r in NAMES if r not in failed]
    need(runs, "all nine runs failed")
    split = {r: dict(run=r, variant=r.split("_")[0], seed=int(r.split("_")[1])) for r in runs}

    # 1. real images
    real = read_table(source / "real_scores.csv", ["id", "plume", "run", "score"], ["score"])
    ids = list(dict.fromkeys(real.id))
    score = cube(real, {"id": ids, "run": runs}, "score", "real_scores.csv")
    plume = real.groupby("id").plume.first().loc[ids].to_numpy()
    if small:
        listed = pd.read_csv(ROOT / "task10/results/lists/val.csv").set_index("id_loc_image")
        need(set(ids) <= set(listed.index), "real_scores.csv: an id is not in val.csv")
        listed = listed.loc[ids]
        group, new = np.arange(len(ids)) // 3, np.arange(len(ids)) % 2 == 0
    else:
        listed = pd.read_csv(ROOT / "task10/results/lists/test.csv").set_index("id_loc_image")
        need(set(ids) == set(listed.index) and listed.index.is_unique, "real_scores.csv: the ids are not those of test.csv")
        listed = listed.loc[ids]
        need(listed.new_site.dtype == bool and not listed.group.isna().any(), "test.csv: new_site or group")
        group, new = np.unique(listed.group, return_inverse=True)[1], listed.new_site.to_numpy()
    need((listed.isplume.to_numpy() == plume).all(), "real_scores.csv: plume differs from the list of images")
    expect(plume.sum(), 1073, "images with a plume")
    expect((~plume).sum(), 3000, "images without a plume")
    expect((plume & new).sum(), 112, "plumes at new sites")
    need(len(plume) and (plume & new).any() and (~plume).any(), "real_scores.csv: a class of images is empty")

    own = {}
    rows = []
    for i, r in enumerate(runs):
        s = score[:, i]
        t = own[r] = float(threshold_5(s[~plume]))
        rows.append(split[r] | {
            "threshold": t, "images_without_plume": int((~plume).sum()), "without_plume_above_threshold": int((s[~plume] > t).sum()),
            "plumes": int(plume.sum()), "plumes_found": int((s[plume] > t).sum()), "share_found": float((s[plume] > t).mean()),
            "plumes_new_sites": int((plume & new).sum()), "plumes_found_new_sites": int((s[plume & new] > t).sum()),
            "share_found_new_sites": float((s[plume & new] > t).mean()),
            "average_precision": average_precision(s, plume), "average_precision_new_sites": average_precision(s[new], plume[new]),
            "share_plumes_above_0.5": float((s[plume] > 0.5).mean()), "share_without_plume_above_0.5": float((s[~plume] > 0.5).mean())})
    table_runs = pd.DataFrame(rows)

    # 2. textures; hits has the axes image, run, condition, threshold (0.5, own), measure (alarm, localized)
    texture = read_table(source / "texture_scores.csv", ["code", "group", "run", "condition", "score", "inside"], ["score", "inside"])
    codes = sorted(set(texture.code))
    expect(len(codes), 373, "texture images")
    axes = {"code": codes, "run": runs, "condition": CONDITIONS}
    level, inside = (cube(texture, axes, column, "texture_scores.csv") for column in ("score", "inside"))
    need((texture.groupby("code").group.nunique() == 1).all(), "texture_scores.csv: an image has two groups")
    texture_group = np.unique(texture.groupby("code").group.first().loc[codes], return_inverse=True)[1]
    thresholds = np.array([[0.5, own[r]] for r in runs])
    alarm = level[..., None] > thresholds[None, :, None, :]
    hits = np.stack([alarm, alarm & (inside[..., None] >= 0.5)], -1).astype(np.int64)
    total = hits.sum(0)
    kinds, measures = ["0.5", "own 5 %"], ["alarm", "localized"]
    table_texture = pd.DataFrame([split[r] | {"condition": c, "threshold_kind": kinds[k], "threshold": thresholds[i, k], "images": len(codes)}
                                  | {m: int(total[i, j, k, q]) for q, m in enumerate(measures)}
                                  | {f"share_{m}": total[i, j, k, q] / len(codes) for q, m in enumerate(measures)}
                                  for i, r in enumerate(runs) for j, c in enumerate(CONDITIONS) for k in range(2)])

    # 3. draws of groups for every run that exists and, independently, of the three seeds, which are used only if all nine runs exist
    drawn = {}  # (what, threshold kind, measure) -> (hits: draws x runs, images: draws, taken seeds: draws x 3)
    groups = texture_group.max() + 1
    by_group = np.zeros((groups, *hits.shape[1:]), np.int64)
    np.add.at(by_group, texture_group, hits)
    taken = draw(rng, groups)
    images = taken @ np.bincount(texture_group)
    sums = (taken @ by_group.reshape(groups, -1)).reshape(DRAWS, *hits.shape[1:])
    seeds = draw(rng, 3)
    for j, c in enumerate(CONDITIONS):
        for k in range(2):
            for q, m in enumerate(measures):
                drawn[c, kinds[k], m] = sums[:, :, j, k, q], images, seeds
    taken, seeds = draw(rng, group.max() + 1), draw(rng, 3)
    for what, keep in [("real plumes", np.ones(len(plume), bool)), ("real plumes, new sites", ~plume | new)]:  # new sites: only their plumes, the threshold is the one of all images without a plume
        pairs = [drawn_found(score[keep, i], plume[keep], group[keep], taken) for i in range(len(runs))]
        drawn[what, "own 5 %", "found"] = np.stack([p[0] for p in pairs], 1), pairs[0][1], seeds
    need(drawn["real plumes", "own 5 %", "found"][1].min() > 0, "a draw has no plume")
    hits_new, images_new, _ = drawn["real plumes, new sites", "own 5 %", "found"]
    draws_without_new = int((images_new == 0).sum())  # nothing can be found in such a draw: share 0
    drawn["real plumes, new sites", "own 5 %", "found"] = hits_new, np.maximum(images_new, 1), seeds

    def limits(key):  # of every single run
        h, n, _ = drawn[key]
        return np.percentile(h / n[:, None], [2.5, 97.5], axis=0)

    for what, column in [("real plumes", "share_found"), ("real plumes, new sites", "share_found_new_sites")]:
        table_runs[f"{column}_low"], table_runs[f"{column}_high"] = limits((what, "own 5 %", "found"))
    for q, m in enumerate(measures):
        both = np.stack([[limits((c, kind, m)) for kind in kinds] for c in CONDITIONS])  # conditions x threshold x (low, high) x runs
        table_texture[f"share_{m}_low"], table_texture[f"share_{m}_high"] = (both[:, :, e].transpose(2, 0, 1).ravel() for e in range(2))

    value = {(c, kinds[k], m): {r: total[i, j, k, q] / len(codes) for i, r in enumerate(runs)}
             for j, c in enumerate(CONDITIONS) for k in range(2) for q, m in enumerate(measures)}
    for what, kind, measure, column in [("real plumes", "own 5 %", "found", "share_found"), ("real plumes, new sites", "own 5 %", "found", "share_found_new_sites"),
                                        ("real images", "none", "average precision", "average_precision"),
                                        ("real images, new sites", "none", "average precision", "average_precision_new_sites")]:
        value[what, kind, measure] = dict(zip(table_runs.run, table_runs[column]))
    rows = []
    for key, each in value.items():
        for a, b in CONTRASTS:
            mean, number = contrast(each, a, b)
            row = dict(zip(("what", "threshold_kind", "measure"), key)) | {"contrast": f"{a} - {b}" if b else a, "seeds": number, "mean": mean, "low": None, "high": None}
            if key in drawn and not failed:
                h, n, s = drawn[key]
                row["low"], row["high"] = interval(drawn_contrast(h, s, a, b) / (3 * n))
            rows.append(row)
    table_means = pd.DataFrame(rows)

    # H4 to H6. The margin is given in twentieths, so that a draw exactly at the margin is recognised exactly.
    incompatible, found = ("incompatible", "0.5", "localized"), ("real plumes", "own 5 %", "found")
    injection = ("10 m injection", "0.5", "localized")

    def more_than_10(key, a, b):  # whole numbers again: is the mean over the three seeds more than 10 points (higher)?
        j, h = CONDITIONS.index(key[0]), total[:, :, 0, 1]
        each = {r: int(h[i, j]) for i, r in enumerate(runs)}
        return 10 * sum(each[f"{a}_{s}"] - (each[f"{b}_{s}"] if b else 0) for s in SEEDS) > 3 * len(codes)

    gate = None if failed else more_than_10(injection, "D10", "N")
    tests = []
    for name, key, a, b, twentieths in [("H4", incompatible, "D10", "C20", 6), ("H5", found, "C20", "D10", -1), ("H6", found, "C20", "N", 0)]:
        row = dict(hypothesis=name, what=key[0], measure=key[2], threshold_kind=key[1], contrast=f"{a} - {b}", margin=twentieths / 20,
                   estimate=contrast(value[key], a, b)[0], seeds=contrast(value[key], a, b)[1], low=None, high=None, p=None)
        if not failed:
            h, n, s = drawn[key]
            number = drawn_contrast(h, s, a, b)
            row["low"], row["high"] = interval(number / (3 * n))
            row["p"] = (1 + int((20 * number <= twentieths * 3 * n).sum())) / (DRAWS + 1)
        tests.append(row)
    for row, p in zip(tests, [None] * 3 if failed else holm([row["p"] for row in tests])):
        row["p_holm"] = p
        if failed or (row["hypothesis"] == "H4" and not gate):
            row["verdict"] = "undecided"
        else:
            row["verdict"] = "confirmed" if p <= 0.025 and row["low"] > row["margin"] else "not confirmed"
    table_tests = pd.DataFrame(tests)

    # 4. readings of section 8
    h4 = tests[0]["verdict"]
    if failed:
        readings = dict.fromkeys(["D10_responds", "C20_responds", "both_respond_and_H4_not_confirmed", "N_responds"], "undecided")
    else:
        d10, c20 = more_than_10(incompatible, "D10", "N"), more_than_10(incompatible, "C20", "N")
        readings = {"D10_responds": d10, "C20_responds": c20, "both_respond_and_H4_not_confirmed": d10 and c20 and h4 == "not confirmed",
                    "N_responds": more_than_10(incompatible, "N", None)}

    # 5. releases
    path = source / "releases.npz"
    need(path.is_file(), f"no file {path}")
    with np.load(path, allow_pickle=False) as pack:
        need({"runs", "events", "difference", "one", "five"} <= set(pack.files), "releases.npz: arrays missing")
        pack = {name: pack[name] for name in ("runs", "events", "difference", "one", "five")}
    events = [str(e) for e in pack["events"]]
    names = [str(r) for r in pack["runs"]]
    need(len(set(events)) == len(events) and sorted(names) == sorted(runs), "releases.npz: dates or runs")
    for name, shape in [("difference", (10,)), ("one", (len(runs), 10, 2)), ("five", (len(runs), 252, 2))]:
        need(pack[name].shape == (len(events), *shape), f"releases.npz: shape of {name} {pack[name].shape}")
        need(np.isfinite(pack[name]).all(), f"releases.npz: {name} has a value that is not finite")
    need(all(((pack[n] >= 0) & (pack[n] <= 1)).all() for n in ("one", "five")), "releases.npz: a value outside 0-1")
    facts = pd.read_csv(ROOT / "task4a/results/releases_events.csv")
    facts = facts[facts.skipped.isna() & (facts.pool == "past") & (facts.method == "best1") & (facts.point == "published")]
    need(facts.event.is_unique and set(events) <= set(facts.event), "releases.npz: a date is not in releases_events.csv")
    facts = facts.set_index("event").loc[events]
    need(facts.status.isin(["release", "blank"]).all() and np.isfinite(facts.kgh).all(), "releases_events.csv: status or kgh")
    order = [names.index(r) for r in runs]
    one, five = pack["one"][:, order].astype(float), pack["five"][:, order].astype(float)
    release, kgh = (facts.status == "release").to_numpy(), facts.kgh.to_numpy()
    classes = {"no release": (~release, 49), "release": (release, 80), "500 < kg/h <= 1000": (release & (kgh > 500) & (kgh <= 1000), 39),
               "1000 < kg/h <= 1700": (release & (kgh > 1000) & (kgh <= 1700), 15)}
    counts = [release_counts(pack["difference"], one, five, thresholds[:, k]) for k in range(2)]
    rows = []
    for label, (chosen, expected) in classes.items():
        size = int(chosen.sum())
        expect(size, expected, f"dates '{label}'")
        if not size:
            continue
        taken = draw(rng, size)
        for k, kind in enumerate(kinds):
            for q, measure in enumerate(["any alarm", "alarm within 500 m"]):
                part = counts[k][q][chosen]
                shares = (taken @ part) / (252 * size)
                for i, r in enumerate(runs):
                    low, high = interval(shares[:, i])
                    rows.append(split[r] | {"dates": label, "number_of_dates": size, "threshold_kind": kind, "threshold": thresholds[i, k], "measure": measure,
                                            "share": part[:, i].sum() / (252 * size), "low": low, "high": high})
    table_releases = pd.DataFrame(rows)

    # 6. learning rate and time
    rates = read_table(source / "rate_scores.csv", ["id", "plume", "run", "score"], ["score"])
    need(sorted(set(rates.run)) == [5e-5, 1.5e-4, 5e-4], f"rate_scores.csv: rates {sorted(set(rates.run))}")
    ids = list(dict.fromkeys(rates.id))
    by_rate = cube(rates, {"id": ids, "run": [5e-5, 1.5e-4, 5e-4]}, "score", "rate_scores.csv")
    val = pd.read_csv(ROOT / "task10/results/lists/val.csv").set_index("id_loc_image").isplume
    need(set(ids) <= set(val.index), "rate_scores.csv: an id is not in val.csv")
    expect(len(ids), len(val), "images of the rate choice")
    val = val.loc[ids].to_numpy()
    need((rates.groupby("id").plume.first().loc[ids].to_numpy() == val).all() and val.any(), "rate_scores.csv: plume differs from val.csv")
    precision = {rate: average_precision(by_rate[:, i], val) for i, rate in enumerate([5e-5, 1.5e-4, 5e-4])}
    rate = choose_rate(precision)
    recorded = read_json(source / "epochs.json")
    need(finished["epochs"] == recorded["epochs"], "finished.json and epochs.json give different numbers of epochs")
    if small and not (source / "clock.json").is_file():
        time = "not calculated: no clock.json"
    else:
        time = time_rule(read_json(source / "clock.json"), (source / "train_log.jsonl").read_text())
        time |= {"recorded": {k: recorded[k] for k in ("epochs", "spent_h", "epoch_h")}, "agrees": time["epochs"] == recorded["epochs"]}

    ties = int((np.sort(pack["difference"], 1)[:, 1:] == np.sort(pack["difference"], 1)[:, :-1]).any(1).sum())
    reading = {
        "small": small, "draws": DRAWS, "random_seed": SEED, "runs": runs, "failed": failed,
        "verdicts": {row["hypothesis"]: row["verdict"] for row in tests},
        "gate_D10_learned_the_10_m_injection": "undecided" if failed else gate,
        "gate_value_D10_minus_N": contrast(value[injection], "D10", "N")[0], "readings": readings,
        "rate": {"average_precision": {str(k): v for k, v in precision.items()}, "chosen": rate, "recorded": finished.get("rate"), "agrees": finished.get("rate") == rate},
        "time": time,
        "input": {"texture_images": len(codes), "texture_groups": int(texture_group.max() + 1), "real_images": len(plume), "real_groups": int(group.max() + 1),
                  "release_dates": len(events), "dates_with_equal_dissimilarity_of_two_references": ties,
                  "draws_without_a_plume_at_new_sites": draws_without_new}}
    return {"tests": table_tests, "runs": table_runs, "texture": table_texture, "means": table_means, "releases": table_releases}, reading


def time_rule(clock, log):
    """Hours from the start of the download to the end of the first run, N_101; epoch time: mean over its epochs."""
    lines = [json.loads(line) for line in log.splitlines() if line.strip()]
    first = {line["epoch"]: line for line in lines if line["run"] == "N_101"}  # a repeated epoch: the last record counts
    need(first and sorted(first) == list(range(1, max(first) + 1)), "train_log.jsonl: epochs of N_101")
    spent = (datetime.fromisoformat(first[max(first)]["at"]).timestamp() - clock["stage3_started"]) / 3600
    epoch = sum(line["seconds"] for line in first.values()) / len(first) / 3600
    need(math.isfinite(spent) and math.isfinite(epoch) and epoch > 0, "time rule: value not finite")
    return {"spent_h": spent, "epoch_h": epoch, "epochs": epochs_allowed(spent, epoch)}


# ---------------------------------------------------------------- self-check

def check():
    """Examples calculated by hand."""
    # Threshold: 40 images, 5 % = 2 of them are above it, so it is the third score from the top.
    assert threshold_5(np.arange(1.0, 41.0)) == 38
    s = np.random.default_rng(1).permutation(3000) / 3000
    assert (s > threshold_5(s)).sum() == 150
    # Average precision: 0.9 plume (precision 1, half of the plumes), 0.8 not, 0.7 one plume and one not together (2 of 4): 0.5 x 1 + 0.5 x 0.5
    assert abs(average_precision(np.array([0.7, 0.9, 0.1, 0.8, 0.7]), np.array([True, True, False, False, False])) - 0.75) < 1e-12
    # Holm: 0.01 x 3; 0.03 x 2; 0.04 x 1 raised to 0.06
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.6, 0.7]), [1, 1, 1])
    # 252 sets: reference 0 is the most similar, then 1, ... Reference 0 is in 126 sets; reference 1 is the best one in C(8,4) = 70 sets.
    assert len(SETS) == 252
    one, five = np.zeros((2, 1, 10, 2)), np.zeros((2, 1, 252, 2))
    one[0, 0, 0, 0] = one[1, 0, 1, 0] = 0.9
    five[0, 0, :, 1] = 0.5                       # date 0: always near the stack; date 1: near it only in the sets with reference 9
    five[1, 0, (SETS == 9).any(1), 1] = 1        # best is 1, 0 is not there, 9 is there: C(7,3) = 35 sets
    alarm, near = release_counts(np.tile(np.arange(10.0), (2, 1)), one, five, np.array([0.5]))
    assert alarm.ravel().tolist() == [126, 70] and near.ravel().tolist() == [126, 35]
    assert release_counts(np.tile(np.arange(10.0), (2, 1)), one, five, np.array([0.9]))[0].sum() == 0  # equal to the threshold is no alarm
    # Rate: 0.495 is within one point of 0.50, 0.48 is not. Time: 5 + 8 x 5 x 1 + 3 = 48 h; never more than 10 epochs.
    assert choose_rate({5e-5: 0.50, 1.5e-4: 0.495, 5e-4: 0.48}) == 1.5e-4
    assert epochs_allowed(5, 1) == 5 and epochs_allowed(5.01, 1) == 4 and epochs_allowed(1, 0.1) == 10
    log = "\n".join(json.dumps({"run": "N_101", "epoch": e, "seconds": 3600, "at": f"1970-01-01T0{e}:00:00+0000"}) for e in (1, 2))
    assert time_rule({"stage3_started": 0}, log) == {"spent_h": 2.0, "epoch_h": 1.0, "epochs": 5}
    # Contrast of drawn seeds: seed 101 taken twice, 103 once: 2 x (5 - 1) + (7 - 1) = 14
    hits = np.array([[1, 5, 0, 1, 6, 0, 1, 7, 0]])
    assert drawn_contrast(hits, np.array([[2, 0, 1]]), "D10", "N").tolist() == [14]
    # Draws: the fast way must give the same as writing out every drawn image, also with equal scores.
    rng = np.random.default_rng(2)
    score, plume, group = np.round(rng.random(400), 2), rng.random(400) < 0.3, rng.integers(0, 25, 400)
    taken = draw(rng, 25, 700)
    found, total = drawn_found(score, plume, group, taken)
    for i in range(len(taken)):
        image = np.repeat(np.arange(400), taken[i][group])
        s, q = score[image], plume[image]
        assert found[i] == (s[q] > threshold_5(s[~q])).sum() and total[i] == q.sum()
    print("self-check passed")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("source", nargs="?", type=Path, default=ROOT / "task10/results/stage3", help="input folder")
    options.add_argument("target", nargs="?", type=Path, default=ROOT / "task10/cache/stage3/recalc/output", help="output folder")
    options.add_argument("--small", action="store_true", help="relax the expected numbers of rows")
    options.add_argument("--check", action="store_true", help="only the self-check")
    options = options.parse_args()
    check()
    if not options.check:
        tables, reading = calculate(options.source, options.small)
        options.target.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(options.target / f"second_{name}.csv", index=False)
        (options.target / "second_reading.json").write_text(json.dumps(reading, indent=1, default=lambda v: v.item()))
        print("written:", ", ".join(f"second_{name}.csv ({len(table)} rows)" for name, table in tables.items()), "and second_reading.json in", options.target)
