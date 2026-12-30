"""Tables of stage 2 from the saved scores. Rules, tests and intervals are those of task10/decide.py and task10/pair.py; nothing is chosen here.
Run: sh task10/run.sh -m task10.stage2.analyse a | b | c [dry]  ->  results/stage2/{a,b,c}_*.csv"""
import json
import sys

import numpy as np
import pandas as pd

from task4a import common as tc
from task10 import decide, pair
from task10.finite import finite
from task10.stage2 import run

OUT, PUBLISHED = run.OUT, "MARS-S2L"
CASA_GRANDE = ["Casa Grande", "Standford_controlled_releases"]  # one stack under two names: 2024-2025 and 2022 (task10/input/analysis/stored_checks.py)
LIMITS = lambda r: {k: r[k] for k in ("estimate", "low", "high")}


def scores(names, empty=()):
    d = pd.concat([pd.read_csv(OUT / f"{n}.csv") for n in names], ignore_index=True); finite(d, "scores")
    return d.assign(alert=d.score > .5, localized=(d.score > .5) & (d.inside >= .5))


def wide(d, measure):
    p = d.pivot(index=["code", "group"], columns=["model", "condition"], values=measure).astype(float); finite(p, measure)
    return p, decide.weights(p.index.get_level_values("group"))


def shares(d, **more):
    out = []
    for m in ("localized", "alert"):
        p, W = wide(d, m)
        for k, c in p: out.append(more | dict(measure=m, model=k, condition=c, images=len(p), groups=p.index.get_level_values("group").nunique(), count=int(p[k, c].sum())) | LIMITS(decide.row(decide.mean(W, p[k, c]))) | dict(median_score=float(d[(d.model == k) & (d.condition == c)].score.median())))
    return out


def difference(p, W, k, a, b):
    return decide.row(decide.mean(W, p[k, a] - p[k, b]))


def show(t, index, columns, values="estimate"):
    q = t.assign(text=[f"{100 * r.estimate:.1f} [{100 * r.low:.1f}; {100 * r.high:.1f}]" for r in t.itertuples()]); print(q.pivot_table(index=index, columns=columns, values="text", aggfunc="first", sort=False).to_string(), "\n")


def a():
    d = scores(["a_scores_old", "a_scores_new"]); assert run.DRY or (d.code.nunique() == 373 and len(d) == 373 * 10 * 4)
    t = pd.DataFrame(shares(d)); t.round(6).to_csv(OUT / "a_shares.csv", index=False); show(t[t.measure == "localized"], "condition", "model"); show(t[t.measure == "alert"], "condition", "model")
    p, W = wide(d, "localized"); rows = []; S, C = pair.S, pair.C
    pairs = {"shifted - compatible": ("shifted", "compatible"), "shifted amplified - compatible amplified": (S, C), "compatible amplified - nothing": (C, "nothing"), "incompatible - shifted amplified": ("incompatible", S), "outside both - compatible": ("outside both", "compatible"), "incompatible - compatible": ("incompatible", "compatible"),
             "sensor-consistent, shifted nodes - sensor-consistent": ("sensor-consistent, shifted nodes", "sensor-consistent"), "10 m injection - sensor-consistent": ("10 m injection", "sensor-consistent")}
    D = {(k, n): difference(p, W, k, *v) for k in run.wc.MODELS for n, v in pairs.items()}
    e = pd.DataFrame([dict(model=k, difference=n) | LIMITS(v) for (k, n), v in D.items()]); e.round(6).to_csv(OUT / "a_differences.csv", index=False); show(e, "difference", "model")
    get = lambda n: D[PUBLISHED, n]
    first = decide.reading_2a(get("shifted - compatible")); second = pair.reading(get("shifted amplified - compatible amplified"), get("compatible amplified - nothing"), get("incompatible - shifted amplified")); both = pair.together(first, second)
    out = json.loads(json.dumps(dict(first_rule=first, pair=second, conclusion=both, control_above_80=bool(p[PUBLISHED, C].mean() > .8)), default=lambda x: x.item())); (OUT / "a_rules.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def b():
    d = scores(["b_scores"]); s = pd.read_csv(run.TABLES / "b_scenes.csv", keep_default_na=False); assert run.DRY or set(d.code) == set(s.code[s.excluded == ""])
    t = decide.stage2b(d); t.to_csv(OUT / "b_tests.csv", index=False); print(t.round(6).to_string(index=False), "\n")
    parts = {"all": d, "field places": d[d.part == "field"], "archive sites": d[d.part == "archive"], "archive sites new to the network": d[(d.part == "archive") & d.strictly_new]}
    q = pd.DataFrame([r for k, x in parts.items() for r in shares(x, places=k)]); q.round(6).to_csv(OUT / "b_shares.csv", index=False); rows = []
    for k, x in parts.items():
        p, W = wide(x, "localized"); show(q[(q.places == k) & (q.measure == "localized")], ["places", "images", "condition"], "model")
        for m in run.wc.MODELS:
            for n, v in {"incompatible - compatible": ("incompatible", "compatible"), "10 m injection - sensor-consistent": ("10 m injection", "sensor-consistent"), "incompatible - nothing": ("incompatible", "nothing")}.items(): rows.append(dict(places=k, images=len(p), model=m, difference=n) | LIMITS(difference(p, W, m, *v)))
    e = pd.DataFrame(rows); e.round(6).to_csv(OUT / "b_differences.csv", index=False); show(e, ["places", "difference"], "model"); print(s.groupby(["part", s.excluded.replace("", "used")]).size().to_string())


def c():
    d = pd.read_csv(OUT / "c_scores.csv"); finite(d, "2C"); assert not d.duplicated(["release", "host", "field", "way"]).any() and (run.DRY or (len(d) == 776 * 3 and d.release.nunique() == 80 and (d.way.value_counts() == 776).all()))
    e = pd.read_csv(tc.RES / "releases_events.csv", low_memory=False); e = e[e.skipped.isna() & (e.pool == "past") & (e.method == "best1") & (e.point == "published")].set_index("event")
    x = d.groupby(["way", "release", "site", "kgh"], sort=False)[["detection", "alarm"]].mean().reset_index()
    for m in ("detection", "alarm"): x["observed_" + m] = x.release.map(e[m])
    finite(x, "2C by date"); x.to_csv(OUT / "c_dates.csv", index=False); rows = []
    for way, g in x.groupby("way", sort=False):
        for where, h in (("all sites", g), ("Casa Grande only", g[g.site.isin(CASA_GRANDE)])):
            for m in ("detection", "alarm"):
                t = decide.releases_2c(h[m], h["observed_" + m], h.kgh)
                for k, (lo, hi) in enumerate(((500, 1000), (1000, 1700))):  # intervals of the two shares themselves, from the same draws of dates
                    y = h[(h.kgh > lo) & (h.kgh <= hi)]; j = np.random.default_rng(decide.SEED + 2).integers(len(y), size=(decide.N_BOOT, len(y)))
                    for n, col in (("expected", m), ("observed", "observed_" + m)): t.loc[k, [n + "_low", n + "_high"]] = np.percentile(y[col].to_numpy()[j].mean(1), [2.5, 97.5])
                rows.append(t.assign(way=way, dates_from=where, measure={"detection": "alert within 500 m of the stack", "alarm": "any alert"}[m]))
    t = pd.concat(rows, ignore_index=True); finite(t, "2C table"); t.round(6).to_csv(OUT / "c_compare.csv", index=False); print(t[["measure", "dates_from", "way", "rate", "dates", "expected", "expected_low", "expected_high", "observed", "observed_low", "observed_high", "difference", "low", "high", "reading"]].round(3).to_string(index=False))
    i = d[d.way == "10 m injection"]; q = pd.DataFrame([dict(inserted_plumes=len(i), cut_at_the_table_edge=int((i.cells_cut > 0).sum()), dates_with_a_cut=i[i.cells_cut > 0].release.nunique(), largest_share_of_mass_cut=i.mass_cut.max(), largest_column=i.largest_column.max())]); q.to_csv(OUT / "c_cut.csv", index=False); print(q.to_string(index=False))


if __name__ == "__main__":
    run.start("analyse"); globals()[sys.argv[1]]()
