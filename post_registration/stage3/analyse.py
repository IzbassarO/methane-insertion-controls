"""Tables of stage 3 from the saved scores. H4 to H6, their limits, Holm correction and the gate of H4 are in the sealed task10/decide.py; everything else here is descriptive.
Run: sh task10/run.sh -m task10.stage3.analyse [dry]  ->  results/stage3/tests.csv, tests_runs.csv, runs.csv, texture_shares.csv, texture_means.csv, real_means.csv, releases.csv, reading.json"""
import json

import numpy as np
import pandas as pd

from task10 import decide, finite
from task10.stage3 import common as c
from task10.stage3 import evaluate as ev

LIMITS = lambda draws: {k: v for k, v in decide.row(draws).items() if k in ("estimate", "low", "high")}


def threshold_of(score, plume, rate=.05):
    """Threshold of a run: 5 % of the images without a plume score above it (same rule as decide.found_at)."""
    n = np.sort(score[~plume])[::-1]; k = int(np.floor(rate * len(n) + 1e-9)); return float(n[k])


def seeds_drawn():
    """Row 0: every seed once; then three seeds drawn with replacement, as in decide.stage3."""
    return np.vstack([np.ones(3), np.random.default_rng(decide.SEED + 1).multinomial(3, np.full(3, 1 / 3), size=decide.N_BOOT)]) / 3


def over_seeds(x, S, a, b=None):
    """x[variant, seed]: draws. Mean of a variant over the seeds, or of the difference a - b."""
    return LIMITS(sum(S[:, i] * (x[a, s] - (x[b, s] if b else 0)) for i, s in enumerate(c.SEEDS)))


def dates_of(z, e, i, thresholds, runs):
    rows = []
    for k, r in enumerate(runs):
        for label, thr in (("0.5", .5), ("own", thresholds[r])):
            v = np.array([ev.shares(z, n, k, thr) for n in i]); g = e.kgh.to_numpy(); blank = e.status.to_numpy() == "blank"
            for name, m, col, what in (("blank dates", blank, 0, "any alarm"), ("blank dates", blank, 1, "alarm within 500 m"), ("release dates", ~blank, 0, "any alarm"), ("release dates", ~blank, 1, "alarm within 500 m"), ("release dates, 0.5-1.0 t/h", (g > 500) & (g <= 1000), 1, "alarm within 500 m"), ("release dates, 1.0-1.7 t/h", (g > 1000) & (g <= 1700), 1, "alarm within 500 m")):
                x = v[m, col]
                if len(x): j = np.random.default_rng(decide.SEED + 2).integers(len(x), size=(decide.N_BOOT, len(x))); rows.append(dict(run=r, threshold=label, dates_of=name, measure=what, dates=len(x)) | LIMITS(np.r_[x.mean(), x[j].mean(1)]))
    return pd.DataFrame(rows)


def main():
    files = ev.runs(); failed = [c.name_of(*x) for x in c.NINE if c.name_of(*x) not in files]; S = seeds_drawn()
    real, tex = pd.read_csv(c.OUT / "real_scores.csv"), pd.read_csv(c.OUT / "texture_scores.csv"); finite.finite(real, "real"); finite.finite(tex, "texture")
    l = pd.read_csv(c.HERE / "results/lists/test.csv").set_index("id_loc_image")
    if c.DRY: l = pd.DataFrame(dict(group=np.arange(real.id.nunique()) // 3, new_site=np.arange(real.id.nunique()) % 2 == 0), index=real.id.unique())
    real["group"], real["new_site"] = real.id.map(l.group), real.id.map(l.new_site).astype(bool)
    for d in (real, tex): d[["variant", "seed"]] = [(r.split("_")[0], int(r.split("_")[1])) for r in d.run]
    assert c.DRY or (len(real) == 4073 * len(files) and real.plume.sum() == 1073 * len(files) and len(tex) == 373 * 8 * len(files))

    p = real.pivot(index=["id", "group", "plume", "new_site"], columns=["variant", "seed"], values="score"); finite.finite(p, "real scores"); plume, new = (p.index.get_level_values(k).to_numpy(bool) for k in ("plume", "new_site")); V = decide.weights(p.index.get_level_values("group"))
    thr, found, found_new, rows = {}, {}, {}, []; some = ~plume | new  # new sites: only their plumes, but the threshold is the one of all images without a plume
    for v, s in p:
        x = p[v, s].to_numpy(); r = c.name_of(v, s); thr[r] = threshold_of(x, plume); found[v, s], found_new[v, s] = decide.found_at(V, x, plume), decide.found_at(V[:, some], x[some], plume[some])
        assert abs((x[plume] > thr[r]).mean() - found[v, s][0]) < 1e-6 and (c.DRY or abs((x[~plume] > thr[r]).mean() - .05) < 2e-3)
        a, b = LIMITS(found[v, s]), LIMITS(found_new[v, s])
        rows.append(dict(run=r, variant=v, seed=s, threshold=thr[r], average_precision=decide.average_precision(plume, x), found=a["estimate"], found_low=a["low"], found_high=a["high"], average_precision_new=decide.average_precision(plume[new], x[new]), found_new=b["estimate"], found_new_low=b["low"], found_new_high=b["high"], plumes=int(plume.sum()), plumes_new=int((plume & new).sum()), found_at_half=float((x[plume] > .5).mean()), false_at_half=float((x[~plume] > .5).mean())))

    tex["own"] = tex.run.map(thr); shares, X = [], {}
    for label, t in (("0.5", .5), ("own", tex.own)):
        for m, hit in (("localized", (tex.score > t) & (tex.inside >= .5)), ("alert", tex.score > t)):
            q = tex.assign(hit=hit.astype(float)).pivot(index=["code", "group"], columns=["condition", "variant", "seed"], values="hit"); finite.finite(q, m); W = decide.weights(q.index.get_level_values("group"))
            for k in q: X[(label, m, *k)] = decide.mean(W, q[k]); shares.append(dict(threshold=label, measure=m, condition=k[0], run=c.name_of(*k[1:]), images=len(q), count=int(q[k].sum())) | LIMITS(X[(label, m, *k)]))
    runs = pd.DataFrame(rows).merge(pd.DataFrame(shares).query("threshold == '0.5' and measure == 'localized'").pivot(index="run", columns="condition", values="estimate").add_prefix("localized: ").reset_index(), on="run"); order = {c.name_of(*x): i for i, x in enumerate(c.NINE)}
    runs = runs.sort_values("run", key=lambda x: x.map(order)); runs.to_csv(c.OUT / "runs.csv", index=False); pd.DataFrame(shares).sort_values(["threshold", "measure", "condition", "run"]).to_csv(c.OUT / "texture_shares.csv", index=False)
    z, e = np.load(c.OUT / "releases.npz"), ev.dates().set_index("event"); e = e.loc[z["events"]].reset_index(); z = {k: z[k] for k in z.files}; assert c.DRY or len(e) == 129
    dates = dates_of(z, e, range(len(e)), thr, list(z["runs"])); dates.to_csv(c.OUT / "releases.csv", index=False)

    if failed: reading = dict(failed_runs=failed, verdict="H4, H5 and H6 are undecided: a run failed twice")
    else:
        t, again = decide.stage3(tex.assign(localized=(tex.score > .5) & (tex.inside >= .5)), real); t.to_csv(c.OUT / "tests.csv", index=False); again.to_csv(c.OUT / "tests_runs.csv", index=False)
        assert np.allclose(again.set_index(["variant", "seed"]).real_found.sort_index(), runs.set_index(["variant", "seed"]).found.sort_index())
        ways, pairs = [], [("N", None), ("D10", None), ("C20", None), ("D10", "C20"), ("D10", "N"), ("C20", "N")]
        for label in ("0.5", "own"):
            for m in ("localized", "alert"):
                for k in ev.CONDITIONS:
                    x = {(v, s): X[label, m, k, v, s] for v in c.HOW for s in c.SEEDS}; ways += [dict(threshold=label, measure=m, condition=k, what=a if b is None else f"{a} - {b}") | over_seeds(x, S, a, b) for a, b in pairs]
        w = pd.DataFrame(ways); w.to_csv(c.OUT / "texture_means.csv", index=False)
        pd.DataFrame([dict(images=n, what=a if b is None else f"{a} - {b}") | over_seeds(x, S, a, b) for n, x in (("all sites", found), ("new sites", found_new)) for a, b in pairs]).to_csv(c.OUT / "real_means.csv", index=False)
        at = w[(w.threshold == "0.5") & (w.measure == "localized") & (w.condition == "incompatible")].set_index("what").estimate
        reading = dict(failed_runs=[], verdicts=dict(zip(t.hypothesis, t.verdict)), D10_minus_N_on_its_own_plumes=float(t.learned.iloc[0]), D10_answers_texture=bool(t.D10_answers_texture.iloc[0]), C20_answers_texture=bool(t.C20_answers_texture.iloc[0]), N_on_incompatible_texture=float(at["N"]), N_answers_texture=bool(at["N"] > .10), both_answer_and_H4_not_confirmed=bool(t.D10_answers_texture.iloc[0] and t.C20_answers_texture.iloc[0] and t.verdict.iloc[0] != "confirmed"))
    (c.OUT / "reading.json").write_text(json.dumps(reading, indent=1))
    if not c.DRY:
        print(json.dumps(reading, indent=1))
        if not failed: print(t.round(5).to_string(index=False), "\n"); print((100 * w[(w.threshold == "0.5") & (w.measure == "localized")].pivot(index="condition", columns="what", values="estimate").loc[list(ev.CONDITIONS)]).round(1).to_string(), "\n")
        print(runs.round(3).T.to_string(), "\n"); print(dates.pivot_table(index=["threshold", "dates_of", "measure"], columns="run", values="estimate", sort=False).round(3).to_string())


if __name__ == "__main__":
    c.start(); main()
