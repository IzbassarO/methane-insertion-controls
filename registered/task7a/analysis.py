"""From stored scores to contrasts, intervals and the verdicts of PROTOCOL.md.

Unit: a cell = one site x one field cluster (wind regime of the LES, release case of MicroHH, wind of WRF). Every cell has equal weight.
Bootstrap: crossed. 50 km groups of sites and field clusters are resampled independently, whole; a cell gets the product of the two weights.
Few field clusters: beside the percentile interval a t interval with (clusters - 1) degrees of freedom is computed; the wider side decides.

Run: sh task7a/run.sh -m task7a.analysis
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RES, CACHE = HERE / "results", HERE / "cache"
SEED, N_BOOT, LIMIT, HALF, INSIDE = 270104, 20_000, .10, .5, .5
MEASURES = ["detection", "alarm", "own_map", "mean5"]
PAIRS = {"A-C": ("A10", "C20psf"), "A-D": ("A10", "D10psf"), "A-B": ("A10", "B20"), "D-C": ("D10psf", "C20psf"), "B-C": ("B20", "C20psf")}


def load(design=None, scenes=None, folder=None):
    d = pd.read_csv(RES / "design.csv.gz") if design is None else design
    s = pd.read_csv(RES / "scenes.csv") if scenes is None else scenes
    parts, skipped = [], []
    for p in s.itertuples():
        f = (folder or CACHE / "scores") / f"{p.code}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        v, best = z["values"], int(np.argmin([float(x) for x in str(p.differences).split()]))
        parts.append(pd.DataFrame(dict(run=z["run"], score=v[:, best], mean=v[:, :5].mean(1), place=v[:, 5], own_place=v[:, 6])))
        skipped.append(z["skipped"])
    x = d.merge(pd.concat(parts), on="run", how="inner").merge(s[["code", "pool", "group", "satellite", "country", "strictly_new", "b12", "texture"]], on="code")
    x["alarm"] = (x.score > HALF).astype(float)
    x["detection"] = x.alarm * (x.place >= INSIDE)  # the primary measure, same rule as H4 of Task 5A
    x["own_map"] = x.alarm * (x.own_place >= INSIDE)
    x["mean5"] = ((x["mean"] > HALF) & (x.place >= INSIDE)).astype(float)
    return x, np.concatenate(skipped).astype(int)


def table(x, variant, measure):
    """sites x clusters; several images of one cell (phases, rates) are averaged first."""
    return x[x.variant == variant].pivot_table(index="code", columns="cluster", values=measure, aggfunc="mean")


def boot(cells, group, seed=SEED, n=N_BOOT, clusters=True):
    """cells: list of arrays sites x clusters (NaN = excluded) sharing the same draws -> list of (n + 1) values; entry 0 is the estimate."""
    rng, (S, K) = np.random.default_rng(seed), cells[0].shape
    u, inv = np.unique(np.asarray(group), return_inverse=True)
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)[:, inv].astype(float)
    v = rng.multinomial(K, np.full(K, 1 / K), size=n).astype(float) if clusters and K > 1 else np.ones((n, K))
    w, v = np.vstack([np.ones(S), w]), np.vstack([np.ones(K), v])
    out = []
    for c in cells:
        ok = np.isfinite(c)
        num, den = ((w @ np.where(ok, c, 0)) * v).sum(1), ((w @ ok.astype(float)) * v).sum(1)
        out.append(np.divide(num, den, out=np.full(n + 1, np.nan), where=den > 0))
    return out


def interval(b, K, limit=0.0):
    e, r = b[0], b[1:][np.isfinite(b[1:])]
    lo, hi = np.percentile(r, [2.5, 97.5])
    out = dict(estimate=e, low=lo, high=hi, clusters=K)
    p = ((r <= limit).sum() + 1) / (len(r) + 1)
    if K > 1:
        se = r.std() * np.sqrt(K / (K - 1))
        h = stats.t.ppf(.975, K - 1) * se
        p = max(p, stats.t.sf((e - limit) / se, K - 1)) if se > 0 else p
        out |= dict(low=min(lo, e - h), high=max(hi, e + h), percentile_low=lo, percentile_high=hi)
    return out | dict(p_one_sided=p)


def contrast(x, pair, measure, limit=0.0, **k):
    a, b = (table(x, v, measure) for v in PAIRS[pair])
    a, b = a.align(b, join="inner")
    g = x.drop_duplicates("code").set_index("code").group.reindex(a.index)
    d = (a - b).to_numpy()
    r = interval(boot([d], g, **k)[0], d.shape[1], limit)
    m = np.isfinite(d)
    return dict(contrast=pair, measure=measure, first=np.nanmean(np.where(m, a, np.nan)), second=np.nanmean(np.where(m, b, np.nan)), sites=len(d), groups=g.nunique(), cells=int(m.sum())) | r


def holm(p):
    p = np.asarray(p, float)
    o, a = np.argsort(p), np.empty(len(p))
    a[o] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[np.argsort(p)]), 1)
    return a


MISSING = .05  # largest share of lost sites or main cells with which a verdict is given


def completeness(x, skipped, d, s):
    """Every run of the design is scored, left out for cloud, or belongs to a lost scene; nothing goes missing in silence."""
    done = set(x.code) | set(d.code[d.run.isin(skipped)])
    want = d[d.code.isin(done)].run
    assert not x.run.duplicated().any() and set(x.run) | set(skipped) == set(want) and not set(x.run) & set(skipped), "runs of a scored scene are missing"
    n = (d.family == "main").sum()
    return dict(sites_planned=len(s), sites_scored=x.code.nunique(), lost_scenes=sorted(set(s.code) - done), main_cells_missing=float(1 - (x.family == "main").sum() / n), missing_too_many=bool(max(1 - x.code.nunique() / len(s), 1 - (x.family == "main").sum() / n) > MISSING))


ABSORPTION = ["absorption x 0.8", "absorption x 1.2", "absorption whole column"]


def subsets(x):
    big = x.drop_duplicates("code").group.value_counts().idxmax()
    q = lambda c: x[c] > x.drop_duplicates("code")[c].median()
    return {"all sites": x.run >= 0, "s4: sites of Task 4A": x.pool == "s4", "s5: sites of Task 5A": x.pool == "s5", "new: never used sites": x.pool == "new", "without the largest 50 km group": x.group != big, "largest 50 km group": x.group == big,
            "Sentinel-2A": x.satellite == "S2A", "Sentinel-2B": x.satellite == "S2B", "not seen in network training": x.strictly_new.astype(bool), "seen or next to seen": ~x.strictly_new.astype(bool), "United States": x.country == "United States of America", "other countries": x.country != "United States of America",
            "bright surface": q("b12"), "dark surface": ~q("b12"), "mottled surface": q("texture"), "smooth surface": ~q("texture")}


def verdicts(x):
    """Primary hypothesis and the five secondary ones."""
    main, rows = x[x.family == "main"], []
    h1 = contrast(main, "A-C", "detection", LIMIT)
    rows.append(dict(hypothesis="H1", limit=LIMIT) | h1)
    second = {"S1": contrast(main, "A-D", "detection"), "S2": contrast(main, "A-B", "detection")}
    t = {v: table(main, v, "detection").to_numpy() for v in ("A10", "C20psf", "D10psf")}
    g = main.drop_duplicates("code").set_index("code").group.reindex(table(main, "A10", "detection").index)
    s3 = (t["A10"] - t["D10psf"]) - (t["D10psf"] - t["C20psf"])
    second["S3"] = dict(contrast="(A-D)-(D-C)", measure="detection", cells=int(np.isfinite(s3).sum())) | interval(boot([s3], g)[0], s3.shape[1])
    second["S4"] = contrast(x[x.family == "microhh"], "A-C", "detection")
    weakest = [contrast(x[x.family == f], "A-C", "detection") | dict(note=f) for f in ABSORPTION]
    second["S5"] = max(weakest, key=lambda r: r["p_one_sided"])  # all three must pass
    for (k, r), p in zip(second.items(), holm([r["p_one_sided"] for r in second.values()])):
        rows.append(dict(hypothesis=k, limit=0.0) | r | dict(p_holm=p, confirmed=p < .025))
    rows[0] |= dict(p_holm=h1["p_one_sided"], confirmed=h1["low"] > LIMIT, direction_reproduced=h1["low"] > 0)
    return pd.DataFrame(rows)


def decision(x, V, T, complete):
    """GO / LIMITED GO / NO-GO exactly as in PROTOCOL.md, section 8."""
    pick = lambda **k: T.loc[np.logical_and.reduce([T[a] == b for a, b in k.items()])]
    ac = dict(contrast="A-C", measure="detection")
    v = V.set_index("hypothesis")
    regimes = pick(family="main", level="regime", **ac).estimate
    phases = pick(family="phase", level="phase", **ac).estimate
    cases = pick(family="microhh", level="regime", **ac).estimate
    no_big = pick(family="main", level="subset", part="without the largest 50 km group", **ac).iloc[0]
    checks = dict(lower_bound_above_10=bool(v.low["H1"] > LIMIT), lower_bound_above_0=bool(v.low["H1"] > 0), regimes_positive=int((regimes > 0).sum()), regimes=len(regimes), phases_positive=int((phases > 0).sum()), phases=len(phases), microhh_mean_positive=bool(v.estimate["S4"] > 0), microhh_cases_positive=int((cases > 0).sum()),
                  without_largest_group_above_0=bool(no_big.low > 0), absorption_all_above_0=bool(v.confirmed["S5"]))
    broken = not checks["lower_bound_above_0"] or not checks["microhh_mean_positive"] or checks["phases_positive"] <= 1
    robust = checks["regimes_positive"] >= 8 and checks["phases_positive"] == 4 and checks["microhh_cases_positive"] >= 3 and checks["without_largest_group_above_0"] and checks["absorption_all_above_0"]
    unfinished = complete["missing_too_many"] or (len(regimes), len(phases), len(cases)) != (10, 4, 4)
    checks |= complete
    checks["decision"] = "NO DECISION" if unfinished else "NO-GO" if broken else "GO" if checks["lower_bound_above_10"] and robust else "LIMITED GO"
    return checks


def main():
    from task7a.freeze import check, digest_scores
    import json
    check()
    log = [json.loads(r) for r in open(RES / "run_log.jsonl")]
    assert log[-1]["scores_sha256"] == digest_scores(), "scores changed after the run"
    x, skipped = load()
    d = pd.read_csv(RES / "design.csv.gz")
    complete = completeness(x, skipped, d, pd.read_csv(RES / "scenes.csv"))
    d[d.run.isin(skipped)].groupby(["family", "cluster"]).size().rename("images_left_out").reset_index().to_csv(RES / "left_out.csv", index=False)
    rows = []

    def add(y, level, part, pairs, measures=("detection",), **k):
        for pair in pairs:
            if not set(PAIRS[pair]) <= set(y.variant):
                continue
            for m in measures:
                rows.append(dict(family=y.family.iloc[0], kgh=y.kgh.iloc[0], level=level, part=part) | contrast(y, pair, m, **k))
    for (fam, q), y in x.groupby(["family", "kgh"]):
        add(y, "all", "", PAIRS, MEASURES)
        if y.cluster.nunique() > 1:
            for c, z in y.groupby("cluster"):
                add(z, "regime", c, PAIRS)
    main_ = x[x.family == "main"]
    for name, k in subsets(main_).items():
        add(main_[k], "subset", name, PAIRS)
    for (a, b), z in x[x.family == "phase"].groupby(["off_row", "off_col"]):
        add(z, "phase", f"{a:g} m, {b:g} m", ["A-C"])
    for (a, b), z in main_.groupby(["off_row", "off_col"]):
        add(z, "offset", f"{a:g} m, {b:g} m", ["A-C"])
    five = main_[main_.cluster.isin(["L01", "L03", "L05", "L07", "L09"])]
    add(five, "five regimes", "reference for the sensitivity runs", ["A-C"], MEASURES)
    T = pd.DataFrame(rows)
    T["interval_covers"] = np.where(T.clusters > 1, "sites and fields", "sites only")
    T["transport_speed"] = T.part.where(T.level == "regime").map(pd.read_csv(RES / "fields.csv").groupby("cluster").wind.mean())
    T.round(6).to_csv(RES / "contrasts.csv", index=False)
    V = verdicts(x)
    V.round(6).to_csv(RES / "verdicts.csv", index=False)
    # response width: C with a changed response against A of the same cells of the main run
    out, a, g = [], table(five, "A10", "detection"), five.drop_duplicates("code").set_index("code").group
    for fam in ["main", "response x 0.85", "response x 1.15", "response + 20 m box (double blur)"]:
        c = table(five if fam == "main" else x[x.family == fam], "C20psf", "detection")
        p, q = a.align(c, join="inner")
        out.append(dict(response=fam.replace("main", "reference"), C=np.nanmean(q)) | interval(boot([(p - q).to_numpy()], g.reindex(p.index))[0], p.shape[1]))
    pd.DataFrame(out).round(6).to_csv(RES / "response.csv", index=False)
    # generators on the same sites: difference of the contrasts
    out = []
    G = {k: (table(x[x.family == k], "A10", "detection") - table(x[x.family == k], "C20psf", "detection")) for k in ("main", "gauss", "microhh", "wrf")}
    for k in ("gauss", "microhh", "wrf"):
        a, b = G["main"].align(G[k], join="inner", axis=0)
        g = x.drop_duplicates("code").set_index("code").group.reindex(a.index)
        A, B = boot([a.to_numpy()], g)[0], boot([b.to_numpy()], g)[0]
        out.append(dict(generators=f"LES minus {k}", les=A[0], other=B[0]) | interval(A - B, min(a.shape[1], b.shape[1] if b.shape[1] > 1 else 99)))
    pd.DataFrame(out).round(6).to_csv(RES / "generators.csv", index=False)
    z = x[x.family == "zero"]
    pd.DataFrame([dict(measure=m, **interval(boot([table(z, "A10", m).to_numpy()], z.drop_duplicates("code").set_index("code").group.reindex(table(z, "A10", m).index))[0], 10)) for m in MEASURES]).round(6).to_csv(RES / "zero_dose.csv", index=False)
    D = decision(x, V, T, complete)
    (RES / "decision.json").write_text(json.dumps(D, indent=1))
    x.drop(columns=["group", "country", "satellite", "strictly_new", "b12", "texture"]).to_csv(RES / "scores.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    print(V.round(4).to_string(), "\n", T[(T.level == "all")].round(3).to_string(), "\n", json.dumps(D, indent=1))


if __name__ == "__main__":
    main()
