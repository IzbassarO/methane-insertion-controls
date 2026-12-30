"""Intervals, tests and verdicts of PROTOCOL.md. Sealed. Input are tables of decisions per image; no network here.
Run the checks on made-up data: sh task10/run.sh -m task10.decide"""
import numpy as np
import pandas as pd

from task7a.analysis import holm

N_BOOT, SEED, FAMILY = 20_000, 20261228, .025  # one-sided family level


def weights(group, n=N_BOOT, seed=SEED):
    """Row 0: every group once (the estimate). Rows 1..n: 50 km groups drawn with replacement; an image gets the count of its group."""
    u, inv = np.unique(np.asarray(group), return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)
    return np.vstack([np.ones(len(u), int), w])[:, inv].astype(np.float32)


def mean(W, x):
    """einsum on purpose: on this Mac `float32 matrix @ vector` of numpy 2.5.5 (Accelerate) returns stray NaN when the memory of the result held NaN before (116 to 300 of 300 trials; float64 and matrix @ matrix: 0)."""
    return np.einsum("ij,j->i", W, np.asarray(x, float)) / W.sum(1, dtype=float)


def row(draws, margin=0.0, side=1):
    """side 1: H says value > margin; side -1: value < margin. p: share of draws on the wrong side."""
    assert np.isfinite(draws).all(), "a draw is not finite"
    e, r = float(draws[0]), draws[1:]
    lo, hi = np.percentile(r, [2.5, 97.5])
    return dict(estimate=e, low=float(lo), high=float(hi), margin=margin, p=float(((side * (r - margin) <= 0).sum() + 1) / (len(r) + 1)))


def reading_2a(d):
    """Rule of the task: shifted minus compatible above 20 points = the network notices the broken grid; below 5 = fine ripple; otherwise undecided. `firm`: the whole interval lies on that side."""
    v = "grid violation" if d["estimate"] > .20 else "fine ripple" if d["estimate"] < .05 else "undecided"
    return d | dict(reading=v, firm=bool(d["low"] > .20 if v == "grid violation" else d["high"] < .05 if v == "fine ripple" else d["low"] >= .05 and d["high"] <= .20))


def verdicts(tests):
    """tests: {name: (draws, margin, side)} -> table; confirmed if Holm-adjusted p <= FAMILY and the limit of the interval is beyond the margin."""
    t = pd.DataFrame([dict(hypothesis=k) | row(*v) for k, v in tests.items()])
    t["p_holm"] = holm(t.p)
    side = np.array([v[2] for v in tests.values()])
    t["confirmed"] = (t.p_holm <= FAMILY) & np.where(side > 0, t.low > t.margin, t.high < t.margin)
    return t


def stage2b(t):
    """t: one row per site x network x condition; columns code, group, model, condition, localized."""
    p = t.pivot_table(index=["code", "group"], columns=["model", "condition"], values="localized", aggfunc="first").astype(float)
    assert p.notna().all().all(), "a condition is missing for some site"
    W, m, n = weights(p.index.get_level_values("group")), p["MARS-S2L"], p["MARS-S2L, no simulation"]
    return verdicts({"H1 incompatible - compatible > 50": (mean(W, m["incompatible"] - m["compatible"]), .50, 1), "H2 10 m injection - sensor-consistent > 10": (mean(W, m["10 m injection"] - m["sensor-consistent"]), .10, 1),
                     "H3 no simulation: incompatible - nothing < 10": (mean(W, n["incompatible"] - n["nothing"]), .10, -1)})


def found_at(W, score, plume, rate=.05):
    """Share of plume images above the threshold that lets `rate` of the images without a plume through; the threshold is chosen again in every draw."""
    n, p = np.flatnonzero(~plume), np.flatnonzero(plume)
    o = n[np.argsort(-score[n], kind="stable")]
    out = np.empty(len(W))
    for a in range(0, len(W), 1000):
        w = W[a:a + 1000]; c = np.cumsum(w[:, o], 1)
        k = (c <= rate * c[:, -1:]).sum(1)  # number of leading negatives that may pass
        thr = np.where(k < len(o), score[o][np.minimum(k, len(o) - 1)], -np.inf)
        out[a:a + 1000] = (w[:, p] * (score[p][None] > thr[:, None])).sum(1) / np.maximum(w[:, p].sum(1), 1)
    return out


GATE = .10  # H4 is read only if D10 learned to find the plumes that were inserted its way


def stage3(texture, real):
    """texture: code, group, variant (N, D10, C20), seed, condition ("incompatible", "10 m injection"), localized (threshold 0.5). real: id, group, plume, variant, seed, score.
    Draws: 50 km groups and, independently, the three seeds, so that three runs are not taken for more than three."""
    seeds = sorted(real.seed.unique()); rng = np.random.default_rng(SEED + 1)
    S = np.vstack([np.ones(len(seeds)), rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=N_BOOT)]) / len(seeds)
    q = texture.pivot_table(index=["code", "group"], columns=["condition", "variant", "seed"], values="localized", aggfunc="first").astype(float)
    assert len(seeds) == 3 and q.notna().all().all(), "a run or an image is missing"
    W = weights(q.index.get_level_values("group"))
    tex, inj = ({(v, s): mean(W, q[c, v, s]) for v in ("N", "D10", "C20") for s in seeds} for c in ("incompatible", "10 m injection"))
    r = real.pivot_table(index=["id", "group", "plume"], columns=["variant", "seed"], values="score", aggfunc="first")
    assert r.notna().all().all(), "a score is missing"
    V, plume = weights(r.index.get_level_values("group")), r.index.get_level_values("plume").to_numpy(bool)
    fnd = {(v, s): found_at(V, r[v, s].to_numpy(), plume) for v in ("N", "D10", "C20") for s in seeds}
    d = lambda x, a, b: sum(S[:, i] * (x[a, s] - x[b, s]) for i, s in enumerate(seeds))
    t = verdicts({"H4 incompatible texture, D10 - C20 > 30": (d(tex, "D10", "C20"), .30, 1), "H5 real plumes found, C20 - D10 > -5": (d(fnd, "C20", "D10"), -.05, 1), "H6 real plumes found, C20 - N > 0": (d(fnd, "C20", "N"), 0., 1)})
    learned, answers = float(d(inj, "D10", "N")[0]), {v: float(d(tex, v, "N")[0]) > GATE for v in ("D10", "C20")}
    t["verdict"] = np.where(t.confirmed, "confirmed", "not confirmed")
    if learned <= GATE: t.loc[0, "verdict"] = "undecided: D10 did not learn the inserted plumes"
    runs = pd.DataFrame([dict(variant=v, seed=s, incompatible=tex[v, s][0], injection_10m=inj[v, s][0], real_found=fnd[v, s][0]) for v, s in tex])
    return t.assign(learned=learned, D10_answers_texture=answers["D10"], C20_answers_texture=answers["C20"]), runs


def average_precision(plume, score):
    """Area under precision against recall, one step per distinct score."""
    plume, score = np.asarray(plume, bool), np.asarray(score, float)
    o = np.argsort(-score, kind="stable"); last = np.r_[np.diff(score[o]) != 0, True]
    tp, n = np.cumsum(plume[o])[last], np.flatnonzero(last) + 1
    return float((np.diff(np.r_[0, tp]) / plume.sum() * tp / n).sum())


def choose_rate(ap):
    """{learning rate: AP on val.csv} -> the largest rate whose AP is at most 0.01 below the best."""
    return max(r for r, a in ap.items() if a >= max(ap.values()) - .01)


def epochs(spent_h, epoch_h, reserve_h=3.0, limit_h=48.0, most=10):
    """Epochs for all nine runs after the first run of ten epochs took spent_h in all, downloads and choice of the rate included."""
    return int(min(most, np.floor((limit_h - reserve_h - spent_h) / (8 * epoch_h) + 1e-9)))


def releases_2c(expected, observed, kgh, seed=SEED + 2):
    """One value per release date. Difference of the means and its interval from drawing dates, for the two rate classes."""
    (e, o, k), rows = (np.asarray(x, float) for x in (expected, observed, kgh)), []
    for name, lo, hi in (("0.5-1.0 t/h", 500, 1000), ("1.0-1.7 t/h", 1000, 1700)):
        x = (e - o)[(k > lo) & (k <= hi)]
        b = np.r_[x.mean(), x[np.random.default_rng(seed).integers(len(x), size=(N_BOOT, len(x)))].mean(1)]
        r = row(b); rows.append(dict(rate=name, dates=len(x), expected=e[(k > lo) & (k <= hi)].mean(), observed=o[(k > lo) & (k <= hi)].mean(), difference=r["estimate"], low=r["low"], high=r["high"], reading="too high" if r["low"] > 0 else "too low" if r["high"] < 0 else "no difference established"))
    return pd.DataFrame(rows)


def selfcheck():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(80), 4)
    def table(p): return pd.concat([pd.DataFrame(dict(code=np.arange(320), group=g, model=m, condition=c, localized=rng.random(320) < q)) for (m, c), q in p.items()])
    M, N = "MARS-S2L", "MARS-S2L, no simulation"
    yes = stage2b(table({(M, "incompatible"): .95, (M, "compatible"): .02, (M, "10 m injection"): .9, (M, "sensor-consistent"): .4, (N, "incompatible"): .02, (N, "nothing"): .01}))
    no = stage2b(table({(M, "incompatible"): .5, (M, "compatible"): .02, (M, "10 m injection"): .45, (M, "sensor-consistent"): .4, (N, "incompatible"): .2, (N, "nothing"): .01}))
    assert yes.confirmed.all() and not no.confirmed.any(), (yes, no)
    assert [reading_2a(row(np.r_[x, x + rng.normal(0, .01, 999)]))["reading"] for x in (.3, .01, .1)] == ["grid violation", "fine ripple", "undecided"]
    s = np.r_[np.linspace(0, 1, 100), np.full(10, .97)]; f = found_at(np.ones((1, 110), np.float32), s, np.arange(110) >= 100)
    assert f[0] == 1 and found_at(np.ones((1, 110), np.float32), np.r_[np.linspace(0, 1, 100), np.full(10, .5)], np.arange(110) >= 100)[0] == 0
    k = np.arange(900); gr = k // 3
    tex = pd.concat([pd.DataFrame(dict(code=k[:300], group=gr[:300], variant=v, seed=z, condition=c, localized=rng.random(300) < q)) for c, p in (("incompatible", (.01, .8, .05)), ("10 m injection", (.2, .9, .6))) for v, q in zip(("N", "D10", "C20"), p) for z in (1, 2, 3)])
    real = pd.concat([pd.DataFrame(dict(id=k, group=gr, plume=k < 300, variant=v, seed=z, score=np.where(k < 300, rng.normal(m, 1, 900), rng.normal(0, 1, 900)))) for v, m in (("N", 1.), ("D10", 2.), ("C20", 2.4)) for z in (1, 2, 3)])
    t, runs = stage3(tex, real); assert t.verdict.tolist() == ["confirmed"] * 3 and len(runs) == 9 and t.D10_answers_texture.all() and not t.C20_answers_texture.any(), t
    weak = tex.assign(localized=np.where((tex.condition == "10 m injection") & (tex.variant == "D10"), tex[(tex.condition == "10 m injection") & (tex.variant == "N")].localized.mean() > rng.random(len(tex)), tex.localized))
    assert stage3(weak, real)[0].verdict[0].startswith("undecided"), "the gate of H4 does not work"
    for broken in (real.iloc[1:], real[real.seed != 3]):
        try: stage3(tex, broken)
        except AssertionError: pass
        else: raise SystemExit("missing scores were accepted")
    assert average_precision([1, 0, 1, 0], [.9, .8, .7, .1]) == (1 + 2 / 3) / 2 and average_precision([1, 0], [.5, .5]) == .5
    assert choose_rate({5e-5: .800, 1.5e-4: .795, 5e-4: .78}) == 1.5e-4 and epochs(5, .3) == 10 and epochs(6, .6) == 8
    z = releases_2c(np.full(40, .9), np.zeros(40), np.r_[np.full(25, 800), np.full(15, 1200)]); assert z.reading.tolist() == ["too high"] * 2 and z.dates.tolist() == [25, 15]
    print("decide: checks passed"); print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    selfcheck()
