"""From scores to decisions, thresholds, paired contrasts and intervals.

Unit: site. Subsets of references are averaged inside the scene first and are never counted as observations.
Every bootstrap draw resamples calibration sites AND evaluated sites, and repeats the choice of thresholds.

Run: sh task4a/run.sh -m task4a.analysis dev|test
  dev   the first date of every calibration site: used to debug, to fix the localiser and to plan the sample size
  test  the new sites, once, after the freeze
"""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

from robust.sets import xyz
from task4a.common import CACHE, DOSES, K, N_BOOT, N_REF, PRIMARY, RES, SEED, WEAK, WIND, WINDS, table

SUBSETS = np.array(list(combinations(range(N_REF), K)))
_at = {tuple(s): i for i, s in enumerate(SUBSETS)}
SPLITS = np.array([(i, _at[tuple(sorted(set(range(N_REF)) - set(s)))]) for i, s in enumerate(SUBSETS) if s[0] == 0])
PICK = np.random.default_rng(SEED).integers(K, size=len(SUBSETS))  # the reference that "random1" takes from each five
GRID = np.round(np.arange(0, 1.0001, .002), 3)  # candidate thresholds
PUBLISHED = int(np.flatnonzero(GRID == .5)[0])
METHODS = ["best1", "mean5", "median5", "weighted5", "max5", "mapmean5", "random1"]
INSIDE = .5  # share of the strongest region that must lie in the plume mask (with a rim of one 20 m pixel)
POOLED = -1  # "dose" of the mean over WEAK
PLUME, UPWIND, ACROSS = 4, 5, 6  # columns of the stored regions


class Data:
    """Scores of one role; one row per scene."""

    def __init__(self, role, codes):
        self.codes = list(codes)
        self.z = [dict(np.load(CACHE / f"scores_{role}" / f"{c}.npz")) for c in self.codes]

    def has(self, tag):
        return np.array([f"{tag}|1" in z for z in self.z])

    def get(self, tag, m, rows=None):
        return np.stack([z[f"{tag}|{m}"] for i, z in enumerate(self.z) if rows is None or rows[i]])

    def difference(self, pool, rows=None):
        return np.stack([z["difference"][z[f"pool_{pool}"]] for i, z in enumerate(self.z) if rows is None or rows[i]])


def rule_scores(s, d, consensus):
    """method -> scene score for each five available references. s, d: scenes x 10; consensus: scenes x 252."""
    S, D = s[:, SUBSETS], d[:, SUBSETS]
    w = 1 / D
    return dict(best1=np.take_along_axis(S, D.argmin(2)[:, :, None], 2)[:, :, 0], mean5=S.mean(2), median5=np.median(S, 2), weighted5=(w * S).sum(2) / w.sum(2), max5=S.max(2), mapmean5=consensus,
                random1=S[:, np.arange(len(SUBSETS)), PICK])


def localisers(one, five, d, col):
    """The same answer to "is the strongest region at the plume?" for every method. consensus is the primary one."""
    hit = one[:, :, col] >= INSIDE
    h, D = hit[:, SUBSETS], d[:, SUBSETS]
    return dict(consensus=five[:, :, col] >= INSIDE, best_map=np.take_along_axis(h, D.argmin(2)[:, :, None], 2)[:, :, 0], any_map=h.any(2), three_maps=h.sum(2) >= 3)


def curve(S, V=None):
    """scenes x thresholds: share of fives with score > threshold (and with the right place, if V is given)."""
    out = np.empty((len(S), len(GRID)))
    for i, s in enumerate(S):
        v = np.ones(s.shape) if V is None else V[i].astype(float)
        b = np.searchsorted(GRID, s, side="left")  # thresholds GRID[:b] are below the score
        c = np.bincount(b, v, len(GRID) + 1)
        out[i] = (c.sum() - np.cumsum(c)[:len(GRID)]) / len(s)
    return out


def split_curves(S, V=None):
    """Disagreement of two disjoint fives, both alarm, both silent; scenes x thresholds."""
    b = np.searchsorted(GRID, S, side="left")
    if V is not None:
        b = np.where(V, b, 0)  # an alarm at the wrong place counts as no detection
    x, y = b[:, SPLITS[:, 0]], b[:, SPLITS[:, 1]]
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    tail = lambda a: np.stack([1 - np.cumsum(np.bincount(r, minlength=len(GRID) + 1))[:len(GRID)] / len(SPLITS) for r in a])
    both, either = tail(lo), tail(hi)
    return dict(D=either - both, both_alarm=both, both_silent=1 - either)


def draws(cluster, n, seed):
    u, inv = np.unique(np.asarray(cluster), return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)[:, inv].astype(float)
    return np.vstack([np.ones(len(inv)), w])  # row 0 is the estimate itself


def average(W, X):
    return W @ X / W.sum(1)[:, None]


def threshold(rate, target):
    """First threshold whose alarm rate does not exceed the target; rate: draws x thresholds, falling."""
    return (rate <= target[:, None] + 1e-12).argmax(1)


def interval(b):
    e, b = b[0], b[1:]
    q = np.percentile(b, [2.5, 97.5])
    p = min(1.0, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / (len(b) + 1))
    return dict(estimate=e, low=q[0], high=q[1], se=b.std(), p=p)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty(len(p))
    out[o] = np.minimum(a, 1)
    return out


def calibration_curves(cal, sites, wind, pool):
    """site x thresholds of zero-dose alarms per method: fives, then dates, then sites."""
    tag = f"main|{wind:.0f}|0|{pool}"
    S = rule_scores(cal.get(tag, 1)[:, :, 0], cal.difference(pool), cal.get(tag, 5)[:, :, 0])
    return {m: pd.DataFrame(curve(v)).groupby(np.asarray(sites)).mean().to_numpy() for m, v in S.items()}


class Study:
    def __init__(self, role, n_boot=N_BOOT, scenes=None, cluster=None, vary_cal=True):
        c = table("scenes_cal")
        c = c[c.excluded.isna()].sort_values("scene_code")
        self.cal, self.cal_sites = Data("cal", c.scene_code), c.id_location.to_numpy()
        s = c[~c.id_location.duplicated()] if role == "dev" else table("scenes_test").query("excluded.isna()").sort_values("scene_code")
        self.s = (s if scenes is None else s[s.scene_code.isin(scenes)]).reset_index(drop=True)
        self.x = Data("cal" if role == "dev" else "test", self.s.scene_code)
        self.W = draws(self.s.id_location if cluster is None else cluster, n_boot, SEED)
        u = c.drop_duplicates("id_location").sort_values("id_location")  # the order of calibration_curves
        n = len(u)
        self.C = draws(np.arange(n) if cluster is None else regions(u), n_boot, SEED + 1) if vary_cal else np.ones((n_boot + 1, n))
        self.rows, self.keep = [], {}

    def thresholds(self, wind, pool, target=None, own=False):
        """draws x 1 index of the threshold of each method. target None: the alarm rate of best1 at the published 0.5.
        own: thresholds matched on the evaluated sites instead of the calibration sites (sensitivity analysis only)."""
        r = {m: average(self.W, v) for m, v in self.curves(f"main|{wind:.0f}|0", pool)["alarm"].items()} if own else {m: average(self.C, v) for m, v in calibration_curves(self.cal, self.cal_sites, wind, pool).items()}
        t = r["best1"][:, PUBLISHED] if target is None else np.full(len(self.C), target)
        out = {m: threshold(v, t) for m, v in r.items()} | {"rate": t}
        return out if target is not None else out | {"best1": np.full(len(t), PUBLISHED)}

    def curves(self, tag, pool, rows=None, loc="consensus"):
        """measure -> method -> scenes x thresholds."""
        one, five, d = self.x.get(f"{tag}|{pool}", 1, rows), self.x.get(f"{tag}|{pool}", 5, rows), self.x.difference(pool, rows)
        S = rule_scores(one[:, :, 0], d, five[:, :, 0])
        V, U, A = (localisers(one, five, d, k)[loc] for k in (PLUME, UPWIND, ACROSS))
        out = {k: {} for k in ("alarm", "detection", "control_upwind", "control_across", "D", "both_alarm", "both_silent", "both_detect", "stable_miss")}
        for m, s in S.items():
            out["alarm"][m], out["detection"][m], out["control_upwind"][m], out["control_across"][m] = curve(s), curve(s, V), curve(s, U), curve(s, A)
            for k, v in split_curves(s).items():
                out[k][m] = v
            out["both_detect"][m] = split_curves(s, V)["both_alarm"]
            out["stable_miss"][m] = (out["detection"][m] == 0).astype(float)
        return out

    def at(self, X, t, rows=None):
        """draws: mean over scenes of X at the threshold of each draw."""
        W = self.W if rows is None else self.W[:, rows]
        full = np.empty(len(W))
        for u in np.unique(t):
            k = t == u
            full[k] = W[k] @ X[:, u] / W[k].sum(1)
        return full

    def contrasts(self, tag, pool, wind=WIND, points=("published", "matched"), loc="consensus", methods=METHODS, base="best1", measures=None, label=None, rows=None, target=None, own=False):
        family, w, q = tag.split("|")
        cv, out = self.curves(tag, pool, rows, loc), []
        for point in points:
            t = {m: np.full(len(self.W), PUBLISHED) for m in METHODS} if point == "published" else self.thresholds(wind, pool, target, own)
            for k in measures or cv:
                b = {m: self.at(cv[k][m], t[m], rows) for m in methods}
                sd = {m: cv[k][m][:, t[m][0]] for m in methods}
                self.keep |= {(label or family, pool, float(w), point, loc, k, m, int(q)): (b[m], sd[m], GRID[t[m][0]]) for m in methods}
                info = dict(label=label or family, pool=pool, wind=float(w), dose=int(q), point=point, localiser=loc, measure=k, n=len(sd[base]))
                out += [info | dict(method=m, versus="") | interval(b[m]) | dict(threshold=GRID[t[m][0]], sd=sd[m].std(ddof=1)) for m in methods]
                out += [info | dict(method=m, versus=base) | interval(b[m] - b[base]) | dict(threshold=GRID[t[m][0]], sd=(sd[m] - sd[base]).std(ddof=1)) for m in methods if m != base]
        self.rows += out
        return pd.DataFrame(out)


def pooled(st, base="best1"):
    """The mean over the four weak rates, draw by draw (thresholds do not depend on the rate). Stored with dose = -1."""
    for key in [k for k in st.keep if k[-1] == WEAK[0]]:
        label, pool, w, point, loc, k, m, _ = key
        if not all(key[:-1] + (q,) in st.keep for q in WEAK):
            continue
        get = lambda method, i: np.mean([st.keep[(label, pool, w, point, loc, k, method, q)][i] for q in WEAK], 0)
        info = dict(label=label, pool=pool, wind=w, dose=POOLED, point=point, localiser=loc, measure=k, n=len(get(m, 1)), method=m, threshold=st.keep[key][2])
        st.rows.append(info | dict(versus="") | interval(get(m, 0)) | dict(sd=get(m, 1).std(ddof=1)))
        if m != base:
            st.rows.append(info | dict(versus=base) | interval(get(m, 0) - get(base, 0)) | dict(sd=(get(m, 1) - get(base, 1)).std(ddof=1)))


def pick(t, **k):
    for a, b in k.items():
        t = t[t[a] == b]
    assert len(t) == 1, (k, len(t))
    return t.iloc[0]


def regions(s, km=50):
    return fcluster(linkage(xyz(s), "single"), km, "distance")


if __name__ == "__main__":
    from task4a.report_tables import run
    if sys.argv[1] == "test":
        from task4a.freeze import check
        check()
    run(sys.argv[1])
