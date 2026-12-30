"""Confirmatory experiment of Task 5A: five nearest PAST references, new sites. See PROTOCOL.md; nothing here may change after the freeze.

Rules         best1: the reference with the smallest band difference, threshold 0.5. mean5: mean of the five scores.
Place         strongest region of the mean map of the five, >= 50 % inside the plume mask with a rim of one 20 m pixel; the same for both rules.
Losing two    every choice of 3 of the 5 references (10 choices): the rule is applied to what is left.
Thresholds    equal alarm rate at zero dose on 303 calibration sites (94 + 209 sites of Task 4A, seen).

Run: sh task5a/run.sh -m task5a.confirm score [helpers] | analyse new | analyse dev
"""
import sys
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from task4a import analysis as an
from task4a.common import CACHE as OLD, DOSES, WEAK, WIND, sha_array, table
from task4a.peaks import peak, where
from task5a.common import CACHE, RES, SEED

N = 5
SUBS = [s for r in range(1, N + 1) for s in combinations(range(N), r)]  # 31 sets of available references
AT = {s: i for i, s in enumerate(SUBS)}
ALL, ONE, THREE = AT[tuple(range(N))], [AT[(i,)] for i in range(N)], [AT[s] for s in combinations(range(N), 3)]
GRID, HALF = an.GRID, an.PUBLISHED
INSIDE, PLUME = .5, 4
N_BOOT = 20_000
MARGIN, TEN_M = -.05, .10  # largest tolerated loss of detections; smallest overstatement by the 10 m insertion that matters


def every_mean(maps, masks):
    """31 x 7: strongest region of the mean map of every set of references."""
    return np.array([where(maps[list(s)].mean(0) if len(s) > 1 else maps[s[0]], masks, 1e-5) for s in SUBS])


def score(helpers=5):
    from task4a.plume import gaussian_fine, insert
    from task5a.freeze import check
    from task5a.insertion import variant
    from task5a.scoring import run
    check("A")
    s = pd.read_csv(RES / "scenes_new.csv").query("excluded.isna()").sort_values("scene_code").set_index("scene_code")
    refs = dict(list(pd.read_csv(RES / "references_new.csv").groupby("scene_code")))

    def jobs(code):
        p, z = SimpleNamespace(**s.loc[code]), np.load(CACHE / "inputs" / f"{code}.npz")
        t, cloud, bg, src, unit = z["target"], z["cloudmask"], z["refs"], tuple(int(v) for v in z["src"]), z["uv"]
        assert sha_array(t) == p.target_sha and sha_array(bg) == p.refs_sha
        M = np.concatenate([z["masks"], np.stack([binary_dilation(x, np.ones((5, 5))) for x in z["masks"]])])
        out = [(f"main|4|{q}", insert(t, gaussian_fine(q, *(unit * WIND), src), p), unit * WIND) for q in DOSES]
        out += [("10old|4|1500", variant(t, 1500, unit * WIND, src, p, "10old"), unit * WIND)]
        out += [(f"main|{w:.0f}|{q}", insert(t, gaussian_fine(q, *(unit * w), src), p), unit * w) for w in (2., 8.) for q in (0, 2000, 5000)]
        return dict(difference=refs[code].sort_values("ref").difference.to_numpy()), M, [(tag, im, bg, cloud, uv) for tag, im, uv in out]
    run("new", list(s.index), jobs, every_mean, helpers)


# ---------------------------------------------------------------- from scores to scene values
def scene(a, d):
    """a: 31 x 7 or, for the calibration, 5 x 7 single maps; d: differences of the five references. Scores of both rules with all five references and with every three."""
    s = a[ONE, 0]
    three = np.array(list(combinations(range(N), 3)))
    return dict(best=s[d.argmin()], mean=s.mean(), best3=s[three[np.arange(len(three)), d[three].argmin(1)]], mean3=s[three].mean(1), one=s)


def values(a, d):
    """Curves over GRID of the per-scene measures. V, V3: right place, from the mean map of the references in use."""
    x, k = scene(a, d), GRID[None]
    V, V3 = a[ALL, PLUME] >= INSIDE, (a[THREE, PLUME] >= INSIDE)[:, None]
    out = {}
    for name, full, three in (("best1", x["best"], x["best3"]), ("mean5", x["mean"], x["mean3"])):
        A, A3 = full > GRID, three[:, None] > k
        H3 = A3 & V3
        out |= {("alarm", name): A, ("detection", name): A & V, ("changes", name): (A3 != A).mean(0), ("stable_miss", name): ~H3.any(0), ("always", name): H3.all(0), ("detection3", name): H3.mean(0)}
    return {k: np.asarray(v, float) for k, v in out.items()}


def site_mean(X, sites):
    return pd.DataFrame(X).groupby(np.asarray(sites)).mean().to_numpy()


def calibration():
    """site x GRID of zero-dose alarms on the 303 sites of Task 4A, five nearest past references of the ten."""
    out, group = {"best1": [], "mean5": []}, []
    for role in ("cal", "test"):
        s = table(f"scenes_{role}").query("excluded.isna()").sort_values("scene_code")
        for p in s.itertuples():
            z = np.load(OLD / f"scores_{role}" / f"{p.scene_code}.npz")
            a, d = z["main|4|0|past|1"][:N], z["difference"][z["pool_past"]][:N]
            out["best1"].append(a[d.argmin(), 0] > GRID)
            out["mean5"].append(a[:, 0].mean() > GRID)
            group.append(role + p.id_location)
    return {k: site_mean(np.array(v, float), group) for k, v in out.items()}


def thresholds(C, W):
    r = W @ C["mean5"] / W.sum(1)[:, None]
    return an.threshold(r, W @ C["best1"][:, HALF] / W.sum(1))


def seen_scenes():
    """The 303 sites of Task 4A in the shape of the new scores (first date, past references). For layout tests and for the power calculation only.
    The place of three references is not stored there, so the place of five is used."""
    out, info = [], []
    for role in ("cal", "test"):
        s = table(f"scenes_{role}").query("excluded.isna()").sort_values("scene_code")
        s = s[~s.id_location.duplicated()]
        for c in s.scene_code:
            z, r = np.load(OLD / f"scores_{role}" / f"{c}.npz"), {}
            for q in DOSES:
                a = np.zeros((len(SUBS), 7))
                a[:] = z[f"main|4|{q}|past|5"][0]
                a[ONE] = z[f"main|4|{q}|past|1"][:N]
                r[f"main|4|{q}"] = a
            i = z["difference"][z["pool_any"]].argmin()  # the 10 m insertion exists only for the ten nearest dates of any sign
            r["ten"] = [float(z[k][i, 0] > .5 and z[k][i, PLUME] >= INSIDE) for k in ("grid10|4|1500|any|1", "main|4|1500|any|1")]
            out.append(dict(r, difference=z["difference"][z["pool_past"]][:N]))
        info.append(s)
    return pd.concat(info).reset_index(drop=True), out


def at(X, idx, W):
    """draws: weighted mean over sites of X at the threshold of each draw"""
    out = np.empty(len(W))
    for u in np.unique(idx):
        j = idx == u
        out[j] = W[j] @ X[:, u] / W[j].sum(1)
    return out


def analyse(role):
    if role == "new":
        from task5a.freeze import check
        from task5a.scoring import usable
        check("A")
        s = pd.read_csv(RES / "scenes_new.csv").query("excluded.isna()").sort_values("scene_code")
        s = s[s.scene_code.isin(usable("new", list(s.scene_code)))].reset_index(drop=True)
        Z = [dict(np.load(CACHE / "scores_new" / f"{c}.npz")) for c in s.scene_code]
    else:
        s, Z = seen_scenes()
        [z.pop("ten") for z in Z]
    sites, first = np.unique(s.id_location, return_index=True)
    info, C = s.iloc[first].reset_index(drop=True), calibration()
    W, Wc = an.draws(np.arange(len(sites)), N_BOOT, SEED), an.draws(np.arange(len(C["best1"])), N_BOOT, SEED + 1)
    cv, scenes = {}, {}
    for tag in [k for k in Z[0] if k != "difference"]:
        v = [values(z[tag], z["difference"]) for z in Z]
        v = {k: np.array([x[k] for x in v]) for k in v[0]}
        scenes[tag] = v
        cv[tag] = {k: site_mean(x, s.id_location) for k, x in v.items()}
    cv["main|4|-1"] = {k: np.mean([cv[f"main|4|{q}"][k] for q in WEAK], 0) for k in cv["main|4|0"]}  # equal weight for 1, 1.5, 2, 3 t/h
    half = np.full(N_BOOT + 1, HALF)
    here = {m: cv["main|4|0"]["alarm", m] for m in ("best1", "mean5")}
    t = {"published": half, "matched": thresholds(C, Wc), "matched on the new sites": thresholds(here, W)}
    region = an.regions(info)
    big = region == np.bincount(region).argmax()
    usa = info.country.to_numpy() == "United States of America"
    new = info.strictly_new.to_numpy(bool)
    groups = {"all": np.ones(len(sites), bool), "new to the network": new, "known region": ~new, "United States": usa, "other countries": ~usa, "largest 50 km group": big, "without the largest 50 km group": ~big}
    rows, keep = [], {}
    for g, sel in groups.items():
        w = W * sel
        w = np.where((w.sum(1) > 0)[:, None], w, sel * 1.)
        for tag, x in cv.items():
            family, wind, dose = tag.split("|")
            for point, idx in t.items():
                for m in ("alarm", "detection", "changes", "stable_miss", "always", "detection3"):
                    a, b = at(x[m, "best1"], half, w), at(x[m, "mean5"], idx, w)
                    keep[g, tag, point, m] = b - a
                    rows.append(dict(group=g, sites=int(sel.sum()), scenes=int(np.isin(s.id_location, sites[sel]).sum()), insertion=family, wind=int(wind), dose=int(dose), point=point, measure=m, best1=a[0], mean5=b[0], threshold=GRID[idx[0]]) | an.interval(b - a))
    # sites with several dates: missed on every one of them
    several = s.groupby("id_location").scene_code.transform("size").to_numpy() > 1
    w = W[:, np.isin(sites, s.id_location[several])]
    for q in WEAK + [5000]:
        never = {m: 1 - pd.DataFrame(scenes[f"main|4|{q}"]["detection", m][several]).groupby(s.id_location[several].to_numpy()).max().to_numpy() for m in ("best1", "mean5")} if several.any() else None
        for point, idx in t.items() if several.any() else ():
            a, b = at(never["best1"], half, w), at(never["mean5"], idx, w)
            rows.append(dict(group="sites with 2-3 dates", sites=w.shape[1], scenes=int(several.sum()), insertion="main", wind=4, dose=q, point=point, measure="missed on every date", best1=a[0], mean5=b[0], threshold=GRID[idx[0]]) | an.interval(b - a))
    T = pd.DataFrame(rows)
    T.round(6).to_csv(RES / f"confirm_{role}.csv", index=False)
    print("calibration sites", len(C["best1"]), {k: (GRID[v[0]], *np.percentile(GRID[v], [2.5, 97.5])) for k, v in t.items()}, "| sites", len(sites), "scenes", len(s), "| 50 km groups", len(set(region)), "largest", big.sum())
    verdict(T, cv, t, W, region, big, role)


def verdict(T, cv, t, W, region, big, role):
    """The four hypotheses of the protocol, one-sided at 0.025, Holm over the four; then the same contrast in the pre-specified checks."""
    k, R = cv["main|4|-1"], an.draws(region, N_BOOT, SEED + 2)
    half = t["published"]
    contrast = {"H1": lambda w, idx: at(k["detection", "mean5"], idx, w) - at(k["detection", "best1"], half, w), "H2": lambda w, idx: at(k["detection", "mean5"], half, w) - at(k["detection", "best1"], half, w),
                "H3": lambda w, idx: at(k["stable_miss", "mean5"], half, w) - at(k["stable_miss", "best1"], half, w)}
    if "10old|4|1500" in cv:
        contrast["H4"] = lambda w, idx: at(cv["10old|4|1500"]["detection", "best1"], half, w) - at(cv["main|4|1500"]["detection", "best1"], half, w)
    limit = {"H1": (MARGIN, 1), "H2": (0, -1), "H3": (0, 1), "H4": (TEN_M, 1)}
    out = []
    for h, f in contrast.items():
        c, sign = limit[h]
        b = f(W, t["matched"])
        assert np.isfinite(b).all()
        r = dict(hypothesis=h, limit=c, estimate=b[0], low=np.percentile(b[1:], 2.5), high=np.percentile(b[1:], 97.5), p_one_sided=((sign * b[1:] <= sign * c).sum() + 1) / len(b))
        checks = {"50km": f(R, t["matched"]), "without_largest_group": f(np.where((W * ~big).sum(1)[:, None] > 0, W * ~big, ~big * 1.), t["matched"])} | ({"own_threshold": f(W, t["matched on the new sites"])} if h == "H1" else {})
        for name, x in checks.items():
            lo, hi = np.percentile(x[1:], [2.5, 97.5])
            r |= {f"{name}_estimate": x[0], f"{name}_low": lo, f"{name}_high": hi}
        r["checks_hold"] = all((r[f"{n}_low"] > c) if sign > 0 else (r[f"{n}_high"] < c) for n in checks)
        out.append(r)
    V = pd.DataFrame(out)
    V["p_holm"] = an.holm(V.p_one_sided)
    V["confirmed"] = V.p_holm < .025
    V.round(6).to_csv(RES / f"verdict_{role}.csv", index=False)
    print(V.round(4).T.to_string())
    x = T[(T.group == "all") & (T.insertion == "main") & (T.wind == 4) & (((T.dose == 0) & (T.measure == "alarm")) | (T.dose == -1))]
    print(x[["dose", "point", "measure", "best1", "mean5", "threshold", "estimate", "low", "high"]].round(3).to_string())


if __name__ == "__main__":
    score(int(sys.argv[2]) if len(sys.argv) > 2 else 5) if sys.argv[1] == "score" else analyse(sys.argv[2])
