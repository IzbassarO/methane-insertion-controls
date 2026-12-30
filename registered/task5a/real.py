"""Experiment B: real plumes that another instrument saw within an hour of Sentinel-2. See PROTOCOL_B.md; nothing here may change after the freeze.

real    the Sentinel-2 image itself, five newest clear past references
blank   the newest of six past references plays the image, the next five are its references; into it goes a simulated plume of the reported rate and wind
        20psf (Task 4A insertion) at 0.5, 1 and 2 times the reported rate, 10old (insertion of Tasks 2A.5 and 3A) at the reported rate, and nothing
found   alarm, and the strongest region of the mean map of the five touches the circle of 300 m around the reported source; the same for every rule and image
downwind variant: the region touches the circle or the sector of +-45 degrees downwind up to 1 km, because real plumes are patchy; the mirrored upwind sector shows how often that happens by chance

Run: sh task5a/run.sh -m task5a.real score [helpers] | analyse
"""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from task4a import analysis as an
from task5a.common import CACHE, RES, SEED
from task5a.confirm import ALL, GRID, HALF, N_BOOT, ONE, calibration, every_mean, thresholds

TOUCH_M, DECOY_M, WIDE_M, SECTOR_M = 300, 700, 500, 1000
IMAGES = ["real", "blank 0", "blank 20psf 1", "blank 20psf 0.5", "blank 20psf 2", "blank 10old 1"]
YY, XX = np.mgrid[:200, :200]


def wind_vector(p):
    """Transport vector (u, v) from the wind given with the plume; 'from' direction in degrees. At least 1 m/s, so that the plume model stays finite."""
    s, a = max(p.wind, 1.0), np.radians(p.wind_from)
    return np.array([-s * np.sin(a), -s * np.cos(a)])


def masks(src, uv):
    """0 circle at the source, 1 wide circle, 2-5 circles of the first size 700 m upwind, across (two) and downwind, 6 downwind and 7 upwind: circle plus sector."""
    n = uv / np.hypot(*uv)
    circle = lambda r, c, m: np.hypot(YY - r, XX - c) * 10 <= m
    step = DECOY_M / 10
    at = [(-n[0], -n[1]), (-n[1], n[0]), (n[1], -n[0]), (n[0], n[1])]  # east, north
    along = ((XX - src[1]) * n[0] - (YY - src[0]) * n[1]) / np.maximum(np.hypot(YY - src[0], XX - src[1]), 1e-9)  # cosine of the angle to the wind
    sector = [circle(*src, TOUCH_M) | (circle(*src, SECTOR_M) & (sign * along >= np.sqrt(.5))) for sign in (1, -1)]
    return np.stack([circle(*src, TOUCH_M), circle(*src, WIDE_M)] + [circle(src[0] - step * b, src[1] + step * a, TOUCH_M) for a, b in at] + sector)


def score(helpers=5):
    from task5a.freeze import check
    from task5a.insertion import variant
    from task5a.scoring import run
    check("B")
    s = pd.read_csv(CACHE / "real_scenes.csv").query("excluded.isna()").sort_values("code").set_index("code")

    def jobs(code):
        p, z = SimpleNamespace(**s.loc[code]), np.load(CACHE / "real" / f"{code}.npz")
        uv, src, b = wind_vector(p), (p.src_row, p.src_col), SimpleNamespace(satellite=p.blank_satellite, sza=p.blank_sza, vza=p.blank_vza)
        out = [("real", z["target"], z["refs"], z["cloudmask"], uv)]
        for name in IMAGES[1:]:
            _, *how = name.split()
            out.append((name, z["blank"] if how == ["0"] else variant(z["blank"], p.kgh * float(how[1]), uv, src, b, how[0]), z["blank_refs"], z["blank_cloudmask"], uv))
        return dict(difference=z["difference"], blank_difference=z["blank_difference"]), masks(src, uv), out
    run("real", list(s.index), jobs, every_mean, helpers)


def curves(a, d):
    """measure -> thresholds for one image; a: 31 x 9 (score, shares of the strongest region in the eight masks)."""
    s, place = a[ONE, 0], a[ALL, 1:]
    out = {}
    for m, x in (("best1", s[d.argmin()]), ("mean5", s.mean())):
        A = x > GRID
        out |= {("alarm", m): A, ("found", m): A & (place[0] > 0), ("found, wide circle", m): A & (place[1] >= .5), ("found, downwind", m): A & (place[6] > 0), ("upwind control", m): A & (place[7] > 0), ("decoy upwind", m): A & (place[2] > 0), ("decoy across", m): A * (place[3:5] > 0).mean()}
    return {k: np.asarray(v, float) for k, v in out.items()}


def analyse():
    from task5a.freeze import check
    from task5a.scoring import usable
    check("B")
    s = pd.read_csv(CACHE / "real_scenes.csv").query("excluded.isna()").sort_values("code")
    s = s[s.code.isin(usable("real", list(s.code)))].reset_index(drop=True)
    X = {i: [] for i in IMAGES}
    for c in s.code:
        z = np.load(CACHE / "scores_real" / f"{c}.npz")
        for i in IMAGES:
            X[i].append(curves(z[i], z["difference"] if i == "real" else z["blank_difference"]))
    X = {i: {k: np.array([x[k] for x in v]) for k in v[0]} for i, v in X.items()}
    place, at = np.unique(s.place, return_inverse=True)
    C = calibration()
    W, Wc = an.draws(np.arange(len(place)), N_BOOT, SEED), an.draws(np.arange(len(C["best1"])), N_BOOT, SEED + 1)
    t = {"published": np.full(N_BOOT + 1, HALF), "matched": thresholds(C, Wc)}
    lag = s.dt_min.abs()
    groups = {"all": np.ones(len(s), bool), "lag up to 15 min": lag <= 15, "lag up to 30 min": lag <= 30, "lag above 30 min": lag > 30, "1-2 t/h": s.kgh < 2000, "2-3 t/h": (s.kgh >= 2000) & (s.kgh < 3000), "3-5 t/h": (s.kgh >= 3000) & (s.kgh < 5000),
              "above 5 t/h": s.kgh >= 5000, "United States": s.country == "United States", "other countries": s.country != "United States", "wind below 3 m/s": s.wind < 3, "wind 3 m/s and more": s.wind >= 3,
              "nothing found in the blank": X["blank 0"]["found", "best1"][:, HALF] == 0, "one plume in the chip": s.others_in_chip == 0, "plume on one day only": s.plume_days <= 1, "plume on several days": s.plume_days > 1,
              "direction from the catalogue": ~s.wind_filled.fillna("").str.contains("direction"), "wind within 45 degrees of the outline": s.wind_off <= 45}

    def mean(Y, sel, idx):  # reads the current W
        """draws of the mean over places of the mean over overpasses; Y: scenes x thresholds"""
        sel = np.asarray(sel)
        n = np.bincount(at[sel], minlength=len(place))
        w = W * (n > 0)
        w[w.sum(1) == 0] = n > 0
        out = np.empty(len(W))
        for u in np.unique(idx):
            y, j = np.bincount(at[sel], Y[sel][:, u], len(place)) / np.maximum(n, 1), idx == u
            out[j] = w[j] @ y / w[j].sum(1)
        return out
    rows, keep = [], {}
    for g, sel in groups.items():
        sel = np.asarray(sel)
        if len(set(at[sel])) < 5:
            continue
        info = dict(group=g, places=len(set(at[sel])), overpasses=int(sel.sum()))
        for i in IMAGES:
            for k in ("alarm", "found", "found, wide circle", "found, downwind", "upwind control", "decoy upwind", "decoy across"):
                a = mean(X[i][k, "best1"], sel, t["published"])
                keep[g, i, k, "best1"] = a
                rows.append(info | dict(image=i, measure=k, rule="best1", point="published") | an.interval(a))
                for point, idx in t.items():
                    b = mean(X[i][k, "mean5"], sel, idx)
                    keep[g, i, k, "mean5 " + point] = b
                    rows.append(info | dict(image=i, measure=k, rule="mean5", point=point) | an.interval(b))
                    rows.append(info | dict(image=i, measure=k, rule="mean5 - best1", point=point) | an.interval(b - a))
        for i in IMAGES[1:]:
            for rule in ("best1", "mean5 published", "mean5 matched"):
                rows.append(info | dict(image=i + " - real", measure="found", rule=rule.split()[0], point=(rule.split() + ["published"])[1]) | an.interval(keep[g, i, "found", rule] - keep[g, "real", "found", rule]))
        # share of the sources that would have to be active, if the insertion were right in everything else
        for i in ("blank 20psf 1", "blank 10old 1"):
            for k in ("found", "found, downwind"):
                a, b = keep[g, "real", k, "best1"], keep[g, i, k, "best1"]
                rows.append(info | dict(image="real / " + i, measure=k, rule="best1", point="published") | an.interval(a / np.maximum(b, 1e-3)))
    T = pd.DataFrame(rows)
    T.round(5).to_csv(RES / "real_results.csv", index=False)
    # The two hypotheses, then the same contrasts when whole 50 km groups are drawn and without the largest group
    first = s.drop_duplicates("place").sort_values("place")
    region = an.regions(first)
    big = region == np.bincount(region).argmax()
    print("places", len(place), "overpasses", len(s), "50 km groups", len(set(region)), "largest", big.sum())

    def contrasts(sel=None, k="found"):
        f = lambda i, m, point="published": mean(X[i][k, m], np.ones(len(s), bool) if sel is None else np.asarray(sel), t[point])
        return f("real", "mean5") - f("real", "best1"), f("real", "best1") - (f("blank 20psf 1", "best1") + f("blank 10old 1", "best1")) / 2
    base, versions = W, {"places": contrasts(), "downwind_rule": contrasts(k="found, downwind"), "clean_blank": contrasts(groups["nothing found in the blank"]), "one_plume_in_chip": contrasts(groups["one plume in the chip"])}
    W = an.draws(region, N_BOOT, SEED + 2)
    versions["50km"] = contrasts()
    if (~big).sum() >= 5:
        W = base * ~big
        W[W.sum(1) == 0] = ~big
        versions["without_largest_group"] = contrasts()
    names = ("B1 at the published threshold the mean finds fewer real plumes", "B2 real detection is below the middle of the 20 m and 10 m predictions")
    out = []
    for j, h in enumerate(names):
        b = versions["places"][j]
        r = dict(hypothesis=h, estimate=b[0], low=np.percentile(b[1:], 2.5), high=np.percentile(b[1:], 97.5), p_one_sided=((b[1:] >= 0).sum() + 1) / len(b))
        for v in list(versions)[1:]:
            r |= {f"{v}_estimate": versions[v][j][0], f"{v}_low": np.percentile(versions[v][j][1:], 2.5), f"{v}_high": np.percentile(versions[v][j][1:], 97.5)}
        r["checks_hold"] = all(r[f"{v}_high"] < 0 for v in list(versions)[1:])
        out.append(r)
    V = pd.DataFrame(out)
    assert np.isfinite(V.estimate).all()
    V["p_holm"] = an.holm(V.p_one_sided)
    V["confirmed"] = V.p_holm < .025
    V.round(6).to_csv(RES / "real_verdict.csv", index=False)
    print(V.round(4).T.to_string())
    v = T[(T.measure == "found")].assign(text=lambda d: (100 * d.estimate).round(1).astype(str) + " [" + (100 * d.low).round(1).astype(str) + "; " + (100 * d.high).round(1).astype(str) + "]")
    print(v[v.group == "all"].pivot_table(index="image", columns=["rule", "point"], values="text", aggfunc="first", sort=False).to_string())
    print(v[v.rule == "best1"].pivot_table(index=["group", "places"], columns="image", values="text", aggfunc="first", sort=False).to_string())


if __name__ == "__main__":
    score(int(sys.argv[2]) if len(sys.argv) > 2 else 5) if sys.argv[1] == "score" else analyse()
