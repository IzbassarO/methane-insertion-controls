"""Real metered releases: an exploratory check at three places, never a confirmation.

2024-2025  Stanford deposit, Casa Grande and Evanston, images from releases_images.py; days without any recorded release are blanks and references
2021-2022  the 13 metered dates of development set C (already seen in earlier tasks), archive chips
The wind given to the network is the 10 m wind measured at the site (2024-2025) or the logged one (2021-2022).
Thresholds are those of the calibration sites; nothing is tuned here.

Run: sh task4a/run.sh -m task4a.releases [local]  ->  results/releases_events.csv, releases_summary.csv
"""
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd
from georeader.geotensor import GeoTensor
from marss2l.mars_sentinel2.mixing_ratio_methane import difference_bands
from marss2l.mars_sentinel2.utils import align_images
from rasterio.transform import Affine

from task4a import analysis as an
from task4a.common import CACHE, N_BOOT, N_REF, RES, ROOT, SEED, WIND, fetch, read, table

QUIET_H, AFTER_H, NEAR_M, DAYS = 3, 1, 500, 120  # hours without a release before and after a blank, radius that counts as "at the source", window of references
MIN_CLEAR = .80
YY, XX = np.mgrid[:200, :200]


def wind(day, when):
    """Mean 10 m wind (u, v) over the ten minutes before the overpass."""
    for f in (CACHE / "stanford").glob("*_wind+meteorological_data.csv"):
        if tuple(int(x) for x in f.name.split("_")[0].split("-")) == tuple(int(x) for x in str(day).split("-")):
            t = pd.read_csv(f, low_memory=False)
            c = {k: next(x for x in t.columns if x.startswith(k)) for k in ("TIMESTAMP", "WndDir_10meter", "MeanWndSpd_10meter")}
            ts = pd.to_datetime(t[c["TIMESTAMP"]], errors="coerce", utc=True).dt.tz_localize(None)
            k = (ts > when - pd.Timedelta("10min")) & (ts <= when)
            s, a = pd.to_numeric(t[c["MeanWndSpd_10meter"]][k], errors="coerce"), np.radians(pd.to_numeric(t[c["WndDir_10meter"]][k], errors="coerce"))
            if s.notna().sum() >= 10:
                return -float((s * np.sin(a)).mean()), -float((s * np.cos(a)).mean())  # "from" direction -> transport vector
    return None


def new_events():
    """One row per clear overpass with its status, and a loader for the pixels."""
    m = table("metered_2024_2025")
    m["time"] = pd.to_datetime(m.time)
    d = table("release_dates").query("error.isna()").copy()
    d["when"] = pd.to_datetime(d.sensing)
    rows = []
    for r in d.itertuples():
        q = m[m.location == r.site]
        gap = (r.when - q.time).dt.total_seconds() / 3600
        # The scene name carries the start of the datatake; the pass over the site is some minutes later, hence the 0.5 h tolerance.
        own = q[(q.satellite == r.satellite) & (gap.abs() < .5)]
        flight = ((q.satellite == "AVIRIS") & (q.time.dt.date == r.when.date())).any()
        status = "release" if len(own) else "other release" if flight or ((gap > -AFTER_H - .2) & (gap < QUIET_H + .2)).any() else "blank"
        when = own.time.iloc[0] if len(own) else r.when + pd.Timedelta("10min")
        w = wind(r.day, when)
        rows.append(dict(event=r.file[:-4], site=r.site, day=r.day, satellite=r.satellite, status=status, kgh=float(own.ch4_kgh_mean.iloc[0]) if len(own) else 0.0 if status == "blank" else np.nan, clear=r.clear,
                         u=w[0] if w else np.nan, v=w[1] if w else np.nan, src_row=r.src_row, src_col=r.src_col, file=r.file, crs=r.crs, x0=r.x0, y0=r.y0))
    e = pd.DataFrame(rows)
    e["first"] = e.status.map({"release": 0, "other release": 1, "blank": 2})  # a day with any release is never a blank
    e = e.sort_values(["site", "day", "first", "clear"], ascending=[True, True, True, False]).drop_duplicates(["site", "day"])

    def load(r):
        z = np.load(CACHE / "release_scenes" / r.file)
        tr = Affine(10, 0, r.x0, 0, -10, r.y0)
        return GeoTensor(z["image"], tr, r.crs, fill_value_default=0), GeoTensor((z["cloudmask"] == 0) & ~z["nodata"], tr, r.crs, fill_value_default=False)
    return e, load


def old_events():
    from pilot.common import s2l_index
    from robust.sets import RELEASE_SITES
    dev = pd.read_csv(ROOT / "results/dev_inventory.csv").query("metered_kgh.notna()").set_index("id_loc_image")
    i = s2l_index()
    i = i[i.s2 & i.location_name.isin(RELEASE_SITES)]
    out = []
    for name, g in i.groupby("location_name"):
        lo, hi = RELEASE_SITES[name]
        g = g[g.id_loc_image.isin(dev.index) | (~g.isplume & (g.observability == "clear") & (g.percentage_clear >= 95) & ~g.day.between(lo, hi) & (g.day < "2024-08"))]
        k = g.id_loc_image.isin(dev.index)
        out.append(pd.DataFrame(dict(event=g.id_loc_image.map(dev.scene_code).where(k, g.id_loc_image.astype(str)), site=name, day=g.day, satellite=g.satellite, status=np.where(k, "release", "blank"),
                                     kgh=g.id_loc_image.map(dev.metered_kgh).where(k, np.nan), clear=g.percentage_clear / 100, u=g.wind_u, v=g.wind_v, src_row=99.5, src_col=99.5, s2path=g.s2path, mask=g.cloudmaskpath)))
    e = pd.concat(out).sort_values(["site", "day", "kgh"]).drop_duplicates(["site", "day"])
    e.loc[e.kgh < 50, "status"] = "blank"  # metered near zero

    def load(r):
        fetch(r.s2path), fetch(r.mask)
        return read(r.s2path)[:6], read(r.mask, True)
    return e, load


def score_all(e, load, want, tag, pool):
    from task4a.infer import probabilities
    from task4a.peaks import means, singles
    got, imgs = [], {}
    ex = ThreadPoolExecutor(4)

    def img(r):
        if r.event not in imgs:
            imgs[r.event] = load(r)
        return imgs[r.event]
    refs_ok = e[(e.status == "blank") & (e.clear >= .95)]
    for r in e[want(e)].itertuples():
        q = refs_ok[(refs_ok.site == r.site) & (refs_ok.day != r.day)].assign(lag=lambda x: (pd.to_datetime(x.day) - pd.Timestamp(r.day)).dt.days)
        q = q[q.lag.abs() <= DAYS].assign(gap=lambda x: x.lag.abs()).sort_values(["gap", "day"])
        pools = {"any": q.head(N_REF), "past": q[q.lag < 0].head(N_REF)}
        rec = dict(source=tag, event=r.event, site=r.site, day=r.day, satellite=r.satellite, status=r.status, kgh=r.kgh, clear=r.clear, u=r.u, v=r.v)
        pools = {k: p for k, p in pools.items() if len(p) == N_REF}
        if not pools or not np.isfinite([r.u, r.v]).all() or r.clear < MIN_CLEAR:
            got.append(rec | dict(skipped="cloud" if r.clear < MIN_CLEAR else "wind missing" if not np.isfinite([r.u, r.v]).all() else "fewer than 10 references"))
            continue
        t, valid = img(r)
        tf = t.astype(np.float32)
        near = np.hypot(YY - r.src_row, XX - r.src_col) * 10 <= NEAR_M
        if not valid.values.squeeze()[near].mean() > .9:
            got.append(rec | dict(skipped="cloud at the source"))
            continue

        def one(x):
            b, v = img(x)
            z = difference_bands(t, b, [0, 1, 2, 4], valid_mask_curr=valid, valid_mask_bg=v, corregister=True)
            return float(z.values[z.values != z.fill_value_default].mean()), align_images(tf, b.astype(np.float32), corregister=True).values.astype(np.float32)
        n = np.array([-(YY - r.src_row), XX - r.src_col])  # north, east in pixels
        w = np.array([r.v, r.u]) / max(np.hypot(r.u, r.v), 1e-6)
        along, dist = n[0] * w[0] + n[1] * w[1], np.hypot(*n)
        masks = np.stack([near, (along >= -5) & near, (along < -5) & near])
        for name, p in pools.items():
            a = list(ex.map(one, p.itertuples()))
            P = probabilities(t.values, np.stack([x[1] for x in a]), (~valid.values.squeeze().astype(bool)).astype(np.uint8), (r.u, r.v))
            s1, s5 = pool.apply(singles, (P, masks)), pool.apply(means, (P, 5, masks))
            got.append(rec | dict(skipped="", pool=name, one=s1, five=s5, difference=np.array([x[0] for x in a])))
        if len(got) % 20 == 0:
            print(tag, len(got), flush=True)
    return got


def main():
    from task4a.infer import start
    start([])
    with get_context("spawn").Pool(4) as pool:
        e, load = new_events()
        print(e.groupby(["site", "status"]).agg(n=("day", "size"), clear=("clear", lambda x: (x >= .95).sum())).to_string(), flush=True)
        got = score_all(e, load, lambda x: x.status.isin(["release", "blank"]), "2024-2025", pool)
        e, load = old_events()
        got += score_all(e, load, lambda x: x.event.astype(str).str.fullmatch(r"C\d+"), "2021-2022", pool)
    (CACHE / "release_scores.pkl").write_bytes(pickle.dumps(got))  # used by local_match, added after the results were seen
    st = an.Study("dev", 200)
    rows = []
    for g in got:
        base = {k: v for k, v in g.items() if k not in ("one", "five", "difference")}
        if g["skipped"]:
            rows.append(base)
            continue
        S = an.rule_scores(g["one"][None, :, 0], g["difference"][None], g["five"][None, :, 0])
        V = g["five"][:, 1] >= an.INSIDE  # strongest region within 500 m of the stack, the same for every method
        t = st.thresholds(WIND, g["pool"])
        for m in an.METHODS:
            for point, thr in (("published", .5), ("matched", an.GRID[t[m][0]])):
                H = S[m][0] > thr
                a, b = H[an.SPLITS[:, 0]], H[an.SPLITS[:, 1]]
                rows.append(base | dict(method=m, point=point, threshold=thr, alarm=H.mean(), detection=(H & V).mean(), D=(a != b).mean()))
    t = pd.DataFrame(rows)
    t.round(5).to_csv(RES / "releases_events.csv", index=False)
    summarise(t)


def summarise(t):
    """Rates by group and paired differences to the best single; intervals resample DATES inside one site and say nothing about other sites."""
    x = t[(t.skipped.fillna("") == "")].copy()
    x["group"] = pd.cut(x.kgh, [-1, 50, 500, 800, 1300, 1e5], labels=["blank", "0.05-0.5 t/h", "0.5-0.8 t/h", "0.8-1.3 t/h", "above 1.3 t/h"]).astype(str)
    x = pd.concat([x, x[x.kgh.between(50, 1300)].assign(group="all below 1.3 t/h")])
    out, rng = [], np.random.default_rng(SEED)
    for key, g in x.groupby(["source", "pool", "point", "group"]):
        for k in ("alarm", "detection", "D"):
            p = g.pivot_table(index=["site", "day"], columns="method", values=k)
            place = p.index.get_level_values(0).to_numpy()  # dates are resampled inside each place
            i = np.hstack([rng.choice(np.flatnonzero(place == s), size=(N_BOOT // 4, (place == s).sum())) for s in np.unique(place)])
            for m in p:
                b = p[m].to_numpy()
                out.append(dict(zip(["source", "pool", "point", "group"], key)) | dict(measure=k, method=m, versus="", dates=len(p), sites=p.index.get_level_values(0).nunique(), estimate=b.mean(), low=np.percentile(b[i].mean(1), 2.5), high=np.percentile(b[i].mean(1), 97.5)))
                if m != "best1":
                    b = (p[m] - p["best1"]).to_numpy()
                    out.append(dict(zip(["source", "pool", "point", "group"], key)) | dict(measure=k, method=m, versus="best1", dates=len(p), sites=p.index.get_level_values(0).nunique(), estimate=b.mean(), low=np.percentile(b[i].mean(1), 2.5), high=np.percentile(b[i].mean(1), 97.5)))
    s = pd.DataFrame(out)
    s.round(5).to_csv(RES / "releases_summary.csv", index=False)
    print(t.drop_duplicates(["source", "event"]).groupby(["source", "site", "status", t.skipped.fillna("")]).size().to_string())
    print(s[s.method.isin(["best1", "mean5"]) & (s.measure != "D") & (s.pool == "past")].round(3).to_string())


def local_match(n=N_BOOT // 4):
    """POST HOC, not in the protocol. Casa Grande 2024-2025: the threshold of the mean is matched on the blank dates of the same place, again in every draw of dates.
    Separates "the threshold did not transfer to this place" from "the mean loses real plumes at equal alarm rates"."""
    got = [g for g in pickle.loads((CACHE / "release_scores.pkl").read_bytes()) if not g["skipped"] and g["source"] == "2024-2025" and g["site"] == "Casa Grande"]
    out, grid = [], np.r_[0, np.geomspace(1e-4, 1, 600)]
    for pool in ("any", "past"):
        q = [g for g in got if g["pool"] == pool]
        S = [an.rule_scores(g["one"][None, :, 0], g["difference"][None], g["five"][None, :, 0]) for g in q]
        V = [g["five"][:, 1] >= an.INSIDE for g in q]
        kgh, blank = np.array([g["kgh"] for g in q]), np.array([g["status"] == "blank" for g in q])
        c = {(m, k): np.array([[((s[m][0] > t) & (v if k == "detection" else True)).mean() for t in grid] for s, v in zip(S, V)]) for m in ("best1", "mean5") for k in ("alarm", "detection")}
        half = {k: np.array([((s["best1"][0] > .5) & (v if k == "detection" else True)).mean() for s, v in zip(S, V)]) for k in ("alarm", "detection")}
        rng = np.random.default_rng(SEED)
        B, bands = np.flatnonzero(blank), {"all below 1.3 t/h": ~blank & (kgh < 1300), "0.5-1.3 t/h": ~blank & (kgh >= 500) & (kgh < 1300), "0.8-1.3 t/h": ~blank & (kgh >= 800) & (kgh < 1300)}
        for name, sel in bands.items():
            R, d = np.flatnonzero(sel), []
            for i in range(n + 1):
                b, r = (B, R) if i == 0 else (rng.choice(B, len(B)), rng.choice(R, len(R)))
                t = (c["mean5", "alarm"][b].mean(0) <= half["alarm"][b].mean() + 1e-12).argmax()
                d.append((grid[t], half["alarm"][b].mean(), c["mean5", "alarm"][b, t].mean(), half["detection"][r].mean(), c["mean5", "detection"][r, t].mean()))
            d = np.array(d)
            x = d[:, 4] - d[:, 3]
            out.append(dict(pool=pool, band=name, blanks=len(B), releases=len(R), threshold_mean=d[0, 0], alarm_blank_best=d[0, 1], alarm_blank_mean=d[0, 2], detection_best=d[0, 3], detection_mean=d[0, 4], difference=x[0], low=np.percentile(x[1:], 2.5), high=np.percentile(x[1:], 97.5)))
    # Also post hoc: hits inside the 500 m circle on blank days are subtracted, common thresholds of the calibration sites.
    e = pd.read_csv(RES / "releases_events.csv")
    e = e[e.skipped.isna() & (e.source == "2024-2025") & (e.site == "Casa Grande") & e.method.isin(["best1", "mean5"])]
    x, rng = [], np.random.default_rng(SEED)
    for (pool, point), g in e.groupby(["pool", "point"]):
        p = g.pivot_table(index=["status", "day"], columns="method", values="detection")
        a, b = ((p.loc[k].mean5 - p.loc[k].best1).to_numpy() for k in ("release", "blank"))
        d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
        x.append(dict(pool=pool, point=point, releases=len(a), blanks=len(b), difference_releases=a.mean(), difference_blanks=b.mean(), excess=a.mean() - b.mean(), low=np.percentile(d, 2.5), high=np.percentile(d, 97.5)))
    x = pd.DataFrame(x)
    x.round(4).to_csv(RES / "releases_minus_blanks_posthoc.csv", index=False)
    print(x.round(3).to_string())
    t = pd.DataFrame(out)
    t.round(4).to_csv(RES / "releases_local_match_posthoc.csv", index=False)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main() if len(sys.argv) == 1 else local_match()
