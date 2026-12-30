"""Image lists of stages 2 and 3, fixed before any score. No network, nothing is downloaded. Rules in task10/PROTOCOL.md.
grid.csv       2A  373 scenes of the texture controls: regime, field, place of the source (as in task9a/scripts/weights_control.py)
field.csv      2B  one earlier-day image for each of the 153 places near cataloged plumes (codes only, no catalog data)
archive.csv    2B  archive sites that no experiment touched, up to TRIES dates each; archive_refs.csv: up to five earlier clear images
releases.csv   2C  release date x host date without a release x field
train.csv, val.csv, test.csv   stage 3: images for training, for the choice of the learning rate, and real annotated plumes with a random set of images without a plume
Run: sh task10/run.sh -m task10.lists"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

from pilot.common import s2l_index
from robust.sets import km_to, reference_pool, xyz
from task4a.common import CHIP_KM, ROOT, SITE_KM, table
from task7a import experiment as ex

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/lists"
SEED, DAYS, N_REF, TRIES, HOSTS = 20261227, 365, 5, 3, 5
PER_SITE, NEGATIVES = 30, 3000  # stage 3: images without a plume per training site (30 keeps the sampling shares of the full list: 24 % real plumes, 23 % inserted, 53 % none), test images without a plume
MB = 1.021  # mean size of a Sentinel-2 file with its cloud mask


def used_sites(idx):
    """Sites named in any table of the earlier tasks."""
    ids, used = set(idx.id_location), set()
    for f in ROOT.rglob("*.csv"):
        s = str(f.relative_to(ROOT))
        if s.startswith((".", "data/raw", "exports", "task10", "Invisible")) or "/cache/" in s: continue
        with open(f, errors="ignore") as h: head = h.readline()
        if any(k in head for k in ("location", "site")):
            for c in (d := pd.read_csv(f, low_memory=False, dtype=str)).columns:
                if "loc" in c or "site" in c: used |= set(d[c].dropna()) & ids
    return used


def design(rng, n):
    """Regime i % 10, balanced use of its 12 fields, one of 16 positions of the source inside the 20 m pixel."""
    f = pd.read_csv(ex.RES / "fields.csv"); L = sorted(c for c in f.cluster.unique() if c.startswith("L"))
    deck = {c: np.concatenate([rng.permutation(f.field[f.cluster == c]) for _ in range(n // 12 + 1)]) for c in L}
    o = np.array(ex.PHASES)[rng.integers(len(ex.PHASES), size=n)]
    return pd.DataFrame(dict(cluster=[L[i % 10] for i in range(n)], field=[int(deck[L[i % 10]][i]) for i in range(n)], off_row=o[:, 0], off_col=o[:, 1]))


def grid():
    d = pd.read_csv(ex.RES / "design.csv.gz").query("family == 'main' and variant == 'A10'")
    s = pd.read_csv(ex.RES / "scenes.csv"); keep = set(pd.read_csv(ROOT / "task9a/results/weights_control_scores.csv").code)
    rows = [dict(code=p.code, group=p.group, strictly_new=p.strictly_new) | d[d.code == p.code].reset_index(drop=True).loc[i % 10][["cluster", "field", "off_row", "off_col"]].to_dict() for i, p in enumerate(s.itertuples()) if p.code in keep]
    return pd.DataFrame(rows)


def stage2b(idx, rng):
    real = pd.read_csv(ROOT / "task5a/cache/real_scenes.csv").query("excluded.isna()").sort_values("code").drop_duplicates("place").reset_index(drop=True)
    test = idx[(idx.split_name == "test_2023") & idx.s2]
    site = idx.drop_duplicates("id_location").set_index("id_location")
    used = used_sites(idx)
    places = pd.concat([site.loc[sorted(used), ["lat", "lon"]], pd.read_csv(ROOT / "task5a/cache/real_list.csv")[["lat", "lon"]]])
    pool = reference_pool(test).assign(date=lambda x: pd.to_datetime(x.day))
    ids = sorted(i for i in set(pool.id_location) - used if str(site.offshore[i]) != "True")
    ids = [i for i, k in zip(ids, km_to(site.loc[ids], places)) if k >= SITE_KM]
    near = pd.Series(fcluster(linkage(xyz(site.loc[ids]), "single"), CHIP_KM, "distance"), ids)
    seen = site.loc[sorted(set(idx[idx.split_name.isin(["train_2023", "val_2023"])].id_location))]
    km = pd.Series(km_to(site.loc[ids], seen), ids)
    rows, refs, done = [], [], set()
    for i in rng.permutation(ids):
        q = pool[pool.id_location == i]
        ok = [r for r in q.itertuples() if ((q.date < r.date) & (q.date >= r.date - pd.Timedelta(days=DAYS))).any()]
        if not ok or near[i] in done: continue
        done.add(near[i])
        for k, j in enumerate(rng.permutation(len(ok))[:TRIES]):
            r, m, code = ok[j], site.loc[i], f"G{len(done):03d}{'abc'[k]}"
            back = q[(q.date < r.date) & (q.date >= r.date - pd.Timedelta(days=DAYS))].sort_values("date", ascending=False).head(N_REF)
            rows.append(dict(scene_code=code, attempt=k, id_location=i, country=m.country, lat=m.lat, lon=m.lon, strictly_new=bool(km[i] >= CHIP_KM), day=r.day, satellite=r.satellite, sza=r.sza, vza=r.vza, wind_u=r.wind_u, wind_v=r.wind_v, tile=r.tile, s2path=r.s2path, cloudmaskpath=r.cloudmaskpath, turn=rng.uniform(0, 2 * np.pi)))
            refs += [dict(scene_code=code, ref=n, tile=x.tile, lag=(x.date - r.date).days, satellite=x.satellite, s2path=x.s2path, cloudmaskpath=x.cloudmaskpath) for n, x in enumerate(back.itertuples())]
    a = pd.DataFrame(rows); first = a.drop_duplicates("id_location")
    both = pd.concat([real[["lat", "lon"]], first[["lat", "lon"]]], ignore_index=True)
    group = fcluster(linkage(xyz(both), "single"), 50, "distance")  # 50 km groups over both parts
    D = design(rng, len(both))
    field = pd.concat([real[["code", "place"]].assign(group=group[:len(real)]), D[:len(real)]], axis=1)
    extra = pd.concat([first[["id_location"]].assign(group=group[len(real):]).reset_index(drop=True), D[len(real):].reset_index(drop=True)], axis=1)
    return field, a.merge(extra, on="id_location"), pd.DataFrame(refs)


def releases():
    """Hosts: the HOSTS dates without any metered record on that day at the same site that are nearest in time, clear at the stack, with ten earlier dates without a release within 120 days."""
    from task4a import releases as rl
    e = pd.read_csv(ROOT / "task4a/results/releases_events.csv", low_memory=False)
    want = e[e.skipped.isna() & (e.status == "release") & (e.pool == "past") & (e.method == "best1") & (e.point == "published")]
    f = pd.read_csv(ex.RES / "fields.csv"); f = f[f.generator == "les"]; speed = f.groupby("cluster").wind.first()
    rng, rows = np.random.default_rng(SEED + 2), []
    m = table("metered_2024_2025"); metered = set(zip(m.location, pd.to_datetime(m.time).dt.strftime("%Y-%m-%d")))
    for tag, (t, load) in (("2024-2025", rl.new_events()), ("2021-2022", rl.old_events())):
        t = t.assign(date=pd.to_datetime(t.day)); b = t[(t.status == "blank") & (t.clear >= .95)]; clear = {}
        def good(h):
            if h.event not in clear:
                past = b[(b.site == h.site) & (b.date < h.date) & (b.date >= h.date - pd.Timedelta(days=rl.DAYS))]
                ok = len(past) >= rl.N_REF
                if ok:
                    _, valid = load(h); near = np.hypot(rl.YY - h.src_row, rl.XX - h.src_col) * 10 <= rl.NEAR_M
                    ok = valid.values.squeeze()[near].mean() > .9
                clear[h.event] = ok
            return clear[h.event]
        for r in want[want.source == tag].itertuples():
            q = b[b.site == r.site].assign(gap=lambda x: (x.date - pd.Timestamp(r.day)).abs()).sort_values(["gap", "day"])
            hosts = []
            for h in q.itertuples():
                if len(hosts) == HOSTS: break
                if h.day != r.day and (h.site, str(h.day)) not in metered and good(h): hosts.append(h)
            s = float(np.hypot(r.u, r.v)); regime = (speed - s).abs().idxmin()
            for h in hosts:
                for k in rng.permutation(f.field[f.cluster == regime])[:2]:
                    rows.append(dict(source=tag, site=r.site, release=r.event, day=r.day, kgh=r.kgh, u=r.u, v=r.v, speed=s, regime=regime, regime_speed=speed[regime], host=h.event, host_day=h.day, gap_days=h.gap.days, field=int(k)))
        print(tag, "blank dates", len(b), "releases wanted", (want.source == tag).sum(), "blank dates tried", len(clear), "usable as host", sum(clear.values()))
    return want, pd.DataFrame(rows)


def stage3(idx, rng, evaluation):
    """evaluation: id_loc_image of every image that stage 3 will be judged on."""
    from robust.sets import RELEASE_SITES
    c = [k for k in ("id_loc_image", "id_location", "location_name", "country", "tile", "day", "satellite", "observability", "isplume", "s2path", "cloudmaskpath", "ch4path", "plumepath") if k in idx]
    s2 = idx[idx.s2 & ~idx.location_name.isin(RELEASE_SITES)]
    t = s2[(s2.split_name == "train_2023") & ~s2.id_loc_image.isin(evaluation)]
    held = idx[idx.id_loc_image.isin(evaluation)]; same = set(zip(held.id_location, held.day))
    t = t[[k not in same for k in zip(t.id_location, t.day)]]
    neg = t[~t.isplume].sample(frac=1, random_state=SEED).groupby("id_location").head(PER_SITE)
    train = pd.concat([t[t.isplume], neg]).sort_values("id_loc_image")
    val = s2[(s2.split_name == "val_2023") & (s2.observability == "clear")]
    val = pd.concat([val[val.isplume], val[~val.isplume].sample(1000, random_state=SEED)]).sort_values("id_loc_image")
    q = s2[(s2.split_name == "test_2023") & (s2.observability == "clear")]
    test = pd.concat([q[q.isplume], q[~q.isplume].sample(NEGATIVES, random_state=SEED)]).sort_values("id_loc_image")
    site = idx.drop_duplicates("id_location").set_index("id_location"); seen = sorted(set(idx[idx.split_name.isin(["train_2023", "val_2023"])].id_location)); at = sorted(set(test.id_location))
    km, group = pd.Series(km_to(site.loc[at], site.loc[seen]), at), pd.Series(fcluster(linkage(xyz(site.loc[at]), "single"), 50, "distance"), at)
    return train[c], val[c], test[c].assign(new_site=test.id_location.map(km >= CHIP_KM), group=test.id_location.map(group))


def main():
    from task10.stage1.images import find
    OUT.mkdir(parents=True, exist_ok=True); assert not (HERE / "freeze.json").exists(), "the lists are sealed"
    idx, rng, L = s2l_index(), np.random.default_rng(SEED), {}
    L["grid"] = grid()
    L["field"], L["archive"], L["archive_refs"] = stage2b(idx, rng)
    want, L["releases"] = releases()
    sc = pd.read_csv(ex.RES / "scenes.csv")
    judged = idx[idx.split_name == "test_2023"].id_loc_image  # every evaluation image is from this part or from the release sites, which are left out altogether
    L["train"], L["val"], L["test"] = stage3(idx, rng, set(judged))
    for k, d in L.items(): d.to_csv(OUT / f"{k}.csv", index=False)
    miss = lambda d: sum(find(x) is None for x in d.s2path.drop_duplicates())
    a = L["archive"]; r = L["releases"]
    print("2A", len(L["grid"]), "| 2B field", len(L["field"]), "groups", L["field"].group.nunique(), "| archive sites", a.id_location.nunique(), "strictly new", int(a.drop_duplicates("id_location").strictly_new.sum()), "groups of both", pd.concat([a.group, L["field"].group]).nunique())
    f = a[a.attempt == 0]; fr = L["archive_refs"][L["archive_refs"].scene_code.isin(f.scene_code)]
    print("references per archive site", fr.groupby("scene_code").size().value_counts().sort_index().to_dict(), "files to download, first dates", miss(pd.concat([f, fr])), "all dates", miss(pd.concat([a, L["archive_refs"]])), "x", MB, "MB")
    print("2C releases", r.release.nunique(), "of", len(want), "hosts per release", r.groupby("release").host.nunique().value_counts().to_dict(), "different hosts", r.host.nunique(), "images per way", len(r), "median gap", r.gap_days.median(), "days; by class", r.drop_duplicates("release").groupby(pd.cut(r.drop_duplicates("release").kgh, [0, 500, 1000, 1700, 1e5])).size().to_dict())
    for k in ("train", "val", "test"): d = L[k]; print(k, len(d), "with plume", int(d.isplume.sum()), "sites", d.id_location.nunique(), "to download", miss(d), "files, GB", round(miss(d) * MB / 1000, 1), d.get("new_site", pd.Series(dtype=bool)).groupby(d.isplume).sum().to_dict())
    print("methane maps", L["train"].ch4path[L["train"].isplume].nunique())


if __name__ == "__main__":
    main()
