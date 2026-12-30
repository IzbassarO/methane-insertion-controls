"""Overlap audit of the pilot and draw of three development sets outside the future audit.

Run: python -m robust.sets  ->  results/dev_inventory.csv, results/validation_overlap.csv
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pilot.common import HF_REV, PROC, RAW, RES, SEED, hf_file, s2l_index

DAYS, MIN_REFS, K, MIN_KM = 120, 5, 5, 3.0
CHIP_DIAG_KM = 2 * 2 ** .5  # 2 km chips cannot share a pixel if their centres are farther apart
RELEASE_SITES = {"Standford_controlled_releases_2021": ("2021-10-01", "2021-11-30"),
                 "Standford_controlled_releases": ("2022-10-01", "2022-12-15")}  # campaign windows, padded


def xyz(d):
    la, lo = np.radians(d.lat.to_numpy(float)), np.radians(d.lon.to_numpy(float))
    return 6371 * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def km_to(sites, targets):
    return cKDTree(xyz(targets)).query(xyz(sites))[0]


def reference_pool(idx):
    """Images that may serve as a reference: logged clear, no plume, at least 95 % clear, one per day."""
    r = idx[idx.s2 & ~idx.isplume & (idx.observability == "clear") & (idx.percentage_clear >= 95)]
    return r.sort_values(["id_location", "day", "tile"]).drop_duplicates(["id_location", "day"])


def count_refs(scenes, pool):
    days = {k: v.to_numpy() for k, v in pd.to_datetime(pool.day).groupby(pool.id_location)}
    out = []
    for loc, day in zip(scenes.id_location, pd.to_datetime(scenes.day).to_numpy()):
        dt = np.abs((days.get(loc, np.array([], "datetime64[ns]")) - day) / np.timedelta64(1, "D"))
        out.append(int(((dt > 0) & (dt <= DAYS)).sum()))
    return out


def draw(idx, frame_sites, rng):
    site = idx.drop_duplicates("id_location").set_index("id_location")
    known = set(idx[idx.split_name.isin(["train_2023", "val_2023"])].id_location)
    far = pd.Series(km_to(site, site.loc[sorted(frame_sites)]) >= MIN_KM, site.index)
    base = idx[idx.s2 & (idx.observability == "clear") & ~idx.offshore.astype(str).eq("True")
               & ~idx.id_location.isin(frame_sites) & idx.id_location.map(far)]
    base = base.sort_values(["isplume", "id_loc_image"], ascending=[False, True]).drop_duplicates(["id_location", "day"])
    pool, out = reference_pool(idx), []

    def eligible(split):
        d = base[base.split_name == split]
        return d.assign(n_refs=count_refs(d, pool[pool.split_name == split])).query("n_refs >= @MIN_REFS")

    seed = lambda: int(rng.integers(2 ** 31))
    a = eligible("test_2023")
    pos, neg = a[a.isplume], a[~a.isplume].groupby("id_location").sample(1, random_state=seed())
    n_neg = 200 - len(pos)
    is_known = neg.id_location.isin(known)
    out.append(pd.concat([pos, neg[is_known].sample(n_neg // 2, random_state=seed()),
                          neg[~is_known].sample(n_neg - n_neg // 2, random_state=seed())]).assign(set="A"))
    b = eligible("val_2023")
    pos, neg = b[b.isplume], b[~b.isplume]
    neg = neg.loc[rng.permutation(neg.index)].groupby("id_location").head(3)
    out.append(pd.concat([pos, neg.sample(200 - len(pos), random_state=seed())]).assign(set="B"))

    # C: metered releases, and dates at the same two sites outside the release campaigns.
    truth = pd.read_csv(hf_file("MARS-S2L", HF_REV, "data/control_releases/releases_cleaned_up_data.csv",
                                RAW / "marss2l/control_releases/releases_cleaned_up_data.csv")).set_index("tile").ch4_kgh_mean
    c = idx[idx.s2 & idx.location_name.isin(RELEASE_SITES)].copy()
    c["metered_kgh"] = c.tile.map(truth)
    lo, hi = c.location_name.map(lambda n: RELEASE_SITES[n][0]), c.location_name.map(lambda n: RELEASE_SITES[n][1])
    c["campaign"] = (c.day >= lo) & (c.day <= hi)
    c["n_refs"] = count_refs(c, reference_pool(c[~c.campaign]))
    rel = c[c.metered_kgh.notna()]
    quiet = c[~c.campaign & (c.observability == "clear") & (c.n_refs >= MIN_REFS)].drop_duplicates(["id_location", "day"])
    c = pd.concat([rel, quiet.groupby("id_location").sample(30, random_state=seed())]).assign(set="C")
    c["isplume"] = c.metered_kgh.fillna(0) >= 100  # one 5 kg/h release is far below any detection limit
    out.append(c)
    d = pd.concat(out, ignore_index=True)
    d.insert(0, "scene_code", [f"{s}{i + 1:03d}" for s in "ABC" for i in rng.permutation((d.set == s).sum())])
    return d


def overlap(d, idx, frame_sites):
    """One row per scene: every way in which it could be known to the network or belong to the future audit."""
    tr, va = idx[idx.split_name == "train_2023"], idx[idx.split_name == "val_2023"]
    site = idx.drop_duplicates("id_location").set_index("id_location")
    seen = site.loc[sorted(set(tr.id_location) | set(va.id_location))]
    last = tr.groupby("id_location").day.max()
    o = d[["set", "scene_code", "group", "id_location", "day", "isplume"]].copy()
    for n, s in (("train", tr), ("val", va)):
        o[f"image_in_{n}"] = d.tile.isin(set(s.tile)) | d.id_loc_image.isin(set(s.id_loc_image))
        o[f"official_reference_in_{n}"] = d.background_image_tile.isin(set(s.tile))
        o[f"site_in_{n}"] = d.id_location.isin(set(s.id_location))
    o["days_after_last_training_image_of_site"] = (pd.to_datetime(d.day) - pd.to_datetime(d.id_location.map(last))).dt.days
    # Distance to the nearest OTHER site that the network has seen.
    near = cKDTree(xyz(seen)).query(xyz(site.loc[d.id_location]), k=2)
    own = d.id_location.isin(seen.index).to_numpy()
    o["km_to_other_seen_site"] = np.where(own, near[0][:, 1], near[0][:, 0])
    o["chip_may_overlap_other_seen_site"] = o.km_to_other_seen_site < CHIP_DIAG_KM
    o["strictly_new_site"] = ~own & ~o.chip_may_overlap_other_seen_site
    o["km_to_audit_site"] = km_to(site.loc[d.id_location], site.loc[sorted(frame_sites)])
    o["in_audit_frame"] = d.id_location.isin(frame_sites) & d.day.str.startswith("2024")
    return o


if __name__ == "__main__":
    idx = s2l_index()
    pilot = pd.read_csv(RES / "pilot_inventory.csv")
    frame_sites = set(pd.read_csv(PROC / "frame_2024.csv").id_location)
    d = draw(idx, frame_sites | set(pilot.id_location), np.random.default_rng(SEED + 25))
    d["group"] = np.where(d.isplume, "positive", "negative")
    assert not d[d.set != "C"].id_location.isin(frame_sites).any()
    keep = ["set", "scene_code", "group", "id_location", "location_name", "country", "lat", "lon", "day", "satellite", "tile",
            "background_image_tile", "isplume", "ch4_fluxrate", "metered_kgh", "percentage_clear", "wind_u", "wind_v", "sza", "vza",
            "split_name", "id_loc_image", "n_refs"]
    d.reindex(columns=keep).to_csv(RES / "dev_inventory.csv", index=False)
    o = pd.concat([overlap(pilot.assign(set="pilot"), idx, frame_sites), overlap(d, idx, frame_sites)])
    o.round(2).to_csv(RES / "validation_overlap.csv", index=False)
    print(d.groupby(["set", "group"]).agg(n=("day", "size"), sites=("id_location", "nunique"), refs=("n_refs", "median")))
    flags = [c for c in o if o[c].dtype == bool and c != "isplume"]
    print(o.groupby(["set", "group"])[flags].sum().T.to_string())
    m = o[(o.set == "pilot") & o.group.isin(["positive", "negative"])]
    print("main comparison:", len(m), "site in train", m.site_in_train.sum(), "strictly new", m.strictly_new_site.sum())
