"""Inventory and geometry. The network is NOT run here.

Counts the available references from the raw index again (own code, compared with the earlier table), aligns them,
builds the common clear mask, places the source and fixes the masks before any methane is added.

Run: sh task3a/run.sh -m task3a.prepare  ->  results/scenes.csv, results/references.csv, .cache/task3a/inputs/<code>.npz
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from marss2l.mars_sentinel2.mixing_ratio_methane import difference_bands
from marss2l.mars_sentinel2.utils import align_images
from scipy.ndimage import minimum_filter, shift as nd_shift

from robust.plumes import core, gaussian_ppb
from task3a.common import CACHE, CHIPS, MASK_PPB, MIN_WIND, N_REF, PRIMARY, RES, ROOT, SHIFT_PX, WIND, read, sha_array

YY, XX = np.mgrid[:200, :200]


def uv(p):
    """Transport direction from the target metadata at the fixed speed; eastward if it is undefined."""
    s = np.hypot(p.wind_u, p.wind_v)
    return (np.array([p.wind_u, p.wind_v]) / s * WIND, True) if s >= MIN_WIND else (np.array([WIND, 0.0]), False)


def place(common):
    """Usable pixel nearest to the centre: its whole 5 x 5 neighbourhood is clear on every date."""
    ok = minimum_filter(common.astype(np.uint8), 5, mode="constant") > 0
    if not ok.any():
        return None
    d = np.where(ok, np.hypot(YY - 100, XX - 100), np.inf)
    return tuple(int(v) for v in np.unravel_index(d.argmin(), d.shape))


def moved(mask, dr, dc):
    return nd_shift(mask.astype(np.uint8), (dr, dc), order=0, mode="constant") > 0


def masks_for(src, w, common):
    """Plume mask of 1.5 t/h, shared by all doses, and two controls of the same shape away from the plume."""
    plume = core(gaussian_ppb(PRIMARY, *w, source=src), MASK_PPB)
    upwind = np.zeros_like(plume)  # point reflection about the source
    r, c = np.nonzero(plume)
    r, c = 2 * src[0] - r, 2 * src[1] - c
    k = (r >= 0) & (r < 200) & (c >= 0) & (c < 200)
    upwind[r[k], c[k]] = True
    n = np.array([w[0], w[1]]) / np.hypot(*w)  # unit vectors: along = (east, north); across, left of the wind = (-n, e)
    side = [moved(plume, -SHIFT_PX * n[0] * s, -SHIFT_PX * n[1] * s) for s in (1, -1)]  # row grows southward
    side = [m & ~plume for m in side]
    across = side[0] if (side[0] & common).sum() >= (side[1] & common).sum() else side[1]
    return np.stack([plume & common, upwind & common & ~plume, across & common]), plume


def main():
    raw = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_all.csv", low_memory=False)
    raw["date"] = pd.to_datetime(raw.tile_date.str[:10])
    pool = raw[(raw.split_name == "test_2023") & raw.satellite.str.startswith("S2") & (raw.observability == "clear") & ~raw.isplume & (raw.percentage_clear >= 95)]
    pool = pool.sort_values("tile").drop_duplicates(["id_location", "date"])
    by_id = raw.drop_duplicates("id_loc_image").set_index("id_loc_image")
    old = pd.read_csv(ROOT / "results/robustness_pairs.csv").query("set == 'A' and rank > 0")
    d = pd.read_csv(ROOT / "results/dev_inventory.csv").query("set == 'A' and not isplume").sort_values("scene_code")
    (CACHE / "inputs").mkdir(parents=True, exist_ok=True)
    scenes, refs = [], []
    ex = ThreadPoolExecutor(8)
    for n, p in enumerate(d.itertuples(), 1):
        r = by_id.loc[p.id_loc_image]
        q = pool[pool.id_location == p.id_location].copy()
        q["lag"] = (q.date - r.date).dt.days
        q = q[q.lag.abs().between(1, 120)].assign(gap=lambda z: z.lag.abs()).sort_values(["gap", "tile"]).head(20)
        o = old[old.scene_code == p.scene_code]
        same_pool = set(o.reference) == set(q.tile)
        missing = [x for x in [*q.s2path, *q.cloudmaskpath, r.s2path, r.cloudmaskpath] if not (CHIPS / x.split("/")[-1]).exists()]
        info = dict(scene_code=p.scene_code, id_location=p.id_location, country=p.country, lat=p.lat, lon=p.lon, day=p.day, satellite=p.satellite, sza=p.sza, vza=p.vza,
                    logged_wind=float(np.hypot(p.wind_u, p.wind_v)), n_available=len(q), pool_matches_earlier_table=same_pool, files_missing=len(missing), official=r.background_image_tile)
        assert not missing, missing
        q["past10"] = (q.lag < 0) & ((q.lag < 0).cumsum() <= N_REF)
        q["first10"] = np.arange(len(q)) < N_REF
        q = q[q.first10 | q.past10]
        img, valid = read(r.s2path), read(r.cloudmaskpath, True)
        t = img[:6]

        def one(x):
            b, v = read(x.s2path)[:6], read(x.cloudmaskpath, True)
            z = difference_bands(t, b, [0, 1, 2, 4], valid_mask_curr=valid, valid_mask_bg=v, corregister=True)
            z = z.values[z.values != z.fill_value_default]
            # Given a mask, align_images() also ZEROES cloudy reference pixels. The published chain does not, so the network input is aligned without it.
            a = align_images(t.astype(np.float32), b.astype(np.float32), corregister=True).values.astype(np.float32)
            _, va = align_images(t.astype(np.float32), b.astype(np.float32), v, corregister=True)
            return float(z.mean()) if z.size else np.inf, a, np.asarray(va.values).squeeze().astype(bool) & (a > 0).all(0)
        got = list(ex.map(one, q.itertuples()))
        bg, ok = np.stack([g[1] for g in got]), np.stack([g[2] for g in got])
        vis = np.asarray(valid.values).squeeze().astype(bool) & (t.values > 0).all(0)
        # The mask is common to the references of one regime; past-only references outside the first ten do not shrink it.
        common = vis & ok[q.first10.to_numpy()].all(0)
        w, known = uv(p)
        src = place(common)
        reason = ""
        if src is None:
            reason = "no 5x5 neighbourhood clear on all dates"
            src, m = (100, 100), np.zeros((3, 200, 200), bool)
        else:
            m, full = masks_for(src, w, common)
            if np.hypot(src[0] - 100, src[1] - 100) > 40:
                reason = "source would be more than 400 m from the centre"
            elif m[0].sum() < .5 * full.sum():
                reason = "less than half of the plume mask is clear on all dates"
        orbit = lambda x: x.split("_")[4]
        for k, (x, g) in enumerate(zip(q.itertuples(), got)):
            refs.append(dict(scene_code=p.scene_code, ref=k, tile=x.tile, day=str(x.date.date()), lag=x.lag, first10=x.first10, past10=x.past10, difference=g[0],
                             same_orbit=orbit(x.tile) == orbit(r.tile), same_satellite=x.satellite == r.satellite, is_official=x.tile == r.background_image_tile,
                             clear_share=float(g[2].mean())))
        same_day = (q.date == r.date).any() or q.date.duplicated().any() or (q.tile == r.tile).any()
        reason = reason or ("reference repeats the target or another reference" if same_day else "")
        scenes.append(info | dict(n_first10=int(q.first10.sum()), n_past=int(q.past10.sum()), wind_known=known, u=w[0], v=w[1], src_row=src[0], src_col=src[1],
                                  common_share=float(common.mean()), plume_px=int(m[0].sum()), upwind_px=int(m[1].sum()), across_px=int(m[2].sum()), excluded=reason,
                                  primary_set=len(q[q.first10]) == N_REF and not reason, target_sha=sha_array(t.values), refs_sha=sha_array(bg)))
        np.savez(CACHE / "inputs" / f"{p.scene_code}.npz", target=t.values, cloudmask=(~np.asarray(valid.values).squeeze().astype(bool)).astype(np.uint8), official=img.values[6:],
                 refs=bg, common=common, masks=m, src=src, uv=w)
        if n % 20 == 0:
            print(n, "scenes", flush=True)
    s, f = pd.DataFrame(scenes), pd.DataFrame(refs)
    s.to_csv(RES / "scenes.csv", index=False)
    f.to_csv(RES / "references.csv", index=False)
    chk = f.merge(old.rename(columns={"reference": "tile", "difference": "old"})[["scene_code", "tile", "old"]], on=["scene_code", "tile"], how="left")
    print("negatives", len(s), "with >=10:", int((s.n_available >= 10).sum()), "primary", int(s.primary_set.sum()), "| pools equal:", int(s.pool_matches_earlier_table.sum()),
          "| largest gap of similarity to the earlier table:", (chk.difference - chk.old).abs().max(), "missing", int(chk.old.isna().sum()))
    print(s[s.excluded != ""][["scene_code", "n_available", "excluded"]].to_string())
    print(s[s.primary_set][["common_share", "plume_px", "upwind_px", "across_px", "n_past"]].describe().round(2).to_string())
    print("sites", s[s.primary_set].id_location.nunique(), "| >=10 past", int((s.n_past >= 10).sum()), "of which primary", int(((s.n_past >= 10) & s.primary_set).sum()), "| >=5 past", int((s.n_past >= 5).sum()), "| refs", len(f))


if __name__ == "__main__":
    main()
