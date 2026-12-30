"""Downloads chips, aligns references, fixes source position and masks. The network is NOT run here and no score is read.

Run: sh task4a/run.sh -m task4a.prepare cal|test  ->  results/scenes_<role>.csv, references_<role>.csv, cache/inputs/<code>.npz
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from marss2l.mars_sentinel2.mixing_ratio_methane import difference_bands
from marss2l.mars_sentinel2.utils import align_images

from pilot.physics import B11, B12
from task4a.common import CACHE, MAX_OFFSET, MAX_RMS, RES, WIND, fetch, read, sha_array, table
from task3a.prepare import masks_for, place  # same geometry rules as Task 3A
from task4a.plume import native


def direction(p):
    """Unit vector of the logged wind; a direction drawn in advance if the logged wind is below 1 m/s."""
    s = np.hypot(p.wind_u, p.wind_v)
    return (np.array([p.wind_u, p.wind_v]) / s, True) if s >= 1 else (np.array([np.cos(p.turn), np.sin(p.turn)]), False)


def prepare(p, refs, ex):
    list(ex.map(fetch, [p.s2path, p.cloudmaskpath, *refs.s2path, *refs.cloudmaskpath]))
    t, valid = read(p.s2path)[:6], read(p.cloudmaskpath, True)
    tf = t.astype(np.float32)

    def one(x):
        b, v = read(x.s2path)[:6], read(x.cloudmaskpath, True)
        z = difference_bands(t, b, [0, 1, 2, 4], valid_mask_curr=valid, valid_mask_bg=v, corregister=True)
        z = z.values[z.values != z.fill_value_default]
        bf = b.astype(np.float32)
        a = align_images(tf, bf, corregister=True).values.astype(np.float32)  # without the mask: with it, cloudy pixels are zeroed (error of Task 3A)
        _, va = align_images(tf, bf, v, corregister=True)
        return float(z.mean()) if z.size else np.inf, a, np.asarray(va.values).squeeze().astype(bool) & (a > 0).all(0)
    got = list(ex.map(one, refs.itertuples()))
    bg, ok = np.stack([g[1] for g in got]), np.stack([g[2] for g in got])
    clear = np.asarray(valid.values).squeeze().astype(bool)
    common = clear & (t.values > 0).all(0) & ok.all(0)
    w, known = direction(p)
    rms = max(native(t.values[b])[0] for b in (B11, B12))
    src, reason, m = place(common), "", np.zeros((3, 200, 200), bool)
    if src is None:
        reason, src = "no 5x5 neighbourhood clear on all dates", (100, 100)
    else:
        m, full = masks_for(src, w * WIND, common)
        if np.hypot(src[0] - 100, src[1] - 100) > MAX_OFFSET:
            reason = "source would be more than 400 m from the centre"
        elif m[0].sum() < .5 * full.sum():
            reason = "less than half of the plume mask is clear on all dates"
        elif rms > MAX_RMS:
            reason = "20 m grid of B11 or B12 cannot be recovered"
        elif not np.isfinite([g[0] for g in got]).all():
            reason = "similarity of a reference is undefined"
    np.savez(CACHE / "inputs" / f"{p.scene_code}.npz", target=t.values, cloudmask=(~clear).astype(np.uint8), refs=bg, common=common, masks=m, src=src, uv=w)
    info = dict(wind_known=known, u=w[0], v=w[1], src_row=src[0], src_col=src[1], common_share=common.mean(), plume_px=int(m[0].sum()), upwind_px=int(m[1].sum()), across_px=int(m[2].sum()),
                swir_rms=rms, excluded=reason, target_sha=sha_array(t.values), refs_sha=sha_array(bg))
    return info, [g[0] for g in got]


def main(role):
    (CACHE / "inputs").mkdir(parents=True, exist_ok=True)
    c, lists = table("candidates").query("role == @role"), dict(list(table("reference_lists").groupby("scene_code")))
    scenes, refs, done = [], [], set()
    with ThreadPoolExecutor(12) as ex:
        for n, p in enumerate(c.sort_values(["attempt", "scene_code"] if role == "test" else ["scene_code"]).itertuples(), 1):
            if role == "test" and p.id_location in done:
                continue
            q = lists[p.scene_code].sort_values("ref")
            info, diff = prepare(p, q, ex)
            scenes.append(dict(p._asdict()) | info)
            refs.append(q.assign(difference=diff))
            if not info["excluded"]:
                done.add(p.id_location)
            if n % 20 == 0:
                print(role, n, "scenes,", len(done), "sites kept", flush=True)
    s = pd.DataFrame(scenes).drop(columns=["Index", "s2path", "cloudmaskpath", "turn"])
    s.to_csv(RES / f"scenes_{role}.csv", index=False)
    pd.concat(refs).drop(columns=["s2path", "cloudmaskpath"]).to_csv(RES / f"references_{role}.csv", index=False)
    print(s.groupby(s.excluded.replace("", "kept")).agg(rows=("scene_code", "size"), sites=("id_location", "nunique")))


if __name__ == "__main__":
    main(sys.argv[1])
