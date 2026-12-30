"""What the changes of stages 2A and 3 do to the pixels, before any network sees them. No score.
grid   the 373 scenes of 2A: share of every change outside the bilinear 20 m grid of the scene, outside both spaces, largest change of B12; and whether the first three textures equal those of Task 9A
train  300 downloaded methane maps put into the downloaded training images by the developers' simulator: absorbed radiance of C20 against D10 and share outside the grid
Run: sh task10/run.sh -m task10.stage1.manipulation grid | train"""
import sys

import numpy as np
import pandas as pd
import rasterio

from task7a import experiment as ex, forward as fw
from task7a.lattice import BANDS, on_lattice
from task10.stage1.images import OUT, ROOT, find
from task10.variants import Simulator, apply, outside_both, plumes, rms, textures

DEST = OUT if not (ROOT / "task10/freeze.json").exists() else ROOT / "task10/results/after_seal"  # the sealed tables are never written again
DEST.mkdir(exist_ok=True)
share = lambda x, t: float(np.sqrt(((x - on_lattice(x, t)) ** 2).sum() / max((x ** 2).sum(), 1e-9)))


def scenes():
    """Same scenes, regimes, masks and random numbers as task9a/scripts/weights_control.py."""
    rng = np.random.default_rng(270107)
    d = pd.read_csv(ex.RES / "design.csv.gz").query("family == 'main' and variant == 'A10'")
    for i, p in enumerate(pd.read_csv(ex.RES / "scenes.csv").itertuples()):
        z = np.load(ex.ROOT / p.file); t = z["target"]
        r = d[d.code == p.code].reset_index(drop=True).loc[i % 10]
        P, w, c = plumes(t, r, p)
        m, full = ex.plume_mask(c * 1500, z["common"])
        if m.sum() < max(100, .5 * full.sum()): continue
        rim = ex.binary_dilation(m, np.ones((5, 5)))
        yield i, p, r, z, t, rim, P, w, textures(t, rim, P["10 m injection"], rng)


def grid():
    from itertools import islice
    from task9a.scripts import weights_control as old
    for (i, p, r, z, t, rim, P, w, T), (q, _, names, im, *_) in zip(islice(scenes(), 6), old.scenes(8)):
        im = dict(zip(names, im)); assert p.code == q.code
        for a, b in (("nothing", "unchanged"), ("compatible", "compatible noise"), ("incompatible", "incompatible noise")): assert (apply(t, T[a]) == im[b]).all(), a
        for a in ("10 m injection", "sensor-consistent"): assert (apply(t, P[a]) == im[a]).all(), a
    print("identical to the images of Task 9A in the first six scenes")
    rows = []
    for i, p, r, z, t, rim, P, w, T in scenes():
        for k, x in {**T, **P}.items():
            y = t[BANDS].astype(float) - apply(t, x)[BANDS]  # what remains after rounding
            rows.append(dict(code=p.code, condition=k, outside_grid=share(x, t), outside_grid_rounded=share(y, t) if y.any() else 0, outside_both=float(np.sqrt((outside_both(x, t) ** 2).sum() / max((x ** 2).sum(), 1e-9))),
                             rms_b12=float(rms(x)[1, 0, 0]), largest_b12=float(np.abs(x[1] / np.maximum(t[BANDS[1]], 1)).max()), energy_in_mask=float((x * rim ** 1) .__pow__(2).sum() / max((x ** 2).sum(), 1e-9))))
    d = pd.DataFrame(rows); d.round(5).to_csv(DEST / "manipulation_grid.csv", index=False)
    print(d.code.nunique(), "scenes"); print(d.groupby("condition", sort=False).median(numeric_only=True).round(4).to_string())


def train():
    maps, im = pd.read_csv(OUT / "train_maps_300.csv"), pd.read_csv(OUT / "train_images_300.csv")
    x = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_all.csv", low_memory=False).set_index("id_loc_image")
    pl = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_plumes.csv", low_memory=False).set_index("id_plume")
    from shapely import wkt
    from georeader import rasterize
    from marss2l.dataframe_image_plumes import fake_reader
    sims, rows, rng = {k: Simulator(k) for k in ("N", "D10", "C20")}, [], np.random.default_rng(1)
    im = im[(im.observability == "clear") & ~im.isplume].reset_index(drop=True)
    for n, q in enumerate(maps.itertuples()):
        g = im.loc[n % len(im)]; meta = x.loc[g.id_loc_image]; src = x.loc[q.id_loc_image]
        with rasterio.open(find(g.s2path)) as f: a = f.read()[:, :200, :200]
        with rasterio.open(find(q.ch4path)) as f: ch = np.nan_to_num(f.read(1).astype(float))
        label = np.asarray(rasterize.rasterize_geometry_like(wkt.loads(pl.geometry[q.id_plume]), fake_reader(src), crs_geometry="EPSG:4326", all_touched=True, return_only_data=True)).astype(bool)
        h, w = min(ch.shape[0], label.shape[0]), min(ch.shape[1], label.shape[1]); label, ch = label[:h, :w], ch[:h, :w]
        if not label.any(): continue
        scale, seed, got = rng.uniform(.5, 1.5), int(rng.integers(1 << 31)), {}
        for k, s in sims.items():
            np.random.seed(seed)
            got[k] = s.simulate_plume(ch4=ch * scale, plume_mask=label, wind_vector_ch4=[src.wind_u, src.wind_v], image=a, b11_index=4, b12_index=5, satellite=meta.satellite, vza=meta.vza, sza=meta.sza, wind_vector_image=[meta.wind_u, meta.wind_v])
        if sims["C20"].blank: rows.append(dict(id_plume=q.id_plume, image=g.id_loc_image, usable=False)); continue
        assert sims["N"].blank and not sims["D10"].blank and (got["D10"]["label"] == got["C20"]["label"]).all()
        d10, c20 = (a[BANDS].astype(float) - got[k]["image"][BANDS] for k in ("D10", "C20"))
        rows.append(dict(id_plume=q.id_plume, image=g.id_loc_image, usable=True, pixels=int(got["D10"]["label"].sum()), sum_ratio=float(c20.sum() / d10.sum()) if d10.sum() else np.nan, outside_d10=share(d10, a), outside_c20=share(c20, a), rms_d10=float(rms(d10)[1, 0, 0]), off_rms_c20=float(np.sqrt(((c20 - on_lattice(c20, a)) ** 2).mean())), sum_d10=float(d10.sum()), sum_c20=float(c20.sum())))
    d = pd.DataFrame(rows); d.round(5).to_csv(DEST / "manipulation_train.csv", index=False)
    print(len(d), "pairs, usable", int(d.usable.sum())); u = d[d.usable == True]
    print(u[["sum_ratio", "outside_d10", "outside_c20", "off_rms_c20", "pixels"]].astype(float).describe(percentiles=[.025, .5, .975]).round(4).to_string())
    print("sum within 2 %:", round(float((u.sum_ratio.sub(1).abs() <= .02).mean()), 3), "total absorbed C20/D10 over all pairs", round(float(u.sum_c20.sum() / u.sum_d10.sum()), 4))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
