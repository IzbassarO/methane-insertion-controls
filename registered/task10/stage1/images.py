"""Item 4 of stage 1. Which interpolation from 20 m to 10 m gives B11 and B12 of the training images, and how much of the methane maps lies outside the 20 m grid. No network.

An image that is an interpolation of 20 m pixels lies in the space spanned by the shifted kernel. The residual of the least-squares projection on that space is then only rounding:
0.289 counts x sqrt(1 - share of free parameters) = 0.25. Kernels: nearest (2 phases per axis); bilinear, cubic convolution with a = -0.5 and a = -0.75, cubic B-spline (4 phases per axis).
At phases .25 and .75 the cubic convolution with a = -0.5 spans exactly the space of the bilinear kernel (it equals bilinear interpolation of 20 m pixels filtered with -3/32, 38/32, -3/32), so the
residual cannot tell them apart. The counts of the original product are whole numbers; the 20 m pixels recovered with the right kernel therefore gather at whole numbers. Measure:
R = |mean exp(2 pi i pixel)| over the inner 20 m pixels, about exp(-2 pi^2 / 12) = 0.19 for the right kernel with rounded 10 m values and 0 +- 0.01 for a wrong one.
Phase p: chip pixel i sits at i / 2 + p in units of 20 m pixels. The four phases 0, .25, .5, .75 are all that a factor of two allows with pixel centres or pixel corners as the origin.

Run: sh task10/run.sh task10/stage1/images.py lists | local | sample
lists   draws the 300 images and 300 maps (seed below)       -> results/stage1/train_images_300.csv, train_maps_300.csv
local   what is on disk: 27 training images, 40 maps of 2021  -> results/stage1/interpolation_local.csv, maps_local.csv
sample  the drawn lists, once downloaded                      -> results/stage1/interpolation_sample.csv, maps_sample.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
OUT, NEW = ROOT / "task10/results/stage1", ROOT / "task10/cache/chips"
CHIPS = [ROOT / "data/raw/marss2l/chips", *(ROOT / f"task{k}a/cache/chips" for k in (4, 5, 7)), NEW]
SEED, N = 20261226, 300
B11, B12 = 4, 5  # of the six bands; the same six of the reference follow
ROUNDING = .35  # counts; pure rounding leaves 0.25


def cubic(a):
    return lambda x: np.where(x < 1, (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1, np.where(x < 2, a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a, 0))


KERNELS = {"nearest": lambda x: (x < .5).astype(float), "bilinear": lambda x: np.maximum(0, 1 - x), "bicubic a=-0.5": cubic(-.5), "bicubic a=-0.75": cubic(-.75),
           "cubic B-spline": lambda x: np.where(x < 1, (4 - 6 * x ** 2 + 3 * x ** 3) / 6, np.where(x < 2, (2 - x) ** 3 / 6, 0))}
PHASES = {k: (.25, .75) if k == "nearest" else (0., .25, .5, .75) for k in KERNELS}


def matrix(kernel, phase, n=200):
    t = np.arange(n) / 2 + phase
    m = KERNELS[kernel](np.abs(t[:, None] - np.arange(-3, n // 2 + 4)[None]))
    return m[:, np.abs(m).max(0) > 1e-12]


def basis(kernel, phase):
    u, s, _ = np.linalg.svd(matrix(kernel, phase), full_matrices=False)
    return u[:, s > 1e-9 * s[0]]


Q = {(k, p): basis(k, p) for k in KERNELS for p in PHASES[k]}


INV = {(k, p): np.linalg.pinv(matrix(k, p)) for k in ("bilinear", "bicubic a=-0.5") for p in (.25, .75)}
TIE = "bicubic a=-0.5"


def whole(a, k, r, c):
    """How closely the recovered 20 m pixels gather at whole numbers (R above); eight pixels at every edge are left out."""
    n = (INV[k, r] @ a.astype(float) @ INV[k, c].T)[8:-8, 8:-8]
    return float(np.exp(2j * np.pi * n).mean().real)


def project(a, k, r, c):
    u, v = Q[k, r], Q[k, c]
    return u @ (u.T @ a @ v) @ v.T


def residuals(a):
    """rms residual for every kernel at its best pair of phases."""
    a, out = a.astype(float), {}
    for k in KERNELS:
        e = {(r, c): float(np.sqrt(((a - project(a, k, r, c)) ** 2).mean())) for r in PHASES[k] for c in PHASES[k]}
        b = min(e, key=e.get)
        out[k] = (e[b], *b)
    return out


def selfcheck():
    """Every kernel recognises its own rounded image at every phase and no other kernel does."""
    rng = np.random.default_rng(0)
    for k in KERNELS:
        for r in PHASES[k]:
            c = PHASES[k][-1]
            a = np.round(2500 + 400 * Q[k, r] @ rng.normal(size=(Q[k, r].shape[1], Q[k, c].shape[1])) @ Q[k, c].T * 10)
            e = residuals(a)
            twin = {"bilinear": TIE, TIE: "bilinear"}.get(k) if r in (.25, .75) else None
            assert e[k][0] < ROUNDING and e[k][1:] == (r, c) and min(v[0] for q, v in e.items() if q not in (k, twin)) > 1, (k, r, e)
    for k, other in (("bilinear", TIE), (TIE, "bilinear")):
        n = rng.integers(1500, 4000, (matrix(k, .25).shape[1], matrix(k, .75).shape[1]))
        a = np.round(matrix(k, .25) @ n @ matrix(k, .75).T)
        assert whole(a, k, .25, .75) > .15 and abs(whole(a, other, .25, .75)) < .05, k


def find(remote):
    n = Path(remote).name
    return next((d / n for d in CHIPS if (d / n).exists()), None)


def tables():
    d = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_all.csv", low_memory=False)
    p = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_plumes.csv", low_memory=False)
    d["s2"] = d.satellite.str.startswith("S2")
    return d, p.merge(d[["id_loc_image", "split_name", "ch4path", "s2", "id_location"]], on="id_loc_image")


def lists():
    d, p = tables()
    rng, t = np.random.default_rng(SEED), d[(d.split_name == "train_2023") & d.s2].sort_values("s2path")
    sites = rng.permutation(np.sort(t.id_location.unique()))[:N]
    pick = []
    for i in sites:
        g = t[t.id_location == i]
        here = g[[find(x) is not None for x in g.s2path]]
        g = here if len(here) else g  # files on disk first
        pick.append(g.iloc[int(rng.integers(len(g)))])
    a = pd.DataFrame(pick)[["id_loc_image", "id_location", "country", "tile_date", "satellite", "observability", "percentage_clear", "isplume", "s2path"]]
    a.to_csv(OUT / "train_images_300.csv", index=False)
    m = p[(p.split_name == "train_2023") & p.s2 & (p.ch4_fluxrate > 3500) & (p.ch4_fluxrate < 70000)].sort_values("id_plume")  # range the package inserts
    m = m.drop_duplicates("ch4path")
    b = m.iloc[np.sort(rng.permutation(len(m))[:N])][["id_plume", "id_loc_image", "id_location", "ch4_fluxrate", "ch4path"]]
    b.to_csv(OUT / "train_maps_300.csv", index=False)
    print("images", len(a), "sites", a.id_location.nunique(), "on disk", sum(find(x) is not None for x in a.s2path), "| maps", len(b), "of", len(m), "sites", b.id_location.nunique(), "on disk", sum(find(x) is not None for x in b.ch4path))


def images(rows, name):
    out = []
    for r in rows.itertuples():
        with rasterio.open(find(r.s2path)) as f:
            x = f.read()
        for role, o in (("image", 0), ("reference", 6)):
            for band, b in (("B11", B11), ("B12", B12)):
                a = x[o + b]
                e = residuals(a)
                best = min(e, key=lambda k: e[k][0])
                w = dict(whole_bilinear=np.nan, whole_bicubic=np.nan)
                if best in ("bilinear", TIE) and e[best][1] in (.25, .75) and e[best][2] in (.25, .75):
                    w = dict(whole_bilinear=whole(a, "bilinear", *e[best][1:]), whole_bicubic=whole(a, TIE, *e[best][1:]))
                    best = "bilinear" if w["whole_bilinear"] > max(.05, w["whole_bicubic"]) else TIE if w["whole_bicubic"] > .05 else "bilinear or bicubic a=-0.5"
                e.setdefault(best, e["bilinear"])
                out.append(dict(id_loc_image=r.id_loc_image, id_location=r.id_location, satellite=r.satellite, role=role, band=band, best=best, phase_row=e[best][1], phase_col=e[best][2], rounding_only=e[best][0] < ROUNDING, zeros=float((a == 0).mean())) | w | {k: round(e[k][0], 4) for k in KERNELS})
    t = pd.DataFrame(out)
    t.to_csv(OUT / f"interpolation_{name}.csv", index=False)
    print(len(rows), "images,", rows.id_location.nunique(), "sites")
    print(t.groupby(["role", "band", "best"]).agg(n=("best", "size"), rounding_only=("rounding_only", "sum"), sites=("id_location", "nunique")).to_string())
    print(t.groupby(["role", "band"])[list(KERNELS)].median().round(3).to_string())
    print(t.groupby(["role", "band"])[["whole_bilinear", "whole_bicubic"]].describe(percentiles=[.05, .5, .95]).round(3).T.to_string())
    print(t.groupby(["role", "phase_row", "phase_col"]).size().to_string())
    bad = t[~t.rounding_only]
    print("not explained by any kernel:", len(bad)); print(bad.head(20).to_string())
    k = t.pivot(index=["id_loc_image", "role"], columns="band", values=["best", "phase_row", "phase_col"])
    print("B11 and B12 with the same phase:", int(((k.phase_row.B11 == k.phase_row.B12) & (k.phase_col.B11 == k.phase_col.B12)).sum()), "of", len(k))


def maps(rows, name):
    """Share (root of the sum of squares) of the map outside the bilinear 20 m grid at its best phase: whole map, and the map as the package inserts it (label mask x smoothing), before rotation."""
    from georeader import rasterize
    from marss2l.dataframe_image_plumes import fake_reader
    from shapely import wkt
    d = tables()[0].set_index("id_loc_image")
    p = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_plumes.csv", low_memory=False).set_index("id_plume")
    out = []
    for r in rows.itertuples():
        with rasterio.open(find(r.ch4path)) as f:
            a = np.nan_to_num(f.read(1).astype(float))
        label = np.asarray(rasterize.rasterize_geometry_like(wkt.loads(p.geometry[r.id_plume]), fake_reader(d.loc[r.id_loc_image]), crs_geometry="EPSG:4326", all_touched=True, return_only_data=True)).astype(bool)
        z = distance_transform_edt(label)
        cut = np.clip(a * np.clip(z / max(z[label].mean(), 1e-6), 0, 1), 0, 16000)  # plumesimulation.simulate_plume, smooth_ch4=True
        rec = dict(id_plume=r.id_plume, id_location=r.id_location, ch4_fluxrate=r.ch4_fluxrate, plume_pixels=int(label.sum()))
        for k, x in (("whole", a), ("inserted", cut)):
            e = {(u, v): np.sqrt(((x - project(x, "bilinear", u, v)) ** 2).sum() / (x ** 2).sum()) for u in (.25, .75) for v in (.25, .75)}
            rec[k] = min(e.values())
        with rasterio.open(find(r.ch4path)) as f:
            rec["dtype"] = f.dtypes[0]
        out.append(rec)
    t = pd.DataFrame(out)
    t.round(5).to_csv(OUT / f"maps_{name}.csv", index=False)
    print(len(t), "maps,", t.id_location.nunique(), "sites", t.dtype.unique()); print((100 * t[["whole", "inserted"]]).describe().round(2).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    selfcheck()
    if sys.argv[1] == "lists":
        lists()
    else:
        d, p = tables()
        if sys.argv[1] == "local":
            t = d[(d.split_name == "train_2023") & d.s2]
            images(t[[find(x) is not None for x in t.s2path]], "local")
            q = p[p.s2 & p.ch4path.notna()]
            maps(q[[find(x) is not None for x in q.ch4path]].drop_duplicates("ch4path"), "local")
        else:
            images(pd.read_csv(OUT / "train_images_300.csv"), "sample")
            maps(pd.read_csv(OUT / "train_maps_300.csv"), "sample")
