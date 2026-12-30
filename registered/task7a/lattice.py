"""EXPLORATORY, written after the scores were opened; changes no hypothesis and no verdict.

B11 and B12 of the archive are bilinear interpolations of 20 m pixels. A and D multiply them on the 10 m grid and so create structure that this
interpolation cannot contain ("off the lattice"). Is A - C a response to methane, or to that structure?
PA, PD   A and D with the removed radiance projected (least squares) on the lattice of the scene: the off-lattice part is taken away
C+offA   C plus only the off-lattice part of A
Once per site, WITHOUT any plume: the off-lattice part of A alone; random noise off the lattice; the same amount of random noise on the lattice.
All 374 sites, three of the ten wind regimes per site in rotation; A, B, C, D of the same cells are the stored scores.

Run: sh task7a/run.sh -m task7a.lattice  ->  results/posthoc_lattice_scores.csv, results/posthoc_lattice.csv
"""
import sys

import numpy as np
import pandas as pd

from task7a import analysis as an, experiment as ex, forward as fw

OUT = ex.RES / "posthoc_lattice_scores.csv"
BANDS = list(fw.BANDS.values())


def on_lattice(x, image):
    """Least-squares projection of each SWIR layer of x on what bilinear interpolation of 20 m pixels can produce in this scene."""
    out = []
    for a, b in zip(x, BANDS):
        _, r, c, _ = fw.recover(image[b])
        q, w = fw.QR[r][0], fw.QR[c][0]
        out.append(q @ (q.T @ a @ w) @ w.T)
    return np.array(out)


def selfcheck():
    rng = np.random.default_rng(0)
    t = np.zeros((6, 200, 200))
    for b in BANDS:
        t[b] = fw.HAT[.25][0] @ rng.uniform(2000, 3000, (fw.HAT[.25][0].shape[1], fw.HAT[.75][0].shape[1])) @ fw.HAT[.75][0].T
    x = rng.normal(size=(2, 200, 200))
    p = on_lattice(x, t)
    assert np.allclose(on_lattice(t[BANDS], t), t[BANDS]) and np.allclose(on_lattice(p, t), p) and np.abs(on_lattice(x - p, t)).max() < 1e-9


def score():
    prob, rng = ex.network(), np.random.default_rng(270107)
    d = pd.read_csv(ex.RES / "design.csv.gz").query("family == 'main' and variant == 'A10'")
    s = pd.read_csv(ex.RES / "scenes.csv")
    rows = []
    for i, p in enumerate(s.itertuples()):
        z = np.load(ex.ROOT / p.file)
        t, bg = z["target"], z["refs"][[int(k) for k in p.refs.split()]]
        best, g = int(np.argmin([float(v) for v in p.differences.split()])), d[d.code == p.code].reset_index(drop=True)
        for n, j in enumerate((i % 10, (i + 3) % 10, (i + 7) % 10)):
            r = g.loc[j]
            c, w = ex.column(r.field, p, (r.off_row, r.off_col), t)
            m, full = ex.plume_mask(c * 1500, z["common"])
            if m.sum() < max(100, .5 * full.sum()):
                continue
            rim, uv = ex.binary_dilation(m, np.ones((5, 5))), np.array([p.u, p.v]) * w
            loss = {v: t[BANDS].astype(float) - fw.insert(t, c * 1500, p, v)[BANDS] for v in ("A10", "C20psf", "D10psf")}
            P = {v: on_lattice(x, t) for v, x in loss.items()}
            off = loss["A10"] - P["A10"]
            images = {"PA": P["A10"], "PD": P["D10psf"], "C+offA": loss["C20psf"] + off}
            if n == 0:
                e = rng.standard_normal((2, 200, 200)) * rim
                rms = lambda x: np.sqrt((x ** 2).mean((1, 2), keepdims=True))
                on = on_lattice(e, t)
                images |= {"no plume, offA": off, "no plume, noise off": (e - on) / rms(e - on) * rms(off), "no plume, noise on": on / rms(on) * rms(off)}
            for name, x in images.items():
                im = t.copy()
                im[BANDS] = np.clip(np.round(t[BANDS] - x), 0, None)
                k = ex.measure(prob(im, bg, z["cloudmask"], uv), np.packbits(rim), best)
                rows.append(dict(code=p.code, group=p.group, cluster=r.cluster, variant=name, alarm=k[best] > .5, detection=k[best] > .5 and k[5] >= .5,
                                 peak=100 * float((x[1] / np.maximum(t[BANDS[1]], 1)).max()), added=float(x[1].sum() / max(loss["A10"][1].sum(), 1)), off_rms=float(rms_off(x, t))))
        if i % 25 == 24:
            print(i + 1, "sites", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


def rms_off(x, t):
    x = np.round(x)
    return np.sqrt(((x - on_lattice(x, t))[1] ** 2).mean())


def analyse():
    t = pd.read_csv(OUT)
    x, _ = an.load()
    old = x[(x.family == "main")][["code", "group", "cluster", "variant", "alarm", "detection"]]
    zero = x[x.family == "zero"][["code", "group", "cluster", "alarm", "detection"]].assign(variant="no plume")
    key = t[["code", "cluster"]].drop_duplicates()
    a = pd.concat([t, old.merge(key), zero.merge(key)])
    group = a.drop_duplicates("code").set_index("code").group
    rows = []
    for m in ("detection", "alarm"):
        T = {v: g.pivot_table(index="code", columns="cluster", values=m, aggfunc="mean").astype(float).reindex(group.index) for v, g in a.groupby("variant")}
        for v, q in T.items():
            rows.append(dict(measure=m, what=v, kind="share", cells=int(q.notna().sum().sum()), estimate=np.nanmean(q)))
        for u, v in (("A10", "C20psf"), ("PA", "C20psf"), ("A10", "PA"), ("D10psf", "C20psf"), ("PD", "C20psf"), ("D10psf", "PD"), ("D10psf", "B20"), ("PD", "B20"), ("PA", "PD"), ("C+offA", "C20psf"),
                     ("no plume, noise off", "no plume"), ("no plume, noise on", "no plume"), ("no plume, offA", "no plume")):
            q = (T[u] - T[v])
            r = an.interval(an.boot([q.to_numpy()], group)[0], q.shape[1])
            rows.append(dict(measure=m, what=f"{u} - {v}", kind="difference", cells=int(q.notna().sum().sum())) | r)
    out = pd.DataFrame(rows)
    out.round(5).to_csv(ex.RES / "posthoc_lattice.csv", index=False)
    print((out[["measure", "what", "kind", "cells", "estimate", "low", "high"]].round(4)).to_string())
    print(t.groupby("variant")[["peak", "added", "off_rms"]].mean().round(3).to_string())


if __name__ == "__main__":
    selfcheck()
    if "analyse" not in sys.argv:
        score()
    analyse()
