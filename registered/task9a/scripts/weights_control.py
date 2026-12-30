"""Extra control with the other released weights; plan in task9a/WEIGHTS_CONTROL_PLAN.md.
Run: sh task9a/run.sh task9a/scripts/weights_control.py [analyse|test]  ->  task9a/results/weights_control{_scores,}.csv"""
import sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
from scipy.ndimage import binary_dilation
from task4a.peaks import where
from task7a import experiment as ex, forward as fw
from task7a.lattice import BANDS, on_lattice

OUT, W = ex.ROOT / "task9a/results", ex.ROOT / ".cache/task9a/weights"
MODELS = {"MARS-S2L": ("data/raw/marss2l/weights/IMEO_UNEP_MARS-S2L.ckpt", True), "MARS-S2L, no simulation": (W / "MARSS2Lnosim_20250605.ckpt", True),
          "CH4Net, simulation": (W / "CH4Netsim_20250605.ckpt", False), "CH4Net": (W / "CH4Net_20250329.ckpt", False)}
STORED = {"incompatible part": "no plume, offA", "incompatible noise": "no plume, noise off", "compatible noise": "no plume, noise on"}


def scenes(n):
    rng = np.random.default_rng(270107)  # the numbers of task7a/lattice.py, drawn in the same order
    d = pd.read_csv(ex.RES / "design.csv.gz").query("family == 'main' and variant == 'A10'")
    rms = lambda x: np.sqrt((x ** 2).mean((1, 2), keepdims=True))
    for i, p in enumerate(pd.read_csv(ex.RES / "scenes.csv").itertuples()):
        if i == n: return
        z = np.load(ex.ROOT / p.file); t = z["target"]
        best = int(np.argmin([float(v) for v in p.differences.split()])); bg = z["refs"][[int(k) for k in p.refs.split()]][best]
        r = d[d.code == p.code].reset_index(drop=True).loc[i % 10]
        c, w = ex.column(r.field, p, (r.off_row, r.off_col), t)
        m, full = ex.plume_mask(c * 1500, z["common"])
        if m.sum() < max(100, .5 * full.sum()): continue
        rim, base = binary_dilation(m, np.ones((5, 5))), t[BANDS].astype(float)
        a, s = (base - fw.insert(t, c * 1500, p, v)[BANDS] for v in ("A10", "C20psf"))
        off = a - on_lattice(a, t); e = rng.standard_normal((2, 200, 200)); on = on_lattice(e * rim, t); bad = e * rim - on
        y, x = np.mgrid[:200, :200]; r0, c0 = np.argwhere(rim).mean(0); q = (y - r0) ** 2 + (x - c0) ** 2
        disk = q <= np.sort(q, axis=None)[rim.sum() - 1]; bd = e[:, ::-1, ::-1] * disk; bd = bd - on_lattice(bd, t)
        noise = bad / rms(bad) * rms(off); ok = on / rms(on) * rms(off)
        X = {"unchanged": 0 * a, "10 m injection": a, "sensor-consistent": s, "incompatible part": off, "incompatible noise": noise, "compatible noise": ok,
             **{f"compatible noise x{k}": k * ok for k in (2, 4, 8)}, "incompatible noise, disk": bd / rms(bd) * rms(off), "incompatible noise, B12 only": noise * np.array([0, 1])[:, None, None]}
        im = np.repeat(t[None], len(X), 0)
        im[:, BANDS] = np.clip(np.round(base[None] - np.array(list(X.values()))), 0, None)
        yield p, r.cluster, list(X), im, bg, z["cloudmask"], np.array([p.u, p.v]) * w, {k: disk if k.endswith("disk") else rim for k in X}


def networks():
    import torch
    from marss2l.mars_sentinel2.plume_detection_model import MARSS2LModel, MODELS as INFO
    from task4a.infer import DEVICE, geo
    info = INFO["MARS-S2L"]; g = lambda a: geo(np.clip(np.nan_to_num(a), 0, 10000).astype(np.float32)); N = {}
    for k, (f, full) in MODELS.items():
        m = MARSS2LModel(device=torch.device("cpu"), weights=str(f), bands=info["bands"], multipass=full, wind=full, cloud_mask=full, cat_mbmp=full, norm_wind=info["norm_wind"], norm_data=info["norm_data"], corregister=False, architecture=info.get("architecture"))
        m.model.to(DEVICE).eval(); N[k] = m, full

    def run(k, images, bg, cloud, uv):
        m, full = N[k]; kw = dict(background_image=g(bg), wind_vector=np.array(uv, np.float32), validmask=geo(cloud == 0, False)) if full else {}
        x = torch.tensor(np.stack([np.asarray(m.tensor_to_predict(g(i), **kw)) for i in images]), device=DEVICE)
        with torch.no_grad(): return torch.cat([torch.sigmoid(m.model({"y_context_ls0_0": b})) for b in x.split(5)]).cpu().numpy().reshape(-1, 200, 200)
    return run


def job(a):
    return where(a[0], [a[1]])


def score(n):
    run, rows, t0 = networks(), [], time.time()
    with get_context("spawn").Pool(6) as pool:
        for i, (p, cl, names, im, bg, cloud, uv, M) in enumerate(scenes(n)):
            for k in MODELS:
                for v, (s, share) in zip(names, pool.map(job, [(q, M[v]) for q, v in zip(run(k, im, bg, cloud, uv), names)])):
                    rows.append(dict(code=p.code, group=p.group, cluster=cl, model=k, image=v, score=s, inside=share))
            if i % 50 == 0: print(i, round(time.time() - t0), "s", flush=True)
    return pd.DataFrame(rows)


def analyse():
    x = pd.read_csv(OUT / "weights_control_scores.csv"); x["alert"] = x.score > .5; x["localized"] = x.alert & (x.inside >= .5)
    old = pd.read_csv(ex.RES / "posthoc_lattice_scores.csv").set_index(["variant", "code"]).detection
    main = x[x.model == "MARS-S2L"].set_index(["image", "code"]).localized
    for a, b in STORED.items():
        o, n = old.loc[b].astype(bool).align(main.loc[a], join="inner"); print("stored decisions reproduced:", a, int((o == n).sum()), "of", len(o))
    rng, rows = np.random.default_rng(91226), []
    def ci(s, g):
        a = pd.DataFrame(dict(s=s.astype(float), g=g)).groupby("g").s.agg(["sum", "count"]).to_numpy(); j = rng.integers(0, len(a), (20000, len(a)))
        return np.quantile(a[j, 0].sum(1) / a[j, 1].sum(1), [.025, .975])
    G = x.drop_duplicates("code").set_index("code").group; P = {m: x.pivot(index="code", columns=["model", "image"], values=m).astype(float) for m in ("localized", "alert")}
    order = list(dict.fromkeys(x.image))
    for m, T in P.items():
        for k in MODELS:
            for v in order:
                s = T[k][v]; lo, hi = ci(s, G); rows.append(dict(measure=m, model=k, what=v, kind="share", sites=len(s), count=int(s.sum()), estimate=s.mean(), low=lo, high=hi))
            for a, b in (("10 m injection", "sensor-consistent"), ("incompatible noise", "compatible noise"), ("incompatible noise", "incompatible noise, disk")):
                s = T[k][a] - T[k][b]; lo, hi = ci(s, G); rows.append(dict(measure=m, model=k, what=f"{a} - {b}", kind="difference", sites=len(s), estimate=s.mean(), low=lo, high=hi))
        for a, b in (("MARS-S2L", "MARS-S2L, no simulation"), ("CH4Net, simulation", "CH4Net")):
            for v in order:
                s = T[a][v] - T[b][v]; lo, hi = ci(s, G); rows.append(dict(measure=m, model=f"{a} - {b}", what=v, kind="difference", sites=len(s), estimate=s.mean(), low=lo, high=hi))
    r = pd.DataFrame(rows); r.round(5).to_csv(OUT / "weights_control.csv", index=False)
    print((100 * r[r.kind == "share"].pivot_table(index="what", columns=["measure", "model"], values="estimate", sort=False)).round(1).to_string())
    d = r[(r.kind == "difference") & (r.measure == "localized")]; print(d.drop(columns=["measure", "kind", "count"]).round(3).to_string(index=False))


if __name__ == "__main__":
    if "test" in sys.argv: t = score(3); print(t.pivot_table(index="image", columns="model", values="score", sort=False).round(3)); sys.exit()
    if "analyse" not in sys.argv: score(None).to_csv(OUT / "weights_control_scores.csv", index=False)
    analyse()
