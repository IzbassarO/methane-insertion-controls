"""Scores of stage 3. Decisions, thresholds of the runs and intervals are made in analyse.py from the saved numbers.
check      before the seal, no new score: the programs below run on the published MARS-S2L and on the start weights and must give back the decisions of stage 2 (2A) and of Task 4A (129 dates); inputs of real images are compared with those of the detector class  ->  results/stage3/program_check.csv
texture    373 scenes of 2A, eight conditions, nine runs  ->  texture_scores.csv
real       test.csv, nine runs  ->  real_scores.csv
releases   80 dates with a metered release and 49 without: ten references each, rules of task4a/releases.py  ->  releases.npz
The last three refuse to start before all nine runs are finished; with "dry" they take the nine tiny runs of "train dry".
Run: sh task10/run.sh -m task10.stage3.evaluate check | texture | real | releases [dry]"""
import json
import sys
import time

import numpy as np
import pandas as pd

from task10 import finite, freeze_v2
from task10.stage1 import manipulation
from task10.stage2 import run as s2
from task10.stage3 import common as c
from task10.variants import apply
from task4a import analysis as an
from task4a.peaks import means, singles
from task7a import forward as fw
from task7a.lattice import BANDS

CONDITIONS = {"nothing": "nothing", "compatible": "compatible", "shifted": "shifted", "incompatible": "incompatible", "outside both": "outside both", "10 m injection": "A10", "10 m response": "D10psf", "sensor-consistent": "C20psf"}
KNOWN = {"MARS-S2L": c.RAW / "weights/IMEO_UNEP_MARS-S2L.ckpt", "MARS-S2L, no simulation": c.START}


def runs():
    """{run: weights of the last epoch}; a run that failed twice is left out here and shown as failed in the tables."""
    d = json.loads((c.OUT / "finished.json").read_text()); assert d["runs"] == [c.name_of(*x) for x in c.NINE]
    files = {r: c.RUNS / r / f"epoch_{d['epochs']:02d}.ckpt" for r in d["runs"] if r not in d["failed"]}; assert all(f.exists() for f in files.values())
    return files


def networks(files):
    s2.wc.MODELS.clear(); s2.wc.MODELS.update({k: (str(f), True) for k, f in files.items()}); return s2.wc.networks()


def score_texture(files, names, most=None):
    net, rows, t0 = networks(files), [], time.time()
    with finite.pool(s2.HELPERS) as pool:
        for n, (i, p, r, z, t, rim, P, w, T) in enumerate(manipulation.scenes()):
            if n == most: break
            col = s2.ex.column(r.field, p, (r.off_row, r.off_col), t)[0]; X = P | T | {"10 m response": t[BANDS].astype(float) - fw.insert(t, col * 1500, p, "D10psf")[BANDS]}
            bg = z["refs"][[int(k) for k in p.refs.split()]][int(np.argmin(finite.finite([float(v) for v in p.differences.split()])))]
            rows += s2.rows_of(net, pool, dict(code=p.code, group=p.group, cluster=r.cluster), {k: X[k] for k in names}, t, bg, z["cloudmask"], np.array([p.u, p.v]) * w, rim)
            if n % 50 == 0: print(n, "scenes", round(time.time() - t0), "s", flush=True)
    d = pd.DataFrame(rows).rename(columns=dict(model="run")); assert most or (d.code.nunique() == 373 and len(d) == 373 * len(names) * len(files))
    return finite.finite(d, "texture scores")


def dates():
    e = pd.read_csv(c.ROOT / "task4a/results/releases_events.csv", low_memory=False)
    e = e[e.skipped.isna() & (e.pool == "past") & (e.method == "best1") & (e.point == "published")][["source", "event", "site", "day", "status", "kgh", "alarm", "detection"]]
    e["kgh"] = e.kgh.fillna(0.); assert e.status.value_counts().to_dict() == {"release": 80, "blank": 49}; return e.reset_index(drop=True)


def score_releases(files, e):
    net, D, out, t0 = networks(files), s2.Dates(), [], time.time()
    with finite.pool(s2.HELPERS) as pool, finite.threads(4) as threads:
        for n, x in enumerate(e.itertuples()):
            t, refs, cloud, d, near, *_ = D.inputs(x.source, x.event, threads); r, jobs = D.row(x.source, x.event), []
            for k in files:
                P = np.concatenate([net(k, t[None], b, cloud, (r.u, r.v)) for b in refs]); jobs.append((pool.apply_async(singles, (P, near[None])), pool.apply_async(means, (P, 5, near[None]))))
            out.append((d, [a.get() for a, _ in jobs], [b.get() for _, b in jobs]))
            if n % 20 == 0: print(n, "dates", round(time.time() - t0), "s", flush=True)
    return finite.finite(dict(difference=np.array([o[0] for o in out]), one=np.array([o[1] for o in out]), five=np.array([o[2] for o in out])), "releases")  # dates x runs x 10 or 252 x (score, share within 500 m)


def shares(z, i, k, threshold):
    """Date i, run k: best of each of the 252 fives by similarity. Share of alarms, and of alarms whose strongest region lies within 500 m of the stack."""
    H = an.rule_scores(z["one"][i, k][None, :, 0], z["difference"][i][None], z["five"][i, k][None, :, 0])["best1"][0] > threshold
    return float(H.mean()), float((H & (z["five"][i, k][:, 1] >= an.INSIDE)).mean())


def check():
    import torch
    from marss2l.mars_sentinel2.plume_detection_model import MARSS2LModel, MODELS as INFO
    from task4a.infer import geo
    import rasterio
    rows = []; old = pd.concat([pd.read_csv(c.HERE / f"results/stage2/a_scores_{k}.csv") for k in ("old", "new")])
    names = [k for k in CONDITIONS if k != "10 m response"]; d = score_texture(KNOWN, names).merge(old, left_on=["code", "run", "condition"], right_on=["code", "model", "condition"], suffixes=("", "_s2"), validate="one_to_one"); assert len(d) == 373 * 7 * 2
    for k, g in d.groupby("run"):
        same = ((g.score > .5) & (g.inside >= .5)) == ((g.score_s2 > .5) & (g.inside_s2 >= .5)); rows.append(dict(what=f"2A, {k}: same decisions, share", value=float(same.mean()), limit=.99, passed=bool(same.mean() >= .99)))
    e = dates(); z = score_releases({"MARS-S2L": KNOWN["MARS-S2L"]}, e); got = np.array([shares(z, i, 0, .5) for i in range(len(e))]); worst = float(np.abs(got - e[["alarm", "detection"]].to_numpy()).max())
    rows.append(dict(what="129 dates, MARS-S2L: largest difference to the shares of Task 4A", value=worst, limit=.01, passed=worst <= .01))
    data, info, worst = c.Real("val", 40), INFO["MARS-S2L"], 0.; m = MARSS2LModel(device=torch.device("cpu"), weights=str(c.START), bands=info["bands"], multipass=True, wind=True, cloud_mask=True, cat_mbmp=True, norm_wind=info["norm_wind"], norm_data=info["norm_data"], corregister=False, architecture=info.get("architecture"))
    for i, q in enumerate(data.image_dataframe.itertuples()):
        with rasterio.open(q.s2path) as f: a = np.clip(f.read().astype(np.float32), 0, 10000)  # as networks() of weights_control.py and probabilities() of task4a/infer.py do before the detector class
        with rasterio.open(q.cloudmaskpath) as f: v = f.read(1) == 0
        x = np.asarray(m.tensor_to_predict(geo(a[:6]), background_image=geo(a[6:]), wind_vector=np.array([q.wind_u, q.wind_v], np.float32), validmask=geo(v, False))); worst = max(worst, float(np.abs(x - data[i][0].numpy()).max()))
    rows.append(dict(what="input of 40 real images: loader against detector class, largest difference", value=worst, limit=1e-4, passed=worst <= 1e-4))
    t = pd.DataFrame(rows); t.to_csv(c.TABLES / "program_check.csv", index=False); print(t.to_string(index=False)); assert t.passed.all(), "a program does not give back the known numbers"


def keep(d, name):
    f = c.OUT / name; assert c.DRY or not f.exists(), f"{f} exists"; d.to_csv(f, index=False); print(name, len(d), "rows", flush=True)


def texture():
    keep(score_texture(runs(), list(CONDITIONS), 3 if c.DRY else None), "texture_scores.csv")


def real():
    keep(c.score_real("val" if c.DRY else "test", runs(), 48 if c.DRY else None), "real_scores.csv")


def releases():
    f, e, files = c.OUT / "releases.npz", dates(), runs(); assert c.DRY or not f.exists(), f"{f} exists"; e = e.groupby("status").head(2).reset_index(drop=True) if c.DRY else e
    np.savez_compressed(f, runs=np.array(list(files)), events=e.event.to_numpy(str), **score_releases(files, e)); print("releases", len(e), "dates", flush=True)


if __name__ == "__main__":
    c.start(sealed=sys.argv[1] != "check"); t = time.time(); globals()[sys.argv[1]](); c.note("evaluate_log.jsonl", program=sys.argv[1], seconds=round(time.time() - t))
