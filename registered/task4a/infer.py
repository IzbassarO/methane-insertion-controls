"""All network runs. Only scores and the position of the strongest region are kept; decisions are made in analysis.py.

roles     cal   zero dose at every calibration date; all doses at the first date of each calibration site ("development scenes")
          test  refuses to start unless freeze.json matches the protocol, the code, the thresholds and the scene list
families  main  Gaussian plume at 20 m, every dose, 2 / 4 / 8 m/s        shape   retrieved fields of real plumes, 1.5 t/h
          grid10  the 10 m insertion of Task 3A, 1.5 t/h                 winderr the network is told a wind direction 40 degrees off, 1.5 t/h
Run: sh task4a/run.sh -m task4a.infer cal|test [helpers]  ->  cache/scores_<role>/<code>.npz
"""
import json
import pickle
import sys
import time
from collections import deque
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from georeader.geotensor import GeoTensor
from rasterio.transform import Affine
from scipy.ndimage import binary_dilation

from robust.plumes import gaussian_ppb
from task4a.common import CACHE, DOSES, OUT, PRIMARY, RES, SEED, WIND, WINDS, sha, sha_array, table
from task4a.peaks import means, singles
from task4a.plume import SIM, from_10m, gaussian_fine, insert

TR = Affine(10, 0, 0, 0, -10, 0)
TURN = np.radians(40)
DEVICE = "mps"  # largest difference to the CPU in 40 maps: 6e-5; repeats are bit-identical
BATCH = 5  # memory of the GPU is shared with the system
_model = _shapes = None


def geo(a, fill=0):
    return GeoTensor(a, TR, "EPSG:32632", fill_value_default=fill)


def probabilities(target, backs, cloud, wind):
    """Probability map for each reference in `backs`; same input preparation as pilot.detect.run_detector, on the local GPU (MPS)."""
    g = lambda a: geo(np.clip(np.nan_to_num(a), 0, 10000).astype(np.float32))
    t, v, w = g(target), geo(cloud == 0, False), np.array(wind, np.float32)
    x = np.stack([np.asarray(_model.tensor_to_predict(t, background_image=g(b), wind_vector=w, validmask=v)) for b in backs])
    with torch.no_grad():
        out = [torch.sigmoid(_model.model({"y_context_ls0_0": torch.tensor(x[i:i + BATCH], device=DEVICE)})).cpu().numpy() for i in range(0, len(x), BATCH)]
    return np.concatenate(out).reshape(len(x), *target.shape[1:])


def real_shape(s, target, p, src, w):
    """Retrieved field of a real plume, turned into the wind, scaled to 1.5 t/h at 4 m/s, on the 10 m grid of the chip."""
    ueff = lambda x: .33 * x + .45
    k = PRIMARY / s["q"] * ueff(np.hypot(*s["uv"])) / ueff(WIND)
    at = np.unravel_index((s["ppb"] * s["mask"]).argmax(), s["ppb"].shape)
    o = SIM.simulate_plume(ch4=s["ppb"] * k, plume_mask=s["mask"], wind_vector_ch4=s["uv"], wind_vector_image=tuple(w), image=target, b11_index=4, b12_index=5, satellite=p.satellite, vza=p.vza, sza=p.sza,
                           loc_injection=src, plume_source=at, return_transmittance_and_ch4=True)
    return np.asarray(o["ch4"], float), np.asarray(o["label"], bool)


def scene(p, refs, full, number, pool):
    """Runs the network for one scene and hands the maps to the helpers. Returns what is needed to save the scene once they finish."""
    z = np.load(CACHE / "inputs" / f"{p.scene_code}.npz")
    t, cloud, bg, src, unit = z["target"], z["cloudmask"], z["refs"], tuple(int(v) for v in z["src"]), z["uv"]
    assert sha_array(t) == p.target_sha and sha_array(bg) == p.refs_sha
    fat = lambda m: np.stack([binary_dilation(x, np.ones((5, 5))) for x in m])
    M = np.concatenate([z["masks"], fat(z["masks"])])  # plume, upwind, across; then the same with a rim of one 20 m pixel
    pools = {"any": refs[refs.any10].ref.to_numpy(), "past": refs[refs.past10].ref.to_numpy()}
    res, keep = {}, {}
    info = dict(runs=0, key=p.target_sha + p.refs_sha, difference=refs.difference.to_numpy(), pool_any=pools["any"], pool_past=pools["past"])

    def score(tag, image, wind, names, masks=M, small=False, store=False):
        need = sorted(set().union(*[pools[n] for n in names]))
        P = dict(zip(need, probabilities(image, bg[need], cloud, wind)))
        info["runs"] += len(need)
        for n in names:
            a = np.stack([P[k] for k in pools[n]])
            res[f"{tag}|{n}|1"] = pool.apply_async(singles, (a, masks))
            for m in ((2, 3, 5) if small and n == "any" else (5,)):
                res[f"{tag}|{n}|{m}"] = pool.apply_async(means, (a, m, masks))
        if store:
            keep[tag] = np.stack([P[k] for k in pools["any"]]).astype(np.float16)

    for w in WINDS:
        uv = unit * w
        for q in (DOSES if full else [0]):
            im = insert(t, gaussian_fine(q, *uv, src), p)
            assert (im[:4] == t[:4]).all() and (im[4:] <= t[4:] + 1).all() and (q or np.array_equal(im, t))
            score(f"main|{w:.0f}|{q}", im, uv, ["any", "past"] if w == WIND else ["any"], small=full and w == WIND, store=full and w == WIND and q <= 2000)
    a, b = (probabilities(t, bg[pools["any"]], cloud, unit * WIND) for _ in range(2))
    assert np.array_equal(a, b), "the network is not deterministic: stop"
    if full:
        uv = unit * WIND
        im = insert(t, gaussian_fine(PRIMARY, *uv, src), p)
        c, d = np.cos(TURN), np.sin(TURN) * (1 if number % 2 else -1)
        turned = np.array([uv[0] * c - uv[1] * d, uv[0] * d + uv[1] * c])
        score(f"winderr|4|{PRIMARY}", im, turned, ["any"])
        ppb = gaussian_ppb(PRIMARY, *uv, source=src)
        t12, t11 = SIM.transmittance_simulator.transmittance_B12_B11(p.satellite, p.vza, p.sza, deltach4=ppb)
        old = t.copy()
        old[4], old[5] = np.round(t[4] * t11), np.round(t[5] * t12)
        score(f"grid10|4|{PRIMARY}", old, uv, ["any"])
        field, lab = real_shape(_shapes[number % len(_shapes)], t, p, src, uv)
        lab = lab & z["common"]
        if lab.sum() >= 100:
            score(f"shape|4|{PRIMARY}", insert(t, from_10m(field), p, blur=False), uv, ["any"], masks=np.concatenate([[lab], M[1:3], fat(lab[None]), M[4:]]))
    return info, res, keep


def save(out, info, res, keep):
    done = {k: v.get() for k, v in res.items()}
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, **info, **done)
    if keep:
        (CACHE / "maps").mkdir(exist_ok=True)
        np.savez_compressed(CACHE / "maps" / out.name, **keep)
    tmp.rename(out)
    return info["runs"]


def start(shapes):
    global _model, _shapes
    from pilot.detect import load_detector
    torch.set_num_threads(1)
    _model, _shapes = load_detector(), shapes
    _model.model.to(DEVICE).eval()


def templates():
    """Real plumes of development set B whose files are on disk (none of these sites is a test site). Kept in a small file: the index needs 1 GB."""
    f = CACHE / "shapes.pkl"
    if not f.exists():
        from pilot.common import s2l_index
        from robust.experiments import real_templates
        from task4a.common import OLD_CHIPS
        idx = s2l_index()
        local = idx.ch4path.map(lambda x: isinstance(x, str) and (OLD_CHIPS / x.split("/")[-1]).exists())
        idx.loc[~local, "plume"] = np.nan
        f.write_bytes(pickle.dumps(real_templates(idx, np.random.default_rng(SEED), 40)))
    return pickle.loads(f.read_bytes())


def main(role, helpers=5):
    if role == "test":
        from task4a.freeze import check
        check()
    t0, d = time.time(), CACHE / f"scores_{role}"
    d.mkdir(exist_ok=True)
    s = table(f"scenes_{role}")
    s = s[s.excluded.isna()].sort_values("scene_code").reset_index(drop=True)
    first = ~s.id_location.duplicated() if role == "cal" else pd.Series(True, s.index)
    refs = dict(list(table(f"references_{role}").groupby("scene_code")))
    jobs = [(SimpleNamespace(**r), bool(first[i]), d / f"{r['scene_code']}.npz", i) for i, r in enumerate(s.to_dict("records"))]
    todo = [j for j in jobs if not j[2].exists()]
    start(templates())
    runs, waiting = 0, deque()
    print(role, len(jobs), "scenes, to do", len(todo), "| real shapes:", len(_shapes), flush=True)
    with get_context("spawn").Pool(helpers) as pool:
        for n, (p, full, out, i) in enumerate(todo, 1):
            waiting.append((out, *scene(p, refs[p.scene_code].sort_values("ref"), full, i, pool)))
            while len(waiting) > (1 if n < len(todo) else 0):
                runs += save(*waiting.popleft())
            if n % 10 == 0 or n == len(todo):
                print(n, "scenes", runs, "runs", round(time.time() - t0), "s", flush=True)
    log = dict(role=role, scenes=len(jobs), runs=runs, seconds=round(time.time() - t0), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_sha256=sha(OUT / "infer.py"), protocol_sha256=sha(OUT / "PROTOCOL.md") if (OUT / "PROTOCOL.md").exists() else None)
    with open(RES / "run_log.jsonl", "a") as h:
        h.write(json.dumps(log) + "\n")
    print(log)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
