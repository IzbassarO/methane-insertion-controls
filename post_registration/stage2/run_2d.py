"""Experiment 2D, exploratory: CH4UNet of F. Martin-Monier (CC BY 4.0) on the 373 scenes of 2A. Input, sanity check and reading were written in DEVIATIONS.md before the first score.
dry: network with random weights on two scenes, nothing saved | seal: once, before the first score | score | analyse
Run: sh task10/run.sh -m task10.stage2.run_2d <name>  ->  results/stage2/d_*.csv"""
import hashlib
import json
import sys
import time
import types

import numpy as np
import pandas as pd
import torch

from task4a import common as tc
from task4a.peaks import where
from task7a import experiment as ex, forward as fw
from task10 import decide, finite
from task10.stage1 import manipulation
from task10.stage2 import run
from task10.variants import apply

NET, SEAL, NOTES = run.HERE / "cache/ch4unet", run.HERE / "freeze_stage2_2d.json", run.HERE / "DEVIATIONS.md"
FILES = {"model.pth": "86a01ddb196f1f95ebdba4495b28acca9527b03a55ceb7509fc36136a451010e"}
FIVE, STRONG, KGH, PAD = list(run.SAME), "10 m injection, 20 t/h", 20_000, 4
NAME = "CH4UNet"


def channels(image):
    """Six bands (B2, B3, B4, B8, B11, B12, counts) -> the 11 standardised channels of the model card; B10 is not in the archive and stays 0."""
    b2, b3, b4, b8, b11, b12 = image.astype(float) / 10_000
    ratio = lambda a, b: (a - b) / (a + b)
    x = np.stack([b2, b3, b4, b8, 0 * b2, b11, b12, ratio(b12, b11), ratio(b11, b8), ratio(b8, b4), ratio(b11 + b4, b8 + b2)])
    s = x.std((1, 2), keepdims=True); assert (np.flatnonzero(s.ravel() == 0) == [4]).all(), "a channel is constant"
    s[4] = 1
    return np.pad((x - x.mean((1, 2), keepdims=True)) / s, ((0, 0), (PAD, PAD), (PAD, PAD)), mode="reflect").astype(np.float32)


def network(device="mps", weights=True):
    """The published class as it is. It inherits from Lightning, which is not installed; for prediction a plain torch module does the same."""
    pl = types.ModuleType("lightning.pytorch"); pl.LightningModule = type("LightningModule", (torch.nn.Module,), {"save_hyperparameters": lambda self: None})
    top = types.ModuleType("lightning"); top.pytorch = pl; sys.modules |= {"lightning": top, "lightning.pytorch": pl}
    sys.path.insert(0, str(NET)); from ch4_unet import CH4UNet
    torch.manual_seed(0); net = CH4UNet(11, 1, 64)
    if weights:
        assert tc.sha(NET / "model.pth") == FILES["model.pth"]
        net.load_state_dict(torch.load(NET / "model.pth", map_location="cpu", weights_only=True), strict=True)
    net.to(device).eval()

    def maps(images):
        with torch.no_grad(): return net(torch.tensor(np.stack([channels(i) for i in images]), device=device))[0].cpu().numpy()[:, PAD:-PAD, PAD:-PAD]
    return maps


def images(p, r, t, P, T):
    X = P | T; c, _ = ex.column(r.field, p, (r.off_row, r.off_col), t); c = c * KGH
    return {k: apply(t, X[k]) for k in FIVE} | {STRONG: fw.insert(t, np.minimum(c, run.limit()), p, "A10")}, float(np.maximum(c - run.limit(), 0).sum() / c.sum())


def digest():
    return {f: tc.sha(run.HERE / f) for f in ("stage2/run_2d.py", "stage2/run.py", "cache/ch4unet/ch4_unet.py", "cache/ch4unet/README.md", "cache/ch4unet/model.pth")}


def notes(n):
    return hashlib.sha256(NOTES.read_bytes()[:n]).hexdigest()


def seal():
    assert not SEAL.exists() and not list(run.TABLES.glob("d_*"))
    n = NOTES.stat().st_size; SEAL.write_text(json.dumps(dict(sealed=time.strftime("%Y-%m-%dT%H:%M:%S%z"), scores_of_this_network_at_that_moment=0, notes=dict(file="DEVIATIONS.md", first_bytes=n, sha256=notes(n)), sha256=digest()), indent=1)); print(SEAL.read_text())


def check():
    s = json.loads(SEAL.read_text()); assert s["sha256"] == digest() and notes(s["notes"]["first_bytes"]) == s["notes"]["sha256"], "changed after the seal of 2D"


def score(dry=False):
    if not dry: check()
    net, rows, t0 = network(weights=not dry), [], time.time(); cpu = network("cpu", weights=not dry); make = finite.guarded(images); net_, pre = finite.guarded(net), finite.guarded(channels)
    with finite.pool(run.HELPERS) as pool:
        for n, (i, p, r, z, t, rim, P, w, T) in enumerate(manipulation.scenes()):
            if dry and n == 2: break
            I, cut = make(p, r, t, P, T); assert all((v[:4] == t[:4]).all() for v in I.values()); pre(t)
            M = net_(np.stack(list(I.values()))); assert M.shape == (6, 200, 200)
            if n < 3: print("largest difference to the CPU", float(np.abs(M - cpu(np.stack(list(I.values())))).max()), flush=True)
            rows += [dict(code=p.code, group=p.group, model=NAME, condition=c, score=s, inside=share, mass_cut=cut if c == STRONG else 0.) for c, (s, share) in zip(I, pool.map(run.wc.job, [(m, rim) for m in M]))]
            if n % 50 == 0: print(n, "scenes", round(time.time() - t0), "s", flush=True)
    if dry: print("dry run:", len(rows), "rows of a network with random weights; not saved"); return
    assert {x["code"] for x in rows} == set(pd.read_csv(run.LISTS / "grid.csv").code); run.save(rows, "d_scores", 373 * 6)


def analyse():
    check(); d = pd.read_csv(run.TABLES / "d_scores.csv"); finite.finite(d); assert len(d) == 373 * 6
    d = d.assign(alert=d.score > .5, localized=(d.score > .5) & (d.inside >= .5)); rows, diff = [], []
    for m in ("localized", "alert"):
        p = d.pivot(index=["code", "group"], columns="condition", values=m).astype(float); W = decide.weights(p.index.get_level_values("group"))
        get = lambda x: {k: v for k, v in decide.row(decide.mean(W, x)).items() if k in ("estimate", "low", "high")}
        rows += [dict(measure=m, condition=c, images=len(p), count=int(p[c].sum())) | get(p[c]) | dict(median_score=float(d[d.condition == c].score.median())) for c in [*FIVE, STRONG]]
        diff += [dict(measure=m, difference=f"{a} - {b}") | get(p[a] - p[b]) for a, b in ((STRONG, "nothing"), ("incompatible", "compatible"), ("incompatible", "nothing"), ("compatible", "nothing"), ("10 m injection", "sensor-consistent"), ("10 m injection", "nothing"))]
    a, b = pd.DataFrame(rows), pd.DataFrame(diff); a.round(6).to_csv(run.TABLES / "d_shares.csv", index=False); b.round(6).to_csv(run.TABLES / "d_differences.csv", index=False)
    print(a.round(4).to_string(index=False)); print(b.round(4).to_string(index=False)); q = b.estimate[0]; print(f"sanity check: {100 * q:.1f} points, limit 10:", "the experiment is NOT informative" if q <= .10 else "passed"); print("largest share of the 20 t/h plume cut at the edge of the table", d.mass_cut.max())


if __name__ == "__main__":
    run.start("2d"); dict(dry=lambda: score(True), seal=seal, score=score, analyse=analyse)[sys.argv[1]]()
