"""Network runs of Task 7A. The list of runs is fixed by `design()`; decisions are made in analysis.py.

Run: sh task7a/run.sh -m task7a.experiment design | reproduce | score [helpers]
reproduce runs only scenes and images whose scores are already published in Task 5A (a check of the pipeline, nothing new is learned).
"""
import json
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from task4a.peaks import singles, where
from task7a import forward as fw

HERE = Path(__file__).resolve().parent
ROOT, RES, CACHE = HERE.parent, HERE / "results", HERE / "cache"
SEED = 270103
PRIMARY = 1500
MASK_COLUMN = 50e-9 * 3.567e5  # mol/m2, the 50 ppb of Tasks 3A-5A over a standard column
PHASES = [(a, b) for a in (2.5, 7.5, 12.5, 17.5) for b in (2.5, 7.5, 12.5, 17.5)]  # metres inside a 20 m pixel
CORNERS = [(0., 0.), (10., 0.), (0., 10.), (10., 10.)]  # corner, two edges, centre
FIVE = ["L01", "L03", "L05", "L07", "L09"]


def design():
    """run table: one row = one image = five network runs. No random choice is made later."""
    s, f, rng = pd.read_csv(RES / "scenes.csv"), pd.read_csv(RES / "fields.csv"), np.random.default_rng(SEED)
    by = {c: g.field.to_numpy() for c, g in f.groupby("cluster")}
    L = [c for c in by if c.startswith("L")]
    deck = lambda items, n: np.concatenate([rng.permutation(items) for _ in range(n // len(items) + 1)])[:n]  # balanced use
    field = {c: deck(by[c], len(s)) for c in by}
    phase = {c: deck(np.arange(16), len(s)) for c in by}
    rows = []

    def add(family, i, c, q, variants, offset=None, **k):
        o = PHASES[phase[c][i]] if offset is None else offset
        rows.extend(dict(code=s.code[i], family=family, cluster=c, field=int(field[c][i]), kgh=q, variant=v, off_row=o[0], off_col=o[1], where="low", width=1.0, extra_box=0.0) | k for v in variants)
    W = sorted(c for c in by if c.startswith("W"))
    M = sorted(set(by) - set(L) - set(W) - {"G"})
    for i in range(len(s)):
        for c in L:
            add("main", i, c, PRIMARY, fw.VARIANTS)
            add("zero", i, c, 0, ["A10"])
        for c in FIVE:
            for q in (1000, 2000, 3000, 5000):
                add("dose", i, c, q, ["A10", "C20psf"])
            for k in (.8, 1.2):
                add(f"absorption x {k}", i, c, PRIMARY * k, ["A10", "C20psf"])  # extra optical depth = cross-section x column, so a factor on either is the same
            add("absorption whole column", i, c, PRIMARY, ["A10", "C20psf"], where="column")
            add("response x 0.85", i, c, PRIMARY, ["C20psf"], width=.85)
            add("response x 1.15", i, c, PRIMARY, ["C20psf"], width=1.15)
            add("response + 20 m box (double blur)", i, c, PRIMARY, ["C20psf"], extra_box=20.0)
        for c in ("L03", "L07"):
            for o in CORNERS:
                add("phase", i, c, PRIMARY, ["A10", "C20psf"], offset=o)
        for c in M:
            add("microhh", i, c, PRIMARY, fw.VARIANTS)
        for c in [W[(i + j) % len(W)] for j in (0, 4, 8)]:
            add("wrf", i, c, PRIMARY, ["A10", "C20psf"])
        add("gauss", i, "G", PRIMARY, fw.VARIANTS)
    d = pd.DataFrame(rows)
    d.insert(0, "run", np.arange(len(d)))
    d.to_csv(RES / "design.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    print(d.groupby(["family", "variant"]).size().unstack(fill_value=0), "\nimages", len(d), "network runs", 5 * len(d))


# ---------------------------------------------------------------- helper processes: images and maps, no network
_F = _T = None


def column(field, p, offset, target):
    """(fine field at 1 kg/h, unit wind of the plume) for one scene."""
    global _F, _T
    if _F is None:
        _F, _T = np.load(CACHE / "fields.npz"), pd.read_csv(RES / "fields.csv").set_index("field")
    t = _T.loc[field]
    # `turn` is the angle of the plume inside its own frame (degrees, towards row 0): the frame is turned back by it
    a = np.arctan2(p.v, p.u) - np.radians(t.turn)
    at = fw.source_position(target, (int(p.src_row), int(p.src_col)), offset)
    return fw.place(_F[str(field)].astype(float), t.cell, (t.row, t.col), (np.cos(a), np.sin(a)), at), float(t.wind)


def plume_mask(col1500, common):
    """Pixels of the plume: 20 m running mean of the column at 1.5 t/h above the limit, clear on all dates. The same for all variants and rates."""
    x = fw._mean(col1500, (np.arange(fw.SIZE),) * 2, 2)
    y = (x + np.roll(x, 1, 0) + np.roll(x, 1, 1) + np.roll(x, (1, 1), (0, 1))) / 4
    y = np.maximum.reduce([y, np.roll(y, -1, 0), np.roll(y, -1, 1), np.roll(y, (-1, -1), (0, 1))])
    full = y >= MASK_COLUMN
    return full & common, full


def make(job):
    """Images of one scene: list of (run, image or None, wind vector, mask with rim, reason)."""
    p, rows = job
    with np.load(ROOT / p.file) as z:
        t, common = z["target"], z["common"]
    out, memo = [], {}
    for r in rows:
        key = r.field, r.off_row, r.off_col
        if key not in memo:
            c, w = column(r.field, p, (r.off_row, r.off_col), t)
            m, full = plume_mask(c * PRIMARY, common)
            why = "" if m.sum() >= max(100, .5 * full.sum()) else "less than half of the plume or fewer than 100 pixels are clear"
            memo = {key: (c, w, binary_dilation(m, np.ones((5, 5))), why)}
        c, w, m, why = memo[key]
        image = None if why else fw.insert(t, c * r.kgh, p, r.variant, r.where, r.width, r.extra_box)
        out.append((r.run, image, np.array([p.u, p.v]) * w, np.packbits(m), why))
    return out


def measure(maps, mask, best):
    """Five single scores; share of the strongest region inside the mask for the mean map of the five and for the map of the best reference."""
    M = np.unpackbits(mask).reshape(1, 200, 200).astype(bool)
    one = singles(maps, M)
    return [*one[:, 0], where(maps.mean(0), M, 1e-5)[1], one[best, 1]]


def network():
    from task4a import infer
    infer.start([])
    return infer.probabilities


def reproduce(n=8):
    """Old images of Task 5A through this pipeline must give the stored scores."""
    from task4a.plume import gaussian_fine, insert as old_insert
    from task5a.insertion import variant as old_variant
    prob, s = network(), pd.read_csv(RES / "scenes.csv").query("pool == 's5'").head(n)
    worst = 0
    for p in s.itertuples():
        z, old = np.load(ROOT / p.file), np.load(ROOT / f"task5a/cache/scores_new/{p.code}.npz")
        src, uv = tuple(int(v) for v in z["src"]), z["uv"] * 4.
        for tag, im in (("main|4|0", z["target"]), ("main|4|1500", old_insert(z["target"], gaussian_fine(1500, *uv, src), p)), ("10old|4|1500", old_variant(z["target"], 1500, uv, src, p, "10old"))):
            bg = z["refs"][[int(k) for k in p.refs.split()]]
            m = measure(prob(im, bg, z["cloudmask"], uv), np.packbits(binary_dilation(z["masks"][0], np.ones((5, 5)))), 0)
            worst = max(worst, np.abs(np.array(m[:5]) - old[tag][:5, 0]).max(), abs(m[5] - old[tag][30, 4]))
        assert np.allclose(old["difference"], [float(v) for v in p.differences.split()], atol=1e-6)
    print("largest difference to the stored scores of Task 5A:", worst)
    return worst


def score(helpers=7):
    from task7a.freeze import check
    check()
    d, s = pd.read_csv(RES / "design.csv.gz"), pd.read_csv(RES / "scenes.csv").set_index("code", drop=False)
    folder = CACHE / "scores"
    folder.mkdir(exist_ok=True)
    todo = [c for c in s.code if not (folder / f"{c}.npz").exists()]
    prob, t0, failed, waiting, images = network(), time.time(), [], deque(), 0
    by = {c: [SimpleNamespace(**r) for r in g.to_dict("records")] for c, g in d.groupby("code")}

    def save():
        code, got, why = waiting.popleft()
        try:
            runs = sorted(got)
            v = np.array([got[r].get() for r in runs]).reshape(len(runs), 7)
            assert np.isfinite(v).all()
            tmp = folder / f"{code}.part.npz"
            np.savez_compressed(tmp, run=np.array(runs, int), values=v, skipped=np.array(sorted(why), int))
            tmp.rename(folder / f"{code}.npz")
        except Exception as e:  # under its own name, not that of the scene now on the network
            failed.append(dict(code=code, error=repr(e)[:300]))
    with get_context("spawn").Pool(helpers) as pool:
        ahead = deque()
        feed = iter(todo)

        def push():
            c = next(feed, None)
            if c is not None:
                rows = sorted(by[c], key=lambda r: (r.field, r.off_row, r.off_col))
                cut = [i for i in range(len(rows) + 1) if i in (0, len(rows)) or (rows[i].field, rows[i].off_row, rows[i].off_col) != (rows[i - 1].field, rows[i - 1].off_row, rows[i - 1].off_col)]
                p = SimpleNamespace(**s.loc[c].to_dict())
                ahead.append((c, p, [pool.apply_async(make, ((p, rows[a:b]),)) for a, b in zip(cut, cut[1:])]))
        for _ in range(3):
            push()
        while ahead:
            c, p, parts = ahead.popleft()
            push()
            try:
                with np.load(ROOT / p.file) as z:
                    bg, cloud = z["refs"][[int(k) for k in p.refs.split()]], z["cloudmask"]
                best, got, why = int(np.argmin([float(x) for x in p.differences.split()])), {}, []
                for part in parts:
                    for run, im, wind, mask, reason in part.get():
                        if reason:
                            why.append(run)
                            continue
                        got[run] = pool.apply_async(measure, (prob(im, bg, cloud, wind), mask, best))
                        images += 1
                waiting.append((c, got, why))
                while len(waiting) > (2 if ahead else 0):
                    save()
            except Exception as e:  # recorded, never silently dropped
                failed.append(dict(code=c, error=repr(e)[:300]))
            n = len(todo) - len(ahead)
            if n % 5 == 0 or not ahead:
                print(n, "of", len(todo), "scenes", images, "images", len(failed), "failed", round(time.time() - t0), "s", flush=True)
        while waiting:
            save()
    out, stamp = RES / "failed.csv", time.strftime("%Y-%m-%dT%H:%M:%S%z")  # appended: a restart keeps the history
    pd.DataFrame([dict(run_finished=stamp) | r for r in failed], columns=["run_finished", "code", "error"]).to_csv(out, mode="a", header=not out.exists(), index=False)
    from task7a.freeze import digest_scores
    with open(RES / "run_log.jsonl", "a") as h:
        h.write(json.dumps(dict(scenes=len(todo), images=images, failed=len(failed), seconds=round(time.time() - t0), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), scores_sha256=digest_scores())) + "\n")


if __name__ == "__main__":
    {"design": design, "reproduce": reproduce, "score": lambda: score(*map(int, sys.argv[2:]))}[sys.argv[1]]()
