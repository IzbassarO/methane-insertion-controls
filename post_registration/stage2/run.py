"""Stage 2 of PROTOCOL_v2.md: loads images, runs the networks and saves the scores of experiments 2A, 2B and 2C. Insertions, rules and intervals are in the sealed files; what the protocol leaves open is written in CHOICES.md.
prepare   no network: archive images of 2B by the rules of task4a/prepare.py, masks of 2B, images of 2C  ->  results/stage2/b_archive.csv, b_scenes.csv, c_images.csv
seal      once, before the first score: SHA-256 of these programs and tables  ->  freeze_stage2.json
a_check   the five conditions that Task 9A scored; at least 99 % of its decisions must come back in every network and condition, otherwise stop
a, b      the other conditions of 2A; the five conditions of 2B
c_check   the 80 real releases that Task 4A scored, through the program of 2C; c: 2C
Run: sh task10/run.sh -m task10.stage2.run <name> [dry]     dry: made-up maps in place of the networks, three scenes, output in cache/stage2/dry"""
import json
import sys
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from marss2l.mars_sentinel2.mixing_ratio_methane import difference_bands
from marss2l.mars_sentinel2.utils import align_images
from task4a import analysis as an, common as tc, prepare as pr, releases as rl
from task4a.peaks import means, singles
from task5a.real import wind_vector
from task7a import experiment as ex, forward as fw
from task9a.scripts import weights_control as wc
from task10 import finite, freeze_v2
from task10.pair import amplify
from task10.stage1 import manipulation
from task10.stage1.images import find
from task10.variants import apply, plumes, textures

HERE, DRY = freeze_v2.HERE, "dry" in sys.argv
LISTS, TABLES, WORK, SEAL = HERE / "results/lists", HERE / "results/stage2", HERE / "cache/stage2", HERE / "freeze_stage2.json"
OUT = WORK / "dry" if DRY else TABLES
SEALED = ["stage2/run.py", "stage2/analyse.py", "stage2/CHOICES.md", "stage2/__init__.py", "PROTOCOL_v2.md", "freeze_v2.json", "REGISTRATION.md", *(f"results/stage2/{t}.csv" for t in ("b_archive", "b_scenes", "c_images"))]
SAME = {"nothing": "unchanged", "compatible": "compatible noise", "incompatible": "incompatible noise", "sensor-consistent": "sensor-consistent", "10 m injection": "10 m injection"}  # names here and in Task 9A
NEW = ["shifted", "outside both", "shifted, amplified", "compatible, amplified", "sensor-consistent, shifted nodes"]
WAYS = {"10 m injection": "A10", "10 m response": "D10psf", "sensor-consistent": "C20psf"}
SEED_2B, HELPERS = 20261230, 5
small = lambda m, full: m.sum() < max(100, .5 * full.sum())


# ---------------------------------------------------------------- seal
def digest():
    import hashlib
    many = hashlib.sha256("".join(f.name + tc.sha(f) for f in sorted((WORK / "inputs").glob("*.npz"))).encode()).hexdigest()
    return {f: tc.sha(HERE / f) for f in SEALED} | {"prepared images of 2B": many}


def seal():
    assert not SEAL.exists() and {f.name for f in TABLES.iterdir()} == {"b_archive.csv", "b_scenes.csv", "c_images.csv"}, "already sealed, or a score exists"
    SEAL.write_text(json.dumps(dict(sealed=time.strftime("%Y-%m-%dT%H:%M:%S%z"), new_scores_at_that_moment=0, registration="https://osf.io/xbmj2", sha256=digest()), indent=1)); print(SEAL.read_text())


def start(name):
    """The seal of version 2 first; it also switches on the stop at values that are not finite. Nothing is downloaded."""
    freeze_v2.check()

    def no(*a, **k): raise RuntimeError("stage 2 downloads nothing")
    tc.get, tc.chip_path, pr.CACHE = no, find, WORK
    for d in (OUT, WORK / "inputs"): d.mkdir(parents=True, exist_ok=True)
    if name in ("prepare", "seal"): assert not DRY and not SEAL.exists(), "sealed already, or dry"
    elif not DRY:
        old, new = json.loads(SEAL.read_text())["sha256"], digest(); bad = [k for k in old | new if old.get(k) != new.get(k)]
        if bad: raise SystemExit(f"changed after the seal of stage 2: {bad}")


def save(rows, name, expected, empty=()):
    d = pd.DataFrame(rows); assert DRY or len(d) == expected, (name, len(d), expected)
    finite.finite(d, name, empty=empty); f = OUT / f"{name}.csv"; assert DRY or not f.exists(), f"{f} exists"
    d.to_csv(f, index=False); print(name, len(d), "rows", flush=True)


# ---------------------------------------------------------------- 2A and 2B
def made_up(k, images, bg, cloud, uv):
    out = np.random.default_rng(int(images[:, 5].sum()) % 2 ** 32).random((len(images), 200, 200)).astype(np.float32) * .3
    for q in out[::2]: q[90:115, 90:115] = .9
    return out


def rows_of(run, pool, head, X, image, bg, cloud, uv, rim):
    """X: {condition: change}. One row per network and condition: score, and share of the strongest region inside the mask with its rim."""
    im = np.stack([apply(image, x) for x in X.values()])
    return [head | dict(model=k, condition=c, score=s, inside=share) for k in wc.MODELS for c, (s, share) in zip(X, pool.map(wc.job, [(q, rim) for q in run(k, im, bg, cloud, uv)]))]


def score_a(names):
    g, run, rows, t0 = pd.read_csv(LISTS / "grid.csv").set_index("code"), made_up if DRY else wc.networks(), [], time.time()
    with finite.pool(HELPERS) as pool:
        for n, (i, p, r, z, t, rim, P, w, T) in enumerate(manipulation.scenes()):
            if DRY and n == 3: break
            q = g.loc[p.code]; assert (q.group, q.cluster, q.field, q.off_row, q.off_col) == (p.group, r.cluster, r.field, r.off_row, r.off_col), "the scene is not that of the list"
            X = P | T | amplify(T, t)[0]; bg = z["refs"][[int(k) for k in p.refs.split()]][int(np.argmin(finite.finite([float(v) for v in p.differences.split()])))]
            rows += rows_of(run, pool, dict(code=p.code, group=p.group, cluster=r.cluster), {c: X[c] for c in names}, t, bg, z["cloudmask"], np.array([p.u, p.v]) * w, rim)
            if n % 50 == 0: print(n, "scenes", round(time.time() - t0), "s", flush=True)
    assert DRY or {x["code"] for x in rows} == set(g.index)
    return rows


def a_check():
    save(score_a(list(SAME)), "a_scores_old", 373 * 5 * 4)
    d = pd.read_csv(OUT / "a_scores_old.csv").assign(image=lambda x: x.condition.map(SAME)).merge(pd.read_csv(tc.ROOT / "task9a/results/weights_control_scores.csv"), on=["code", "model", "image"], suffixes=("", "_9a"), validate="one_to_one")
    finite.finite(d, "2A check"); assert DRY or len(d) == 373 * 5 * 4
    for s in ("", "_9a"): d["alert" + s] = d["score" + s] > .5; d["localized" + s] = d["alert" + s] & (d["inside" + s] >= .5)
    d = d.assign(same_localized=d.localized == d.localized_9a, same_alert=d.alert == d.alert_9a, score_difference=(d.score - d.score_9a).abs())
    t = d.groupby(["model", "condition"], sort=False).agg(images=("code", "size"), same_localized=("same_localized", "mean"), same_alert=("same_alert", "mean"), largest_score_difference=("score_difference", "max")).reset_index()
    t["passed"] = (t.same_localized >= .99) & (t.same_alert >= .99); t.to_csv(OUT / "a_check.csv", index=False); print(t.round(5).to_string(index=False))
    if not t.passed.all() and not DRY: raise SystemExit("2A: the decisions of Task 9A did not come back. STOP and report.")
    print("2A: check", "passed" if t.passed.all() else "NOT passed")


def a():
    assert DRY or pd.read_csv(OUT / "a_check.csv").passed.all(), "the check of 2A did not pass"
    save(score_a(NEW), "a_scores_new", 373 * 5 * 4)


def field_image(code):
    """Image of an earlier day at a place near a cataloged plume, its five earlier references, wind direction by the rule of Task 5A, source at the catalog point."""
    s = pd.read_csv(tc.ROOT / "task5a/cache/real_scenes.csv").set_index("code").loc[code]
    with np.load(tc.ROOT / f"task5a/cache/real/{code}.npz") as z: t, refs, cloud, d = z["blank"], z["blank_refs"], z["blank_cloudmask"], z["blank_difference"]
    w = wind_vector(s); w = w / np.hypot(*w)
    p = SimpleNamespace(satellite=s.blank_satellite, sza=float(s.blank_sza), vza=float(s.blank_vza), u=float(w[0]), v=float(w[1]), src_row=int(np.floor(s.src_row + .5)), src_col=int(np.floor(s.src_col + .5)))
    return t, refs[int(np.argmin(finite.finite(d)))], cloud, (cloud == 0) & (t > 0).all(0) & (refs > 0).all((0, 1)), p


def archive_image(code):
    s = pd.read_csv(TABLES / "b_archive.csv").set_index("code").loc[code]
    with np.load(WORK / "inputs" / f"{code}.npz") as z: t, refs, cloud, common = z["target"], z["refs"], z["cloudmask"], z["common"]
    d = [float(x) for x in s.differences.split()]; assert len(d) == len(refs)
    return t, refs[int(np.argmin(d))], cloud, common, SimpleNamespace(satellite=s.satellite, sza=float(s.sza), vza=float(s.vza), u=float(s.u), v=float(s.v), src_row=int(s.src_row), src_col=int(s.src_col))


def image_2b(part, code):
    return field_image(code) if part == "field" else archive_image(code)


def prepare():
    a, refs = pd.read_csv(LISTS / "archive.csv"), dict(list(pd.read_csv(LISTS / "archive_refs.csv").groupby("scene_code"))); rows, done = [], set()
    with finite.threads(8) as threads:
        for p in a.itertuples():
            if p.id_location in done: continue
            info, alike = pr.prepare(p, refs[p.scene_code].sort_values("ref"), threads)
            rows.append(dict(code=p.scene_code, id_location=p.id_location, attempt=p.attempt, satellite=p.satellite, sza=p.sza, vza=p.vza) | {k: info[k] for k in ("u", "v", "wind_known", "src_row", "src_col", "common_share", "swir_rms", "excluded")} | dict(references=len(alike), differences=" ".join(repr(float(x)) for x in alike)))
            if not info["excluded"]: done.add(p.id_location)
    arch = pd.DataFrame(rows); arch.to_csv(TABLES / "b_archive.csv", index=False); print(len(arch), "archive images prepared,", len(done), "sites kept of", a.id_location.nunique()); print(arch.excluded.replace("", "kept").value_counts().to_string())
    use = len(done) >= 30; keep, rows = arch.set_index("code").excluded, []
    for part, d in (("field", pd.read_csv(LISTS / "field.csv")), ("archive", a.rename(columns=dict(scene_code="code")))):
        for r in d.itertuples():
            why = "" if part == "field" else "not needed: an earlier date of the site is used" if r.code not in keep else keep[r.code] or ("" if use else "fewer than 30 archive sites")
            if not why:
                t, _, _, common, p = image_2b(part, r.code); m, full = ex.plume_mask(ex.column(r.field, p, (r.off_row, r.off_col), t)[0] * 1500, common)
                why = "less than half of the plume mask or fewer than 100 pixels are clear" if small(m, full) else ""
            rows.append(dict(part=part, code=r.code, group=r.group, strictly_new=part == "archive" and bool(r.strictly_new), cluster=r.cluster, field=r.field, off_row=r.off_row, off_col=r.off_col, excluded=why))
    s = pd.DataFrame(rows); s.to_csv(TABLES / "b_scenes.csv", index=False); print(s.groupby(["part", s.excluded.replace("", "used")]).size().to_string())
    D, l = Dates(), pd.read_csv(LISTS / "releases.csv"); rows = []
    for (tag, host), g in l.groupby(["source", "host"], sort=False):
        r = D.row(tag, host); t, valid = D.t[tag][1](r); near = np.hypot(rl.YY - r.src_row, rl.XX - r.src_col) * 10 <= rl.NEAR_M
        rows.append(dict(source=tag, host=host, site=r.site, satellite=r.satellite, sza=r.sza, vza=r.vza, clear_at_the_stack=float(valid.values.squeeze()[near].mean()), rms=max(fw.recover(t.values[k])[0] for k in fw.BANDS.values()), earlier_dates=len(D.past(tag, r)), release_dates=g.release.nunique()))
    c = pd.DataFrame(rows); c.to_csv(TABLES / "c_images.csv", index=False); print(c.describe().loc[["count", "min", "max"]].round(4).to_string()); assert len(c) == 49 and (c.clear_at_the_stack > .9).all() and (c.earlier_dates == 10).all() and (c.rms < .35).all()


def b():
    """One random pattern for every row of field.csv and then of archive.csv, also for rows that are not used, so that a pattern belongs to a row."""
    s, rng, run, rows, n, t0 = pd.read_csv(TABLES / "b_scenes.csv", keep_default_na=False), np.random.default_rng(SEED_2B), made_up if DRY else wc.networks(), [], 0, time.time()
    with finite.pool(HELPERS) as pool:
        for r in s.itertuples():
            if r.excluded: rng.standard_normal((2, 200, 200)); continue
            t, bg, cloud, common, p = image_2b(r.part, r.code); P, w, c = plumes(t, r, p); m, full = ex.plume_mask(c * 1500, common); assert not small(m, full)
            rim = binary_dilation(m, np.ones((5, 5))); X = P | textures(t, rim, P["10 m injection"], rng)
            if DRY and n % 60: n += 1; continue
            rows += rows_of(run, pool, dict(part=r.part, code=r.code, group=r.group, strictly_new=r.strictly_new, cluster=r.cluster), {k: X[k] for k in SAME}, t, bg, cloud, np.array([p.u, p.v]) * w, rim); n += 1
            if n % 50 == 0: print(n, "images", round(time.time() - t0), "s", flush=True)
    save(rows, "b_scores", int((s.excluded == "").sum()) * 5 * 4)


# ---------------------------------------------------------------- 2C
class Dates:
    """Images of the release sites and their ten newest earlier dates without a release, by the rules of task4a/releases.py."""

    def __init__(self):
        from pilot.common import s2l_index
        i, a = s2l_index().drop_duplicates("s2path").set_index("s2path"), tc.table("release_dates").dropna(subset=["file"]).drop_duplicates("file").set_index("file")
        self.t = {}
        for tag, (e, load), at, key in (("2024-2025", rl.new_events(), a, "file"), ("2021-2022", rl.old_events(), i, "s2path")):
            self.t[tag] = e.assign(event=e.event.astype(str), date=pd.to_datetime(e.day), sza=e[key].map(at.sza), vza=e[key].map(at.vza)), load

    def row(self, tag, event):
        e = self.t[tag][0]; r = e[e.event == event]; assert len(r) == 1, event
        r = next(r.itertuples()); finite.finite((r.sza, r.vza, r.src_row, r.src_col), "angles and stack")
        return r

    def past(self, tag, r):
        e = self.t[tag][0]
        return e[(e.status == "blank") & (e.clear >= .95) & (e.site == r.site) & (e.date < r.date) & (e.date >= r.date - pd.Timedelta(days=rl.DAYS))].sort_values("date", ascending=False).head(tc.N_REF)

    def inputs(self, tag, event, threads):
        """Alignment and similarity with the image as it is, before any insertion."""
        r, load = self.row(tag, event), self.t[tag][1]; q = self.past(tag, r); assert len(q) == tc.N_REF
        t, valid = load(r); tf = t.astype(np.float32)

        def one(x):
            b, v = load(x); z = difference_bands(t, b, [0, 1, 2, 4], valid_mask_curr=valid, valid_mask_bg=v, corregister=True)
            return float(z.values[z.values != z.fill_value_default].mean()), align_images(tf, b.astype(np.float32), corregister=True).values.astype(np.float32)
        got = list(threads.map(one, q.itertuples()))
        near = np.hypot(rl.YY - r.src_row, rl.XX - r.src_col) * 10 <= rl.NEAR_M
        p = SimpleNamespace(satellite=r.satellite, sza=float(r.sza), vza=float(r.vza)); at = (r.src_row + .5) * 10, (r.src_col + .5) * 10  # row 0 is the centre of the first pixel, metres count from its edge
        return finite.finite((t.values, np.stack([g[1] for g in got]), (~valid.values.squeeze().astype(bool)).astype(np.uint8), np.array([g[0] for g in got]), near, p, at), event)


def limit():
    """Largest column of the absorption table, as task7a/forward.py calculates it."""
    return float((np.linspace(0, fw._table()["extra"][-1] ** .5, 4000) ** 2)[-1])


def stack_column(field, u, v, at):
    """Field of 1 kg/h on the fine grid, downwind along (u, v), source exactly at the stack."""
    F, T = np.load(ex.CACHE / "fields.npz"), pd.read_csv(ex.RES / "fields.csv").set_index("field"); t = T.loc[field]; a = np.arctan2(v, u) - np.radians(t.turn)
    return fw.place(F[str(field)].astype(float), t.cell, (t.row, t.col), (np.cos(a), np.sin(a)), at)


def shares(one, five, difference):
    """Best of each of the 252 fives by similarity, threshold 0.5; place: at least half of the strongest region of the mean map of the five within 500 m of the stack."""
    H, V = an.rule_scores(one[None, :, 0], difference[None], five[None, :, 0])["best1"][0] > .5, five[:, 1] >= an.INSIDE
    return dict(alarm=float(H.mean()), detection=float((H & V).mean()))


def made_up_10(t, refs, cloud, uv):
    return made_up("", np.repeat(t[None], len(refs), 0), None, None, None)


def score_c(name, jobs, expected):
    """jobs: {(source, image): [(row to save, change of the image or None, wind)]}; a change is (field, kg/h, u, v, way)."""
    prob, D, rows, wait, t0, n = made_up_10 if DRY else ex.network(), Dates(), [], deque(), time.time(), 0

    def take():
        head, one, five, d = wait.popleft(); rows.append(head | shares(one.get(), five.get(), d))
    with finite.pool(HELPERS) as pool, finite.threads(4) as threads:
        for (tag, event), todo in list(jobs.items())[:2 if DRY else None]:
            t, refs, cloud, d, near, p, at = D.inputs(tag, event, threads); memo = {}
            for head, change, uv in todo[:8 if DRY else None]:
                image, extra = t, {}
                if change is not None:
                    field, kgh, u, v, way = change
                    if (k := (field, u, v)) not in memo: memo = {k: stack_column(field, u, v, at)}
                    c = memo[k] * kgh; extra = dict(largest_column=float(c.max()), cells_cut=int((c > limit()).sum()), mass_cut=float(np.maximum(c - limit(), 0).sum() / c.sum())); image = fw.insert(t, np.minimum(c, limit()), p, way)
                P = prob(image, refs, cloud, uv); wait.append((head | extra, pool.apply_async(singles, (P, near[None])), pool.apply_async(means, (P, 5, near[None])), d)); n += 1
                while len(wait) > 3 * HELPERS: take()
                if n % 100 == 0: print(n, "images", round(time.time() - t0), "s", flush=True)
        while wait: take()
    save(rows, name, expected)


def c_check():
    l = pd.read_csv(LISTS / "releases.csv").drop_duplicates("release")
    score_c("c_real_again", {(r.source, r.release): [(dict(source=r.source, site=r.site, release=r.release, kgh=r.kgh), None, (r.u, r.v))] for r in l.itertuples()}, 80)
    e = pd.read_csv(tc.RES / "releases_events.csv", low_memory=False); e = e[e.skipped.isna() & (e.pool == "past") & (e.method == "best1") & (e.point == "published")][["event", "alarm", "detection"]]
    d = pd.read_csv(OUT / "c_real_again.csv").merge(e, left_on="release", right_on="event", suffixes=("", "_4a"), validate="one_to_one"); finite.finite(d, "2C check"); worst = max((d.alarm - d.alarm_4a).abs().max(), (d.detection - d.detection_4a).abs().max())
    ok = len(d) == 80 and worst <= .01; pd.DataFrame([dict(dates=len(d), largest_difference=worst, passed=ok)]).to_csv(OUT / "c_check.csv", index=False); print("2C: largest difference to the shares of Task 4A", worst, "in", len(d), "dates")
    if not DRY and not ok: raise SystemExit("2C: the shares of Task 4A did not come back. STOP and look for the cause.")


def c():
    assert DRY or pd.read_csv(OUT / "c_check.csv").passed.all(), "the check of 2C did not pass"
    l, jobs = pd.read_csv(LISTS / "releases.csv"), {}
    for r in l.itertuples():
        for way, v in WAYS.items():
            jobs.setdefault((r.source, r.host), []).append((dict(source=r.source, site=r.site, release=r.release, kgh=r.kgh, host=r.host, field=r.field, way=way), (r.field, r.kgh, r.u, r.v, v), (r.u, r.v)))
    score_c("c_scores", jobs, len(l) * 3)


if __name__ == "__main__":
    start(sys.argv[1]); t = time.time(); globals()[sys.argv[1]]()
    with open(OUT / "run_log.jsonl" if SEAL.exists() or DRY else WORK / "run_log.jsonl", "a") as h: h.write(json.dumps(dict(program=sys.argv[1], finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - t))) + "\n")
