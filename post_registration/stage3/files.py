"""Stage 3: Sentinel-2 images, cloud masks and methane maps, from the pinned revision of UNEP-IMEO/MARS-S2L (the author approved up to 15 GB on 2026-12-26). No network score here.
Lists: train.csv, val.csv and test.csv of version 1. Maps: every plume of a training image that the developers' loader may insert (3.5 to 70 t/h, not detached). The labels are drawn from the outlines in the table of the archive, so no label file is needed.
sizes   asks the archive for size and fingerprint of every file  ->  results/stage3/files.csv
get     downloads what is missing; the first call starts the clock of the time rule  ->  results/stage3/clock.json
check   every file: size, SHA-256 (or Git blob SHA-1 for small files), readable, finite, on the expected grid
Run: sh task10/run.sh -m task10.stage3.files sizes | get | check"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from marss2l.dataframe_image_plumes import read_csv_plumes
from pilot.common import HF_REV, UA
from task10.download_2b import REPO, fetch, patient, right
from task10.stage1.images import ROOT, find

HERE = ROOT / "task10"
OUT = HERE / "results/stage3"
TABLE, CLOCK, CAP = OUT / "files.csv", OUT / "clock.json", 15_000_000_000


def wanted():
    L = {k: pd.read_csv(HERE / f"results/lists/{k}.csv") for k in ("train", "val", "test")}
    rows = [dict(file=f, part=k, kind=c) for k, d in L.items() for c in ("s2path", "cloudmaskpath") for f in d[c]]
    p = read_csv_plumes(str(ROOT / "data/raw/marss2l/validated_images_plumes.csv"))  # the package works out which plumes are detached
    p = p[p.id_loc_image.isin(L["train"].id_loc_image) & (p.ch4_fluxrate > 3500) & (p.ch4_fluxrate < 70000) & ~p.is_detached]
    maps = p.id_loc_image.map(L["train"].set_index("id_loc_image").ch4path); assert maps.notna().all(), "a plume without a methane map"
    d = pd.DataFrame(rows + [dict(file=f, part="train", kind="ch4path") for f in maps]).drop_duplicates("file").reset_index(drop=True)
    print("plumes that may be inserted", len(p)); return d


def sizes():
    d, info = wanted(), {}

    def ask(i):
        q = urllib.request.Request(f"https://huggingface.co/api/datasets/{REPO}/paths-info/{HF_REV}", data=json.dumps(dict(paths=d.file[i:i + 100].tolist())).encode(), headers=UA | {"Content-Type": "application/json"})
        return json.loads(patient(lambda: urllib.request.urlopen(q, timeout=120).read()))
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(ask, range(0, len(d), 100)):
            for x in got: info[x["path"]] = x["size"], (x.get("lfs") or {}).get("oid", ""), "" if x.get("lfs") else x["oid"]
    assert set(info) == set(d.file), f"{len(set(d.file) - set(info))} files are not in the archive"
    d["bytes"], d["sha256"], d["git_sha1"] = ([info[f][i] for f in d.file] for i in range(3)); assert ((d.sha256 != "") != (d.git_sha1 != "")).all()
    d.to_csv(TABLE, index=False); here = d.file.map(lambda f: find(f) is not None)
    print(d.groupby(["part", "kind"]).bytes.agg(["size", "sum"]).to_string())
    print("files", len(d), "GB", d.bytes.sum() / 1e9, "| still to download", int((~here).sum()), d.bytes[~here].sum() / 1e9, "GB | with a SHA-256", int((d.sha256 != "").sum()))


def get():
    d = pd.read_csv(TABLE); d = d[[find(f) is None for f in d.file]]; assert d.bytes.sum() <= CAP, "more than the author approved"
    if not CLOCK.exists(): CLOCK.write_text(json.dumps(dict(stage3_started=time.time(), local=time.strftime("%Y-%m-%dT%H:%M:%S%z"), meaning="start of the download; the time rule counts wall-clock hours from here"), indent=1))
    total, t = 0, time.time()
    with ThreadPoolExecutor(8) as pool:
        for i, n in enumerate(pool.map(fetch, d.itertuples()), 1):
            total += n
            if i % 1000 == 0 or i == len(d): print(i, "of", len(d), round(total / 1e9, 2), "GB", round(time.time() - t), "s", flush=True)


def look(x):
    import numpy as np
    import rasterio
    f = find(x.file)
    if f is None or not right(f.read_bytes(), x): return x.kind, "missing or different", x.file
    with rasterio.open(f) as g: a = g.read(); s = a.shape, str(a.dtype)
    return x.kind, str(s) + ("" if np.isfinite(a.astype(float)).all() else " NOT FINITE"), x.file


def check():
    d = pd.read_csv(TABLE)
    with ThreadPoolExecutor(6) as pool: r = pd.DataFrame(list(pool.map(look, d.itertuples())), columns=["kind", "state", "file"])
    print(r.groupby(["kind", "state"]).file.agg(["size", "first"]).to_string())
    r[r.state.str.contains("missing|FINITE")].to_csv(OUT / "files_problems.csv", index=False)


if __name__ == "__main__":
    dict(sizes=sizes, get=get, check=check)[sys.argv[1]]()
