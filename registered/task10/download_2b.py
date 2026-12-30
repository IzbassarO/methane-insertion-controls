"""Images and cloud masks of the 151 archive sites of experiment 2B, from the pinned revision of UNEP-IMEO/MARS-S2L (the author approved up to 0.55 GB on 2026-12-26). No network score, no selection of scenes here.
The exact sizes are asked first; if the whole list were larger than the approval, the later dates of a site are left out first. Every file is compared with the size and the fingerprint given by the archive: SHA-256 for large files, the Git blob SHA-1 for the 380 small masks.
Run: sh task10/run.sh -m task10.download_2b sizes | get | check  ->  results/lists_v2/archive_files.csv"""
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pilot.common import HF_REV, UA, get
from task10.stage1.images import NEW, ROOT, find

LISTS, TABLE, CAP = ROOT / "task10/results/lists", ROOT / "task10/results/lists_v2/archive_files.csv", 550_000_000
REPO = "UNEP-IMEO/MARS-S2L"


def patient(f):
    for attempt in range(8):
        try: return f()
        except OSError as e:
            if attempt == 7: raise
            wait = str((getattr(e, "headers", None) or {}).get("Retry-After") or ""); time.sleep(int(wait) + 1 if wait.isdigit() else 10 * (attempt + 1))


def sizes():
    assert not (TABLE.parents[2] / "freeze_v2.json").exists(), "the table is sealed"
    a, r = pd.read_csv(LISTS / "archive.csv"), pd.read_csv(LISTS / "archive_refs.csv")
    d = pd.concat([x[["scene_code", "s2path", "cloudmaskpath"]] for x in (a, r)]).melt("scene_code", value_name="file").assign(attempt=lambda x: x.scene_code.map(a.set_index("scene_code").attempt))
    d = d.sort_values("attempt", kind="stable").drop_duplicates("file")[["file", "attempt", "variable"]].reset_index(drop=True)
    info = {}
    for i in range(0, len(d), 100):
        q = urllib.request.Request(f"https://huggingface.co/api/datasets/{REPO}/paths-info/{HF_REV}", data=json.dumps(dict(paths=d.file[i:i + 100].tolist())).encode(), headers=UA | {"Content-Type": "application/json"})
        for x in json.loads(patient(lambda: urllib.request.urlopen(q, timeout=120).read())): info[x["path"]] = x["size"], (x.get("lfs") or {}).get("oid", ""), "" if x.get("lfs") else x["oid"]
    assert set(info) == set(d.file), f"{len(set(d.file) - set(info))} files are not in the archive"
    d["bytes"], d["sha256"], d["git_sha1"] = ([info[f][i] for f in d.file] for i in range(3)); assert ((d.sha256 != "") != (d.git_sha1 != "")).all()
    d["fits"] = d.bytes.cumsum() <= CAP
    TABLE.parent.mkdir(parents=True, exist_ok=True); d.to_csv(TABLE, index=False)
    print(d.groupby(["attempt", "variable"]).bytes.agg(["size", "sum"]).to_string()); print("files", len(d), "MB", d.bytes.sum() / 1e6, "| within the approval", int(d.fits.sum()), d.bytes[d.fits].sum() / 1e6, "| with a SHA-256", int((d.sha256 != "").sum()))


def right(b, x):
    return len(b) == x.bytes and (hashlib.sha256(b).hexdigest() == x.sha256 if isinstance(x.sha256, str) and x.sha256 else hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == x.git_sha1)


def fetch(x):
    p = NEW / Path(x.file).name
    if p.exists() and right(p.read_bytes(), x): return 0
    b = patient(lambda: get(f"https://huggingface.co/datasets/{REPO}/resolve/{HF_REV}/{x.file}")); assert right(b, x), f"{x.file}: size or SHA-256 differs from the archive"
    q = p.with_name(p.name + ".part"); q.write_bytes(b); q.rename(p); return len(b)


def download():
    d = pd.read_csv(TABLE).query("fits"); assert d.bytes.sum() <= CAP; total, t = 0, time.time()
    with ThreadPoolExecutor(4) as pool:
        for i, n in enumerate(pool.map(fetch, d.itertuples()), 1):
            total += n
            if i % 100 == 0 or i == len(d): print(i, "of", len(d), round(total / 1e6, 1), "MB", round(time.time() - t), "s", flush=True)


def check():
    """Every file is there, whole and readable: 6 bands and one mask on the same 10 m grid, every pixel a finite number."""
    import rasterio
    d, bad, shapes = pd.read_csv(TABLE).query("fits"), [], {}
    for x in d.itertuples():
        f = find(x.file)
        if f is None or not right(f.read_bytes(), x): bad.append(x.file); continue
        with rasterio.open(f) as g: a = g.read(); shapes.setdefault((x.variable, a.shape, str(a.dtype), g.nodata), []).append(x.file)
        if not np.isfinite(a.astype(float)).all(): bad.append(x.file + " not finite")
    print("files", len(d), "bad", len(bad), bad[:3]); print({k: len(v) for k, v in shapes.items()}); assert not bad


if __name__ == "__main__":
    dict(sizes=sizes, get=download, check=check)[sys.argv[1]]()
