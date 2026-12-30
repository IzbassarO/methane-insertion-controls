"""Files of the two drawn lists that are not on disk, from the pinned revision of UNEP-IMEO/MARS-S2L (approved by the author on 2026-12-26: 298 images and 300 maps, about 360 MB).
Run: sh task10/run.sh task10/stage1/download.py"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from images import NEW, OUT, find
from pilot.common import HF, HF_REV, get

CAP, total = 400e6, 0


def fetch(remote):
    global total
    assert total < CAP, "more than the approved volume"
    for attempt in range(8):
        try:
            b = get(f"{HF}/MARS-S2L/resolve/{HF_REV}/{remote}")
            break
        except OSError as e:
            if attempt == 7:
                raise
            wait = str((getattr(e, "headers", None) or {}).get("Retry-After") or "")
            time.sleep(int(wait) + 1 if wait.isdigit() else 10 * (attempt + 1))
    total += len(b)
    p = NEW / Path(remote).name
    q = p.with_name(p.name + ".part"); q.write_bytes(b); q.rename(p)


NEW.mkdir(parents=True, exist_ok=True)
todo = [x for f, c in (("train_images_300", "s2path"), ("train_maps_300", "ch4path")) for x in pd.read_csv(OUT / f"{f}.csv")[c] if find(x) is None]
t = time.time()
with ThreadPoolExecutor(4) as ex:
    for i, _ in enumerate(ex.map(fetch, todo), 1):
        if i % 100 == 0 or i == len(todo): print(i, "of", len(todo), round(total / 1e6), "MB", round(time.time() - t), "s", flush=True)
