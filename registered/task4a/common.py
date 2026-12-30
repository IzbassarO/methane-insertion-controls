"""Constants of Task 4A (see PROTOCOL.md) and small helpers."""
import hashlib
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from georeader.geotensor import GeoTensor

from pilot.common import HF, HF_REV, get
from task4a.peaks import MIN_PIX, peak  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "task4a"
RES, FIG, CACHE = OUT / "results", OUT / "figures", OUT / "cache"
OLD_CHIPS = ROOT / "data/raw/marss2l/chips"  # read only
NEW_CHIPS = CACHE / "chips"

SEED = 251228
N_BOOT = 20_000
DOSES = [0, 1000, 1500, 2000, 3000, 5000]  # kg/h
WEAK = [1000, 1500, 2000, 3000]  # at 20 m the network finds half of the plumes near 2-3 t/h
PRIMARY = 1500
WINDS = [2.0, 4.0, 8.0]
WIND = 4.0
N_REF, K = 10, 5
SITE_KM, CHIP_KM = 3.0, 2.83  # distance to every earlier site; distance at which two 2 km chips cannot overlap
MASK_PPB = 50.0  # of the 1.5 t/h plume at 4 m/s; one mask for every dose and wind
MAX_OFFSET = 40  # pixels from the chip centre to the source
MAX_RMS = 1.0  # counts; larger residual means that the 20 m grid could not be recovered


_gate = threading.Semaphore(4)  # polite: at most four downloads at once


def chip_path(name):
    name = Path(name).name
    return OLD_CHIPS / name if (OLD_CHIPS / name).exists() else NEW_CHIPS / name


def fetch(remote):
    """One chip of the pinned dataset revision, downloaded once into task4a/cache. Waits as long as the server asks after a 429."""
    p = chip_path(remote)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(8):
            try:
                with _gate:
                    b = get(f"{HF}/MARS-S2L/resolve/{HF_REV}/{remote}")
                break
            except OSError as e:
                if attempt == 7:
                    raise
                wait = str((getattr(e, "headers", None) or {}).get("Retry-After") or "")
                time.sleep(int(wait) + 1 if wait.isdigit() else 20 * (attempt + 1))
        tmp = p.with_suffix(".part")
        tmp.write_bytes(b)
        tmp.rename(p)
    return p


def read(remote, mask=False):
    with rasterio.open(chip_path(remote)) as f:
        return GeoTensor(f.read(1) == 0 if mask else f.read(), f.transform, f.crs, fill_value_default=False if mask else 0)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def table(name):
    return pd.read_csv(RES / f"{name}.csv")
