"""Frozen constants of Task 3A (see PROTOCOL.md) and small helpers. No network access is possible from here."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from georeader.geotensor import GeoTensor
from scipy.ndimage import label

import pilot.common as pc
import pilot.scenes as ps


def _offline(*a, **k):
    raise RuntimeError("Task 3A is offline: a file is missing from the local cache")


pc.get = ps.get = _offline  # hf_file() falls back to get(); a missing chip must stop the run, not download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "task3a"
RES = OUT / "results"
FIG = OUT / "figures"
CACHE = ROOT / ".cache/task3a"
CHIPS = ROOT / "data/raw/marss2l/chips"

SEED = 251227
N_BOOT = 20_000
DOSES = [0, 1000, 1500, 2000, 5000]  # kg/h
PRIMARY = 1500
WIND = 4.0  # m/s, given to the plume and to the network at every dose, zero included
N_REF, K = 10, 5
THRESHOLD, MIN_PIX = .5, 100
COVER = .10  # share of the plume mask that one connected detection must cover
COVERS = [.05, .10, .20]
MASK_PPB = 50.0
DELTA, EPS = .05, .02  # non-inferiority margin and tolerated growth of zero-dose alerts
MIN_WIND = 1.0  # below this the logged direction is treated as undefined
SHIFT_PX = 60  # distance of the displaced control mask
METHODS = ["best1", "mean5", "median5", "vote5", "weighted5", "mapmean5"]


def read(path, mask=False):
    with rasterio.open(CHIPS / Path(path).name) as f:
        return GeoTensor(f.read(1) == 0 if mask else f.read(), f.transform, f.crs, fill_value_default=False if mask else 0)


def components(prob, thr=THRESHOLD, n=MIN_PIX):
    """Labels of 8-connected regions above `thr` that have at least n pixels: (label image, kept labels)."""
    lab, _ = label(prob > thr, structure=np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    keep = np.flatnonzero(size >= n)
    return lab, keep[keep > 0]


def coverage(prob, masks):
    """For each mask: the largest share of it that ONE kept component covers. Also whether any component is kept."""
    lab, keep = components(prob)
    if not len(keep):
        return np.zeros(len(masks)), False
    return np.array([np.bincount(lab[m], minlength=lab.max() + 1)[keep].max() / max(m.sum(), 1) for m in masks]), True


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def primary_scenes():
    d = pd.read_csv(RES / "scenes.csv")
    return d[d.primary_set]
