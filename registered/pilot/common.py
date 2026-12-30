"""Paths, pinned sources and small helpers shared by the Task 2A pilot."""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
RES = ROOT / "results"
FIG = ROOT / "docs/figures"

SEED = 20261224
HF_REV = "c26b1d7e31a0c5241fa37c9140802622c215eb32"  # MARS-S2L dataset, 2026-07-09
EMIT_REV = "4e6c50999eb430fa33abc9488b71cd1a0dcd7991"  # MARS-Hyperspectral-EMIT-v2025
HF = "https://huggingface.co/datasets/UNEP-IMEO"
GCS = "gcp-public-data-sentinel-2"
UA = {"User-Agent": "Mozilla/5.0 (research; generic client)"}
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]  # order of the MARS-S2L chips
CLOUD_MAX = 10.0  # eo:cloud_cover, per cent, threshold of the Task 1B frame


def get(url, timeout=180):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as f:
        return f.read()


def hf_file(repo, rev, path, dest):
    """Download one file of a pinned Hugging Face dataset revision, once."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(get(f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"))
        tmp.rename(dest)
    return dest


def s2l_index():
    """All rows of the MARS-S2L index (93,538 images) with a `day` column."""
    p = hf_file("MARS-S2L", HF_REV, "validated_images_all.csv", RAW / "marss2l/validated_images_all.csv")
    d = pd.read_csv(p, low_memory=False)
    d["day"] = d.tile_date.str[:10]
    d["s2"] = d.satellite.str.startswith("S2")
    return d


def emit_index():
    out = []
    for s in ("train", "val", "test"):
        f = f"{s}_t_v2025A.csv"
        p = hf_file("MARS-Hyperspectral-EMIT-v2025", EMIT_REV, "csvs/" + f, RAW / "emit_v2025" / f)
        out.append(pd.read_csv(p).assign(emit_split=s))
    return pd.concat(out, ignore_index=True)


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
