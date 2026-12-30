"""Shared by the programs of stage 3 (section 8 of PROTOCOL_v2.md): lists, training examples, networks, scores of real images, seal. Insertions, sampling fixes and rules are in the sealed variants.py and decide.py; what the protocol leaves open is in CHOICES.md."""
import hashlib
import json
import sys
import time
from pathlib import Path

import loguru
import numpy as np
import pandas as pd
import torch

from marss2l import loaders
from marss2l.dataframe_image_plumes import process_images_and_plumes, read_csv_images, read_csv_plumes
from marss2l.models import UnetOriginal
from task10 import finite, freeze_v2
from task10.stage1.images import ROOT, find
from task10.variants import Training
from task4a.common import sha
from task4a.peaks import peak

loguru.logger.remove(); torch.set_num_threads(1)
DRY = "dry" in sys.argv  # few examples, made-up names, everything in cache/stage3/dry; no score is printed
HERE, RAW = ROOT / "task10", ROOT / "data/raw/marss2l"
TABLES, WORK, SEAL = HERE / "results/stage3", HERE / "cache/stage3", HERE / "freeze_stage3.json"
OUT = WORK / "dry" if DRY else TABLES
RUNS = OUT / "runs" if DRY else WORK / "runs"
START = ROOT / ".cache/task9a/weights/MARSS2Lnosim_20250605.ckpt"
HOW, SEEDS, RATES, RATE_SEED = ("N", "D10", "C20"), (101, 102, 103), (5e-5, 1.5e-4, 5e-4), 100
EPOCH, BATCH, MOST, WORKERS = 64 if DRY else 20_000, 16, 2 if DRY else 10, 3
KINDS = ("none", "real", "inserted", "blank")
DEVICE = torch.device("mps")
SEALED = ["PROTOCOL_v2.md", "freeze_v2.json", "REGISTRATION.md", "stage2/run.py", *(f"stage3/{f}" for f in ("__init__.py", "common.py", "files.py", "pairs.py", "train.py", "launch.py", "evaluate.py", "analyse.py", "CHOICES.md")), *(f"results/stage3/{f}" for f in ("files.csv", "clock.json", "pairs.csv", "pairs.json", "program_check.csv"))]
name_of = lambda how, seed: f"{how}_{seed}"
NINE = [(h, s) for s in SEEDS for h in HOW]  # order of the protocol: N, D10, C20 for one seed, then the next seed


def digest():
    many = hashlib.sha256("".join(f + sha(find(f)) for f in sorted(pd.read_csv(TABLES / "files.csv").file)).encode()).hexdigest()
    return {f: sha(HERE / f) for f in SEALED} | {"start weights": sha(START), "images, cloud masks and methane maps of stage 3": many}


def start(sealed=True):
    """Seal of version 2 (it also switches on the stop at values that are not finite), then the seal of stage 3."""
    freeze_v2.check()
    if sealed and not DRY:
        old, new = json.loads(SEAL.read_text())["sha256"], digest(); bad = [k for k in old | new if old.get(k) != new.get(k)]
        if bad: raise SystemExit(f"changed after the seal of stage 3: {bad}")
    OUT.mkdir(parents=True, exist_ok=True)


def note(file, **k):
    with open(OUT / file, "a") as h: h.write(json.dumps(k | dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))) + "\n")


def notes(file):
    return [json.loads(x) for x in (OUT / file).read_text().splitlines()] if (OUT / file).exists() else []


# ---------------------------------------------------------------- images
def _subset(what, column, ids, name):
    f = WORK / f"{what}_{name}.csv"; d = pd.read_csv(RAW / f"validated_images_{what}.csv", low_memory=False, dtype=str)
    d[d[column].isin(ids)].to_csv(f, index=False); return str(f)


def _images(name):
    ids = set(pd.read_csv(HERE / f"results/lists/{name}.csv").id_loc_image); I = read_csv_images(_subset("all", "id_loc_image", ids, name))
    assert set(I.id_loc_image) == ids, f"{name}: the package leaves out {len(ids) - len(I)} images of the list"
    for k in ("s2path", "cloudmaskpath"): I[k] = [str(find(x)) for x in I[k]]
    return I


class Examples(Training):
    """Training set of the protocol on train.csv. Example i of a seed is the same image, crop, turn, map, place and scale in N, D10 and C20 (variants.py)."""

    def __init__(self, how, seed):
        I = _images("train"); P = process_images_and_plumes(read_csv_plumes(_subset("plumes", "id_loc_image", set(I.id_loc_image), "train")), I)
        maps = set(pd.read_csv(TABLES / "files.csv").query("kind == 'ch4path'").file)  # the plumes that the loader may take; the others stay in the table without a file
        P["ch4path"] = [str(find(x)) if x in maps else "not downloaded" for x in P.ch4path]
        super().__init__(how, seed, image_dataframe=I, plume_dataframe=P, window_size_training=192, n_samples_per_epoch_train=EPOCH * MOST)

    def __getitem__(self, i):
        try: g = super().__getitem__(i)
        except RuntimeError as e:  # a value that is not finite after the insertion: the package hides it, variants.py then reports a lost plume; the failure rule needs the first cause
            if isinstance(e.__context__, (finite.NotFinite, FloatingPointError)): raise e.__context__ from None
            raise
        return g["y_context_ls0_0"], g["y_target"], g["ch4forweighting"], KINDS.index(self.kind)


class Real(loaders.DatasetPlumes):
    """Images of val.csv or test.csv as the developers' loader prepares them, 200 x 200, with the reference stored in the same file."""

    def __init__(self, name, most=None):
        I = _images(name).sort_values("id_loc_image").head(most) if most else _images(name).sort_values("id_loc_image")
        finite.finite(I[["wind_u", "wind_v", "sza", "vza"]], f"{name}.csv")  # the package would replace a missing wind by 4 m/s
        super().__init__(mode="test", do_simulation=False, image_dataframe=I); self.ids, self.plume = I.id_loc_image.tolist(), I.isplume.astype(bool).tolist()

    @finite.guarded
    def __getitem__(self, i):
        return super().__getitem__(i)["y_context_ls0_0"], i


# ---------------------------------------------------------------- networks
def network(file):
    s = torch.load(file, map_location="cpu", weights_only=True)["model_state_dict"]
    for p in ("_orig_mod.module.", "module."): s = {k.removeprefix(p): v for k, v in s.items()}
    net = UnetOriginal(in_channels=16, out_channels=1, batch_norm=True); net.load_state_dict(s, strict=True); finite.finite(s, f"weights {file}")
    return net.to(DEVICE)


def top(p):
    return peak(p)[0]


def score_real(name, files, most=None):
    """Scene score (rule of MARS-S2L) of every image of a list under every network of `files` = {name: weights}."""
    data, nets, jobs = Real(name, most), {k: network(f).eval() for k, f in files.items()}, []
    loader = torch.utils.data.DataLoader(data, batch_size=8, num_workers=2, worker_init_fn=finite.worker)
    with finite.pool(4) as pool:
        for n, (x, ids) in enumerate(loader):
            x = x.to(DEVICE)
            with torch.no_grad(): P = {k: finite.finite(torch.sigmoid(net({"y_context_ls0_0": x})).cpu().numpy(), k) for k, net in nets.items()}
            jobs += [(k, ids.tolist(), pool.map_async(top, list(p))) for k, p in P.items()]
            if len(jobs) > 60: jobs[-60][2].wait()
            if n % 100 == 0: print(name, n * 8, "of", len(data), "images", flush=True)
        rows = [dict(id=data.ids[i], plume=data.plume[i], run=k, score=s) for k, ids, j in jobs for i, s in zip(ids, j.get())]
    d = pd.DataFrame(rows); assert len(d) == len(data) * len(files) and not d.duplicated(["id", "run"]).any()
    return finite.finite(d, "scores of real images")


if __name__ == "__main__":  # the seal of stage 3, once, before the first training step
    freeze_v2.check(); assert sys.argv[1] == "seal" and not SEAL.exists() and not (WORK / "runs").exists() and not (TABLES / "train_log.jsonl").exists(), "already sealed, or a training run exists"
    p = json.loads((TABLES / "pairs.json").read_text()); assert p["passed"] and pd.read_csv(TABLES / "program_check.csv").passed.all(), "a check did not pass"
    SEAL.write_text(json.dumps(dict(sealed=time.strftime("%Y-%m-%dT%H:%M:%S%z"), training_steps_at_that_moment=0, registration="https://osf.io/xbmj2", sha256=digest()), indent=1)); print(SEAL.read_text())
