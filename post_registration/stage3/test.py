"""Tests of the training programs before the seal, in cache/stage3/dry (64 examples per epoch, two epochs). No score is printed.
1  600 draws from the real training list with the real cloud masks: image, crop, turn, wind, clouds and reference are the same in N, D10 and C20, labels of D10 and C20 are equal, no inserted plume is lost; shares of the kinds of examples
2  a run that is stopped after the first epoch and continued ends with the weights of a run without a stop
3  a value that is not finite: the run is repeated once, then left as failed; another error stops the program
Run: sh task10/run.sh -m task10.stage3.test dry"""
import shutil
from collections import Counter

import numpy as np
import pandas as pd
import torch

from task10 import finite
from task10.stage3 import common as c, train as t
from task10.variants import Simulator


def same_examples(n=600):
    S, count, rest = {h: c.Examples(h, 100) for h in c.HOW}, Counter(), [1, 2, 3, 4, *range(7, 16)]  # every channel but mbmp, B11 and B12 of the image
    for i in range(n):
        g = {h: s[i] for h, s in S.items()}; k = {h: c.KINDS[v[3]] for h, v in g.items()}; count[k["D10"]] += 1
        assert all(torch.equal(g[h][0][rest], g["D10"][0][rest]) for h in ("N", "C20")) and torch.equal(g["D10"][1], g["C20"][1]) and torch.equal(g["D10"][2], g["C20"][2]) and g["D10"][0].shape == (16, 192, 192)
        if k["D10"] == "inserted": assert k == dict(N="blank", D10="inserted", C20="inserted") and not g["N"][1].any() and g["D10"][1].any() and not torch.equal(g["D10"][0][5:7], g["C20"][0][5:7])
        else: assert len(set(k.values())) == 1 and all(torch.equal(g[h][0], g["D10"][0]) for h in c.HOW)
    print("examples: the same in the three variants;", {k: round(v / n, 3) for k, v in count.items()})


def resume():
    for how, stops in (("D10", (2,)), ("C20", (1, 2))):
        for e in stops: t.fit(f"test_{how}", how, 7, 1e-4, e)
    for e in (1, 2): t.fit("test_again", "D10", 7, 1e-4, e)
    a, b, other = (torch.load(c.RUNS / f"test_{k}/epoch_02.ckpt", weights_only=True)["model_state_dict"] for k in ("D10", "again", "C20")); start = c.network(c.START).cpu().state_dict()
    gap = lambda x, y: max(float((x[k].float() - y[k].float()).abs().max()) for k in x if "num_batches" not in k)
    print("largest weight difference: continued against uninterrupted", gap(a, b), "| D10 against C20", gap(a, other), "| against the start", gap(a, start)); assert gap(a, b) < 1e-2 * gap(a, start)


class Bad(c.Examples):
    def __getitem__(self, i):
        x, y, w, k = super().__getitem__(i); return finite.finite(x * (np.nan if i == 70 else 1), "planted"), y, w, k


class Planted(Simulator):
    def simulate_plume(self, *a, **k):
        super().simulate_plume(*a, **k); raise finite.NotFinite("planted after the insertion")


class Hidden(c.Examples):  # the package catches this error and goes on without the plume
    def __init__(self, how, seed):
        super().__init__(how, seed); self.simulator = Planted(how)


class Broken(c.Examples):
    def __getitem__(self, i): raise OSError("planted")


def failure():
    """The error is planted inside a worker process, as in a real run."""
    good, c.Examples = c.Examples, Bad
    assert t.train("test_bad", "N", 7, 1e-4, 2) is False and t.failures("test_bad") == 2 and (c.RUNS / "test_bad_failed1/epoch_01.ckpt").exists() and (c.RUNS / "test_bad_failed2").exists() and not (c.RUNS / "test_bad").exists()
    c.Examples = Hidden; assert t.train("test_hidden", "D10", 7, 1e-4, 1) is False and t.failures("test_hidden") == 2
    c.Examples = Broken
    try: t.train("test_broken", "N", 7, 1e-4, 1)
    except OSError: pass
    else: raise SystemExit("an ordinary error was swallowed")
    c.Examples = good; assert t.failures("test_broken") == 0; print("failure rule: works")


if __name__ == "__main__":
    assert c.DRY; c.start()
    for f in (c.RUNS, c.OUT / "train_log.jsonl", c.OUT / "failures.jsonl"): shutil.rmtree(f) if f.is_dir() else f.unlink(missing_ok=True)
    same_examples(); resume(); failure()
