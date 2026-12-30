"""Tests of finite.py: a value that is not finite is planted at every stage of stages 2 and 3, the way real programs reach the functions (imported by name before the check is switched on, helper processes, threads, the loader of marss2l). No network: a stand-in takes its place.
Run: sh task10/run.sh -m task10.finite_test   (the training part needs the downloaded files of stage 1)"""
from types import SimpleNamespace

import loguru
import numpy as np
import pandas as pd
import torch

from task10 import decide, finite as fi
from task10.decide import average_precision, found_at, reading_2a, stage2b
from task10.finite import NotFinite, finite, install
from task10.pair import reading
from task10.variants import Training, apply, on_20m
from task4a.analysis import rule_scores
from task4a.peaks import where
from task7a.forward import recover

BAD = np.nan
loguru.logger.remove()


def own_helper(a):  # as job() of weights_control.py: a function of the program itself, run in a helper process
    return where(a[0], [a[1]])


def raw_helper(m):  # looks at nothing and returns a harmless number
    return float(np.nan_to_num(m).max())


def makes_its_own(bad):  # the NaN appears only inside the helper, as when a helper opens its own image
    x = np.full((200, 200), 2000.); x[7, 7] = BAD if bad else 2000.
    return int(recover(x)[1] > 0)


def imports_late(bad):
    from task10.decide import found_at as late
    s = np.linspace(0, 1, 40); s[5] = BAD if bad else s[5]
    return float(late(np.ones((1, 40), np.float32), s, np.arange(40) >= 30)[0])


def hides(bad):  # as the preparation of the network input, in a function of the program itself
    return raw_helper([1., BAD if bad else 1.])


class Set(Training):  # cloud masks of the training images are not on disk
    def load_image_method(self, item, key):
        return np.zeros((200, 200), np.uint8) if key == "cloudmaskpath" else super().load_image_method(item, key)


class Holes(Set):
    def load_plume_simulation(self, *a, **k):
        c, m = super().load_plume_simulation(*a, **k); c = np.array(c, float); c[np.asarray(m).astype(bool)] = BAD
        return c, m


def values():
    good = [1.5, np.arange(4.), np.arange(4), "text", None, True, {"a": [1., (2., np.ones(2))]}, pd.DataFrame(dict(a=[1., 2.], b=["x", "y"], c=[True, False])), torch.ones(3), np.array(["x"], object), SimpleNamespace(a=1., b="x"), {1., 2.}, np.random.default_rng(0), pd.Timestamp("2024-01-01"), slice(1), len]
    for x in good: assert finite(x) is x
    bad = [np.nan, np.inf, np.float32("nan"), np.array([1, np.nan], np.float32), np.array([1, -np.inf]), {"a": [1., (2., np.array([np.nan]))]}, pd.DataFrame(dict(a=[1., np.nan])), pd.DataFrame(dict(a=["x", None])), pd.DataFrame(dict(a=pd.array([1, None], "Int64"))), pd.DataFrame([[1., np.inf]]),
           pd.DataFrame([[1., np.nan]], columns=["a", "a"]), pd.Series([np.inf, 1]), pd.Series([1., [np.nan]], dtype=object), pd.DataFrame(dict(a=[1.]), index=[np.nan]), pd.MultiIndex.from_tuples([(1., 2.), (1., np.nan)]), torch.tensor([1., BAD]), torch.tensor([float("inf")], dtype=torch.float16), np.array([1., np.nan], object),
           complex(1, np.nan), np.array([None, 1.], object), SimpleNamespace(a=np.nan), {1., np.nan}, pd.NA, pd.NaT, np.array(["NaT"], "datetime64[D]"), np.ma.masked_array([1., 2.], [0, 1]), np.array([(1., np.nan)], [("a", float), ("b", float)]), {"a": 1.}.items().__iter__(), object()]
    for x in bad:
        try: finite(x)
        except NotFinite: continue
        raise SystemExit(f"not noticed: {x!r}")
    finite(pd.DataFrame(dict(a=[1.], reason=[None])), empty=("reason",))


def must_stop(cases):
    for k, f in cases.items():
        try: f()
        except (NotFinite, FloatingPointError) as e: print(f"  stopped at {k}: {str(e)[:110]}")
        else: raise SystemExit(f"{k} went through")


def stages():
    import task4a.infer as inf
    seen = []

    class Stand:  # in place of the network; notes what would have reached it
        def tensor_to_predict(self, t, **k): seen.append(t); return np.zeros((16, 200, 200), np.float32)

        def model(self, x): return torch.zeros(len(x["y_context_ls0_0"]), 1, 200, 200)
    inf._model, inf.DEVICE = Stand(), "cpu"; ok = np.full((6, 200, 200), 2000, np.uint16); refs = np.repeat(ok[None], 2, 0).astype(np.float32); cloud = np.zeros((200, 200), np.uint8)
    assert np.isfinite(inf.probabilities(ok, refs, cloud, (1., 2.))).all() and len(seen) == 2; seen.clear()
    hole = refs.copy(); hole[1, 4, 5, 5] = BAD; m = np.zeros((200, 200)); m[50:80, 50:80] = .9; mask = m > 0; pm = m.copy(); pm[3, 3] = BAD
    t = pd.DataFrame([dict(code=i, group=i // 3, model=k, condition=c, localized=float(i % 2)) for i in range(60) for k in ("MARS-S2L", "MARS-S2L, no simulation") for c in ("nothing", "compatible", "incompatible", "10 m injection", "sensor-consistent")])
    stage2b(t); assert where(m, [mask])[0] > .89; pair = dict(estimate=.3, low=.2, high=.4)
    real = inf.probabilities; s = np.random.default_rng(0).random((2, 10)); five = np.random.default_rng(1).random((2, 252)); rule_scores(s, s, five)
    must_stop({"a hole in a background image": lambda: real(ok, hole, cloud, (1., 2.)), "a missing wind": lambda: real(ok, refs, cloud, (BAD, 1.)), "a hole in the image": lambda: real(np.where(ok == 1, 0, BAD), refs, cloud, (1., 2.)), "a NaN in a texture": lambda: apply(ok, np.full((2, 200, 200), BAD)),
               "a NaN absorption": lambda: on_20m(ok[4], np.full((200, 200), BAD)), "a NaN band": lambda: recover(np.full((200, 200), BAD)), "NaN turned into a pixel": lambda: np.array([BAD]).astype(np.uint16), "a NaN that a function of the program would hide": lambda: hides(True), "a NaN in a map": lambda: where(pm, [mask]), "a NaN similarity of a background": lambda: rule_scores(s, np.where(s == s[0, 3], BAD, s), five),
               "a missing decision": lambda: stage2b(t.assign(localized=t.localized.where(t.index != 7))), "a NaN score": lambda: average_precision([1, 0], [.5, BAD]), "an infinite score": lambda: found_at(np.ones((2, 2)), np.array([np.inf, 1.]), np.array([True, False])), "a NaN draw": lambda: decide.row(np.r_[0., BAD, np.ones(50)]),
               "a NaN interval": lambda: reading_2a(dict(estimate=.1, low=BAD, high=1.)), "a NaN in the pair": lambda: reading(pair | dict(low=BAD), pair), "a NaN loss": lambda: fi.step(torch.tensor(BAD)), "a NaN weight": lambda: fi.step(torch.tensor(1.), torch.nn.Linear(2, 2).apply(lambda q: torch.nn.init.constant_(q.weight, BAD)))})
    must_stop({"a hole on the way to the four networks of Task 9A": lambda: fi.guarded(lambda: raw_helper)()(pm)})  # networks() returns the function that runs them
    assert not seen, "a hole reached the network"
    with fi.pool(2) as p:
        assert p.map(own_helper, [(m, mask)])[0][0] > .89
        must_stop({"a NaN map in a helper process": lambda: p.starmap(where, [(pm, [mask])]), "a NaN map in a helper written in the program": lambda: p.map(own_helper, [(pm, mask)]), "a NaN map in a helper that hides it": lambda: p.map(raw_helper, [pm]), "a NaN made inside a helper": lambda: p.map(makes_its_own, [True]), "a NaN in a function that a helper imports late": lambda: p.map(imports_late, [True]), "a NaN that a helper makes and hides": lambda: p.map(hides, [True])})
        for f in (makes_its_own, hides, imports_late): assert p.map(f, [False]) == [f(False)]
    with fi.threads(2) as p: must_stop({"NaN turned into a pixel in a thread": lambda: list(p.map(lambda x: np.array(x).astype(np.uint16), [[BAD]]))})


def training(draws=60):
    from marss2l.dataframe_image_plumes import process_images_and_plumes, read_csv_images, read_csv_plumes
    from task10.stage1.images import OUT, ROOT, find
    I = read_csv_images(str(ROOT / "task10/cache/loader/images.csv")); P = process_images_and_plumes(read_csv_plumes(str(ROOT / "task10/cache/loader/plumes.csv")), I)
    for D in (I, P):
        for k in {"s2path", "ch4path"} & set(D): D[k] = [str(f) if isinstance(x, str) and (f := find(x)) else None for x in D[k]]
    I, P = I[I.id_loc_image.isin(pd.read_csv(OUT / "train_images_300.csv").id_loc_image) & I.s2path.notna()].assign(percentage_clear=100.), P[P.ch4path.notna()]
    base = lambda how="D10", cls=Set, i=I: cls(how, 1, image_dataframe=i.copy(), plume_dataframe=P.copy(), window_size_training=192, n_samples_per_epoch_train=400)
    S = base(); go = lambda: [S[i] for i in range(draws)]; go(); assert finite(S) is S
    must_stop({"a missing wind in the list of training images": lambda: base(i=I.assign(wind_u=I.wind_u.where(I.index != I.index[3])))})
    batches = lambda x: sum(len(b["id_loc_image"]) for b in torch.utils.data.DataLoader(torch.utils.data.Subset(x, range(draws)), batch_size=10, num_workers=2, multiprocessing_context="spawn", worker_init_fn=fi.worker))
    assert batches(S) == batches(base("C20")) == draws; must_stop({"a NaN in a methane map inside a worker of DataLoader": lambda: batches(base(cls=Holes))})
    t = S.simulator.transmittance_simulator; old = t.transmittance_B12_B11

    def broken(*a, **k):
        x, y = old(*a, **k); x = np.array(x, float); x[len(x) // 2] = BAD; return x, y
    t.transmittance_B12_B11 = broken; must_stop({"a NaN absorption inside the loader of marss2l": go}); t.transmittance_B12_B11 = old
    H = base(cls=Holes); must_stop({"a NaN in a methane map inside the loader": lambda: [H[i] for i in range(draws)]})
    t.transmittance_B12_B11 = lambda *a, **k: 1 / 0
    try: go()
    except ZeroDivisionError: print("  stopped at any other error that would lose a plume")
    else: raise SystemExit("a plume was lost silently")
    t.transmittance_B12_B11 = old; go(); print("  no false stop in the real training set")


if __name__ == "__main__":
    n = install(); assert n > 30 and install() == 0, n
    print(len([1 for m, w in fi.WHERE.items() for x in vars(__import__(m, fromlist=["x"])).values() if getattr(x, "guarded", False) and getattr(x, "__module__", "") == m]) + 3, "listed functions guarded,", n, "with those of this program"); values(); stages(); decide.selfcheck(); training(); print("finite: all tests passed")
