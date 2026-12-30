"""Task 10 stops at the first value that is not a finite number. Reason and measurements: task10/NAN_REPORT.md.

finite(x)       raises NotFinite if a number anywhere in x (array, tensor, table, list, scene, single number) is NaN or infinite, or if an entry of a table is missing; returns x
install()       puts this check on the input and output of the functions listed in WHERE and of every function written at the top level of the running program.
                freeze_v2.check() calls it; a program calls check() first, before it puts such a function into a dictionary, a partial or a default argument
guarded(f)      the same for one more function, for example in a new module that the program imports
pool, threads   the only ways in which Task 10 starts helper processes and threads: they carry the same check. DataLoader of torch: worker_init_fn=finite.worker
step()          training: loss at every step, weights before a state is saved or scored
The tests are in task10/finite_test.py."""
import collections.abc
import datetime
import functools
import inspect
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import PurePath
from types import SimpleNamespace

import numpy as np
import pandas as pd


class NotFinite(RuntimeError):
    pass


HARMLESS = (str, bytes, bool, int, np.integer, np.bool_, np.random.Generator, PurePath, slice, range, datetime.date, datetime.timedelta, np.dtype, type)


def finite(x, what="value", empty=()):
    """empty: names of table columns in which a missing entry is meant (for example the reason why an image was left out). None as an argument is allowed, None inside an array or a table is a missing entry."""
    if x is None or isinstance(x, HARMLESS) and x is not pd.NaT: return x
    lib = type(x).__module__.split(".")[0]
    if isinstance(x, pd.DataFrame):
        finite(x.index, f"{what}, index")
        for i, c in enumerate(x.columns):
            if c not in empty: finite(x.iloc[:, i], f"{what}, column {c}")
    elif isinstance(x, pd.MultiIndex):
        for i, c in enumerate(x.names): finite(x.get_level_values(i), f"{what}, level {c}")
    elif isinstance(x, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        if (bad := int(np.sum(pd.isna(x)))): raise NotFinite(f"{what}: {bad} of {len(x)} entries are missing or NaN")
        if getattr(x.dtype, "kind", "O") in "fc": finite(np.asarray(x), what)
        elif x.dtype == object: finite(np.asarray(x), what)
    elif isinstance(x, np.ndarray) and x.dtype.names: [finite(x[n], f"{what}, {n}") for n in x.dtype.names]
    elif isinstance(x, (float, complex, np.ndarray, np.generic)):
        a = np.ma.getdata(x) if not isinstance(x, np.ma.MaskedArray) else x.filled(np.nan) if x.dtype.kind in "fc" else x
        a = np.asarray(a)
        if a.dtype.kind in "fc" and not np.isfinite(a).all(): raise NotFinite(f"{what}: {int((~np.isfinite(a)).sum())} of {a.size} numbers are not finite")
        if a.dtype.kind in "mM" and np.isnat(a).any(): raise NotFinite(f"{what}: missing dates")
        if a.dtype == object:
            for v in a.ravel():
                if v is None: raise NotFinite(f"{what}: a missing entry")
                finite(v, what)
    elif isinstance(x, collections.abc.Mapping):
        for k, v in x.items(): finite(v, f"{what}, {k}")
    elif isinstance(x, (list, tuple, set, frozenset, collections.deque, collections.abc.ValuesView)):
        for i, v in enumerate(x): finite(v, f"{what}[{i}]")
    elif isinstance(x, SimpleNamespace): finite(vars(x), what)
    elif lib == "torch" and hasattr(x, "isfinite"):
        if (bad := int((~x.isfinite()).sum())): raise NotFinite(f"{what}: {bad} of {x.numel()} numbers are not finite")
    elif hasattr(x, "values") and hasattr(x, "transform"): finite(np.asarray(x.values), what)  # GeoTensor
    elif x is pd.NA or x is pd.NaT: raise NotFinite(f"{what}: a missing entry")
    elif any(getattr(vars(c).get("__getitem__"), "guarded", False) for c in type(x).__mro__): pass  # a training set: every example is checked when it is taken
    elif callable(x) or lib in ("multiprocessing", "concurrent", "torch"): pass  # functions, pools, devices
    else: raise NotFinite(f"{what}: the type {type(x)} cannot be checked")
    return x


def guarded(f):
    name = f"{f.__module__}.{f.__qualname__}"

    @functools.wraps(f)
    def g(*a, **k):
        finite(a, f"input of {name}"); finite(k, f"input of {name}")
        out = f(*a, **k)
        return guarded(out) if inspect.isfunction(out) else finite(out, f"output of {name}")  # networks() returns the function that runs them
    g.guarded = True
    return g


def _simulate(f):
    """The loader of marss2l catches every exception of its simulator and goes on with an image without a plume, so the reason is kept here and raised again by _example."""
    @functools.wraps(f)
    def g(self, *a, **k):
        try: return finite(f(self, *finite(a, "input of the plume simulator"), **finite(k, "input of the plume simulator")), "output of the plume simulator")
        except Exception as e: self.stop = e; raise
    g.guarded = True
    return g


def _example(f):
    @functools.wraps(f)
    def g(self, i):
        self.simulator.stop = None
        out = f(self, i)
        if self.simulator.stop is not None: raise self.simulator.stop
        return finite(out, f"training example {i}")
    g.guarded = True
    return g


def _lists(f):
    """marss2l replaces a missing wind by 4 m/s in silence, so the lists are checked once, before the first example."""
    @functools.wraps(f)
    def g(self, *a, **k):
        f(self, *a, **k)
        for what in ("image_dataframe", "plume_dataframe"):
            d = getattr(self, what); finite(d[[c for c in ("wind_u", "wind_v", "wind_speed", "sza", "vza", "percentage_clear") if c in d]], f"{what} of the training set")
    g.guarded = True
    return g


def _prepare(f):
    """task4a/prepare.py leaves out an image if its similarity to a background is undefined. Where the other rules are met there are clear pixels, so this can only be a faulty calculation: here it stops the program."""
    @functools.wraps(f)
    def g(p, refs, ex):
        finite((p.wind_u, p.wind_v, p.turn), "logged wind")
        info, alike = f(p, refs, ex)
        if not info["excluded"] or "similarity" in info["excluded"]: finite(alike, "similarity of the backgrounds")
        return finite(info, "preparation of an image"), alike
    g.guarded = True
    return g


ALL = "all functions of the module"
WHERE = {"task10.decide": ALL, "task10.variants": ALL, "task10.pair": ALL, "task7a.forward": ["recover", "insert"], "task7a.lattice": ["on_lattice"], "task7a.experiment": ["column", "plume_mask", "make", "measure", "network"], "task4a.peaks": ["peak", "where", "singles", "means"],
         "task4a.analysis": ["rule_scores", "localisers"], "task4a.prepare": ["direction", "prepare"], "task4a.infer": ["probabilities"], "task9a.scripts.weights_control": ["networks", "job"]}


def install():
    """Every program and module of the project that imported one of these functions by name gets the guarded one. All modules of WHERE are loaded here: task4a.infer before its nan_to_num can turn a missing pixel into 0.
    ponytail: every helper process loads torch and marss2l too; if memory runs short, start fewer helpers."""
    import importlib
    np.seterr(invalid="raise")  # turning NaN into a whole number (images are uint16) and 0/0 also stop the program
    own, new = ("__main__", "__mp_main__"), {}
    for name, names in WHERE.items():
        m = importlib.import_module(name)
        for n in names if names is not ALL else [n for n, f in vars(m).items() if inspect.isfunction(f) and f.__module__ == name and n not in ("selfcheck", "grid", "_sample_window")]:
            f = getattr(m, n)
            if not getattr(f, "guarded", False): new[id(f)] = f, (_prepare if n == "prepare" else guarded)(f)
    program = [f for m in own if m in sys.modules for f in list(vars(sys.modules[m]).values()) if inspect.isfunction(f) and f.__module__ in own and not getattr(f, "guarded", False)]
    new |= {id(f): (f, guarded(f)) for f in program}
    spaces = [vars(m) for m in list(sys.modules.values()) if (getattr(m, "__name__", "") or "").startswith(("task", "robust", "pilot", *own))] + [f.__globals__ for f in program]  # in a helper process the functions of the program look names up in a dictionary of their own
    for d in {id(d): d for d in spaces}.values():
        for n, f in list(d.items()):
            if inspect.isfunction(f) and id(f) in new: d[n] = new[id(f)][1]
    v = sys.modules["task10.variants"]; v.loaders.sample_window = v._sample_window  # otherwise set only where a training set is created, not where a worker process receives it
    for cls, name, wrap in ((v.Training, "__init__", _lists), (v.Training, "__getitem__", _example), (v.Simulator, "simulate_plume", _simulate)):
        f = vars(cls)[name]
        if not getattr(f, "guarded", False): setattr(cls, name, wrap(f)); new[id(f)] = f, None
    return len(new)


def worker(i):
    install()


def pool(n):
    return get_context("spawn").Pool(n, initializer=install)


def threads(n):
    return ThreadPoolExecutor(n, initializer=functools.partial(np.seterr, invalid="raise"))


def step(loss, model=None):
    finite(loss.detach(), "training loss")
    if model is not None: finite({**dict(model.named_parameters()), **dict(model.named_buffers())}, "weights of the network")
    return loss
