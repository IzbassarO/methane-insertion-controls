"""Where the fault of conditions.py begins. Column-contiguous matrix @ vector (and the same call written as vector @ row-contiguous matrix), result memory filled with NaN first; every size repeated.
Run: sh task10/run.sh -m task10.nan.sizes  ->  results/nan/sizes.csv"""
import sys

import numpy as np
import pandas as pd

from task10.nan.conditions_out import OUT

rng, rows, where = np.random.default_rng(0), [], {}
M = [500, 1000, 2000, 4000, 6000, 8000, 10001, 12000, 14001, 16000, 16384, 18000, 20000, 20001, 20002, 20007, 24001, 30000, 40000, 65536, 100001]
for t in (np.float32, np.float64, np.complex64):
    for m in M:
        for n in (1, 2, 4, 8, 16, 32, 64, 80, 104, 150, 209, 320, 373, 374, 640, 1121, 2000):
            if m * n > 4.1e7: continue
            A, x = np.asfortranarray(rng.random((m, n)).astype(t)), rng.random(n).astype(t)
            ref = np.einsum("ij,j->i", A.astype(complex if t is np.complex64 else float), x.astype(complex if t is np.complex64 else float))
            for name, a, b in (("A @ x", A, x), ("x @ A.T", x, A.T)):
                worst, runs, wrong = 0, 0, 0
                for k in range(5):
                    buf = np.full(m, np.nan, t); np.matmul(a, b, out=buf); bad = ~np.isfinite(buf)
                    worst, runs = max(worst, int(bad.sum())), runs + bool(bad.any()); wrong += int((np.abs(buf - ref)[~bad] > 1e-4 * np.abs(ref).max()).sum())
                    if bad.any(): where[t.__name__, m, n, name] = np.flatnonzero(bad)
                rows.append(dict(type=t.__name__, rows=m, columns=n, product=name, runs=5, runs_with_nan=runs, most_nan=worst, wrong_but_finite=wrong))
d = pd.DataFrame(rows); d.to_csv(OUT / "sizes.csv", index=False)
print(len(d), "cases; finite but wrong:", int(d.wrong_but_finite.sum())); print(d.groupby("type").runs_with_nan.agg(["size", lambda x: (x > 0).sum()]).to_string())
b = d[(d.type == "float32") & (d["product"] == "A @ x")]; print(b.pivot(index="rows", columns="columns", values="most_nan").to_string())
print("both ways of writing agree:", (d[d["product"] == "A @ x"].most_nan.to_numpy() == d[d["product"] == "x @ A.T"].most_nan.to_numpy()).mean())
for k in list(where)[:6]: print(k, where[k][:40])
