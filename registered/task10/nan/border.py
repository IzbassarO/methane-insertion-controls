"""Borders of the fault: thousands of random sizes, float32 and float64, matrix @ vector in both memory orders and matrix @ matrix, result memory filled with NaN first.
Run: sh task10/run.sh -m task10.nan.border [threads]  ->  results/nan/border_<threads>.csv   (the wrapper of every task sets one BLAS thread; `threads` = 0 lifts that)"""
import os
import sys

if len(sys.argv) > 1 and "NAN_CHILD" not in os.environ:
    e = {k: v for k, v in os.environ.items() if k not in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")} | {"NAN_CHILD": "1"}
    os.execve(sys.executable, [sys.executable, "-m", "task10.nan.border", *sys.argv[1:]], e)
import numpy as np
import pandas as pd

from task10.nan.conditions_out import OUT

rng, rows = np.random.default_rng(1), []
pool = {t: rng.random(24_000_000).astype(t) for t in (np.float32, np.float64)}
def sizes(k):
    for i in range(k):
        m = int(np.exp(rng.uniform(0, np.log(400_000)))) if i % 3 else int(rng.integers(14_000, 30_000))
        yield m, int(np.exp(rng.uniform(0, np.log(max(1.5, min(5000, 24e6 / m))))))
for i, (m, n) in enumerate(sizes(9000)):
    for t, p in pool.items():
        x, y = p[:n], p[:m]
        for name, a, b, shape in (("columns contiguous @ x", p[:m * n].reshape(m, n, order="F"), x, m), ("rows contiguous @ x", p[:m * n].reshape(m, n), x, m), ("matrix @ matrix", p[:m * n].reshape(m, n), p[:n * 3].reshape(n, 3), (m, 3))):
            buf = np.full(shape, np.nan, t); np.matmul(a, b, out=buf); bad = ~np.isfinite(buf)
            rows.append((t.__name__, name, m, n, int(bad.sum()), int(np.flatnonzero(bad.reshape(m, -1).any(1))[0]) if bad.any() else -1))
d = pd.DataFrame(rows, columns=["type", "product", "rows", "columns", "not_finite", "first_bad_row"])
name = "one_thread" if "NAN_CHILD" not in os.environ else "all_threads"; d[(d.not_finite > 0)].to_csv(OUT / f"border_{name}.csv", index=False)
print(name, "|", len(d), "products"); print(d.groupby(["type", "product"]).not_finite.agg(["size", lambda x: (x > 0).sum()]).to_string())
b = d[d.not_finite > 0]
if len(b):
    print("faulty: rows", b.rows.min(), "-", b.rows.max(), "columns", b["columns"].min(), "-", b["columns"].max(), "not finite", b.not_finite.min(), "-", b.not_finite.max(), "| first bad row is a multiple of 64:", (b.first_bad_row % 64 == 0).mean(), "| all rows after it bad:", (b.rows - b.first_bad_row == b.not_finite).mean())
    f = d[(d.type == "float32") & (d["product"] == "columns contiguous @ x")]
    inside = f[f.rows.between(b.rows.min(), b.rows.max()) & (f["columns"] >= b["columns"].min())]; print("inside this box faulty", int((inside.not_finite > 0).sum()), "of", len(inside))
    print(inside[inside.not_finite == 0].sort_values("rows")[["rows", "columns"]].head(12).to_string(index=False)); print(b.sort_values("rows")[["rows", "columns", "not_finite", "first_bad_row"]].iloc[::max(1, len(b) // 14)].to_string(index=False))
