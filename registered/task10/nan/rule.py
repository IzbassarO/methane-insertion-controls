"""The rule of the fault, tested on new sizes. float32, matrix stored by columns (or vector @ matrix stored by rows). s = how many numbers the first element of the matrix lies after a 64-byte boundary (0 to 15; 0 for every fresh array).
n >= 256 columns, m + s > 512 rows, (m + s) mod 512 between 1 and 63 -> exactly the last min(m, (m + s) mod 512) results keep NaN; all others are right.
The part with s was found by an independent check of the first version of this rule and is tested here with separate code.
Also: other libraries that reach the same routine. Run: sh task10/run.sh -m task10.nan.rule  ->  results/nan/rule.csv, libraries.csv"""
import numpy as np
import pandas as pd
import scipy.linalg
import torch

from task10.nan.conditions_out import OUT

rng, rows = np.random.default_rng(9), []
raw = rng.random(24_000_100).astype(np.float32); pool = raw[(-raw.ctypes.data % 64) // 4:]; assert pool.ctypes.data % 64 == 0


def predicted(m, n, s):
    k = (m + s) % 512
    return min(m, k) if n >= 256 and m + s > 512 and 0 < k < 64 else 0


edge = [(m, n, s) for m in (490, 497, 498, 511, 512, 513, 560, 575, 576, 577, 1023, 1024, 1025, 1087, 1088, 10_000, 10_001, 20_000, 20_001) for n in (255, 256, 257, 320, 374, 1121) for s in (0, 1, 8, 15) if m * n <= 23e6]
rand = [(int(rng.integers(1, 60_000)), int(rng.integers(200, 400)), int(rng.integers(0, 16)) if i % 2 else 0) for i in range(8000)]
for m, n, s in edge + rand:
    A, x = pool[s:s + m * n].reshape(m, n, order="F"), pool[:n]; buf = np.full(m, np.nan, np.float32); np.matmul(A, x, out=buf); bad = ~np.isfinite(buf); p = predicted(m, n, s)
    ref = np.einsum("ij,j->i", A, x, dtype=float) if len(rows) % 10 == 0 else buf
    rows.append((m, n, s, p, int(bad.sum()), bool(bad[m - p:].all() and not bad[:m - p].any()), bool((np.abs(buf - ref)[~bad] <= 1e-4 * np.abs(ref[~bad]).max(initial=0)).all())))
d = pd.DataFrame(rows, columns=["rows", "columns", "offset", "predicted", "found", "same_places", "others_right"]); d.to_csv(OUT / "rule.csv", index=False)
print("sizes", len(d), "faulty", int((d.found > 0).sum()), "| rule right in", int((d.same_places & (d.predicted == d.found)).sum()), "| rows 20000 and 20001 exposed at every offset:", all(predicted(m, 300, s) > 0 for m in (20_000, 20_001) for s in range(16)), "| other results right:", d.others_right.all())


def dirty():
    """Leaves NaN in the memory that the next arrays, work arrays included, will get."""
    z = [np.full(k, np.nan, np.float32) for k in (20001, 303, *(16384 * 1.12 ** np.arange(56)).astype(int)) for _ in range(2)]; t = [torch.full((20001,), float("nan")) for _ in range(12)]; del z, t


A = np.asfortranarray(rng.random((20001, 303)).astype(np.float32)); x = A[7].copy(); T, q = torch.from_numpy(A), torch.from_numpy(x); S = rng.standard_normal((600, 600)).astype(np.float32); y = rng.standard_normal(600).astype(np.float32); right = np.linalg.lstsq(S.astype(float), y.astype(float), rcond=None)[0]
f = {"numpy A @ x": lambda: A @ x, "numpy A @ X, two columns": lambda: A @ np.stack([x, x], 1), "numpy np.dot": lambda: np.dot(A, x), "numpy np.einsum": lambda: np.einsum("ij,j->i", A, x), "numpy A @ x, float64": lambda: A.astype(float) @ x.astype(float),
     "torch CPU A @ x": lambda: (T @ q).numpy(), "torch CPU mm, one column": lambda: torch.mm(T, q[:, None]).numpy(), "torch CPU mm, two columns": lambda: torch.mm(T, torch.stack([q, q], 1)).numpy(), "scipy lstsq, float32": lambda: scipy.linalg.lstsq(S, y)[0] - right, "scipy lstsq, float64": lambda: scipy.linalg.lstsq(S.astype(float), y.astype(float))[0] - right}
out = []
for k, g in f.items():
    nan = wrong = 0
    for _ in range(30):
        dirty(); r = g(); nan += int(not np.isfinite(r).all()); wrong += int("lstsq" in k and np.isfinite(r).all() and np.abs(r).max() > .05 * np.abs(right).max())
    out.append(dict(call=k, runs=30, runs_with_nan=nan, finite_but_wrong=wrong)); print(out[-1])
pd.DataFrame(out).to_csv(OUT / "libraries.csv", index=False)
