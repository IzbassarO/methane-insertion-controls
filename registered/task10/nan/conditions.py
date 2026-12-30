"""When does a matrix product in numpy on this Mac return NaN from finite input? The memory of the result is filled with a chosen value BEFORE the product (out=), so nothing is left to chance.
No image, no network. Run: sh task10/run.sh -m task10.nan.conditions  ->  results/nan/conditions.csv"""
import platform

import numpy as np
import pandas as pd

from task10.nan.conditions_out import OUT
FILL = {"NaN": np.nan, "inf": np.inf, "1e30": 1e30, "0": 0.0}


def cases(t, m, n):
    rng = np.random.default_rng(0); A, x, y, B = (rng.random(s).astype(t) for s in ((m, n), n, m, (n, 6)))
    F, S, R = np.asfortranarray(A), np.repeat(A, 2, 1)[:, ::2], np.repeat(x, 2)[::2]
    return {"A @ x, rows contiguous": (A, x, m), "A @ x, columns contiguous": (F, x, m), "A.T @ y": (A.T, y, n), "y @ A": (y, A, n), "A @ x, A strided (no BLAS)": (S, x, m), "A @ x, x strided": (A, R, m),
            "A @ B": (A, B, (m, 6)), "A @ A.T": (A, A.T, (m, m)) if m <= 600 else None, "A @ one column": (A, x[:, None], (m, 1)), "one row @ B": (x[None], B, (1, 6)), "stack of matrices @ B": (np.stack([A, A]), B, (2, m, 6)), "x . x": (x, x, ())}


rows = []
for t in (np.float32, np.float64, np.complex64, np.complex128):
    for m, n in ((2, 2), (4, 4), (8, 8), (16, 16), (100, 104), (200, 200), (373, 20), (2000, 30), (20001, 80), (20001, 320)):
        for name, c in cases(t, m, n).items():
            if c is None: continue
            a, b, shape = c
            ref = np.einsum("...ij,...jk->...ik" if a.ndim > 1 and b.ndim > 1 else "ij,j->i" if a.ndim > 1 else "i,ij->j" if b.ndim > 1 else "i,i->", a.astype(complex if np.iscomplexobj(a) else float), b.astype(complex if np.iscomplexobj(b) else float))
            for f, v in FILL.items():
                buf = np.full(shape, v, t)
                with np.errstate(all="ignore"): np.matmul(a, b, out=buf)
                bad = ~np.isfinite(buf); ok = np.abs(buf - ref) <= 1e-4 * np.abs(ref).max()
                rows.append(dict(type=t.__name__, rows=m, columns=n, product=name, memory_before=f, not_finite=int(bad.sum()), wrong_but_finite=int((~bad & ~ok).sum()), of=int(buf.size)))
d = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); d.to_csv(OUT / "conditions.csv", index=False)
b = d[(d.not_finite > 0) | (d.wrong_but_finite > 0)]
print(platform.platform(), "numpy", np.__version__, "|", len(d), "cases, with a wrong result", len(b))
print(b.groupby(["type", "product", "memory_before"]).agg(sizes=("rows", "size"), smallest=("rows", "min"), not_finite=("not_finite", "sum"), of=("of", "sum"), wrong_but_finite=("wrong_but_finite", "sum")).to_string())
print(b[(b["product"].str.startswith("A @ x")) & (b.memory_before == "NaN")][["type", "product", "rows", "columns", "not_finite", "of"]].to_string(index=False))
