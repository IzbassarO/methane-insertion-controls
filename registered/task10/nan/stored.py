"""NaN and infinity in everything Tasks 4A, 5A, 7A, 7B and 9A stored: result tables, scores, probability maps, methane fields and network inputs. This alone proves nothing about older results: a NaN can vanish before anything is stored
(NaN > 0.5 is False, argmin picks NaN, Task 7A drops draws that are not finite). The proof is in the types of the operands and in replay.py; here only: are there unexplained NaN?
Run: sh task10/run.sh -m task10.nan.stored  ->  results/nan/stored_files.csv"""
import json
import re

import numpy as np
import pandas as pd

from task10.nan.conditions_out import OUT
from task10.stage1.images import ROOT

SKIP, rows = re.compile(r"/(home|tmp|mpl|xdg|chips|texmf|spectro|offline_review\w*)/|\.part\."), []
for task in ("task4a", "task5a", "task7a", "task7b", "task9a"):
    for f in sorted((ROOT / task).rglob("*")):
        if not f.is_file() or f.is_symlink() or SKIP.search(str(f)) or f.suffix not in (".npz", ".npy", ".csv", ".json", ".gz", ".pkl"): continue
        rel, where = str(f.relative_to(ROOT)), {}; n = bad = inf = 0
        try:
            if f.suffix in (".npz", ".npy"):
                z = np.load(f, allow_pickle=False); z = {k: z[k] for k in z.files} if f.suffix == ".npz" else {"": z}
                for k, a in z.items():
                    if a.dtype.kind in "fc":
                        n += a.size; q = int(np.isnan(a).sum()); bad += q; inf += int(np.isinf(a).sum())
                        if q: where[k] = q
            elif f.suffix in (".csv", ".gz"):
                d = pd.read_csv(f, low_memory=False).select_dtypes("number"); n = d.size; q = d.isna().sum(); where = q[q > 0].to_dict(); bad = int(q.sum()); inf = int(np.isinf(d.to_numpy(float)).sum())
            elif f.suffix == ".json":
                t = f.read_text(); n = len(re.findall(r"\d", t)) and 1; bad = len(re.findall(r"\bNaN\b", t)); inf = len(re.findall(r"\bInfinity\b", t)); json.loads(t)
            else:
                import pickle
                def walk(x):
                    if isinstance(x, dict): x = list(x.values())
                    if isinstance(x, (list, tuple)): return np.add.reduce([walk(y) for y in x]) if len(x) else np.zeros(3, int)
                    if isinstance(x, (float, np.floating)) or isinstance(x, np.ndarray) and x.dtype.kind == "f": return np.array([np.size(x), np.isnan(x).sum(), np.isinf(x).sum()])
                    return np.zeros(3, int)
                n, bad, inf = map(int, walk(pickle.loads(f.read_bytes())))
        except Exception as e: where = {"unreadable": repr(e)[:80]}
        rows.append(dict(task=task, file=rel, folder=re.sub(r"/[^/]+$", "", rel), kind=f.suffix, numbers=n, nan=bad, infinite=inf, where=json.dumps({str(k): (int(v) if not isinstance(v, str) else v) for k, v in where.items()}) if where else ""))
d = pd.DataFrame(rows); d.drop(columns="folder").to_csv(OUT / "stored_files.csv", index=False)
print(d.groupby(["task", "folder", "kind"]).agg(files=("file", "size"), numbers=("numbers", "sum"), files_with_nan=("nan", lambda x: (x > 0).sum()), nan=("nan", "sum"), infinite=("infinite", "sum")).to_string())
print(d[(d.nan > 0) | (d.infinite > 0) | d["where"].str.contains("unreadable")].groupby("folder").head(12)[["file", "numbers", "nan", "infinite", "where"]].to_string(index=False, max_colwidth=220))
