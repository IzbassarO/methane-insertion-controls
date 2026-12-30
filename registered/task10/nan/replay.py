"""Runs the analyses of older tasks again in a disposable copy (task10/cache/replay, copy-on-write, no extra disk space) under watch.c and compares every table they write with the stored one.
In the copy the memory of every matrix product is filled with NaN first, so a product that can leave NaN does so every time. No network: a call of any torch module and every internet connection raise.
Run: sh task10/run.sh -m task10.nan.replay build | control | clone | one <module or file> [args] | all [task] | own"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
COPY, LIB, LOGS = ROOT / "task10/cache/replay", ROOT / "task10/cache/watch/watch.dylib", ROOT / "task10/cache/watch/logs"
PARTS = ["task3a", "task4a", "task5a", "task7a", "task7b", "task9a", "pilot", "robust", "results", "task6a", ".cache/task9a", ".venv"]
SIGNED = re.compile(r"plume_download_\d")  # tables with signed links stay out of the copy

INNER = r"""
import runpy, socket, sys
def no(*a, **k): raise RuntimeError("BLOCKED: the replay may not use the network")
socket.socket.connect = no
import torch
torch.nn.Module.__call__ = no
sys.argv = sys.argv[1:]
t = sys.argv[0]
runpy.run_path(t, run_name="__main__") if t.endswith(".py") else runpy.run_module(t, run_name="__main__", alter_sys=True)
"""


def build():
    """Compiles watch.c; the first line of replay_*.csv is not touched, the SHA-256 of source and program go to results/nan/watcher.csv."""
    import hashlib
    LIB.parent.mkdir(parents=True, exist_ok=True); cmd = ["/usr/bin/cc", "-O2", "-dynamiclib", "-framework", "Accelerate", "-o", str(LIB), str(HERE.with_name("watch.c"))]; subprocess.run(cmd, check=True)
    from task10.nan.conditions_out import OUT
    (OUT / "watcher.csv").write_text("file,sha256\n" + "".join(f"{f.name},{hashlib.sha256(f.read_bytes()).hexdigest()}\n" for f in (HERE.with_name("watch.c"), LIB)))


def env(log, extra=""):
    keep = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | (dict.fromkeys(("HOME", "TMPDIR", "TORCH_HOME", "XDG_CACHE_HOME", "HF_HOME"), str(COPY / "task7b/work")) if "task7b" in extra else {})
    return keep | dict(DYLD_INSERT_LIBRARIES=str(LIB), NAN_LOG=str(log), PYTHONPATH=":".join(x for x in (extra, str(COPY), str(ROOT / ".venv/lib/python3.12/site-packages")) if x))


def clone():
    assert not COPY.exists(), "the copy exists"
    todo = [ROOT / p for p in PARTS] + [f for f in (ROOT / "data").iterdir() if f.name != "raw"] + [f for f in (ROOT / "data/raw").iterdir() if not SIGNED.search(f.name)] + [f for f in ROOT.iterdir() if f.is_file() and f.suffix in (".lock", ".toml", ".md")]
    for f in todo:
        if f.is_symlink() or not f.exists(): continue
        (COPY / f.relative_to(ROOT)).parent.mkdir(parents=True, exist_ok=True); subprocess.run(["/bin/cp", "-cR", str(f), str(COPY / f.relative_to(ROOT))], check=True)


def totals(log):
    out = {}
    for x in (log.read_text().splitlines() if log.exists() else []):
        x = x.split("\t")
        if x[1] == "total": out[x[2]] = [a + int(b) if i < 4 else max(a, int(b)) for i, (a, b) in enumerate(zip(out.get(x[2], [0] * 5), x[3:]))]
        elif x[1].startswith(("NOT", "NaN")): out.setdefault("noted in the log", [0] * 5)[2 if x[1].startswith("NOT") else 3] += 1  # also helpers that never reach their normal end
    return out  # routine -> calls, calls of the faulty size, results with NaN from finite input, results with NaN from input with NaN, longest result


def one(target, *args, extra=""):
    name = re.sub(r"\W+", "_", "_".join([target, *args])); LOGS.mkdir(parents=True, exist_ok=True); log, text = LOGS / f"{name}.log", LOGS / f"{name}.txt"
    log.unlink(missing_ok=True); before = {f: f.stat().st_mtime_ns for f in COPY.rglob("*") if f.is_file()}; t = time.time()
    with text.open("w") as o: code = subprocess.run([sys.executable, "-c", INNER, target, *args], cwd=COPY, env=env(log, extra), stdout=o, stderr=subprocess.STDOUT).returncode
    new = [f for f in COPY.rglob("*") if f.is_file() and before.get(f) != f.stat().st_mtime_ns and "/home/" not in str(f) and f.suffix != ".pyc"]
    return dict(target=" ".join([target, *args]), code=code, seconds=round(time.time() - t), blocked="BLOCKED" in text.read_text(), products=totals(log), files=[str(f.relative_to(COPY)) for f in new], last=text.read_text().strip().splitlines()[-1:][0][:200] if text.read_text().strip() else "")


def control():
    """The watcher must see the fault in a product that has it, and must stay silent for the same product in float64 and for einsum."""
    LOGS.mkdir(parents=True, exist_ok=True); f = LOGS / "control.py"
    f.write_text("import numpy as np, sys\nr=np.random.default_rng(0); A=np.asfortranarray(r.random((20001,320)).astype(sys.argv[1])); x=r.random(320).astype(sys.argv[1])\ny=A@x if sys.argv[2]=='at' else np.einsum('ij,j->i',A,x)\nprint(int((~np.isfinite(y)).sum()))\n")
    for t, how in (("float32", "at"), ("float64", "at"), ("float32", "einsum")):
        log = LOGS / "control.log"; log.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, str(f), t, how], env=env(log), capture_output=True, text=True); print(t, how, "| NaN in the result:", r.stdout.strip(), r.stderr[-300:], "| watcher:", totals(log))


S7, V7, S9 = "task7b/statistics7.py", "task7b/tests/verify_independent.py", "task9a/scripts/"
TARGETS = [["task4a.analysis", "dev"], ["task4a.analysis", "test"], ["task4a.power"], ["task4a.verify", "test"], ["task4a.verify", "test", "packed"], ["task4a.releases"], ["task4a.releases", "local"], ["task4a.figures", "test"],
           ["task5a.past"], ["task5a.robustness"], ["task5a.misses"], ["task5a.physics", "closure"], ["task5a.physics", "releases"], ["task5a.physics", "amplitude"], ["task5a.gap"], ["task5a.power"], ["task5a.confirm", "analyse", "dev"], ["task5a.confirm", "analyse", "new"], ["task5a.verify"],
           ["task5a.real", "analyse"], ["task5a.posthoc"], ["task5a.real_signal"], ["task5a.real_signal", "summary"], ["task5a.practice"], ["task5a.real_posthoc"], ["task5a.audit"], ["task5a.figures"],
           ["task7a.absorption"], ["task7a.fields"], ["task7a.physics"], ["task7a.experiment", "design"], ["task7a.analysis"], ["task7a.posthoc"], ["task7a.lattice", "analyse"], ["task7a/verify/recompute.py"], ["task7a/verify/compare.py"], ["task7a/verify/artefact/predict.py", "60"], ["task7a/verify/artefact/verify.py"], ["task7a/verify/artefact/generalise.py"], ["task7a/verify/artefact/mechanism.py", "76"], ["task7a/verify/artefact/training_like.py"], ["task7a.figures"],
           ["task7b/tests/test_mbmp.py"], ["task7b/tests/replay.py"], ["task7b/tests/offline_bootstrap.py"], [S7, "TAB"], [S7, "X"], ["task7b/operations.py", "TAB"], ["task7b/operations.py", "X"], [V7, "TAB"], [V7, "X"], ["task7b/diagnose.py"], ["task7b/meter.py"], ["task7b/rangecheck.py"], ["task7b/referral.py"], ["task7b/gap.py"], ["task7b/window.py"], ["task7b/fieldcheck.py", "BX"], ["task7b/joint.py", "TABX"], ["task7b/calibration_sets.py"], ["task7b/figures.py"],
           *([S9 + x + ".py"] for x in ("verify_statistics", "revision_numbers", "fig1_map", "fig2_pathways", "fig3_primary", "fig4_texture", "fig5_weights", "fig6_operations", "figS6_references", "si_figures", "si_tables", "evidence", "check_text")), [S9 + "weights_control.py", "analyse"]]


def differ(f):
    """Largest difference of a table written by the replay from the stored one; None: nothing to compare."""
    import numpy as np
    import pandas as pd
    a, b = COPY / f, ROOT / f
    if not b.exists(): return "no stored file"
    if a.read_bytes() == b.read_bytes(): return "identical"
    if a.suffix not in (".csv", ".npz", ".json"): return "picture or text"
    if a.suffix == ".json":
        flat = lambda x: [z for y in (x.values() if isinstance(x, dict) else x) for z in flat(y)] if isinstance(x, (dict, list)) else [x]
        x, y = flat(json.loads(a.read_text())), flat(json.loads(b.read_text())); num = lambda z: np.array([u for u in z if isinstance(u, (int, float))], float); pairs = [(num(x), num(y))]
        if [u for u in x if isinstance(u, str)] != [u for u in y if isinstance(u, str)]: return "other text"
    elif a.suffix == ".npz": x, y = np.load(a), np.load(b); pairs = [(x[k], y[k]) for k in y.files if x[k].dtype.kind in "fiub"]
    else:
        x, y = pd.read_csv(a), pd.read_csv(b)
        if len(x) != len(y) or list(x) != list(y): return f"other shape {x.shape} {y.shape}"
        words = [c for c in y if y[c].dtype.kind not in "fiub"]
        if not x[words].astype(str).equals(y[words].astype(str)): return "other text"
        x, y = x.drop(columns=words), y.drop(columns=words); pairs = [(x.to_numpy(float), y[list(x)].to_numpy(float))]
    if any(p.shape != q.shape or (np.isnan(p.astype(float)) != np.isnan(q.astype(float))).any() for p, q in pairs): return "other shape or other empty cells"
    return max((float(np.nanmax(np.abs(p.astype(float) - q.astype(float)), initial=0)) for p, q in pairs), default=0.)


def all(which=""):
    import pandas as pd
    from task10.nan.conditions_out import OUT
    rows, files = [], []
    for t in TARGETS:
        if which not in t[0]: continue
        r = one(*t, extra=f"{COPY}/task7b:{COPY}/task7b/tests" if "task7b/" in t[0] else str(COPY / "task9a/scripts") if S9 in t[0] else "")
        c = {f: differ(f) for f in r["files"]}; num = [x for x in c.values() if isinstance(x, float)]; P = r["products"]; g = lambda k, i: P.get(k, [0] * 5)[i]
        rows.append(dict(target=r["target"], finished=r["code"] == 0, stopped_at_network=r["blocked"], seconds=r["seconds"], float32_matrix_vector=g("numpy sgemv", 0) + g("scipy sgemv", 0) + g("torch sgemv", 0), of_faulty_size=g("numpy sgemv", 1) + g("scipy sgemv", 1) + g("torch sgemv", 1),
                         float64_matrix_vector=g("numpy dgemv", 0), float32_matrix_matrix=g("numpy sgemm", 0), float64_matrix_matrix=g("numpy dgemm", 0), nan_created=g("noted in the log", 2), nan_came_in=g("noted in the log", 3), files_written=len(c), identical=sum(x == "identical" for x in c.values()), largest_difference=max(num, default=0. if "identical" in c.values() else None), last_line="" if r["code"] == 0 else r["last"]))
        files += [dict(target=r["target"], file=f, compared_with_stored=x) for f, x in c.items()]
        print({k: v for k, v in rows[-1].items() if v not in (0, 0., "", False)}, [f for f, x in c.items() if x not in ("identical", "picture or text") and not (isinstance(x, float) and x < 1e-9)][:6], flush=True)
        name = f"replay{'_' + which.replace('/', '') if which else ''}"; pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False); pd.DataFrame(files).to_csv(OUT / f"{name}_files.csv", index=False)


def own():
    """The code of Task 10 itself under the watcher, in place: these modules write nothing."""
    import pandas as pd
    rows = []
    for m in ("task10.decide", "task10.variants", "task10.pair"):
        log = LOGS / f"{m}.log"; log.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, "-c", INNER, m], cwd=ROOT, env=env(log) | dict(PYTHONPATH=os.environ["PYTHONPATH"]), capture_output=True, text=True); P = totals(log)
        rows.append(dict(module=m, passed=r.returncode == 0, float32_matrix_vector=sum(P.get(k, [0])[0] for k in ("numpy sgemv", "scipy sgemv", "torch sgemv")), of_faulty_size=sum(P.get(k, [0, 0])[1] for k in ("numpy sgemv", "scipy sgemv", "torch sgemv")), nan_created=sum(v[2] for v in P.values()), products=sum(v[0] for v in P.values()))); print(rows[-1], r.stderr[-300:])
    from task10.nan.conditions_out import OUT
    pd.DataFrame(rows).to_csv(OUT / "own_code.csv", index=False)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "one": print(json.dumps(one(*a[1:], extra=str(COPY / "task7b") if "task7b/" in a[1] else ""), indent=1))
    else: globals()[a[0]](*a[1:])
