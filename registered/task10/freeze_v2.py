"""Seal of task10/PROTOCOL_v2.md: everything of the first seal (which stays as it is), the first version itself, the new code and tables, the downloaded files of 2B and the images of 2021-2022 for 2C.
`make` runs once, before the first new score. The programs of stages 2 and 3 start with check(): it refuses to go on if a sealed file changed, is missing or a new one stands beside it, and it switches on the stop at values that are not finite.
Run: sh task10/run.sh -m task10.freeze_v2 make | check"""
import hashlib
import json
import re
import sys
import time

from task4a.common import ROOT, chip_path, sha
from task10 import freeze

HERE, SEAL = freeze.HERE, freeze.HERE / "freeze_v2.json"
OWN = ["PROTOCOL_v2.md", "NAN_REPORT.md", "pair.py", "finite.py", "finite_test.py", "freeze_v2.py", "download_2b.py", "freeze.json", *(f"nan/{f}" for f in ("__init__.py", "conditions_out.py", "conditions.py", "sizes.py", "border.py", "rule.py", "watch.c", "replay.py", "stored.py"))]
RESULTS = {"stored_checks", "stage1", "lists", "lists_v2", "v2", "nan", "nan_after_seal", "after_seal"}


def images_old():
    """2C: hosts of 2021-2022; stage 3: the real releases of 2021-2022; with their earlier blank dates, by the rules of task4a/releases.py. The images of 2024-2025 are in the first seal."""
    import pandas as pd
    from task4a import releases as rl
    r = pd.read_csv(HERE / "results/lists/releases.csv"); e, _ = rl.old_events()
    b, need = e[(e.status == "blank") & (e.clear >= .95)].assign(date=lambda x: pd.to_datetime(x.day)), set()
    for h in e[e.event.isin(r[r.source == "2021-2022"].host) | e.event.astype(str).str.fullmatch(r"C\d+")].itertuples():
        day = pd.Timestamp(h.day); q = b[(b.site == h.site) & (b.date < day) & (b.date >= day - pd.Timedelta(days=rl.DAYS))].sort_values("date", ascending=False).head(rl.N_REF)
        need |= {h.s2path, h.mask, *q.s2path, *q["mask"]}
    return sorted(need)


def digest():
    import pandas as pd
    from task10.stage1.images import find
    one = lambda f: sha(f) if f.exists() else "missing"
    many = lambda files, where: hashlib.sha256("".join(f + sha(where(f)) for f in files).encode()).hexdigest()
    old = images_old(); files = pd.read_csv(HERE / "results/lists_v2/archive_files.csv").query("fits").file
    tables = sorted(f for d in ("v2", "lists_v2", "nan") for f in (HERE / "results" / d).glob("*.csv"))
    return freeze.digest() | {f"task10/{f}": one(HERE / f) for f in OWN} | {str(f.relative_to(ROOT)): sha(f) for f in tables} | {f"2B archive files ({len(files)})": many(files, find), f"images of 2021-2022 for 2C and stage 3 ({len(old)})": many(old, chip_path), "results/dev_inventory.csv": sha(ROOT / "results/dev_inventory.csv")}


KNOWN = {"input/figures/data/fig4a_metered_classes.csv", "input/figures/data/figS_equal_peak.csv", "results/stored_checks/equal_peak_shares.csv", "results/stored_checks/release_classes.csv", "results/stored_checks/release_overpasses.csv",  # results of older tasks
         "results/nan/rule.csv"}  # "found": NaN found by the test of the library
KINDS = {"", ".py", ".md", ".json", ".csv", ".tsv", ".txt", ".log", ".pdf", ".sh", ".c", ".dylib", ".tag", ".lock"}


def suspects():
    """Files of task10 that could hold a score or an output of a network, by kind, name and head of the table; downloaded images must be on a list. This is a search, not a proof: a number in a text file is not noticed."""
    import pandas as pd
    lists = [pd.read_csv(HERE / "results" / f).astype(str) for f in ("lists_v2/archive_files.csv", "stage1/train_images_300.csv", "stage1/train_maps_300.csv")]
    listed, out = {x.split("/")[-1] for d in lists for c in d for x in d[c].dropna() if x.endswith(".tif")}, [f"results/{x.name}" for x in (HERE / "results").iterdir() if x.name not in RESULTS]
    for x in HERE.rglob("*"):
        name = str(x.relative_to(HERE))
        if not x.is_file() or name in KNOWN: continue
        if name.startswith("cache/chips/"): bad = x.name not in listed
        else: bad = x.suffix.lower() not in KINDS or "scores" in x.name.lower() or x.suffix in (".csv", ".tsv") and re.search(r"\b(scores?|localized|alarm|alert|detections?|found|inside|probabilit\w*)\b", x.open(errors="replace").readline().lower())
        if bad: out.append(name)
    return out


def check():
    freeze.check()
    old, new = json.loads(SEAL.read_text())["sha256"], digest()
    bad = [k for k in old if old[k] != new.get(k) and k != "machine"] + [f"{k} (new)" for k in new if k not in old]
    if bad: raise SystemExit(f"changed after the second freeze: {bad}")
    from task10.finite import install
    install()


if __name__ == "__main__":
    if sys.argv[1] == "make":
        assert not SEAL.exists(), "already frozen"
        assert not suspects(), f"files that could hold a score: {suspects()[:5]}"
        freeze.check()
        d = digest(); first = json.loads((HERE / "freeze.json").read_text()); assert "missing" not in d.values() and all(d[k] == v for k, v in first["sha256"].items() if k != "machine")
        SEAL.write_text(json.dumps(dict(version=2, frozen=time.strftime("%Y-%m-%dT%H:%M:%S%z"), first_version_frozen=first["frozen"], files_that_could_hold_a_score=0, declared_network_runs_since_the_first_version=0, sha256=d), indent=1))
        print(len(d), "entries")
    elif sys.argv[1] == "suspects": print(suspects())
    else:
        check(); print("unchanged since the second freeze; the stop at values that are not finite is on")
