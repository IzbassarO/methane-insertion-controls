"""Seal of task10/PROTOCOL.md. `make` runs once, before the first new score; the programs of stages 2 and 3 call check() and refuse to start if anything changed.
Run: sh task10/run.sh -m task10.freeze make | check"""
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

from task4a.common import ROOT, sha

HERE = Path(__file__).resolve().parent
OWN = ["PROTOCOL.md", "variants.py", "lists.py", "decide.py", "freeze.py", "run.sh", "stage1/images.py", "stage1/manipulation.py", "stage1/whole_scenes.py", "stage1/compare_findings.py", "stage1/loader_check.py", "stage1/__init__.py", "__init__.py", "stage1/speed.py", "stage1/download.py"]
OTHERS = ["task4a/peaks.py", "task4a/infer.py", "task4a/common.py", "task4a/prepare.py", "task4a/releases.py", "task4a/plume.py", "task4a/analysis.py", "task5a/real.py", "task7a/forward.py", "task7a/experiment.py", "task7a/lattice.py", "task7a/analysis.py", "task7a/results/scenes.csv", "task7a/results/design.csv.gz", "task7a/results/fields.csv", "task7a/results/absorption_lut.npz", "task7a/cache/fields.npz",
          "task3a/common.py", "task3a/prepare.py", "pilot/physics.py", "pilot/detect.py", "task5a/common.py", "task5a/confirm.py", "robust/plumes.py", "task5a/cache/real_scenes.csv", "task4a/results/release_dates.csv", "task4a/results/metered_2024_2025.csv", "task9a/scripts/weights_control.py", "task9a/results/weights_control_scores.csv", "task4a/results/releases_events.csv", "robust/sets.py", "pilot/common.py", "uv.lock", "data/raw/marss2l/validated_images_all.csv", "data/raw/marss2l/validated_images_plumes.csv", "data/raw/marss2l/weights/IMEO_UNEP_MARS-S2L.ckpt",
          *(f".cache/task9a/weights/{n}" for n in ("MARSS2Lnosim_20250605.ckpt", "MARSS2Lnosim_20250605.json", "CH4Net_20250329.ckpt", "CH4Netsim_20250605.ckpt"))]


def digest():
    import marss2l
    import pandas as pd
    many = lambda f: hashlib.sha256("".join(Path(x).name + sha(x) for x in sorted(f)).encode()).hexdigest()
    lists, stage1 = sorted((HERE / "results/lists").glob("*.csv")), sorted((HERE / "results/stage1").glob("*.csv"))
    field = [ROOT / f"task5a/cache/real/{c}.npz" for c in pd.read_csv(HERE / "results/lists/field.csv").code]
    return {f"version of {m}": version(m) for m in ("torch", "numpy", "scipy", "pandas", "marss2l")} | {"machine": platform.platform()} | {f"task10/{f}": sha(HERE / f) for f in OWN} | {str(f.relative_to(ROOT)): sha(f) for f in lists + stage1} | {f: sha(ROOT / f) for f in OTHERS} | {
        "2A input scenes": many([ROOT / f for f in pd.read_csv(ROOT / "task7a/results/scenes.csv").file]), "2B field scenes": many(field), "marss2l package": many(f for k in ("*.py", "*.json") for f in Path(marss2l.__file__).parent.rglob(k)), "ESA response files": many((ROOT / "task7a/cache/spectro/psf").rglob("*B1[12].csv")),
        "release scenes": many((ROOT / "task4a/cache/release_scenes").glob("*.npz")), "wind at the releases": many((ROOT / "task4a/cache/stanford").glob("*_wind+meteorological_data.csv"))}


def check():
    old, new = json.loads((HERE / "freeze.json").read_text())["sha256"], digest()
    bad = [k for k in old if old[k] != new.get(k) and k != "machine"]  # an update of the system is recorded, not refused
    if bad: raise SystemExit(f"changed after the freeze: {bad}")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        assert not (HERE / "freeze.json").exists(), "already frozen"
        assert not list((HERE / "cache").rglob("*scores*")) and not list((HERE / "results").rglob("*scores*")), "scores exist"
        (HERE / "freeze.json").write_text(json.dumps(dict(frozen=time.strftime("%Y-%m-%dT%H:%M:%S%z"), new_scores_at_that_moment=0, sha256=digest()), indent=1))
        print((HERE / "freeze.json").read_text())
    else:
        check(); print("unchanged since the freeze")
