"""Folder of the tables of task10/nan. After the second seal the sealed tables are never written again."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / ("results/nan_after_seal" if (HERE / "freeze_v2.json").exists() else "results/nan")
OUT.mkdir(parents=True, exist_ok=True)
