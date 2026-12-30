# Programs written after registration

The plan at https://osf.io/xbmj2 announced that these programs would be written later. They are **not part of the registration**.
Their hashes were recorded only on the computer of the authors before the programs were used (`freeze_*.json`).
They are exact copies; `shasum -a 256 -c SHA256SUMS` checks them. Read the same steps in clear form in `experiments/05` to `08` and `10`.

| File or folder | Content |
|---|---|
| `stage2/` | Grid shift, other sites, metered releases (`run.py`, `analyse.py`), network from another group (`run_2d.py`), wind of the catalog (`wind.py`) |
| `stage3/` | Training experiment: files, training, evaluation, tables, and a second, independent calculation (`recalculate.py`) |
| `CHOICES.md` in both | What the plan had left open, written before the scores (in Russian) |
| `freeze_*.json` | Hashes of programs and tables at that time. Some of the listed tables are not published. |
| `DEVIATIONS.md` | Log of all deviations (in Russian). Notes about the writing of the article at its end were cut. Section S9.7 of the SI gives the deviations in English. |

`stage3/test.py` is in no hash list. The hash of `stage3/recalculate.py` is recorded only in `DEVIATIONS.md`.
License: MIT.
