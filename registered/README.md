# Registered files

These files are exact copies of what was fixed on 26 December 2026, before the new scores were computed. The plan was
registered at https://osf.io/xbmj2, which is public. Nothing here was edited, so the code is dense and some comments are in Russian.
Paths inside these files are those of the original project and do not exist here. The plan and some notes are in
Russian; `osf/` has the English plan. **To read or run the method, use `src/` and `experiments/`.** This folder is the proof of what was fixed.

Check the copies (from this folder): `shasum -a 256 -c --ignore-missing SHA256SUMS`. It skips the 18 files that cannot be published;
see [WITHHELD.md](WITHHELD.md). The hash of the plan is `d16f6565028792ddb89de5f96fc80566a3074e1998b5c1b0e65411a92a56b34e`.

Five of the ten conditions in the grid shift experiment had been scored before registration (Section S9.2 of the SI). The programs
that ran the networks, the training and the evaluation were written after it and are in [post_registration/](../post_registration).

## Folders

| Folder | Content | Section of the article |
|---|---|---|
| `osf/` | The four files at OSF: plan in English (md, pdf), plan in Russian (the version that counts), list of hashes | Statistics and Registration; S9.1 |
| `task10/` | Plan, image lists, textures, decision rules, checks before scoring | S9 |
| `task10/stage1/` | Tests of the archive before scoring: interpolation, methane maps, properties of the textures | S2, S9 |
| `task10/nan/`, `NAN_REPORT.md` | Tests of a fault of NumPy on this computer, where a matrix product could return values that are not finite. All programs stop at such a value. | not in the article |
| `task10/results/lists/` | Image lists: `grid` (grid shift), `releases` (metered releases), `train`, `val`, `test` (training) | S9.2, S9.4, S9.5 |
| `pilot/`, `robust/`, `task3a/` | Early helper code that later programs import | none |
| `task4a/` | Reference images at 209 sites, first comparison with metered releases | S1.2, S8.2, S8.5 |
| `task5a/` | Reference images at 133 sites, overpasses near cataloged plumes | S1.4, S8.7, S8.8 |
| `task7a/` | Forward model, four insertion pathways, texture controls | Simulated Plumes and Injection Pathways; S3-S6, S8.1, S8.3 |
| `task9a/` | Released versions trained with and without simulated plumes | S8.4 |

## Old names and names in the article

| Registered name | Name in the article |
|---|---|
| `A10`, `A` | 10 m injection |
| `D10psf`, `D` | 10 m response |
| `B20`, `B` | 20 m averaging |
| `C20psf`, `C` | sensor-consistent |
| `noise_off` / `noise_on` | incompatible / compatible texture |
| `PA`, `PD` | grid-compatible part of 10 m injection, of 10 m response |
| `offA` | grid-incompatible part of 10 m injection |
| `none`, `blank`, `zero dose` | nothing added |
| `N`, `D10`, `C20` (training) | no insertion, 10 m insertion, 20 m-grid insertion |
| `2A`, `2B`, `2C`, `2D`, stage 3 | grid shift, other sites, metered releases, network from another group, training |
| `lattice` | 20 m grid |
| `cluster` | wind regime or release case of the plume field |
| `group` | spatial group (50 km) |
| `best1`, `mean5` | best single reference, mean of five scores |
| `field` (list), `place` | images near cataloged plumes, place of a cataloged plume |

`src/insertion_controls/names.py` holds the same translation as code.
Group numbers in `task10/results/lists/grid.csv`, `test.csv` and `task9a/results/weights_control_scores.csv` are the original ones and
concern only sites of the MARS-S2L archive. Tables in `data/` use other, random codes.

## Licenses

Code: MIT. The function `_sample_window` in `task10/variants.py` corrects a function of marss2l and may be used under LGPL-3.0-or-later.
Tables: CC BY-NC-SA 4.0, because they derive from MARS-S2L. `task4a/results/release_dates.csv` derives only from the Stanford data and
Sentinel-2: CC BY 4.0. `task10/results/lists/releases.csv` and `task4a/results/releases_events.csv` combine MARS-S2L with the Stanford data
(Reuland et al., https://doi.org/10.25740/qh001qt3946, CC BY 4.0).
