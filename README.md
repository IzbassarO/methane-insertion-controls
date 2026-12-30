# Controls without methane for satellite plume detectors

Networks that find methane plumes in Sentinel-2 images are usually tested on simulated plumes inserted into real images. This
repository holds the code, image lists and result tables of a study that asks what such a test measures. It inserts the same
plumes in four ways and also inserts texture without any methane. In the images we used, bands B11 and B12 were interpolated
from 20 m pixels to 10 m. A plume inserted at 10 m leaves a pattern that this interpolation cannot produce. The main detector we
tested responds to that pattern even without methane, so detection rates from 10 m insertion can be too high.

Article: *Simulated Plumes Can Overstate Satellite Methane Detection: Sentinel-2 Networks Respond to Insertion Texture without Methane*
(M. Sissenbay, I. Orynbassar, G. Shakulikova, Y. Gilazhov; manuscript, 2026). Registered plan: https://osf.io/xbmj2 (public).

## Folders

| Folder | Content |
|---|---|
| `src/insertion_controls/` | Library: insertion of plumes (`forward`, `injection`), split into grid-compatible and incompatible parts (`projection`), detectors, statistics |
| `experiments/` | One folder per experiment; numbers in script names give the order |
| `scripts/` | Figures, tables, number check, downloads |
| `data/` | Image lists, results, values behind each figure. [data/README.md](data/README.md) explains every column. |
| `registered/` | Exact copies of the files fixed before scoring, with their hashes. [What is withheld and why](registered/WITHHELD.md) |
| `post_registration/` | Programs written **after** registration; not part of it |
| `patches/` | Correction of one error in the package marss2l 0.2.14 |
| `examples/`, `tests/` | Two small examples; tests |
| `docs/NUMBERS_REPORT.md` | Numbers of the article compared with the stored results, with a list of those that could not be compared |

Start with [examples/minimal_control.py](examples/minimal_control.py), then `src/insertion_controls/forward/instrument.py` (equations 1-4) and
`src/insertion_controls/projection/grid.py` (equation 5).

## Install and run

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed. Run everything from this folder.

```sh
uv sync                                          # enough for the commands in this block
uv run python examples/minimal_control.py        # made-up image, no downloads
uv run python examples/test_your_detector.py     # controls for a detector of your own
uv run pytest
uv run python scripts/make_figures.py            # all figures -> work/figures
uv run python scripts/make_tables.py             # tables of the SI -> work/tables
```

These commands were run on one Mac (Apple silicon). Without downloads, `make_figures.py` draws 13 of the 17 figures and skips four with a
message: Figures 1, 4 and S5 need prepared images of five scenes, Figure S1 needs map outlines. The table-of-contents graphic, which is not
among the 17, needs the same images as Figure 4. The figure scripts write `data/source_data/` again, and the scripts in
`experiments/` write `data/results/` again; `git diff` shows changes. To get the missing input:

```sh
uv sync --all-extras
uv run python scripts/download/natural_earth.py  # Figure S1
# Figures 1, 4, S5: see docs/REPRODUCE.md
```

## Test your own detector

`control_images` in [src/insertion_controls/controls.py](src/insertion_controls/controls.py) makes five versions of one image: nothing added,
10 m injection, sensor-consistent injection, compatible texture and incompatible texture. The last two contain no methane.

```python
images, mask = control_images(image, column, scene)
for name, version in images.items():
    print(name, my_detector(version, reference))     # count hits inside `mask`
```

- `image`: bands B2, B3, B4, B8, B11, B12 as integers (reflectance x 10,000), 200 x 200 pixels of 10 m, without a plume.
- B11 and B12 must be a bilinear interpolation from 20 m pixels, as in the MARS-S2L archive. Other images are refused with a message.
- `column`: methane in mol/m2, placed with `place_field`. `scene`: satellite and zenith angles.

If the detector finds the incompatible texture much more often than the compatible one, it responds to the way of insertion. Copy
[examples/test_your_detector.py](examples/test_your_detector.py) and replace the two functions marked `REPLACE THIS`.

## Where each result comes from

Scripts are in `experiments/`, tables in `data/results/` under the same folder name. Figure N is drawn by `scripts/figures/figure_N_*.py`;
its values are in `data/source_data/Figure_N*.csv`.

| Folder | Figures and tables | Fixed before scoring? |
|---|---|---|
| `00_archive_checks` | Section S2 | no hypotheses |
| `01_injection_pathways` | Figures 1, 2, S2-S4; Tables S3-S7 | **yes, without external registration** |
| `02_metered_releases` | Figure 3a-b; Tables S8, S17 | **registered at OSF**; observed shares were known before. Table S8 is an earlier, exploratory comparison |
| `03_cataloged_overpasses` | Figures 3c, S10; Table S12 | two hypotheses, without external registration; the rest is descriptive |
| `04_texture_controls` | Figures 1, 4, S5-S7; Table S9 | no, exploratory |
| `05_grid_shift` | Figure 5a; Table S15 | **registered at OSF**; five of ten conditions had been scored before |
| `06_other_sites` | Figure 5b; Tables S14 (H1-H3), S16 | **registered at OSF** |
| `07_released_versions` | Figures 5c, 6; Table S10 | exploratory; the reading of the outcome was fixed |
| `08_training` | Figures 5c-d; Tables S14 (H4-H6), S18-S20 | **registered at OSF** |
| `09_reference_replacement` | Figures S8, S9, S11; Tables S11, S13 | part of the hypotheses, without external registration |
| `10_other_network` | Section S9.6 | no, exploratory |

Figure S1 and Tables S1 and S2 come from `data/image_lists/`. Table S6 also uses 03 and 09, Tables S11 and S13 also use 02 and 03, and the values of
Figures 3c and S10 are written by a script in 09. `registered/` also holds earlier code of experiments that were not registered, because the
registered programs use it.

## What can be repeated

- **From this repository alone:** the figures named above, the tables of the SI except S18 and S21, and most statistics from stored scores.
- **With public downloads (up to about 28 GB):** insertion, scoring and training. We compared the rewritten programs with the original
  ones on small samples; **the full scoring and the training were not run again** with them. See [docs/REPRODUCE.md](docs/REPRODUCE.md).
- **Not from this repository:**
  - The 95% intervals and p values of H1-H3 (other sites). Spatial groups are not published there, because they would help to locate places
    of the Carbon Mapper catalog. The shares can be recomputed.
  - Shares and intervals for the overpasses near cataloged plumes (experiment 03, parts of 09). Only final tables are published.
  - The exact selection of the overpasses near cataloged plumes. Rows of the catalog may not be redistributed, and the public catalog changes.
  - Downloads and scores of all images of experiment 06. The lists of its sites are withheld, because they would help to locate the same places.
    The registered list has 151 archive sites; two of them were lost when images were excluded, so the article counts 149.

## How this code was made

The code of the study was rewritten and documented for this repository with Claude Code (Anthropic). The authors checked it and are
responsible for it. Some of the registered documents are in Russian; the English plan is in [registered/osf/](registered/osf/).

## Licenses

Code: MIT. `data/` and the tables in `registered/`: CC BY-NC-SA 4.0, because they derive from MARS-S2L. `registered/task4a/results/release_dates.csv`:
CC BY 4.0. `patches/`: LGPL-3.0-or-later.

The figures of the article are not stored here. The image of band B12 in Figures 4a, S5 and the table-of-contents graphic comes from
Copernicus Sentinel-2 Level-1C data. The network output maps were calculated with the weights of MARS-S2L and the B12 reductions with
its images; the developers distribute both under CC BY-NC-SA 4.0.

Details and sources: [LICENSE-DATA.md](LICENSE-DATA.md).

## How to cite

Please cite the article and this repository; see [CITATION.cff](CITATION.cff). For the data of others, cite the sources in [LICENSE-DATA.md](LICENSE-DATA.md).
