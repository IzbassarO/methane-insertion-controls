# How to repeat the calculations

The figures and tables can be made from the stored results, see [README.md](../README.md). This page is for readers who want to
insert plumes, run the networks or repeat the training.

**What was run.** We ran the study once with the original programs. The programs here are rewritten for readability. They were compared
with the stored results, but the steps that use a network only on samples (see the last section). Nobody has repeated the whole study
with them.

## Before you start

```sh
uv sync --all-extras
```

- Run all commands from the folder of the repository, for example `uv run python experiments/01_injection_pathways/3_score.py`.
- Downloads and intermediate files go to `work/`, which may be a link to a large disk.
- **The scripts overwrite the tables in `data/`.** Use `git diff` to see what changed and `git restore data` to go back.
- The networks run on the graphics processor of a Mac (Apple silicon) or, elsewhere, on the CPU. NVIDIA cards are not used without a
  change of `DEVICE` in `src/insertion_controls/detectors/marss2l.py`. Other hardware can change scores in the last digits.

## Downloads

| What | Size | License | Script in `scripts/download/` |
|---|---|---|---|
| MARS-S2L: two index tables, four networks | 0.75 GB | CC BY-NC-SA 4.0 | `mars_s2l.py` |
| MARS-S2L: images of the 374 sites | 4.0 GB | same | none: `prepare_listed_sites.py` loads them (see below) |
| MARS-S2L: images for the training | 15.5 GB | same | `mars_s2l.py training` |
| Simulated plumes: MethaNet, MicroHH, WRF-LES | 5.3 GB | CC BY 4.0 (WRF-LES: see the script) | `plume_fields.py` |
| HITRAN lines, solar spectrum, atmosphere, instrument response | 0.1 GB | terms of each source, see the script | `instrument_and_spectroscopy.py` |
| CH4UNet, a network of another group | 0.12 GB | CC BY 4.0 | `other_network.py` |
| Map outlines (Figure S1) | 2.4 MB | public domain | `natural_earth.py` |

Metered releases (1.6 GB, CC BY 4.0) and Level-1C images are downloaded by the scripts of experiments 02 and 03. Each download script
compares the files with the digests of the files used in the study. We did not download the large files again with these scripts: we
checked that the addresses answer and that our copies have the listed digests. The HITRAN server did not answer on that day. If a
server fails, `instrument_and_spectroscopy.py` keeps the other files and prints what to fetch by hand.

## Shortest way to Figures 1, 4 and S5

These figures show five scenes. The commands need all simulated plumes, but only 70 image files (35 MB) and the index (94 MB).
Keep the order: the second script creates the folder that the third one writes to.

```sh
uv run python scripts/download/plume_fields.py
uv run python scripts/download/instrument_and_spectroscopy.py
uv run python experiments/01_injection_pathways/build_plume_fields.py
uv run python experiments/01_injection_pathways/prepare_listed_sites.py examples
uv run python experiments/04_texture_controls/example_scenes.py
uv run python experiments/04_texture_controls/example_scenes_b12.py
uv run python scripts/make_figures.py 1 4 S5 TOC
```

Here only the files in `instrument_response/` are needed from the second script, so a HITRAN failure does not matter. The fifth script
loads the published network (0.16 GB) and stops if a score or decision differs from the stored one. The sixth script reads
band B12 of the five scenes from the Copernicus Level-1C products in a public Google Cloud bucket, for the grey images in Figures 4a and S5, and
stops if a pixel differs from the MARS-S2L archive by more than 1 digital number. We ran the last four commands with local copies of the other
downloads: the scores were identical to the stored ones.

## Images of all 374 sites

Experiments 01, 04, 05, 07, 10 and parts of 00 and 08 use the same prepared images. After the first three commands above, run

```sh
uv run python experiments/01_injection_pathways/prepare_listed_sites.py
```

It reads the published list of sites and stops if an image differs from the one used in the study. In our test all 374 agreed. You do
not need `1_select_sites.py` and the two selection scripts of experiment 09. They show how the sites were chosen and need inputs that
are not in the repository: the starting number of a random selection, `earlier_sites.csv` (MARS-S2L sites used in our earlier work) and the overpasses of experiment 03.

## Experiments

"Tables only" means that the script needs nothing but this repository. Numbers in file names give the order.

| Experiment | Scripts that need downloads | Tables only | Not public |
|---|---|---|---|
| 01 injection | `3_score` (331,000 network runs), `build_absorption_table` (HITRAN), `build_plume_fields`, `measure_instrument_response`, `check_injected_mass`, `test_resampling_to_level_1c` | `2_design_runs`, `4_analyse`, `fit_detection_curves` | input of `1_select_sites` |
| 02 metered releases | `1_download_releases`, `2_read_images`, `4_predict` (23,280 runs) | `5_compare`, `observed_by_rate`, `summarize_observed` | `3_score_observed` needs the scores of the calibration sites (experiment 09) |
| 03 cataloged overpasses | none | none | everything: rows of the Carbon Mapper catalog |
| 04 texture controls | `1_score`, `equal_peak`, `insertion_routine`, `wide_gaussian_plume`, `example_scenes`, `example_scenes_b12` | `2_analyse`, `equal_peak tables` | |
| 05 grid shift | `2_texture_amplitudes`, `3_score` | `4_analyse` | input of `1_draw_image_lists` |
| 06 other sites | none | `recompute_shares` | `1_download_images`, `2_prepare_and_score`, `3_analyse`, `catalog_wind`: lists of images, places and spatial groups |
| 07 released networks | `1_score` | `2_analyse`; `later_checks`, `later_values` (they copy the rows that need more) | coordinates for nine rows of `later_checks` |
| 08 training | `1_download_images`, `2_check_insertion_pairs`, `3_train` (about 30 hours), `4_score`, `training_examples` | `5_analyse`, `later_checks` | trained weights; repeat `3_train` to get them |
| 09 replaced references | none | `values_of_figures_3c_and_s10` | the lists of the calibration sites and of experiment 03; all other scripts depend on them |
| 10 other network | `score` | `analyse` | |
| 00 archive checks | `test_interpolation`, `methane_maps_outside_grid`, `texture_outside_grid`, `training_insertions_outside_grid` | | `draw_samples` preferred files that were on our disk, so it draws other images elsewhere |

Notes

- **01:** without downloads you can insert plumes into your own images: the absorption table and the widths of the instrument response are in
  `data/`. `measure_instrument_response.py` and `build_absorption_table.py` made them and need the downloads.
- **02:** `4_predict` needs `1_download_releases` and `2_read_images`, and `plume_fields.npz`. `2_read_images` also loads a small cloud
  detection network. The public image catalog can change, so compare the new `release_overpasses.csv` with the stored one.
  A run from nothing stops in one place: `3_score_observed` and `4_predict` take the names of the overpasses of 2021-2022 from the stored table
  `scores_metered_overpasses.csv`, which `3_score_observed` itself writes. `08/4_score` reads the same names. Keep the stored table.
- **03:** you can download the catalog yourself and start `1_select_overpasses.py`; its first lines give the address. It also needs
  `earlier_sites.csv` and the lists of experiment 09. The catalog has grown since December 2026, so the selection will differ.
- **05:** the lists drawn by `1_draw_image_lists.py` are stored in `data/image_lists/` and `registered/`, except those of experiment 06, which are withheld.
- **08:** `4_score` has three parts. `textures` needs the prepared 374 images, `metered_releases` the images of experiment 02.
  The correction in `patches/` is applied automatically.

## How the rewritten programs were compared

All comparisons are with the stored results or intermediate files of the original programs, on one Mac.

| Step | Compared | Result |
|---|---|---|
| Tables made from scores (experiments 01-10), also from scores that are not public | complete | equal; one table (`earlier_summary.csv`) differs by up to 0.00001 because of rounding |
| Selection of the 209, 133 and 374 sites; image lists | complete | identical |
| Preparation of the 374 images | complete | images and masks identical |
| Plume fields; absorption spectra | complete | identical |
| Interpolation tests of the archive (00) | complete | equal |
| Cutting Level-1C images: metered sites | 289 images, from stored downloads | identical |
| Cataloged overpasses: selection and preparation | last selection steps; 10 of 239 overpasses, from stored downloads | identical |
| `01/3_score` | 2 of 374 sites (354 images) | identical |
| `04/1_score`, `04/equal_peak` | 3 sites; 2 sites | identical |
| `02/3_score_observed`, `02/4_predict` | 1 overpass; 8 of 776 plumes | equal |
| `05/3_score`, `07/1_score`, `10/score` | 3, 3 and 4 sites | identical |
| `06/2_prepare_and_score` | preparation of 4 sites, scores of 6 sites | identical |
| Reference experiments (09), scoring | 2 images per sample | identical |
| Training (08) | all insertion pairs; 52 training examples; scores of a few images; **no training, no full scoring** | equal |
