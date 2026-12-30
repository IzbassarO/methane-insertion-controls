# Registered files that are not published here

`SHA256SUMS` lists every registered file, also the 18 files below. They were part of the registration, but they cannot be
given to others or would let a reader locate places of the Carbon Mapper catalog. Their hashes remain, so anyone who obtains
an original can check that it is the registered one. `shasum -a 256 -c --ignore-missing SHA256SUMS` checks the files that are here.

## What cannot be recomputed because of this

- **Texture and plumes at other sites (hypotheses H1-H3 in Table S14, Table S16, Figure 5b).**
  The published decisions (`data/results/06_other_sites/decisions.csv.gz`) have no spatial group. About half of the 153
  cataloged places share a group with a site of the archive, whose coordinates are public, so the groups would narrow down
  the places. The shares and differences can be recomputed. **Their 95% intervals and the p values of H1-H3 cannot**, because the
  bootstrap resamples spatial groups. The stored values are in `hypotheses.csv`, `shares.csv` and `differences.csv` of the same folder.
- **Overpasses near cataloged plumes (experiment 03) and the 148 and 173 field overpasses in experiment 09.** Only the final
  tables are published, not the values for single overpasses. Neither shares nor intervals can be recomputed.
- **Images of the 151 further archive sites.** The lists of these images are not published, so they cannot be downloaded or scored again.
  Two of the 151 sites were lost when images were excluded, so the article counts 149.
- All other steps that need coordinates from the catalog.

In every other published table with single images the group codes were replaced by random ones. The same groups remain together,
so the intervals can be recomputed. A bootstrap that draws groups in the order of their codes differs from the stored
limits only by random sampling.

## Data and weights of other groups

| File | What it is | Why it is not here | Where to get it |
|---|---|---|---|
| `data/raw/marss2l/validated_images_all.csv` | Index of the MARS-S2L images | Large file of the MARS-S2L developers | Hugging Face, UNEP-IMEO/MARS-S2L, revision `c26b1d7e31a0`; `scripts/download/mars_s2l.py` |
| `data/raw/marss2l/validated_images_plumes.csv` | Index of the annotated plumes | same | same |
| `data/raw/marss2l/weights/IMEO_UNEP_MARS-S2L.ckpt` | Weights of the published network | same | same |
| `.cache/task9a/weights/MARSS2Lnosim_20250605.ckpt` and `.json` | Weights and settings of MARS-S2L trained without simulated plumes | same | same |
| `.cache/task9a/weights/CH4Netsim_20250605.ckpt` | Weights of CH4Net trained with simulated plumes | same | same |
| `.cache/task9a/weights/CH4Net_20250329.ckpt` | Weights of CH4Net trained without simulated plumes | same | same |
| `task7a/cache/fields.npz` | 178 prepared plume fields (MethaNet, MicroHH, WRF-LES) | Made from data of other groups | Zenodo 22775616, 25259351, 18161182; `scripts/download/plume_fields.py`, then `experiments/01_injection_pathways/build_plume_fields.py` |
| `task4a/results/metered_2024_2025.csv` | Metered rates of 2024-2025 | Data of Stanford University | Stanford Digital Repository, https://doi.org/10.25740/qh001qt3946; `experiments/02_metered_releases/1_download_releases.py` |

## Carbon Mapper catalog

Rows of the catalog may not be redistributed. The article gives the places only in cells of 1 degree.

| File | What it is | What is published instead |
|---|---|---|
| `task5a/cache/real_scenes.csv` | Selected overpasses with coordinates, rates and plume names of the catalog | Counts: `data/image_lists/cataloged_by_country.csv`, `cataloged_by_rate.csv`, `selection_cataloged.csv` |
| `task10/results/lists/field.csv` | 153 images near cataloged plumes, with place and spatial group | Nothing. The list would help to locate the places. |
| `task10/results/nan/stored_files.csv` | List of 9837 intermediate files that were checked for numbers that are not finite | Nothing. The file names contain tile, window and date of the images near cataloged plumes. |
| `task10/results/stage1/whole_scenes.csv` | Interpolation test of 374 + 153 images | `data/results/00_archive_checks/interpolation_of_test_scenes.csv`: the 374 images of the injection experiment only. The other rows would confirm a guessed place. |

The selection can be repeated from the public catalog (https://data.carbonmapper.org) with
`experiments/03_cataloged_overpasses/1_select_overpasses.py`. The catalog changes with time, so the result may differ.

## Lists with coordinates of MARS-S2L sites

These lists hold exact coordinates of the sites, or spatial groups shared with the places of the catalog.

| File | What it is | What is published instead |
|---|---|---|
| `task7a/results/scenes.csv` | 374 images of the injection experiment | `data/image_lists/injection_sites.csv`: no coordinates, new group codes |
| `task10/results/lists/archive.csv` | 347 candidate images at 151 further sites | Nothing. The list would help to locate places of the catalog. |
| `task10/results/lists/archive_refs.csv` | Reference images of these sites | Nothing, for the same reason |
| `task10/results/lists_v2/archive_files.csv` | Archive files of these images and references | Nothing, for the same reason |
| `results/dev_inventory.csv` | Images used while the methods were developed | Nothing. No number of the article uses it. |

The archive index of MARS-S2L contains the coordinates of its own sites.

## Starting number of one random selection (not registered)

`experiments/01_injection_pathways/1_select_sites.py` reads the starting number of its random generator from a file that is not
published, because the number would help to locate places of the catalog. The selected sites are in `data/image_lists/injection_sites.csv`,
and `prepare_listed_sites.py` prepares their images without this number.

## Image arrays behind Figures 1 and 4 (not registered)

The arrays drawn in Figure 1, Figure 4a-b, Figure S5 and the table-of-contents graphic are not published either. They do not contain the
image itself, but many B12 pixel values inside the plume can be calculated from them exactly: the reduction in percent is a
whole number of digital numbers divided by the pixel value. These values come from the images of the MARS-S2L archive.
The grey image of B12 in Figures 4a, S5 and the graphic does not come from the archive: it is drawn from Copernicus Sentinel-2 Level-1C
data. It is not stored here, but `experiments/04_texture_controls/example_scenes_b12.py` makes it from public files.
`data/source_data/` gives summary values for these panels instead. To draw them, follow
"Shortest way to Figures 1, 4 and S5" in [docs/REPRODUCE.md](../docs/REPRODUCE.md).
