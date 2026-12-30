# Licenses of data and images

The code has the MIT license ([LICENSE](LICENSE)). Tables and images have other licenses, because they derive from data of others.

| What | License |
|---|---|
| All of `data/` and all tables in `registered/`, except the file in the next row | CC BY-NC-SA 4.0 |
| `registered/task4a/results/release_dates.csv` | CC BY 4.0 |
| Figures 1, 4, S5 and the table-of-contents graphic (made by the scripts, not stored here); see the next section | CC BY-NC-SA 4.0 |
| `patches/` and the correction of marss2l it describes | LGPL-3.0-or-later |

Texts of the licenses: [LICENSES/](LICENSES). The GPL-3.0 text is there because the LGPL-3.0 refers to it; no file here has the GPL license.

## Figures with images

- **Grey image of band B12** in Figures 4a, S5 and the table-of-contents graphic: Copernicus Sentinel-2 Level-1C data, interpolated to 10 m by
  `experiments/04_texture_controls/example_scenes_b12.py`. The source to name is "contains modified Copernicus Sentinel data".
- **Network output maps** in Figures 4b, S5 and the table-of-contents graphic: made with the weights of MARS-S2L, CC BY-NC-SA 4.0.
- **Reductions of B12** in Figures 1 and 4a and the table-of-contents graphic: calculated with the MARS-S2L copy of the image, CC BY-NC-SA 4.0.

## Sources to name

- **MARS-S2L images, annotations and weights**: International Methane Emissions Observatory, https://doi.org/10.57967/hf/5879,
  revision `c26b1d7e31a0`, CC BY-NC-SA 4.0. Site numbers, image and plume identifiers of the archive, file hashes, and all network scores derive from it.
- **Metered releases 2024-2025**: Reuland, Adams, Kort and Brandt, Stanford Digital Repository, https://doi.org/10.25740/qh001qt3946,
  CC BY 4.0. Rates and winds in `release_insertions.csv`, `release_overpasses.csv`, `data/results/02_metered_releases/` and the two release lists in `registered/`.
  We matched them with Sentinel-2 images and scores.
- **Plume fields**: MethaNet (https://doi.org/10.5281/zenodo.22775616), MicroHH (https://doi.org/10.5281/zenodo.25259351),
  WRF-LES (https://doi.org/10.5281/zenodo.18161182), all CC BY 4.0. Only their properties are listed here, not the fields.
- **Carbon Mapper catalog** (https://data.carbonmapper.org): its rows may not be redistributed and are not in this repository.
- **Sentinel-2**: contains modified Copernicus Sentinel data 2017-2026. Years of the images used, with reference and training images:
  - from the MARS-S2L archive: 2017-2025 (target images 2018-2024; one reference image is from 2017, some are from 2025);
  - cut by us from public Level-1C products: 2019-2026 (cataloged overpasses 2019-2026, metered releases 2024-2025, B12 of the five example scenes 2024).
- **Natural Earth**: public domain.
