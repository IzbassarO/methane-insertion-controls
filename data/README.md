# Tables of this study

Contents: [1. How to read the tables](#1-how-to-read-the-tables), [2. Columns with the same meaning](#2-columns-with-the-same-meaning-in-many-tables),
[3. Tables](#3-tables), [4. Names used in the tables](#4-names-used-in-the-tables). Search for a file name to find its table.

This file describes every table in `data/`. Figure, table and section numbers are the printed numbers of the article and its Supporting Information (Figure S..., Table S..., Section S...).

## 1. How to read the tables

### Folders

| Folder | Content |
|---|---|
| `image_lists/` | which images, sites, plume fields and files were used |
| `results/NN_name/` | scores, shares and differences of one experiment; the scripts are in `experiments/NN_name/` |
| `source_data/` | the numbers shown in each figure panel |

"Written by" names a script in the folder of the same experiment in `experiments/`. Some of these scripts need files that are not in the repository, and some write to `work/`, in a few cases under another name. A table without this note has no script.

Files ending in `.csv.gz` are compressed CSV files. An empty cell means "not applicable" or "not calculated".

### Numbers and units

- **Shares are fractions from 0 to 1.** 0.55 means 55 %.
- **Differences of shares are fractions too.** 0.55 means 55 percentage points.
- Exception: `source_data/` uses percent and percentage points.
- Exception: all values of `08_training/equal_false_alarms.csv` are in percent or percentage points.
- Columns that end in `_percent` are in percent.
- Rates in `rate_kg_h` are in kg/h. Rates in `rate_t_h` and in text such as `1-2 t/h` are in t/h (1 t = 1000 kg).
- DN means digital number of the Sentinel-2 image. 1 DN is a reflectance of 0.0001.
- Lengths and winds have their unit in the column name (`_m`, `_m_s`). Methane columns are in mol/m².
- Image rows count from the north, image columns from the west. One pixel is 10 m. An image has 200 x 200 pixels.
- Truth values are `True`/`False`, or 1/0 where a table says so.

### Terms

- **score**: the largest threshold at which the output map of a network still has a connected region of at least 100 pixels (1 ha). The network map runs from 0 to 1, and so does the score. The score of the MBMP detector has no unit and can be larger than 1.
- **alert**: the score is above the threshold. The threshold is 0.5 unless a table gives another one. The place of the region does not matter.
- **localized**: there is an alert, and the strongest region lies at the plume. The rule for the place depends on the images:
  - inserted plumes and textures: at least half of the strongest region lies inside the plume mask, widened by 20 m;
  - metered releases: at least half of the strongest region lies within 500 m of the release point;
  - cataloged plumes: the strongest region touches a circle of 300 m around the cataloged source.
- **share_in_mask**: share of the strongest region that lies inside the widened plume mask (0-1).
- **plume mask**: pixels where the plume column at 1.5 t/h, averaged over 20 m, is at least 0.0178 mol/m² (50 ppb).
- **rules for "localized" in one table**:

  | Folder | Score from | Place from | At the plume means |
  |---|---|---|---|
  | `01`, `04` | best reference | mean map of the five references | half of the region in the widened mask |
  | `02`, metered releases | best reference | mean map | half of the region within 500 m |
  | `03`, `09`, cataloged plumes | best reference | mean map | region touches the circle of 300 m |
  | `05`, `06`, `07`, `08`, `10` | best reference | map of the best reference | half of the region in the widened mask |

- **map used for the place**: folders 01 to 04 and 09 use the mean map of the five references, and the score of the best reference. Folders 05, 06, 07, 08 and 10 use the map of the best reference for both. Exceptions are given at the table.
- **best reference**: of the available earlier images, the one with the smallest difference from the target image.
- **set of five**: five references out of ten. There are 252 such sets, or 126 pairs of sets without a common image.
- **spatial_group**: sites linked by distances below 50 km. Sites of one group are not independent and are resampled together. The codes were replaced by random codes on purpose. The same code means the same group in all tables of the injection experiment and of the 373 images.
- **wind_regime**: plume fields with the same wind conditions. See Section 4.
- **catalog day / earlier day**: an overpass on the day of a cataloged plume, and an earlier overpass of the same place.

## 2. Columns with the same meaning in many tables

These columns are not repeated below unless a table uses them differently. If a table has no list of columns, all its columns are here.

**What a row describes**

| Column | Meaning |
|---|---|
| `site` | code of a site or of the image of a site. `T...` marks the 209 sites, `N...` the 133 sites and `E...` the 32 further sites. Metered releases use place names |
| `sample` | group of sites or images |
| `spatial_group` | code of the spatial group (see above) |
| `wind_regime` | code of the wind regime (Section 4) |
| `field` | number of the plume field in `image_lists/plume_fields.csv` |
| `offset_row`, `offset_col` | position of the source inside its 20 m pixel, m from the north and from the west edge |
| `source_row`, `source_col` | position of the source in the image, pixels |
| `satellite` | S2A, S2B or S2C |
| `band` | B11 or B12 |
| `country` | country of the site |
| `date` | date of the image (year-month-day) |
| `sun_zenith_deg`, `view_zenith_deg` | zenith angles of the Sun and of the view, degrees |
| `new_to_network` | True: the site is not in the training or validation data of MARS-S2L and at least 2.83 km from them |
| `rate_kg_h` | emission rate, kg/h; 0 if nothing was added |
| `data_source` | releases of 2021-2022 (images of the MARS-S2L archive) or of 2024-2025 (images cut for this study) |
| `archive_site_id`, `archive_image_id`, `archive_plume_id` | identifiers in the MARS-S2L archive |
| `image_path`, `cloud_mask_path`, `methane_map_path`, `file` | path of the file in the MARS-S2L archive |
| `bytes` | size of the file, bytes |
| `sha256` | SHA-256 digest of the file |
| `git_sha1` | Git blob SHA-1 of the file. The archive gives it for small files instead of a SHA-256, so one of the two is always empty |

**What was done**

| Column | Meaning |
|---|---|
| `experiment` | part of the injection experiment (Section 4) |
| `pathway` | injection pathway (Section 4) |
| `image`, `condition` | what was added to the image: a pathway, a texture or nothing (Section 4) |
| `network` | network version (Section 4) |
| `detector` | MARS-S2L or MBMP. `MBMP - MARS-S2L` is the difference between both |
| `measure` | what is averaged, for example `localized` or `alert` |
| `rule` | how several references give one decision (Section 4) |
| `threshold_type` | how the threshold was chosen (Section 4) |
| `threshold` | threshold of the score, or its name |
| `references` | references of any date, or only earlier ones |
| `run` | training run: insertion and seed |
| `training` | insertion used in training (Section 4), or the difference between two of them |
| `seed` | number that fixes the random choices of a training run |
| `subset` | part of the images that is used |
| `hypothesis` | name of a hypothesis that was fixed before the scores were known |
| `kind` | `share` or `difference` |

**Size of the sample**

| Column | Meaning |
|---|---|
| `images`, `sites`, `places`, `overpasses`, `countries` | number of images, sites, places, overpasses, countries |
| `groups`, `spatial_groups` | number of spatial groups |
| `wind_regimes` | number of wind regimes that were averaged. The t interval has one degree of freedom less |
| `site_regime_pairs` | number of pairs of site and wind regime |
| `count` | number of images with a positive decision |

**Results**

| Column | Meaning |
|---|---|
| `estimate` | the share or the difference named in the row |
| `low`, `high` | ends of the 95 % interval. Folder 01, the inserted-plume rows of folder 04 and `wide_gaussian_plume_differences.csv`: the wider of the bootstrap percentiles and a t interval over the wind regimes, so an end can lie outside 0-1. All other tables: bootstrap percentiles |
| `percentile_low`, `percentile_high` | 95 % interval from the bootstrap percentiles alone |
| `group_low`, `group_high` | 95 % interval when spatial groups are resampled. In these tables `low` and `high` come from resampling places |
| `leave_one_site_out_min`, `leave_one_site_out_max` | smallest and largest estimate when one place is left out |
| `without_largest_group` | estimate without the largest spatial group |
| `standard_error` | standard deviation of the bootstrap draws |
| `contrast`, `difference` | which two conditions are compared, written as `A - B`. In a few tables `difference` is the number itself; this is stated there |
| `first`, `second` | shares of the first and of the second condition of a contrast |
| `p_one_sided` | one-sided p value |
| `p` | p value; one-sided for registered hypotheses, two-sided where stated |
| `p_holm` | p value after the Holm correction for the hypotheses of the same family |
| `limit`, `margin` | value that the estimate has to exceed (or, for a hypothesis with "<", stay below) |
| `confirmed` | True: the hypothesis was confirmed at the one-sided level of 0.025 after the Holm correction |
| `score` | score of the map (see Terms) |
| `score_best_reference` | score of the map made with the best reference |
| `share_in_mask` | see Terms |
| `alert`, `localized` | decision (True/False or 1/0), or the share of such decisions |
| `median_score` | median score of the images |
| `changed_decisions` | share of decisions that change when all five references are replaced (Section S8.5, 0-1) |
| `peak_reduction_b12_percent` | largest relative reduction of B12 in the image, percent |
| `recovery_rms_dn` | rms difference between the stored band and the band rebuilt from the recovered 20 m pixels, DN. About 0.25 is rounding |

Most intervals use 20,000 or 10,000 random draws. Section S7 gives the methods.

## 3. Tables

### 3.1 `image_lists/`

#### cataloged_by_country.csv
One row per country. Overpasses near cataloged plumes (Table S2). Written by `experiments/03_cataloged_overpasses/1_select_overpasses.py`.

#### cataloged_by_rate.csv
One row per class of cataloged rate (Table S12). Written by `experiments/03_cataloged_overpasses/1_select_overpasses.py`.
- `rate_class`: range of the cataloged emission rate, t/h

#### grid_shift_images.csv
One row per image of the 373 images with texture controls (Sections S8.3 and S9.2). It gives the wind regime, plume field and source position used for that image. Written by `experiments/05_grid_shift/1_draw_image_lists.py`.

#### injection_sites.csv
One row per site of the injection experiment, 374 sites (Tables S1 and S2, Figure S1). Exact coordinates are left out; the archive identifiers lead to the archive entry. Written by `experiments/01_injection_pathways/1_select_sites.py`.
- `wind_u_m_s`, `wind_v_m_s`: **direction only.** The two numbers form a vector of length 1 without unit, although the names say m/s. The network received this direction times the transport speed of the plume
- `reference_numbers`: positions of the five references in the list of candidate references, separated by spaces
- `reference_differences`: difference between the target and each of the five references in B2, B3, B4 and B11 before insertion, as reflectance. The smallest marks the best reference
- `oldest_reference_days`: day of the oldest reference relative to the target, days (negative = earlier)
- `recovery_rms_dn`: the larger value of the two bands
- `same_grid_in_b11_b12`: True if both bands have the same position of the 20 m grid. Always True
- `clear_share`: share of pixels that are clear in the target and in all references
- `median_b12_reflectance`: median reflectance of B12 (0-1)
- `surface_texture`: standard deviation of ln(B12/B11) over the clear pixels, no unit
- `target_sha256`, `references_sha256`: SHA-256 digests of the prepared image arrays

#### plume_fields.csv
One row per plume field, 178 fields (Table S3). Written by `experiments/01_injection_pathways/build_plume_fields.py`.
- `rotation_deg`: direction of the plume in the original field, degrees. It is not zero only for MicroHH. Each field is turned to the wind of the image
- `plume_source`: model that made the field (Section 4)
- `source_item`: number or name of the field in the published data set
- `forcing`: MethaNet: number of the wind forcing, 1-10. WRF-LES and Gaussian plume: wind speed, m/s. MicroHH: empty
- `transport_speed_m_s`: speed at which the methane moves, m/s
- `cell_m`: cell size of the field used here, m. Always 5
- `source_row`, `source_col`: position of the source in the field, **cells of 5 m**
- `largest_correlation_with_other_field`: largest correlation with another field of the same regime (MethaNet only)
- `peak_column_mol_m2_at_1p5_t_h`: largest methane column at 1.5 t/h, mol/m²
- `mass_kg_at_1p5_t_h`: methane mass in the field at 1.5 t/h, kg

#### references_209_sites.csv.gz
One row per candidate reference of the reference experiment (Sections S1 and S8.5). The last letter of `site` is the attempt: a, b and further letters are different dates of one site. `T` marks the 209 test sites and `K` the calibration sites. Written by `experiments/09_reference_replacement/1_select_209_sites.py`.
- `reference_number`: number in the list of the target image, ordered by distance in time
- `tile`: name of the Sentinel-2 product
- `days_from_target`: day of the reference relative to the target, days (negative = earlier)
- `among_ten_nearest`: True if it is one of the ten nearest dates, earlier or later
- `among_ten_nearest_earlier`: True if it is one of the ten nearest earlier dates

#### release_insertions.csv
One row per plume inserted at the place of a metered release: 80 releases, up to five images without a release, two plume fields (Section S9.4). Written by `experiments/05_grid_shift/1_draw_image_lists.py`.
- `release`: overpass with the release, as `place_date_satellite`
- `date`: date of the release
- `wind_u_m_s`, `wind_v_m_s`, `wind_speed_m_s`: wind at 10 m height during the release, m/s
- `wind_regime`: regime with the transport speed closest to the wind speed
- `regime_transport_speed_m_s`: transport speed of that regime, m/s
- `image_without_release`: overpass that received the plume
- `image_date`: its date
- `days_between`: days between both overpasses, without sign

#### release_overpasses.csv
One row per Sentinel-2 overpass of the two metered sites in 2024-2025 with less than 60 % cloud in the tile, with or without a release (Section S1.3). Two overpasses appear twice (Casa Grande, 2024-06-10 and 2024-10-10); all scripts drop the repeats. Nine overpasses have no product; their last columns are empty. Written by `experiments/02_metered_releases/2_read_images.py`.
- `tile`: Sentinel-2 tile
- `tile_cloud`: cloud cover of the whole tile, percent
- `crs`: map projection
- `window_x_m`, `window_y_m`: upper left corner of the image in this projection, m
- `product`: name of the Level-1C product
- `sensing`: start of sensing from the product name, UTC
- `file`: name of the prepared image, which is not in the repository
- `clear_share`: share of clear pixels

#### selection_133_sites.csv
One row per step of the selection of the 133 sites (Table S1). Written by `experiments/09_reference_replacement/1_select_133_sites.py`.
- `step`: rule that was applied; the numbers count what remains after it
- `new_to_network`: **number** of remaining sites that are new to the network

#### selection_209_sites.csv
One row per step of the selection of the 209 sites (Table S1). The last row counts the calibration sites. Written by `experiments/09_reference_replacement/1_select_209_sites.py`.
- `step`, `new_to_network`: as in the table before

#### selection_cataloged.csv
One row per step of the selection of overpasses near cataloged plumes (Table S1). The final 173 overpasses remain after the check of the images. Written by `experiments/03_cataloged_overpasses/1_select_overpasses.py`.
- `step`: rule that was applied
- `plumes`: number of plumes that remain
- `places`: number of places, counted as clusters of sources closer than 2.83 km

#### selection_other_sites.csv
Number of images used and not used in the experiment at other sites (Section S9.3). Written by `experiments/06_other_sites/2_prepare_and_score.py`.
- `state`: used, or the reason for leaving the image out

#### sites_per_1_degree_cell.csv
Number of sites in cells of one degree (Figure S1).
- `latitude_deg`, `longitude_deg`: centre of the cell, degrees

#### training_files.csv.gz
One row per archive file of the training experiment (Section S9.5). Read by `experiments/08_training/1_download_images.py`.
- `split`: training, validation or test images (`train`, `val`, `test`)
- `kind`: image, cloud mask or methane map

### 3.2 `results/00_archive_checks/`

Checks of the MARS-S2L archive (Section S2), of the textures (Sections S8.3 and S9.2) and of the insertions used in training (Section S9.5).

#### interpolation_by_update_month.csv
One row per month: 300 training images by month of their last update in the archive and by interpolation. Written by `test_interpolation.py`.
- `archive_update`: month
- `bilinear`, `bicubic`, `neither`: number of images with this interpolation

#### interpolation_of_300_images.csv
Which interpolation made the bands B11 and B12 of 300 training images. Four rows per image: target and reference, B11 and B12. Written by `test_interpolation.py`.
- `role`: target image or reference stored in the same file
- `best_kernel`: interpolation with the smallest residual. `a` is the parameter of the bicubic kernel
- `phase_row`, `phase_col`: position of the first 10 m pixel on the 20 m grid, in 20 m pixels
- `residual_is_rounding`: True if the smallest residual is at the level of rounding (below 0.35 DN)
- `zeros`: share of pixels with the value zero
- `whole_number_score_bilinear`, `whole_number_score_bicubic`: the number says how closely the recovered 20 m pixels gather at whole numbers: the mean of cos(2πn) over the pixels n. About 0.19 means whole numbers before rounding, so this kernel is right. About 0 means a wrong kernel. No unit. Empty if the test does not apply
- `residual_nearest`, `residual_bilinear`, `residual_bicubic_a05`, `residual_bicubic_a075`, `residual_cubic_spline`: rms residual of each interpolation at its best position, DN

#### interpolation_of_test_scenes.csv
The same test for the 374 target images of the injection experiment, one row per image and band. Written by `test_interpolation.py`.
- `residual_dn`: rms residual of the bilinear interpolation, DN
- `whole_number_score_bilinear`, `whole_number_score_bicubic`: as in the table before
- `kernel`: result. Always bilinear

#### methane_maps_outside_grid.csv
One row per methane map of 300 annotated plumes that can be inserted in training. Written by `methane_maps_outside_grid.py`.
- `plume_pixels`: number of pixels in the plume label
- `outside_grid_whole_map`, `outside_grid_inserted_part`: share of the map, or of the part inside the label, that no 20 m grid can produce. It is the root sum of squares of this part divided by that of the whole (0-1)

#### sample_300_methane_maps.csv
List of these 300 methane maps, drawn at random from plumes of 3.5 to 70 t/h. `draw_samples.py` shows how the images were drawn. It writes a new draw to another folder, and that draw differs from this one.

#### sample_300_training_images.csv
List of the 300 training images, drawn at random, one per site. The columns are copied from the archive. `draw_samples.py` shows how the images were drawn. It writes a new draw to another folder, and that draw differs from this one.
- `tile_date`: time of the image, UTC
- `observability`: judgement of the archive
- `percentage_clear`: clear pixels, percent
- `isplume`: True if the archive has a plume in the image

#### texture_outside_grid.csv
One row per image and condition: the change made to the 373 images. Written by `texture_outside_grid.py`.
- `outside_grid`: part of the change outside the 20 m grid, root sum of squares relative to the whole change in both bands (0-1), before rounding
- `outside_grid_rounded`: the same after rounding to whole DN
- `outside_both`: part outside both the bilinear and the bicubic grid (a = -0.75), 0-1
- `rms_b12_dn`: rms change of B12 over the image, DN
- `largest_b12_change`: largest relative change of B12, fraction (0.2 = 20 %)
- `share_of_energy_in_mask`: share of the sum of squares of the change inside the widened plume mask (0-1)

#### training_insertions_outside_grid.csv
One row per methane map: the map is inserted at 10 m and on the 20 m grid into a training image. Written by `training_insertions_outside_grid.py`.
- `target_image_id`: archive identifier of the image that received the plume
- `usable`: False if the 20 m pixels of the image cannot be recovered. The other columns are then empty
- `pixels`: number of pixels in the plume label
- `absorbed_signal_ratio_20m_grid_to_10m`: summed reduction of B11 and B12 after insertion on the 20 m grid, divided by that after insertion at 10 m. **It is a ratio of absorbed signal, not of methane mass**
- `outside_grid_10m_insertion`, `outside_grid_20m_insertion`: part of the change outside the 20 m grid (0-1). For the 20 m insertion it is rounding
- `rms_10m_insertion_dn`: rms change of B12 by the 10 m insertion, DN
- `rms_outside_grid_20m_insertion_dn`: rms of the part outside the grid after the 20 m insertion, both bands, DN
- `summed_change_10m_insertion_dn`, `summed_change_20m_insertion_dn`: reduction summed over all pixels and both bands, DN

### 3.3 `results/01_injection_pathways/`

The injection experiment.

#### absorption_after_doubling_methane.csv
Reduction of the radiance when the methane column is doubled (0.65 mol/m² added, Sun at 40 degrees). Section S3. Written by `build_absorption_table.py`.
- `setting`: setting of the calculation; one input differs from `reference`
- `scenario`: where the methane is added, or a comparison value
- `radiance_loss_percent`: reduction of the radiance, percent

#### absorption_against_package_table.csv
Absorption of this study and of the table in the software of the detector (Figure S2b). View from above. Written by `build_absorption_table.py`.
- `added_methane_mol_m2`: added methane column, mol/m²
- `this_study_b12`, `this_study_b11`: loss of radiance in this study, methane in the lowest 500 m, fraction
- `package_b12`, `package_b11`: loss from the table of the package, fraction
- `package_to_this_study_b12`, `package_to_this_study_b11`: ratio of both
- `package_to_whole_column_b12`: ratio of the package to this study with methane spread over the whole column

#### absorption_table.npz
Absorption table used for every inserted plume (Figure S2a, Section S3). Written by `build_absorption_table.py`.
- `amf`: 16 air mass factors from 2 to 5, no unit (1/cos of the Sun angle plus 1/cos of the view angle)
- `extra`: 61 added methane columns from 0 to 60 mol/m²
- `S2A_B11_low`, `S2A_B11_column`, `S2A_B12_low`, `S2A_B12_column`, and the same for `S2B_...` and `S2C_...`: loss of radiance as a fraction, 16 x 61 values (air mass factor x column). `low`: methane in the lowest 500 m. `column`: methane spread over the whole column

#### design.csv.gz
One row per image that was planned (66,198). Written by `2_design_runs.py`.
- `run`: number of the image; the same number is used in `scores.csv.gz`
- `absorption_scenario`: methane in the lowest 500 m or in the whole column
- `response_width_factor`: width of the instrument response relative to the main setting
- `extra_20m_averaging`: width of an additional averaging window, m (0 = none)
- `rate_kg_h`: for `absorption x0.8` and `absorption x1.2` the rate is multiplied instead of the absorption (1200 and 1800 kg/h)
- `pathway`: for `nothing added` the entry is 10 m injection at a rate of 0

#### scores.csv.gz
One row per scored image (66,176). 22 images are missing because too little of the plume mask was clear. Written by `3_score.py`.
- `run`, `absorption_scenario`, `response_width_factor`, `extra_20m_averaging`, `rate_kg_h`, `pathway`: as in `design.csv.gz`
- `mean_of_five_scores`: mean of the five scores, one per reference
- `share_in_mask`: from the mean map of the five references
- `share_in_mask_best_reference`: from the map of the best reference
- `alert`, `localized`: 1 or 0
- `localized_best_reference_map`: 1 or 0; localized when the place comes from the map of the best reference
- `localized_mean_of_five`: 1 or 0; localized when the mean of the five scores is used instead of the score of the best reference

#### differences.csv
One row per comparison of two pathways in one selection of images (Figures 2, S3 and S4; Tables S5 and S7). Written by `4_analyse.py`.
- `subset_type`: how the images are selected: `all`, one wind `regime`, a `subset` of sites, `phase` (source position in the experiment on the source offset), `offset` (source position in the main experiment), `five regimes` (the main experiment in the five regimes of the sensitivity runs)
- `subset`: name of the regime, group of sites or source position (row, column). `32 further sites` are the 32 further sites. `reference for the sensitivity runs` marks the five regimes. Bright, dark, mottled and smooth divide the sites at the median of `median_b12_reflectance` and `surface_texture`
- `interval_covers`: whether the interval covers sites and plume fields or only sites
- `transport_speed_m_s`: transport speed of the regime, m/s; only for rows with one regime

#### fitted_detection_curves.csv
Rate at which a fitted logistic curve reaches a given share (Section S8.2). Written by `fit_detection_curves.py`.
- `share_detected`: 0.5 or 0.9
- `rate_t_h`: emission rate at this share, t/h. `low` and `high` are its interval, t/h

#### hypotheses.csv
One row per prespecified hypothesis of the injection experiment (Table S6). H1 is the main hypothesis, S1 to S5 are secondary. Written by `4_analyse.py`.
- `confirmed`: for H1, True if `low` is above the limit of 0.1; for the others, as in the common list
- `direction_reproduced`: True if `low` is above zero; only for H1
- `note`: the least favorable absorption scenario, which is the one reported; only for S5

#### images_left_out.csv
Images without a score, by experiment and wind regime. Written by `4_analyse.py`.
- `images_left_out`: number of images

#### instrument_response_checks.csv
Sensor-consistent injection with a changed instrument response (Section S5). Written by `4_analyse.py`.
- `localized_sensor_consistent`: share localized with this response
- `difference_to_main`: 10 m injection of the main experiment minus this share; `low`, `high`, `percentile_low`, `percentile_high` and `p_one_sided` belong to it

#### instrument_response_widths.csv
Width of the instrument response of each satellite and band (Section S5). Used by equations 2 and 4. Written by `measure_instrument_response.py`.
- `along_track_m`, `across_track_m`: standard deviation of the Gaussian response along and across the flight direction, m

#### nothing_added.csv
Shares in the images without an added plume, one row per measure (Section S8.1). Written by `4_analyse.py`.

#### recovered_mass.csv
One row per plume field, rate and pathway in a bright uniform image (Table S4). Written by `check_injected_mass.py`.
- `plume_source`: see Section 4
- `recovered_mass_share`: methane mass read back from B12, divided by the injected mass (0-1)
- `peak_reduction_b12`: largest relative reduction of B12. **Fraction, not percent**
- `pixels_above_half_percent`, `pixels_above_1_percent`, `pixels_above_2_percent`: number of 10 m pixels where B12 falls by more than 0.5, 1 or 2 %

#### resampling_to_level_1c.csv
Test of the resampling from the raw image to the Level-1C grid (Section S5). Four random positions of the raw grid for each MethaNet, MicroHH and Gaussian field. Written by `test_resampling_to_level_1c.py`.
- `plume_source`: see Section 4
- `peak_direct`: largest reduction of B12 when the pixels are sampled directly, as in the study, fraction
- `peak_resampled`: the same after sampling on a raw 20 m grid and resampling with a cubic spline
- `peak_width_x1p15`: the same without resampling, with an instrument response that is 1.15 times wider
- `peak_ratio`, `peak_ratio_width_x1p15`: these two values divided by `peak_direct`
- `mass_ratio`: summed reduction after resampling divided by the direct sum

#### shares.csv
Shares of localized images and of alerts by pathway (Figure 2). Written by `4_analyse.py`.

### 3.4 `results/02_metered_releases/`

Overpasses of metered releases (Figure 3a and b, Tables S8 and S17, Sections S8.2 and S9.4). For one overpass, `alert` and `localized` are shares of the 252 sets of five references, so they lie between 0 and 1.

#### earlier_comparison.csv
Observed shares and shares predicted from the fitted curves of the injection experiment (Section S8.2, exploratory). Written by `observed_by_rate.py`.
- `predicted`, `predicted_low`, `predicted_high`: predicted share and its interval
- `observed`, `observed_low`, `observed_high`: observed share and its interval
- `difference`, `difference_low`, `difference_high`: predicted minus observed, with its interval

#### earlier_summary.csv
Shares and differences of seven rules at the metered releases (Table S13, row on metered releases). Written by `summarize_observed.py`. The stored table was calculated from unrounded scores. The script reads scores rounded to five decimals, so its result can differ by 0.00001.
- `rate_class`: range of the metered rate, t/h, or no release
- `compared_with`: if filled, `estimate` is the difference between `rule` and this rule. If empty, `estimate` is the share itself

#### images_without_release.csv
One row per overpass without a release that received inserted plumes (Section S9.4). Written by `4_predict.py`.
- `image_without_release`: overpass, as `place_date_satellite`
- `clear_share_at_release_point`: share of clear pixels at the release point. Always 1, because this was a condition
- `earlier_dates`: number of earlier images that serve as references. Always 10
- `overpasses_served`: number of releases for which this image was used

#### observed_by_overpass.csv
One row per overpass with a release (Figure 3a). Written by `observed_by_rate.py`.
- `wind_speed_m_s`: wind speed at 10 m height, m/s

#### observed_by_rate_class.csv
Observed shares by class of metered rate (Table S8). Written by `observed_by_rate.py`.
- `rate_class_t_h`: range of the metered rate, t/h
- `median_rate_t_h`: median rate, t/h
- `localized`, `low`, `high`: share localized and its interval
- `any_alert`: share of alerts anywhere in the image
- `median_wind_10m_m_s`: median wind speed at 10 m height, m/s

#### observed_by_rate_class_figure.csv
The rows of the table before that use earlier references only (Figure 3b, images without a release). The numbers are the same. Written by `observed_by_rate.py`.
- `rate_class_t_h`, `median_rate_t_h`, `localized`, `low`, `high`, `any_alert`: as in the table before

#### predicted_and_observed.csv
Predicted and observed shares for two classes of rate (Table S17, Figure 3b). The prediction comes from plumes inserted at the release points. Written by `5_compare.py`.
- `rate_class`: range of the metered rate, t/h
- `sites_used`: all sites, or Casa Grande only
- `predicted`, `predicted_low`, `predicted_high`: predicted share and its interval
- `observed`, `observed_low`, `observed_high`: observed share and its interval
- `difference`: predicted minus observed. `low` and `high` are its interval
- `reading`: too high, too low, or no difference established, depending on whether this interval contains zero

#### predicted_by_overpass.csv
One row per overpass and pathway (Figure 3a). Written by `5_compare.py`.
- `overpass`: as `place_date_satellite`
- `predicted_localized`, `predicted_alert`: mean over the inserted plumes of this overpass
- `observed_localized`, `observed_alert`: observed shares

#### range_of_absorption_table.csv
One row: did any plume exceed the range of the absorption table? None did. Written by `5_compare.py`.
- `inserted_plumes`: number of inserted plumes
- `plumes_cut_at_table_edge`: number of plumes with a column above the table
- `overpasses_with_a_cut`: number of overpasses with such a plume
- `largest_share_of_mass_cut`: largest share of the mass above the table
- `largest_column_mol_m2`: largest methane column, mol/m²

#### scores_inserted_plumes.csv
One row per inserted plume and pathway (Section S9.4). Written by `4_predict.py`.
- `overpass`, `image_without_release`: overpass with the release, and overpass that received the plume
- `largest_column_mol_m2`: largest methane column, mol/m²
- `cells_cut`: number of cells above the range of the absorption table. Always 0
- `share_of_mass_cut`: share of the mass in these cells. Always 0

#### scores_metered_overpasses.csv
One row per overpass, kind of references, rule and threshold (Sections S8.2 and S9.4). Overpasses that could not be used have one row with the reason. Written by `3_score_observed.py`.
- `overpass`: as `place_date_satellite`
- `status`: release or no release
- `rate_kg_h`: metered rate. `no release` can have a rate of a few kg/h
- `clear_share`: share of clear pixels
- `wind_u_m_s`, `wind_v_m_s`: wind at 10 m height, m/s; measured at the site or, for the archive images, from a weather reanalysis
- `skipped`: reason why the overpass was not used; empty if it was used
- `changed_decisions`: share of the 126 pairs of sets with different alerts

### 3.5 `results/03_cataloged_overpasses/`

173 overpasses near cataloged plumes (Figure 3c, Figure S10, Tables S6, S12 and S13, Section S8.8). Shares are averages over places. Lists with places, dates or rates of single overpasses are not in the repository.

#### alerts_and_checks.csv
Two kinds of rows (Figure S10). Rows with a rule in `item` belong to panel a and use 148 overpasses. Rows with a day in `item` belong to panel b and use 173 overpasses. Written by `experiments/09_reference_replacement/values_of_figures_3c_and_s10.py`.
- `item`: rule or day
- `removed`, `added`, `unchanged_alerts`: number of alerts that disappear, appear or stay when the five most recent references are replaced by the five before them
- `alerts_per_100`: alerts with the best reference per 100 overpasses
- `extra_per_100`: additional overpasses per 100 with an alert from any of the five references
- `union_per_100`: sum of both

#### by_rate_and_published_curve.csv
Localized shares by cataloged rate and a published detection curve (Table S12). MARS-S2L, best reference, threshold 0.5. Written by `published_curve.py`.
- `subset`: class of the cataloged rate. The rows `133 sites, ...` are plumes inserted at the 133 sites
- `catalog_day`, `earlier_day`: share localized on the catalog day and on the earlier day
- `earlier_day_sensor_consistent`, `earlier_day_10m_injection`: share localized after inserting a plume of the cataloged rate into the earlier day
- `published_curve`: detection probability of the published curve at these rates (0-1)

#### hypotheses.csv
The two prespecified hypotheses at the cataloged plumes (Table S6, Figure S11). First hypothesis: at the threshold of 0.5 the mean of five scores localizes fewer plumes than the best reference. Second: the share on the catalog day lies below the middle of the shares after sensor-consistent and after 10 m injection. The columns with a check in the name repeat the same difference. Written by `3_analyse.py`.
- `downwind_rule_estimate`, `downwind_rule_low`, `downwind_rule_high`: the region may also lie downwind of the source, up to 1 km
- `no_response_earlier_day_estimate`, `no_response_earlier_day_low`, `no_response_earlier_day_high`: only overpasses without a localized response on the earlier day
- `one_plume_in_image_estimate`, `one_plume_in_image_low`, `one_plume_in_image_high`: only images with one cataloged plume
- `group_estimate`, `group_low`, `group_high`: spatial groups are resampled instead of places
- `without_largest_group_estimate`, `without_largest_group_low`, `without_largest_group_high`: without the largest spatial group
- `checks_hold`: True if the interval lies below zero in all checks

#### localized_shares.csv
Localized shares of both detectors (Figure 3c). The interval comes from resampling spatial groups. `image` is the day and the insertion. Written by `experiments/09_reference_replacement/values_of_figures_3c_and_s10.py`.

#### recount_by_subset.csv
Independent second calculation of localized shares in parts of the overpasses (Tables S12 and S13). Written by `recount_by_subset.py`.
- `subset`: `min apart` is the time between the overpass and the catalog observation
- `quantity`: share or difference, with the best reference unless the mean of five scores is named. `+` means that a plume of the cataloged rate was inserted

#### response_shares.csv
All shares and differences by subset (Section S8.8, earlier days in Table S12). Written by `3_analyse.py`.
- `subset`: as in the table before; also classes of rate, wind and country
- `image`: `+` means that a plume of the cataloged rate was inserted; `rate x0.5` and `rate x2` mean half and twice this rate. `A - B` is a difference and `A / B` a ratio
- `measure`: `localized, wide circle`: at least half of the region within 500 m. `localized, downwind`: the circle or the downwind sector up to 1 km. `response upwind`: the same sector on the upwind side. `response 700 m upwind`, `response 700 m across the wind`: circles of 300 m shifted by 700 m
- `p`: two-sided p value, not adjusted

### 3.6 `results/04_texture_controls/`

Texture controls (Figure 4, Table S9, Figures S5 to S7, Section S8.3).

#### decisions.csv
One row per image and condition: 1,121 images with plumes, 373 images with textures (Figure S6). Written by `1_score.py`.
- `absorbed_signal_relative_to_10m_injection`: summed reduction of B12 divided by that of 10 m injection. **It is a ratio of absorbed signal, not of methane mass**
- `rms_outside_grid_dn`: rms of the part outside the 20 m grid in B12 after rounding, DN

#### equal_peak_scores.csv
One row per image and condition when the largest reduction of B12 is made equal between pathways (76 sites, Figure S7a). `peak of ...` names the condition whose peak was taken over. Written by `equal_peak.py`.
- `mean_of_five_scores`: mean of the five scores, one per reference
- `peak_reduction_b12_percent`: mean of the four largest relative reductions of B12, percent
- `summed_reduction_b12_dn`: reduction of B12 summed over the image, DN
- `rms_outside_grid_dn`: rms of the part outside the 20 m grid in B12 inside the plume mask, DN
- `share_outside_grid`: part of the change of both bands outside the 20 m grid after rounding (0-1)
- `rms_rounding_dn`: rms of the rounding, DN. Filled in one row per site

#### equal_peak_shares.csv
Localized shares of these conditions (Figure S7a). Written by `equal_peak.py`.
- `localized`: **number** of localized images
- `share`: share of localized images. `low` and `high` are its interval
- `peak_reduction_b12_percent`, `share_outside_grid`: as in the table before, mean over the images

#### equal_peak_differences.csv
Differences between two of these conditions (Section S8.3). Written by `equal_peak.py`.
- `first`, `second`: **names** of the two conditions
- `difference`: first minus second, share. `low` and `high` are its interval

#### example_scenes.csv
Five example scenes with nine conditions each (Figures 1, 4 and S5). Written by `example_scenes.py`.
- `quantile`: position of the scene (0.1 = 10th percentile) when scenes are ordered by the strength of the incompatible part of 10 m injection. Only cloud-free scenes that follow the majority outcome were ordered
- `rms_change_in_mask_percent`: rms relative change of B12 inside the mask, percent

#### share_outside_grid.csv
Part of the change outside the 20 m grid for four pathways and for the insertion routine of the detector software (Section S8.3), 40 sites. Written by `insertion_routine.py`.
- `insertion`: pathway or routine
- `mean`, `min`, `max`: mean, smallest and largest value over the sites (0-1)

#### share_outside_grid_by_site.csv
The single values behind the table before (Figure S7b). The table does not name the site. Written by `insertion_routine.py`.
- `insertion`: pathway or routine
- `share_outside_grid`: part outside the grid (0-1)

#### shares.csv
Localized shares by condition (Figure 4c). Written by `2_analyse.py`. All plumes have 1.5 t/h.
- `subset`: number of images behind the row
- `localized_images`: number of localized images

#### shares_and_differences.csv
Shares and differences for localized images and for alerts (Table S9, Figure 4d). Rows with a share have no interval; see `shares.csv` for it. Written by `2_analyse.py`.

#### wide_gaussian_plume_differences.csv
The same differences for a wide Gaussian plume (133 sites, 4 m/s; Figure 4d). Written by `wide_gaussian_plume.py`.

### 3.7 `results/05_grid_shift/`

Shift of the 20 m grid at 373 images, registered (Figure 5a, Table S15, Section S9.2).

#### shares.csv
Shares by network and condition. Written by `4_analyse.py`.

#### differences.csv
Differences between two conditions, localized images only. Written by `4_analyse.py`.

#### scores.csv.gz
One row per image, network and condition. Written by `3_score.py`.
- `scored`: whether the images were scored before or after the registration

#### texture_amplitudes.csv
One row per image, texture and band: strength of the textures. Written by `2_texture_amplitudes.py`.
- `amplification`: factor by which the texture was multiplied; 1 if it was not amplified
- `rms_dn`: rms change over the image, DN
- `rms_outside_grid_dn`, `rms_outside_grid_after_rounding_dn`: rms of the part outside the 20 m grid before and after rounding, DN
- `rms_on_grid_dn`: rms of the part on the grid, DN
- `rms_outside_grid_in_mask_dn`: part outside the grid, only pixels in the widened mask counted, divided by all pixels, DN
- `rms_outside_both_grids_dn`: rms of the part outside the bilinear and the bicubic grid, DN
- `power_finer_than_4_pixels`: share of the power of the change at wavelengths below 4 pixels (0-1)
- `power_finer_than_4_pixels_outside_grid`: the same for the part outside the grid. Empty if there is no such part
- `largest_relative_change`: largest change relative to the band, fraction (0.2 = 20 %)
- `share_of_energy_in_mask`: share of the sum of squares inside the widened mask (0-1)

#### registered_reading.json
Result of the rules that were fixed before scoring, for the published MARS-S2L. Shares are fractions. Written by `4_analyse.py`.
- `first_rule`: shifted minus compatible texture: `estimate`, `low`, `high`, `margin`, `p`, `reading` (text) and `firm` (True if the interval gives the same reading as the estimate)
- `pair`: rule for the amplified textures: `reading`, `firm`, `texture_on_the_grid_responds` (True if the amplified compatible texture gives over 20 points more than nothing added), `pattern_matters_too` (True if incompatible texture gives over 10 points more than the amplified shifted one)
- `conclusion`: both rules together: `conclusion` (text) and `firm`
- `control_above_80`: True if over 80 % of the images with amplified compatible texture are localized

### 3.8 `results/06_other_sites/`

Texture and plumes at 302 other sites, registered (Figure 5b, Tables S14 and S16, Section S9.3). In these tables `places` is a **name**: all sites, cataloged places, archive sites, or archive sites new to the network.

#### shares.csv
Shares by group of places, network and condition (Figure 5b, Table S16). Written by `3_analyse.py`.
- `places`: group of places

#### shares_catalog_wind.csv
The same with the wind speed of the catalog for the cataloged places (Section S9.7). Written by `catalog_wind.py`.
- `places`: group of places

#### differences.csv
Differences between two conditions, localized images only (Table S16). Written by `3_analyse.py`.
- `places`: group of places

#### hypotheses.csv
Registered hypotheses H1 to H3 (Table S14). For H3 the estimate has to stay below the margin. Written by `3_analyse.py`.

#### hypotheses_catalog_wind.csv
The same with the wind speed of the catalog (Section S9.7). Written by `catalog_wind.py`.

#### decisions.csv.gz
One row per site, network and condition. `alert` and `localized` are 1 or 0. The site codes `s001` to `s302` do not match the codes in `image_lists/`. The table has no spatial group on purpose, because the places of the Carbon Mapper catalog must stay hidden (see [WITHHELD.md](../registered/WITHHELD.md)). The intervals of the other tables can therefore not be repeated from it. `recompute_shares.py` repeats the shares of all sites.

### 3.9 `results/07_released_versions/`

Released networks trained with and without simulated plumes at 373 images (Figure 6, Table S10, Section S8.4).

#### shares_and_differences.csv
Shares and differences by network and condition. A difference between networks is written in `network`, a difference between conditions in `image`. Written by `2_analyse.py`.

#### scores.csv.gz
One row per image, network and condition. Written by `1_score.py`.

#### later_checks.csv
Checks calculated after the scores were known (Sections S8.1, S8.4 and S9.3). Written by `later_checks.py`.
The row "primary contrast, sites resampled, regimes fixed" is the interval 46.2-61.1 points of Section S8.1. It gives every wind regime the same weight. `01_injection_pathways/4_analyse.py` prints 45.9-61.0 for the same question, because it gives every image the same weight and uses other random draws.
- `quantity`: what was calculated. In the rows on sites farther than 50 km, H1 and H2 are the differences of the registered hypotheses, and `image` has no meaning
- `value`: the number. Its unit depends on `quantity`: a share or difference (0-1), a threshold (0-1), an area under the ROC curve (0-1), or a number of images or sites. `low` and `high` are its interval, if calculated

#### later_values.csv
Single numbers of the text (Sections S1.3 and S2, Table S12). Written by `later_values.py`.
- `quantity`: what was calculated. `dates` are overpasses. `bands` are the 748 bands of the 374 images
- `value`: number of overpasses, sites or bands; rate in kg/h; residual in DN; or detection probability of the published curve (0-1)
- `source`: table or rule behind the number

### 3.10 `results/08_training/`

Training of nine networks: three insertions, three seeds (Figure 5c and d, Tables S14 and S18 to S20, Section S9.5). Intervals cover the spatial groups and, for means of seeds, the seeds. The threshold `5% false alarms` is the threshold of a run that 5 % of the 3,000 real images without a plume exceed.

#### runs.csv
One row per run (Table S19). Written by `5_analyse.py`.
- `threshold_5_percent_false_alarms`: threshold of this run, 0-1
- `average_precision`: average precision on the real images (0-1)
- `real_plumes_found`, `real_plumes_found_low`, `real_plumes_found_high`: share of annotated real plumes with an alert at this threshold, with its interval
- `average_precision_new_sites`, `real_plumes_found_new_sites`, `real_plumes_found_new_sites_low`, `real_plumes_found_new_sites_high`: the same at the new sites (Section S9.5)
- `plumes`, `plumes_new_sites`: number of annotated plumes, all and at new sites
- `real_plumes_found_at_0.5`, `false_alarms_at_0.5`: share of images with and without a plume that have an alert at the threshold 0.5
- `localized: nothing added`, `localized: compatible texture`, `localized: shifted texture`, `localized: incompatible texture`, `localized: texture outside both grids`, `localized: 10 m injection`, `localized: 10 m response`, `localized: sensor-consistent`: share of the 373 images localized under this condition at the threshold 0.5

#### hypotheses.csv
Registered hypotheses H4 to H6 (Table S14). Written by `5_analyse.py`.
- `verdict`: confirmed or not confirmed
- `rise_after_10m_insertion`: rise of the share localized after 10 m injection when the network was trained with 10 m insertion instead of no insertion. H4 was to be read only if it exceeds 0.1. The same number stands in all rows
- `texture_response_10m_insertion`, `texture_response_20m_grid_insertion`: True if training with this insertion raised the response to incompatible texture by over 10 points

#### hypotheses_by_run.csv
The values of each run behind these hypotheses. Written by `5_analyse.py`.
- `localized_incompatible_texture`, `localized_10m_injection`: share of the 373 images localized at the threshold 0.5
- `real_plumes_found`: as in `runs.csv`

#### textures_by_run.csv
Shares of each run by condition. Written by `5_analyse.py`.

#### textures_means_of_seeds.csv
Means of three seeds and differences (Figure 5c, Table S20). Written by `5_analyse.py`.

#### annotated_plumes_means_of_seeds.csv
Share of annotated plumes found at 5 % false alarms, means of three seeds and differences (Figure 5d, Table S20). Written by `5_analyse.py`.
- `sites`: **name**: all sites or new sites

#### scores_textures.csv.gz
One row per image, run and condition. Written by `4_score.py`.

#### scores_annotated_plumes.csv.gz
One row per real test image and run: 4,073 images, 1,073 with an annotated plume. Written by `4_score.py`.
- `plume`: True if the image has an annotated plume

#### metered_releases.csv
Shares of each run at 129 overpasses of metered releases. Written by `5_analyse.py`.
- `overpasses_used`: overpasses without a release, with a release, or with a release in a class of rate
- `measure`: any alert, or localized within 500 m of the release

#### metered_releases_scores.npz
Scores behind the table before. Written by `4_score.py`.
- `runs`: 9 names, insertion and seed
- `events`: 129 overpasses, as `place_date_satellite`
- `difference`: 129 x 10, difference between the target and each reference, reflectance
- `one`: 129 x 9 x 10 x 2 (overpass, run, reference, value). The first value is the score, the second the share of the strongest region within 500 m of the release
- `five`: 129 x 9 x 252 x 2, the same for the mean map of each set of five references

#### equal_false_alarms.csv
Comparison of the three insertions at equal false alarms, a second calculation with separate code (Section S9.5). **All numbers are in percent or percentage points.** An area under the ROC curve is multiplied by 100. Written by `later_checks.py`.
- `threshold`: rule for the threshold, or what is compared for an area under the ROC curve. `real` means the real test images
- `condition`: empty for real images
- `low`, `high`: seeds and spatial groups drawn at random
- `low_exact`, `high_exact`: the same with all 27 possible draws of the seeds
- `low_groups`, `high_groups`: only spatial groups resampled
- `seed_101`, `seed_102`, `seed_103`: value of each seed

#### later_checks.csv
Response of each run to the textures, calculated after the scores were known (Section S9.5). Written by `later_checks.py`.
- `quantity`: what was calculated. The logit is ln(s/(1-s)) of the score s
- `value`: the number; logit units, score (0-1), number of images, or area (0-1). Empty for two networks without this condition

#### insertion_pairs.csv
One row per methane map and calculation: the map was inserted at 10 m and on the 20 m grid into the same image (Section S9.5). Written by `2_check_insertion_pairs.py`.
- `calculation`: with the map and mask as the training code uses them, or as in the check of the archive. The edge of the plume is smoothed differently
- `target_image_id`, `usable`, `pixels`, `summed_change_10m_insertion_dn`, `summed_change_20m_insertion_dn`, `outside_grid_10m_insertion`, `outside_grid_20m_insertion`, `rms_outside_grid_20m_insertion_dn`, `rms_10m_insertion_dn`: as in `00_archive_checks/training_insertions_outside_grid.csv`

#### training_examples.csv
Response of five networks to 332 training examples with an inserted plume, each with five inputs (Section S9.5). Written by `training_examples.py`.
- `example`: number of the example in the training sequence of seed 101
- `run`: network; `starting network` is the network before training
- `input`: what was added to the example
- `logit_in_plume`: mean output of the network before the last step (logit) inside the plume label, no unit
- `loss`: loss function of the training for this example, no unit

#### learning_rate.csv
Choice of the learning rate from three short runs without insertion (Table S18). Written by `3_train.py`.
- `learning_rate`: learning rate, no unit
- `average_precision`: average precision on the validation images (0-1)
- `chosen`: True for the rate used in all nine runs

#### learning_rate_scores.csv
Scores of the 1,267 validation images in these runs. Written by `3_train.py`.
- `plume`: True if the image has an annotated plume
- `learning_rate_run`: learning rate of the run

#### weights_sha256.csv
SHA-256 digest of the final weights of each run. The weights are not in the repository.
- `epoch`: number of the epoch. Always 10

#### training_log.jsonl
One line per epoch: nine runs with ten epochs and three short runs with two. Written by `3_train.py`.
- `run`: name of the run; `rate_...` marks the short runs for the learning rate
- `training`: insertion used in training
- `seed`: seed
- `rate`: learning rate
- `examples_per_epoch`: number of examples per epoch
- `epoch`: number of the epoch
- `seconds`: duration, s
- `mean_loss`: mean loss of the epoch, no unit
- `none`, `real`, `inserted`, `blank`: number of examples without a plume, with a real plume, with an inserted plume, and with a plume that was drawn but not inserted. `inserted` is missing in runs without insertion
- `at`: time at the end of the epoch, with the offset from UTC

#### number_of_epochs.json
How the number of epochs was fixed. It depended only on the available time.
- `epochs`: number of epochs of all nine runs
- `spent_h`: hours from the start of the download to the end of the first run
- `epoch_h`: hours per epoch
- `expected_end_of_training`: expected end, local time
- `decided`: time of the decision

### 3.11 `results/09_reference_replacement/`

Replacement and number of references, and earlier experiments (Sections S8.5 to S8.7 and S8.9). Plumes are Gaussian and were inserted with earlier versions of the method. Shares are averages over places.

#### effects_209_sites.csv
Shares and differences at the 209 sites (Figure S8, Table S11). A `rule` with a minus sign means a difference. Written by `5_analyse.py`. All columns are in the common list; the measures are explained in Section 4.

#### effects_148_overpasses.csv
The same at 148 overpasses near cataloged plumes with ten references (Figure S8, Table S11). Written by `5_analyse.py`.

#### effects_173_overpasses.csv
The same at all 173 overpasses with five references (values of Figure 3c). Here `changed decisions` compares the decision from five references with those from each three of them. Written by `5_analyse.py`.

#### catalog_day_minus_earlier_day.csv
Differences between the catalog day and the earlier day (Table S13). Written by `6_extra_checks.py`.

#### number_of_references.csv
Shares with one to five references, added from the most recent backwards (Figure S9). Written by `6_extra_checks.py`.
- `references_used`: number of references
- `changed_against_five`: share of overpasses with another decision than with five references
- `new_alerts_against_five`: share of overpasses with an alert that is absent with five references

#### extra_checks.csv
One row per day and detector: what happens if every alert from any reference is followed up (Figure S10b, Section S8.7). Shares of the 173 overpasses unless noted. "Mean" is the mean of five scores. Written by `6_extra_checks.py`.
- `alert_best_reference`, `no_alert_best_reference`: alert or no alert with the best reference
- `extra_checks`: no alert with the best reference, but one with another of the five
- `alert_any_reference`: alert with at least one reference
- `no_alert_any_reference`: no alert with any reference
- `extra_checks_localized`: extra checks where the mean map has its strongest region at the source
- `extra_checks_localized_own_map`: extra checks where the map that raised the alert has it there
- `lost_with_mean_same_threshold`, `gained_with_mean_same_threshold`: alerts lost and gained when the mean replaces the best reference at the same threshold
- `lost_with_mean_calibrated`, `gained_with_mean_calibrated`: the same with the threshold calibrated for the mean
- `localized_lost_with_mean_calibrated`, `localized_gained_with_mean_calibrated`: the same for localized responses
- `localized_best_reference`: localized with the best reference
- `localized_best_reference_map`: the same when the place comes from the map of the best reference
- `localized_mean_calibrated`: localized with the mean at its calibrated threshold
- `best_reference_no_alert_but_alert_with_three`, `mean_no_alert_but_alert_with_three`: no alert with five references, but an alert with at least one choice of three of them
- `best_reference_alert_lost_with_some_three`, `mean_alert_lost_with_some_three`: alert with five references that disappears with at least one choice of three
- `best_reference_changed_with_three`, `mean_changed_with_three`: share of the ten choices of three with another decision, averaged
- `mean_minus_best_changed_with_three`: difference of the last two columns
- `extra_checks_per_no_alert`, `extra_checks_per_no_alert_low`, `extra_checks_per_no_alert_high`: extra checks divided by overpasses without an alert, with its interval
- `extra_checks_low`, `extra_checks_high`: interval of `extra_checks`
- `alerts_count`, `extra_checks_count`, `extra_checks_localized_count`: numbers of overpasses

#### turnover_of_alerts.csv
What happens to alerts when the five most recent references are replaced by the five before them, 148 overpasses (Figure S10a). Written by `5_analyse.py`.
- `metric`: what is counted. `some set` and `every set` mean the sets of five from the ten references
- `count`: number of overpasses; empty for the rows with both detectors

#### hypotheses_209_sites.csv
Prespecified hypothesis H1 on changed decisions (Table S6). Rows of MARS-S2L are a benchmark. Written by `5_analyse.py`.
- `sign`: expected sign of the difference, 1 or -1
- `p_one_sided`: not adjusted; Table S6 gives the Holm-adjusted value

#### hypotheses_133_sites.csv
Prespecified hypotheses H2 to H4 (Table S6). H2: the mean at an unchanged threshold localizes fewer plumes. H3: more plumes are never localized. H4: 10 m injection gives more localized plumes than sensor-consistent injection. Written by `5_analyse.py`.
- `sign`, `p_one_sided`: as in the table before

#### agreement_beyond_chance.csv
Agreement of decisions from two sets of references relative to chance (Table S11). Written by `agreement_beyond_chance.py`.
- `alert_rate`: share of alerts over all sets of five
- `kappa`: Cohen's kappa, no unit; 1 is full agreement and 0 agreement by chance. `low` and `high` are its interval

#### calibrated_thresholds.csv
Thresholds calibrated on images without a plume at 94 other sites (Section S6.3). Written by `5_analyse.py`.
- `rule`: detector and rule
- `threshold`: 0-1 for MARS-S2L, no unit for MBMP. 0.5 for MARS-S2L with a single reference is the published value and not calibrated
- `alert_rate`: share of alerts at this threshold
- `site_low`, `site_high`: 95 % interval of the threshold when sites are resampled. `group_low` and `group_high`: spatial groups resampled

#### range_of_absorption_table.csv
MBMP decisions when the absorption table is extended beyond its range (Section S6.2). Written by `7_range_of_absorption_table.py`.
- `share_above_6470`, `share_above_16000`: share of clear pixels where the retrieved enhancement of the target or of the reference exceeds 6,470 or 16,000 ppb
- `share_negative`: share of clear pixels where one of the two is negative
- `decisions_changed`: share of decisions that differ from those with the original table
- `changed_decisions`, `changed_decisions_original`: changed decisions after replacing all references, with the extended and with the original table

#### samples.csv
Size of the samples (Section S1). Written by `5_analyse.py`.
- `largest_group`: number of places in the largest spatial group
- `effective_groups`: number of equal groups that would give the same concentration: (sum of n)² / sum of n², with n the number of places in a group

#### earlier_averaging_five_scores.csv
Mean of five scores minus best single reference in two earlier experiments (Table S13). Written by `earlier_averaging_experiments.py`.
- `measure`: changed decisions, localized, never localized with any set, or changed decisions after two of five references are lost
- `p_two_sided`: two-sided p value, not adjusted
- `recount_low`, `recount_high`: 95 % interval from a second calculation with other random numbers

#### earlier_209_sites_test.csv
Prespecified test at the 209 sites with references of any date (Table S13, Figure S11). Mean of five scores minus best single reference. Written by `earlier_averaging_experiments.py`.
- `rate_kg_h`: always -1. This is a code for the mean of 1, 1.5, 2 and 3 t/h
- `standard_deviation`: standard deviation of the difference between sites
- `p`: two-sided p value
- `confirmed_below_zero`: True if the difference is negative and its adjusted p value is below 0.05

#### earlier_133_sites_hypotheses.csv
Prespecified hypotheses at the 133 sites for MARS-S2L (Tables S6 and S13, Figure S11). H1: the mean at the calibrated threshold loses fewer than 5 points of localized plumes. H2: at the threshold 0.5 it localizes fewer. H3: more plumes are never localized. H4: 10 m injection exceeds sensor-consistent injection by over 10 points. Written by `earlier_averaging_experiments.py`.
- `group_estimate`: estimate for the check with spatial groups; it equals `estimate`
- `without_largest_group_estimate`, `without_largest_group_low`, `without_largest_group_high`: without the largest spatial group
- `own_threshold_estimate`, `own_threshold_low`, `own_threshold_high`: with a threshold calibrated on the 133 sites; only for H1
- `checks_hold`: True if the interval excludes the limit in all checks

#### earlier_insertion_steps.csv
Which step of the insertion matters, 209 sites, wide Gaussian plume (Table S13). `alert`, `localized` and `never_localized` are shares. Written by `earlier_insertion_steps.py`.
- `insertion`: pathway
- `localized_low`, `localized_high`, `alert_low`, `alert_high`: intervals
- `never_localized`, `never_localized_low`, `never_localized_high`: plumes that no set of five references localizes, with the interval

### 3.12 `results/10_other_network/`

CH4UNet, a network from another group, at 373 images (Section S9.6). Its response to strong plumes was used to check if the experiment is informative.

#### shares.csv
Shares by condition. Written by `analyse.py`.

#### differences.csv
Differences between two conditions. Written by `analyse.py`.

#### scores.csv
One row per image and condition. Written by `score.py`.
- `mass_cut`: share of the plume mass above the range of the absorption table (0-1); 0 except for some plumes of 20 t/h

### 3.13 `source_data/`

Each file is named by the printed figure and panel, for example `Figure_3a.csv` for Figure 3, panel a. It holds the numbers that are drawn. The scripts in `scripts/figures/` write the files.

**These tables are in percent and percentage points, not in fractions.** 55 means 55 %. The upper limit of three intervals near 100 % (Figures 2a, 2b and 4c) is slightly above 100 %, because these limits are the estimate plus a multiple of its standard error (Section S7.1).

Columns with the same meaning in many of these files:

| Column | Meaning |
|---|---|
| `localized_percent` | share of localized images, percent |
| `localized_images` | number of localized images |
| `low_percent`, `high_percent` | 95 % interval of the share, percent |
| `difference_percentage_points` | difference between two shares, percentage points |
| `low_percentage_points`, `high_percentage_points` | 95 % interval of a difference, percentage points |
| `seed_101_percent`, `seed_102_percent`, `seed_103_percent` | value of each training seed, percent; empty for networks that were not trained here |
| `rate_t_h` | emission rate, t/h |

Names not listed here have the meaning of Section 2.

| File | One row | Other columns |
|---|---|---|
| `Figure_1b.csv` | pathway in the example scene | `peak_reduction_b12_percent`; `mean_reduction_in_plume_mask_b12_percent`: mean reduction of B12 inside the plume mask, percent |
| `Figure_1c.csv` | pathway in the example scene | `peak_outside_20m_grid_b12_percent`: largest absolute value of the part outside the 20 m grid, percent of B12; `rms_outside_20m_grid_in_plume_mask_b12_percent`: its rms inside the plume mask, percent of B12 |
| `Figure_2a.csv` | pathway and emission rate | |
| `Figure_2b.csv` | source of plume fields and pathway | `plume_fields`: source of the fields |
| `Figure_2c.csv` | difference between pathways | `role`: role of the comparison in the analysis plan. For the response effect minus the sampling effect, two differences are compared |
| `Figure_3a.csv` | overpass with a release | `overpass`: place, date and satellite; `observed_percent`: observed share; `predicted_10m_injection_percent`, `predicted_10m_response_percent`, `predicted_sensor_consistent_percent`: predicted shares, percent |
| `Figure_3b.csv` | class of rate and kind of share | `rate_class`: range of the rate; `share`: predicted by a pathway, or observed |
| `Figure_3c.csv` | kind of share near cataloged plumes | `share`: inserted plumes, published curve, or observed. The curve has no interval |
| `Figure_4a.csv` | condition in the example scene | `rms_change_in_plume_mask_b12_percent`: rms change of B12 inside the plume mask, percent |
| `Figure_4b.csv` | condition in the example scene | |
| `Figure_4c.csv` | condition | |
| `Figure_4d.csv` | inserted plume, whole or without its incompatible part | `insertion`: pathway; `part`: as inserted, or grid-compatible part; `excess_over_sensor_consistent_percentage_points`: share minus that of sensor-consistent injection |
| `Figure_5a.csv` | network and condition | |
| `Figure_5b.csv` | network and condition | |
| `Figure_5c.csv` | network and condition | |
| `Figure_5d.csv` | network and group of sites | `sites`: all sites or new sites; `real_plumes_found_percent`: share of annotated plumes found, percent |
| `Figure_6a.csv` | MARS-S2L version and condition | |
| `Figure_6b.csv` | CH4Net version and condition | |
| `Figure_S1.csv` | cell of one degree and sample | `latitude_deg`, `longitude_deg`: centre of the cell, degrees |
| `Figure_S2a.csv` | satellite, band and added methane | `air_mass_factor`: no unit; `added_methane_mol_m2`: added column, mol/m²; `reduction_of_radiance_percent`: loss of radiance, percent |
| `Figure_S2b.csv` | satellite, Sun angle and added methane | `solar_zenith_angle_deg`: degrees; `added_methane_mol_m2`: mol/m²; `published_table_to_this_study_b12`: ratio of the absorption in B12, no unit |
| `Figure_S3a.csv` | wind regime | `transport_speed_m_s`: m/s; `10m_injection_percent`, `10m_response_percent`, `20m_averaging_percent`, `sensor_consistent_percent`: share localized with each pathway, percent |
| `Figure_S3b.csv` | wind regime | `transport_speed_m_s`: m/s. The difference is 10 m minus sensor-consistent injection |
| `Figure_S4.csv` | subset of sites or other assumption | `subset_or_assumption`: its name; `pairs_of_site_and_regime`: number of pairs; `localized_10m_injection_percent`, `localized_sensor_consistent_percent`: shares, percent |
| `Figure_S5.csv` | scene and condition | `percentile`: position of the scene (see `quantile` in `example_scenes.csv`), percent |
| `Figure_S6a.csv` | image and condition | `largest_change_b12_percent`: largest relative change of B12, percent; `share_of_images_percent`: share of images up to this value, percent |
| `Figure_S6b.csv` | fifth of the images and condition | `fifth`: 1 (weakest) to 5 (strongest change); `median_largest_change_b12_percent`: median of the largest change in this fifth, percent |
| `Figure_S7a.csv` | condition | |
| `Figure_S7b.csv` | site and insertion | `insertion`: pathway or routine; `outside_20m_grid_percent`: part of the change outside the 20 m grid, percent |
| `Figure_S8a.csv` | detector, images and rule | `images`: kind of images; `changed_decisions_percent`: percent |
| `Figure_S8b.csv` | detector and images | `images`: kind of images; `prespecified_test`: True for the test fixed in advance; `change_of_changed_decisions_percentage_points`: mean of five scores minus best single reference |
| `Figure_S8c.csv` | detector, images and rule | `images`: kind of images |
| `Figure_S8d.csv` | detector, images and rule | `images`: kind of images; `never_localized_percent`: images not localized with any set of five, percent |
| `Figure_S9a.csv` | detector, rule and number of references | `references_used`: number; `alerts_percent`: share of alerts, percent |
| `Figure_S9b.csv` | detector, rule and number of references | `references_used`: number |
| `Figure_S9c.csv` | detector, rule and number of references | `references_used`: number; `decisions_unlike_five_references_percent`: share of decisions that differ from those with five references, percent |
| `Figure_S10a.csv` | detector and rule | `alerts_removed`, `alerts_added`, `alerts_unchanged`: number of alerts among 148 overpasses |
| `Figure_S10b.csv` | detector and day | `images`: catalog day or earlier day; `alerts_per_100_overpasses`, `extra_checks_per_100_overpasses`, `all_reviews_per_100_overpasses`: alerts, extra checks and their sum per 100 overpasses |
| `Figure_S11.csv` | study and outcome | `study`: sample; `outcome`: what is compared, mean of five scores minus best single reference; `prespecified_criterion_met`: True if the criterion fixed in advance was met |

## 4. Names used in the tables

**Pathways** (Figure 1)

| Name | Meaning |
|---|---|
| 10 m injection | absorption multiplied onto the stored 10 m pixels |
| 10 m response | as before, after smoothing with the instrument response |
| 20 m averaging | absorption averaged over the 20 m pixels, then interpolated to 10 m |
| sensor-consistent | instrument response and 20 m pixels, then interpolated to 10 m |

**Textures and other conditions**

| Name | Meaning |
|---|---|
| nothing added | the image is unchanged |
| compatible texture | random texture that an image with this 20 m grid can have |
| incompatible texture | random texture of equal rms that no image with this 20 m grid can have |
| shifted texture | the compatible texture moved by one 10 m pixel in both directions |
| shifted texture, amplified | the shifted texture made stronger, so that its part outside the grid equals that of the incompatible texture |
| compatible texture, amplified | the compatible texture multiplied by the same factor |
| texture outside both grids | random texture outside the bilinear and the bicubic grid |
| compatible texture, amplitude x2, x4, x8 | compatible texture multiplied by 2, 4 or 8 |
| incompatible texture in a disk | the texture fills a disk of the same area instead of the plume mask |
| incompatible texture in B12 only | B11 is unchanged |
| compatible part, incompatible part of ... | part of the change by this pathway that lies on, or outside, the 20 m grid |
| sensor-consistent + ... | the named part or texture was added to a sensor-consistent plume |
| sensor-consistent, shifted 20 m grid | sensor-consistent plume with the 20 m grid moved by one 10 m pixel |

**Parts of the injection experiment**

| Name | Meaning |
|---|---|
| main | ten MethaNet wind regimes, 1.5 t/h, four pathways |
| nothing added | the same images without a plume |
| emission rate | other rates from 1 to 5 t/h |
| MicroHH, WRF-LES, Gaussian plume | plume fields from other sources |
| absorption x0.8, x1.2 | weaker and stronger absorption |
| absorption, whole column | methane spread over the whole column |
| instrument response, width x0.85, x1.15 | narrower and wider instrument response |
| instrument response and 20 m averaging twice | an additional averaging over 20 m |
| source offset | source at the corner, edge or centre of a 20 m pixel |

**Plume sources and wind regimes**

| Name | Wind regimes |
|---|---|
| MethaNet LES | `L01` to `L10`, in order of wind; transport speed 0.7 to 4.6 m/s |
| MicroHH | four simulated releases, named by date and time |
| WRF-LES | `W02.0` to `W10.0`: wind speed in m/s |
| Gaussian plume | `G`: one plume at 4 m/s |

**Networks**

| Name | Meaning |
|---|---|
| MARS-S2L | published network, trained with simulated plumes |
| MARS-S2L, trained without simulated plumes | released version; also the starting network of the training experiment |
| CH4Net, trained with simulated plumes; CH4Net, trained without simulated plumes | released single-image networks |
| CH4UNet | network from another group |
| no insertion, 10 m insertion, 20 m-grid insertion | insertion used to train the nine networks of this study |

**Rules and thresholds**

| Name | Meaning |
|---|---|
| best single reference | score with the best reference |
| mean, median, weighted mean, largest of five scores | the five scores are combined. Weights are one over the difference to the target |
| mean of five maps | score of the mean map |
| random single reference | one of the five, drawn at random |
| threshold 0.5 | published threshold |
| calibrated threshold | threshold with the same alert rate as the best reference in images without a plume at other sites |
| published 0.5 or calibrated single-reference threshold | 0.5 for MARS-S2L, calibrated for MBMP |
| same threshold as the best single reference | the mean uses the threshold of the single reference |
| calibrated for the mean | the mean has its own calibrated threshold |

**Measures of the reference experiment**

| Name | Meaning |
|---|---|
| changed decisions | share of decisions that change when all five references are replaced |
| changed decisions, five newest and five oldest | only the split of ten references by date |
| changed decisions, disjoint pairs | pairs of references without a common image, out of five |
| changed localized decisions | the same for localized instead of alert |
| localized, alert | with the five most recent references |
| localized, mean over sets; alert, mean over sets | average over all sets of references |
| localized with every set; never localized with any set | all sets agree |
| alert with every set; no alert with any set | all sets agree |
| localized in the map of the best reference | the place comes from the map of the best reference |
| response in the shifted circle | strongest region in the circle or mask moved to the upwind side of the source |

## 5. License

All tables in `data/` have the license CC BY-NC-SA 4.0. Sources and exact terms are in [LICENSE-DATA.md](../LICENSE-DATA.md).
