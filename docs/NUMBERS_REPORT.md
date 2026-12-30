# Numbers of the article compared with the stored results

Written by `scripts/check_numbers.py`. Do not edit by hand.

A stored value matches if it differs from the printed number by less than half a unit of
the last printed digit. If it lies exactly between two printed values, it is a rounding tie.

## Summary

|  | cells of tables | text, captions, notes |
| --- | --- | --- |
| compared with a stored value: equal | 1930 | 680 |
| compared with a stored value: rounding tie | 9 | 0 |
| compared with a stored value: mismatch | 0 | 0 |
| number in a row label or fixed text: equal | 261 | - |
| setting, listed with a note | - | 519 |
| cited value, listed with its source | - | 36 |
| cannot be checked from the repository | - | 28 |
| changed in the article since the list was made | - | 0 |
| in the article but not in the list | - | 0 |
| in the list but no longer in the article | - | 0 |
| all | 2200 | 1263 |

## Mismatches and rounding ties in tables

| table | row | column | printed | rebuilt | stored value | outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Table S6 | 10 m injection - sensor-consistent > 10 points (primary) | p (Holm) | 0.0001 | 0.0001 | 5e-05 | rounding tie |
| Table S6 | 10 m injection - 10 m response > 0 | p (Holm) | 0.0003 | 0.0003 | 0.00025 | rounding tie |
| Table S6 | 10 m injection - 20 m averaging > 0 | p (Holm) | 0.0003 | 0.0003 | 0.00025 | rounding tie |
| Table S7 | 32 sites not used in earlier work | 10 m (%) | 93.8 | 93.8 | 93.7500 | rounding tie |
| Table S7 | United States | sensor-consistent (%) | 31.2 | 31.2 | 31.2500 | rounding tie |
| Table S7 | United States | difference (points) | 62.7 | 62.7 | 62.7500 | rounding tie |
| Table S10 | incompatible texture | CH4Net, without | 3.1 | 3.1 | 3.1500 | rounding tie |
| Table S12 | 3–5 t/h | earlier day (%) | 21.1 | 21.1 | 21.0500 | rounding tie |
| Table S16 | 10 m injection | MARS-S2L, without | 6.2 | 6.2 | 6.2500 | rounding tie |

## Mismatches, rounding ties and changes in the text

None.

## Numbers of the text without a row in numbers_in_text.csv

None.

## Table cells whose words differ

None.

## Numbers that cannot be checked from the repository

| place | printed | reason |
| --- | --- | --- |
| Article, Network Versions and Training Experiment | 5.6 | million examples; derived from the released weight and configuration files of the detector |
| SI, S1.4 Overpasses near cataloged plumes | 1.6 | needs rows of the Carbon Mapper catalog, which may not be redistributed (median cataloged rate) |
| SI, S1.4 Overpasses near cataloged plumes | 30 | needs rows of the Carbon Mapper catalog, which may not be redistributed (overpasses without a wind direction) |
| SI, Table S1 | 38 | needs rows of the Carbon Mapper catalog, which may not be redistributed (reasons for removal) |
| SI, Table S1 | 24 | needs rows of the Carbon Mapper catalog, which may not be redistributed (reasons for removal) |
| SI, Table S1 | 4 | needs rows of the Carbon Mapper catalog, which may not be redistributed (reasons for removal) |
| SI, S4 Methane fields, plume mask, and mass | 1.01 | check of the averaging of MicroHH columns at three moments; its values were not stored in a table |
| SI, S4 Methane fields, plume mask, and mass | 1.27 | check of the averaging of MicroHH columns at three moments; its values were not stored in a table |
| SI, S8.3 Texture controls | 73 | number of sites that follow the majority outcome; needs the cloud masks of the images |
| SI, S8.3 Texture controls | 73 | number of sites that follow the majority outcome; needs the cloud masks of the images |
| SI, Figure S5 | 73 | number of sites that follow the majority outcome; needs the cloud masks of the images |
| SI, S9.2 Shift of the 20 m grid | 0.95 | median ratio of the amplitudes inside the plume mask |
| SI, S9.3 Texture and plumes at other sites | 151 | number of sites in the registered list; the published list has one row per image and new site codes |
| SI, S9.4 Plumes inserted at the points of metered releases | 0.00001 | largest difference between two runs of the same program; the table of this check is not published |
| SI, S9.5 Training experiment | 0.018 | p value of H6 with fixed training seeds; not stored in a table |
| SI, Table S18 | 58,055 | read from the released weight file of the detector |
| SI, Table S18 | 5.6 | million examples; derived from the released weight and configuration files of the detector |
| SI, Table S18 | 5 | average weight of real plumes in the loss; not stored in a table |
| SI, S9.7 Deviations from the registered plan | 68 | needs rows of the Carbon Mapper catalog, which may not be redistributed (images whose two wind speeds differ by more than a factor of two) |
| SI, S9.7 Deviations from the registered plan | 7 | needs the decisions with the wind of the catalog, which are withheld |
| SI, S9.7 Deviations from the registered plan | 1.6 | comparison of two ways to resample; not stored in a table |
| SI, S10.1 Design and checks | 1 | record of the checks made by the authors |
| SI, S10.1 Design and checks | 80 | record of the checks made by the authors |
| SI, S10.1 Design and checks | 318 | record of the checks made by the authors |
| SI, S10.1 Design and checks | 166 | record of the checks made by the authors |
| SI, S10.1 Design and checks | 60 | record of the checks made by the authors |
| SI, S10.1 Design and checks | 2761 | record of the checks made by the authors |
| SI, S10.1 Design and checks | 0.6 | record of the checks made by the authors |

## Compared numbers by table and section

| table (cells) | numbers | compared with a stored value | equal |
| --- | --- | --- | --- |
| Table S1 | 60 | 37 | 37 |
| Table S2 | 99 | 99 | 99 |
| Table S3 | 19 | 15 | 15 |
| Table S4 | 110 | 96 | 96 |
| Table S5 | 21 | 20 | 20 |
| Table S6 | 105 | 80 | 77 |
| Table S7 | 154 | 144 | 141 |
| Table S8 | 58 | 50 | 50 |
| Table S9 | 98 | 74 | 74 |
| Table S10 | 211 | 200 | 199 |
| Table S11 | 45 | 42 | 42 |
| Table S12 | 37 | 30 | 29 |
| Table S13 | 65 | 47 | 47 |
| Table S14 | 37 | 24 | 24 |
| Table S15 | 222 | 220 | 220 |
| Table S16 | 270 | 260 | 259 |
| Table S17 | 306 | 240 | 240 |
| Table S19 | 96 | 81 | 81 |
| Table S20 | 187 | 180 | 180 |

| section, caption or note | numbers | compared with a stored value | equal |
| --- | --- | --- | --- |
| Article, Abstract | 17 | 11 | 11 |
| Article, Introduction | 4 | 0 | 0 |
| Article, Table 1 | 14 | 13 | 13 |
| Article, Images and Detector | 11 | 3 | 3 |
| Article, Simulated Plumes and Injection Pathways | 20 | 3 | 3 |
| Article, Figure 1 | 4 | 0 | 0 |
| Article, Real Plumes | 22 | 9 | 9 |
| Article, Controls without Methane | 22 | 10 | 10 |
| Article, Network Versions and Training Experiment | 21 | 5 | 5 |
| Article, Statistics and Registration | 8 | 3 | 3 |
| Article, The Insertion Grid Sets the Apparent Detection Rate | 48 | 32 | 32 |
| Article, Figure 2 | 5 | 0 | 0 |
| Article, Metered Releases Fall Far Short of Insertion at 10 m | 61 | 44 | 44 |
| Article, Figure 3 | 5 | 3 | 3 |
| Article, The Network Responds to Insertion Texture without Methane | 74 | 62 | 62 |
| Article, Figure 4 | 8 | 3 | 3 |
| Article, Figure 5 | 9 | 4 | 4 |
| Article, Networks Trained without Simulated Plumes Ignore the Texture, but the Cause Is Open | 51 | 37 | 37 |
| Article, Figure 6 | 4 | 1 | 1 |
| Article, Implications for Methane Monitoring | 14 | 7 | 7 |
| Article, Limitations | 8 | 1 | 1 |
| Article, Data Availability Statement | 4 | 0 | 0 |
| Article, Notes | 2 | 0 | 0 |
| SI, S1.1 Injection experiment | 18 | 13 | 13 |
| SI, Figure S1 | 1 | 0 | 0 |
| SI, S1.2 Reference experiment | 7 | 5 | 5 |
| SI, S1.3 Metered releases | 25 | 12 | 12 |
| SI, S1.4 Overpasses near cataloged plumes | 28 | 11 | 11 |
| SI, Table S1 | 8 | 2 | 2 |
| SI, S2 Recovery of 20 m pixels | 39 | 17 | 17 |
| SI, S3 Absorption by the added methane | 18 | 6 | 6 |
| SI, S4 Methane fields, plume mask, and mass | 25 | 6 | 6 |
| SI, Table S3 | 2 | 0 | 0 |
| SI, S5 Instrument response | 17 | 6 | 6 |
| SI, S6.1 Network | 8 | 0 | 0 |
| SI, S6.2 MBMP detector | 9 | 3 | 3 |
| SI, S6.3 Calibrated thresholds | 17 | 16 | 16 |
| SI, Table S5 | 2 | 0 | 0 |
| SI, S7.1 Injection experiment | 5 | 0 | 0 |
| SI, S7.2 Reference experiment | 12 | 6 | 6 |
| SI, Table S6 | 3 | 0 | 0 |
| SI, S8.1 Injection experiment | 5 | 4 | 4 |
| SI, Table S7 | 3 | 0 | 0 |
| SI, Figure S3 | 3 | 0 | 0 |
| SI, Figure S4 | 3 | 0 | 0 |
| SI, S8.2 Metered releases: earlier exploratory comparison | 66 | 41 | 41 |
| SI, Table S8 | 5 | 0 | 0 |
| SI, S8.3 Texture controls | 37 | 18 | 18 |
| SI, S8.4 Released versions with and without simulated plumes | 61 | 43 | 43 |
| SI, Table S10 | 4 | 1 | 1 |
| SI, Figure S5 | 3 | 0 | 0 |
| SI, Figure S7 | 4 | 1 | 1 |
| SI, S8.5 Replacement of reference images | 54 | 43 | 43 |
| SI, Table S11 | 3 | 2 | 2 |
| SI, Figure S8 | 4 | 2 | 2 |
| SI, Figure S9 | 1 | 1 | 1 |
| SI, Figure S10 | 3 | 2 | 2 |
| SI, S8.8 Overpasses near cataloged plumes by emission rate | 15 | 4 | 4 |
| SI, Table S12 | 5 | 0 | 0 |
| SI, Table S13 | 1 | 0 | 0 |
| SI, Figure S11 | 6 | 2 | 2 |
| SI, S9.1 Registration and what was known before | 2 | 0 | 0 |
| SI, Table S14 | 5 | 1 | 1 |
| SI, S9.2 Shift of the 20 m grid | 19 | 10 | 10 |
| SI, Table S15 | 7 | 3 | 3 |
| SI, S9.3 Texture and plumes at other sites | 27 | 20 | 20 |
| SI, Table S16 | 2 | 2 | 2 |
| SI, S9.4 Plumes inserted at the points of metered releases | 36 | 28 | 28 |
| SI, Table S17 | 2 | 0 | 0 |
| SI, S9.5 Training experiment | 106 | 70 | 70 |
| SI, Table S18 | 10 | 3 | 3 |
| SI, Table S19 | 15 | 5 | 5 |
| SI, Table S20 | 3 | 0 | 0 |
| SI, S9.6 A network from another group (not registered in its final form) | 13 | 8 | 8 |
| SI, S9.7 Deviations from the registered plan | 21 | 12 | 12 |
| SI, S10.1 Design and checks | 7 | 0 | 0 |
| SI, Table S21 | 22 | 0 | 0 |

## Limits of this check

Not read: citations, links, file digests, display equations, title page and authors,
numbers written as words, digits in names (Sentinel-2, B12, H1), column headings of the rebuilt
tables as cells (their numbers are checked as text), and numbers drawn inside the figures.

The limits of the rank correlations in the text are drawn again with a fixed
random seed. All other intervals are read from the stored tables.
