# Do Sentinel-2 methane detectors respond to methane or to the way simulated plumes are inserted?

**Authors:** Madina Sissenbay, Izbassar Orynbassar

**Preregistration.** This plan was written on 26 December 2026, before the first new network score was computed. Some conditions of Experiment A had already been scored in an earlier experiment; Section 3 gives those results.

## 1. Background and questions

Methane detectors for satellite images are often trained and tested on simulated plumes. The plume is calculated and then inserted into a real image. Sentinel-2 records the two bands that are sensitive to methane, B11 and B12, with 20 m pixels. Image archives often store these bands interpolated to 10 m. A plume inserted into the 10 m image leaves a fine texture that interpolation from 20 m pixels cannot produce. In an earlier experiment, the published MARS-S2L detector responded to this texture in images to which no methane had been added. We now ask what exactly the detector responds to, whether the result holds at other places, and whether the way of insertion during training causes it.

| Experiment | Question | Status |
|---|---|---|
| A | Does the network notice a violation of the 20 m grid, or does it respond to any fine ripple? | the rule for interpreting the result is fixed in advance |
| B | Does the response to texture without methane repeat at places where this texture has not been inserted before? | confirmatory, H1–H3 |
| C | What do three ways of insertion predict under the conditions of the metered releases? | a check; the observations are already known |
| D | Does a network from another group show the same response? | descriptive, if open weights can be found |
| E | Does the way of insertion during training itself cause the response? | confirmatory, H4–H6 |

This plan was first written in Russian (see Section 13). In the Russian text and in the checksum file, Experiments A to D are numbered 2A to 2D, and Experiment E is number 3.

## 2. Terms

- **Networks.** We use four sets of weights: MARS-S2L and CH4Net, each trained with and without simulated plumes. MARS-S2L compares the target image with an earlier image of the same place. CH4Net sees only the target image. "The published MARS-S2L" is the version trained with simulated plumes. Networks, preprocessing and probability maps are the same as in our earlier experiments.
- **Developers and archive.** The *developers* are the authors of MARS-S2L. The *archive* is their public data set UNEP-IMEO/MARS-S2L on Hugging Face (version c26b1d7e31a0). It has a training, a validation and a test split.
- **20 m grid.** All 10 m images that bilinear interpolation from 20 m pixels can produce. These images form a linear subspace. The part of a change "outside the grid" is what remains after least-squares projection onto this subspace. A change violates the grid if it has such a part.
- **Textures without methane.** The *compatible* texture is random and lies on the 20 m grid. The *incompatible* texture is random and lies outside it. The *shifted* texture is the compatible texture moved by one 10 m pixel. The *amplified pair* is the shifted and the compatible texture, both multiplied by the same factor. The amplified compatible texture is the *control* of this pair. "Unchanged" means the same image with nothing inserted.
- **Three ways to insert a plume.** *10 m injection*: the absorption is applied to the interpolated 10 m pixels, without the blur of the instrument. *10 m response*: the same, but the absorption is first blurred by the instrument response. *Sensor-consistent*: the blurred absorption is applied to the recovered 20 m pixels, which are then interpolated to 10 m.
- **Plume fields.** The plumes come from the MethaNet large-eddy simulations. A *plume field* is one simulated map of methane. A *wind regime* is a group of plume fields with the same mean wind speed. We use ten wind regimes from this data set.
- **Strength.** The root-mean-square size of a change in one band. We also call it the *dose* when we ask whether a response depends on it. Pixel values are given in digital numbers (DN).
- **Fine ripple.** Variation on the scale of a few pixels, whatever its relation to the grid.
- **pp** stands for percentage points, **AP** for average precision.

## 3. What we knew before the plan was fixed

### 3.1 Earlier results

- **Response to texture** (our earlier experiments with textures and with the four sets of weights; 373 images, share localized). The published MARS-S2L localized the incompatible texture in 94.6% of images, the compatible texture in 1.3%, and something in the unchanged image in 1.6%. In the same order, MARS-S2L trained without simulated plumes gave 0.8%, 0.3% and 0.8%. CH4Net trained with them gave 100%, 1.3% and 1.6%, and CH4Net trained without them 1.6%, 1.6% and 1.6%. The direction of H1–H3 is therefore expected. Only the places are new.
- **Plumes of 1.5 t/h** in the same images. The published MARS-S2L localized 93.8% with 10 m injection and 44.0% with sensor-consistent insertion. The version trained without simulated plumes localized 21.7% and 19.3%.
- **Metered releases** (our earlier analysis of satellite overpasses during controlled releases). Here the measure was an alert with at least half of the strongest region of an average map within 500 m of the release point (see Section 7). The published MARS-S2L gave such a response in 17.3% of cases at 0.54–0.99 t/h (39 dates) and in 19.3% at 1.00–1.68 t/h (15 dates). On 49 dates that we took to be free of releases the share was 3.4%. On 7 of these dates a release began 2–4 h after the overpass; without them the share is 3.2%. Tests with simulated plumes at other places predict 94.0% (10 m injection) and 32.0% (sensor-consistent) for 1.00–1.68 t/h.
- **Field places** (locations of plumes cataloged by other instruments, used in an earlier experiment). In images from an earlier day, the published network responded at the source in 6.4% of cases. Gaussian plumes have already been inserted into these images. The network then responded at the source in 45.4% of cases with 10 m injection and in 20.7% with sensor-consistent insertion. These plumes had the cataloged rate, not 1.5 t/h. The measure also differs from "localized" in Section 4: here an alert counted if the strongest region of the average map of five references touched a circle of 300 m around the source. Neither textures nor MethaNet plumes have been inserted there.
- **Independent work.** Raszka et al. (Zenodo, doi 10.5281/zenodo.25431972) compared the same weights on inserted plumes, without a control for texture.
- **Recalculation.** We recalculated 135 numbers of our earlier results from the stored scores. All agreed; the largest difference was 0.05 pp.

### 3.2 Images used to train the networks

We examined 300 Sentinel-2 images from 300 sites of the training split (`train_2023`), drawn with seed 20261226. No network was run for this.

| B11 and B12 of the target image | Images |
|---|---|
| bilinear interpolation of 20 m pixels; the residual is at the level of rounding (0.25 DN) | 265 |
| bicubic interpolation (a = −0.5); same residual | 18 |
| neither of the two: two images are cubic B-splines; the others are probably mosaicked, shifted, or have empty edges | 17 |

- The grid phase is the distance from the center of a 20 m pixel to the center of the first 10 m pixel of the image, counted in 20 m pixels along each axis. It is mostly ¼ along both axes and is the same in both bands. The number a in the table is the parameter of the bicubic kernel. Nearest-neighbor interpolation does not fit: its residual is tens of DN.
- **At phases of ¼ and ¾, bicubic interpolation with a = −0.5 and bilinear interpolation span the same subspace.** Projection cannot tell them apart. We told them apart because the original 20 m pixels are whole numbers. The mean of cos(2π·n) over the recovered pixels n is 0.17 in the bilinear images and 0.48 in the bicubic images; for the wrong kernel it is near 0. Our earlier conclusion that the images are "bilinear, not bicubic" was not fully justified, but it was correct: by this criterion all 374 scenes of our earlier injection experiment and all 153 images of the field places are bilinear.
- All 18 bicubic images were written to the archive before August 2024. Almost all bilinear images were written later. The present archive was therefore not prepared in a uniform way. The word "bicubic" in the developers' preprint is consistent with this, but our finding does not prove that statement.
- **We checked the present files of the archive, not necessarily the files on which the networks were trained.** The developers' training table is dated 2 March 2025, but 276 of the 300 files (97% of the whole split) were updated later. The earlier versions are unknown.
- The reference image in the same files was shifted for alignment and is usually not an exact interpolation (median residual from bilinear interpolation: 1.6 DN).

We also examined 300 methane maps used for training (developers' filter 3.5–70 t/h; 3.5–61 t/h in our sample; 73 sites). Of the inserted change, 7.3% lies outside the 20 m grid (median; 5th to 95th percentile: 2.6–18.6%). After rotation and insertion with the developers' code the share is 8.7%. With the insertion C20 of Experiment E it is 0.8%, which is the effect of rounding.

### 3.3 Properties of the textures, measured without a network

The table gives medians over 373 images. A share is a ratio of root-mean-square strengths before rounding. For the weak textures, rounding adds about 8% outside the grid (for the compatible texture, 0 becomes 8%). For the plumes, rounding is already included. The bilinear grid is the 20 m grid of Section 2; the bicubic grid is defined in the same way for bicubic interpolation. Nodes are the centers of the 20 m pixels. Section 4 describes the plume mask, the texture outside both grids, and the plume with shifted nodes.

| Change | Outside the bilinear grid | Outside both grids (bilinear and bicubic) | Largest change of B12 |
|---|---|---|---|
| compatible texture | 0 | 0 | 0.5% |
| shifted texture | 60% | 43% | 0.5% |
| **shifted texture, amplified** (factor 1.66) | 60% | 43% | 0.8% |
| **compatible texture, amplified** (same factor) | 0 | 0 | 0.9% |
| incompatible texture | 100% | 82% | 0.6% |
| texture outside both grids | 100% | 100% | 0.5% |
| 10 m injection | 26% | 19% | 5.4% |
| sensor-consistent | 2.4% (rounding) | 1.9% | 2.2% |
| sensor-consistent, shifted nodes | 6.5% | 3.2% | 2.2% |

**Known limitation.** The shifted texture violates the grid less strongly than the incompatible texture: its part outside the grid has 0.6 of the strength. An intermediate or weak response to it (below 5 pp) could therefore be explained by the dose and not only by fine ripple. This is why we added the amplified pair.

**The amplified pair before any scoring** (373 images, both bands). The factor is 1.66 (median; 5th to 95th percentile: 1.57–1.74; range 1.50 to 1.88). Before rounding, the strength outside the grid equals that of the incompatible texture exactly. After rounding, the ratio is 1.00 (median; range 0.97 to 1.17; the large deviations occur for the weakest textures in B11). The two amplified textures have the same total strength. The equality holds for the whole image and for the bilinear grid. Inside the mask, the strength outside the grid is 0.95 of that of the incompatible texture (median; range 0.90 to 0.98). Outside both grids it is 0.87 (0.80 to 0.95).

**What is already known about this pair.** In an earlier experiment we scored the compatible texture at 2, 4 and 8 times its strength. The published MARS-S2L localized it in 7.5%, 29.8% and 55.0% of images, against 1.3% without amplification. The result for the control with factor 1.66 is therefore almost predictable (between 1.3% and 7.5%). No network has seen the shifted texture, plain or amplified.

**What is known about the dose.** In an earlier exploratory experiment on 76 images without added methane, we inserted only the part of a plume that lies outside the grid. The part left by the 10 m injection was localized in 92.1% of images. The part left by the 10 m response, which is about 6 times weaker, was localized in 27.6%, against 3.9% in unchanged images. The two patterns differ. So strength matters. But inside the mask, the part of the shifted texture outside the grid is 3.4 times stronger (median; range 2.5 to 5.0) than the part that was localized in 27.6%. If the pattern does not matter, a response to the shifted texture below 5 pp is hard to explain by dose alone. The patterns differ, so the dose still has to be tested. For the incompatible texture itself, the response hardly depends on strength between images. In the fifth of the images with the weakest incompatible texture (largest change of B12: 0.33%) it was localized in 93%, and in all fifths in 89–100%. We will report this next to the result. For a plume, shifting the nodes gives a share outside the grid close to that of the 10 m response (6.5% and 6.0%).

## 4. Common rules

- **Score, alert, localized.** The network gives a probability for each pixel. The *score* of an image is the highest threshold at which a connected region of at least 100 pixels remains. This region is the *strongest region*. An *alert* is a score above 0.5. A plume or texture is *localized* if there is an alert and at least half of this region lies in the plume mask extended by 20 m. Textures and plumes share one mask, taken from the methane column at 1.5 t/h.
- **Reference image.** We use the best of the available earlier images (up to five), judged by similarity in the visible bands and B11 and chosen before the insertion. In Experiments A and B, the location is judged on the map from this one reference, as in our earlier experiment with the four sets of weights.
- **Textures.** There is one random pattern per image. It is drawn inside the plume mask extended by 20 m and then projected onto the grid or outside it. All textures have the same root-mean-square strength in each band, equal to that of the incompatible part of the 10 m injection. The shifted texture is the same compatible texture moved by one 10 m pixel along rows and columns. The texture outside both grids is the least-squares residual from the sum of the bilinear and the bicubic (a = −0.75) subspaces; at a = −0.5 the bicubic subspace coincides with the bilinear one.
- **Amplified pair.** The factor is calculated separately for each image and band. It is the strength of the incompatible texture divided by the strength of that part of the shifted texture which lies outside the bilinear grid of this image, before rounding. Both the shifted and the compatible texture are multiplied by this factor. No new random pattern is drawn.
- **Plume with shifted nodes.** The sensor-consistent insertion is calculated for a source moved by one 10 m pixel. The resulting change is then moved back.
- **Rounding** is the same as in the archive. Pixel values are never below zero.
- **Values that are not finite numbers.** We found a fault in a numerical library on our computer (Apple Accelerate): a matrix product can contain NaN ("not a number") although all input values are finite. Therefore a NaN, an infinity or an empty cell in the input or output of a checked function stops the program. The checked functions cover the way from the image to the conclusion: recovery of the 20 m pixels, insertion, textures, preparation of the image and similarity of the references, input and output of the network, maps, scores, rules and intervals. All top-level functions of each program are checked too, and so are the functions of any other new module. Turning a NaN into a whole number (images are stored as whole numbers) and dividing 0 by 0 also stop the program. All bootstrap samples are checked, not only the estimate.
- **What happens after such a stop.** The image is not skipped, and an empty value is not replaced by zero. We look for the cause, record it as a deviation, and repeat the whole calculation. For training, the failure rule in Section 9 applies. The check is switched on together with the test of the checksums, and the programs of Experiments A to E do not run without it. It also covers helper processes, threads and the workers of the data loader. Before scores are compared with a threshold, before a minimum is chosen and before an average is taken, each table is checked and its number of rows is compared with the image list. Otherwise a missing score would count as "not localized". We have tested these checks with planted faults. Columns in which gaps are expected, for example the reason for excluding an image, are named openly in the code. The earlier selection rules remain: in Experiment C, an image without wind data in the catalog is not used, as in our earlier analysis of the metered releases, and we report how many there are (see also the notes in Section 7).

## 5. Experiment A: grid violation or fine ripple

We use 373 images: the 374 scenes of our earlier injection experiment without one scene in which too little of the plume mask is clear. Images, wind regimes, masks and random numbers are the same as in our earlier experiment with the four sets of weights. Conditions without methane: unchanged, compatible, shifted, incompatible, outside both grids, **shifted amplified** and **compatible amplified**. Plumes: sensor-consistent, sensor-consistent with shifted nodes, and 10 m injection.

**Check before interpreting the result.** The unchanged image, the compatible texture, the incompatible texture and the two earlier plume insertions must reproduce the decisions of the earlier experiment in at least 99% of cases. If they do not, we stop and look for the cause.

**First rule.** It uses the published MARS-S2L and the share localized, shifted minus compatible. The shifted texture is the compatible texture at a wrong position on the grid. If the network notices violations of the grid, it should respond to the shifted texture. If it hardly responds, fine ripple is the better explanation of its response to the incompatible texture.

| Difference | Conclusion |
|---|---|
| more than 20 pp | the network notices the violation of the grid |
| less than 5 pp | the network responds to fine ripple (with the reservation about dose in Section 3.3) |
| 5 to 20 pp | undecided |

The conclusion follows from the estimate. If the whole 95% interval lies in the same row of the table, we call the conclusion firm, otherwise preliminary. The plumes, the other three networks and the texture outside both grids are reported alongside and do not change the conclusion.

**Rule for the amplified pair.** It was written before any scoring and uses the same network and the same measure. The pair answers one question: can the small strength outside the grid explain a weak response to the shifted texture?

| Shifted amplified minus compatible amplified | Compatible amplified minus unchanged | Conclusion |
|---|---|---|
| more than 20 pp | any | at equal strength outside the grid, the network notices the shift of the grid |
| less than 5 pp | not more than 20 pp | the small strength outside the grid does not explain the weak response to the shifted texture |
| less than 5 pp | more than 20 pp | a strong texture on the grid is enough for a response |
| 5 to 20 pp | any | undecided |

- The conclusion follows from the estimates. It is firm if the whole 95% interval of the first difference stays in the same row; in the two rows with "less than 5 pp", the whole interval of the second difference must stay there too. Otherwise it is preliminary.
- **Incompatible minus shifted amplified.** If this difference is more than 10 pp, the strength outside the grid is not enough to explain the whole response to the incompatible texture, and the pattern matters too. We report this with any conclusion. A difference of 10 pp or less does not prove that the pattern is unimportant, because both shares may be near the ceiling (the incompatible texture was localized in 93% even where it was weakest). We report the shares and scores of all conditions alongside.
- If the compatible amplified texture exceeds the unchanged image by more than 20 pp, we state next to any conclusion that such a texture on the grid causes a response by itself. We do not expect the third row: even at twice its strength, the compatible texture was localized in only 7.5%. If the control is above 80%, the first row cannot be reached, and we will say so.

**How the two rules are combined**

| First rule | Amplified pair | Conclusion of Experiment A |
|---|---|---|
| notices the violation | notices the shift | the network notices the violation of the grid |
| fine ripple, or undecided | notices the shift | it notices the violation if the violation is strong enough; the weak response without amplification is explained by dose, and we do not conclude "fine ripple" |
| fine ripple | small strength does not explain it | fine ripple; the reservation about dose is dropped: at this strength, shifting the grid by one pixel causes no noticeable response (5 pp or more) |
| fine ripple | texture on the grid is enough | fine ripple, and a strong texture on the grid itself causes part of the response |
| undecided | small strength does not explain it, or texture on the grid is enough | undecided |
| notices the violation | small strength does not explain it, or texture on the grid is enough | the two rules disagree: undecided, and we show all shares |
| any | undecided | the conclusion of the first rule stands, and the question of dose stays open |

The combined conclusion is firm only if both conclusions are firm. Otherwise it is preliminary.

**Limitations of the pair**

- We test one kind of violation, a shift by one 10 m pixel, at one strength. The conclusion does not extend to grid violations in general: the incompatible texture violates the grid too, and the network finds it.
- Only the root-mean-square strength outside the bilinear grid over the whole image is equal. Inside the mask it is 0.95, and outside both grids 0.87, of that of the incompatible texture.
- As a whole, the shifted amplified texture is 1.66 times stronger than the incompatible one. It has a part on the grid that is 1.32 times stronger than the whole incompatible texture. The control shows what a texture on the grid does by itself, and it is 1.25 times stronger than this part. We do not test whether the part on the grid can mask the response to the part outside it.
- The patterns differ. Wavelengths shorter than four pixels hold 98% of the power of the incompatible texture, 27% of that of the shifted texture, and 90% of that of its part outside the grid.
- There is no hypothesis for the pair. It is not part of the Holm correction, but it is part of the conclusion of Experiment A. The other three networks are reported alongside.

## 6. Experiment B: texture at new places

- **Field places.** These are 153 locations of cataloged plumes, with one image from an earlier day per location (the first in our list if there were several). Each has five earlier reference images from the earlier experiment. The source is at the cataloged point. The wind follows the rule of that experiment: the cataloged wind, with gaps filled in a fixed way.
- **Archive sites.** These are 151 sites of the test split that appear in no table of our earlier work, lie at least 3 km from every place we have used, and are on land. For 107 of them the site is also new to the network. The image was chosen at random among the clear images that have at least one earlier clear image within 365 days. Clear means here at least 95% clear and without a labeled plume. There are one to four reference images. If our image rules reject an image (cloud, position of the source, or the 20 m grid), we take the next date in our list, up to three dates in all. The order of the dates was drawn at random and is fixed. If fewer than 30 sites are usable, the experiment uses the field places only. This is a planned branch and not a deviation.
- **State of the archive files.** All files were downloaded on 26 December 2026: 536 images and 536 cloud masks, 540.6 MB, from a fixed version of the archive. Sizes and checksums of all files agree with the archive (SHA-256 for 692 files, Git SHA-1 for the 380 small masks), and all values are finite. We have not yet applied our image rules. In earlier work these rules had a fourth reason to exclude an image, an undefined similarity to a reference image. It does not apply here. If the other rules are met, clear pixels exist, so an undefined similarity means a failed calculation and the program stops.
- **Conditions.** Unchanged, compatible, incompatible, 10 m injection and sensor-consistent. The plumes are MethaNet fields at 1.5 t/h. The ten wind regimes are used in turn. The field and the position of the source inside the pixel were assigned in advance. An image is excluded if less than half of the plume mask is clear or if the mask has fewer than 100 clear pixels.

| Hypothesis (share localized) | Network | Margin |
|---|---|---|
| **H1:** incompatible minus compatible | published MARS-S2L | more than 50 pp |
| **H2:** 10 m injection minus sensor-consistent | published MARS-S2L | more than 10 pp |
| **H3:** incompatible minus unchanged | MARS-S2L trained without simulated plumes | less than 10 pp |

The hypotheses are tested on all places together. Field places, archive sites and the sites that are new to the network are also shown separately, without tests. Results for CH4Net are descriptive.

## 7. Experiment C: comparison with metered releases

- **Images.** There are 80 dates with a release. For each we take up to five dates of the same site that are closest in time and meet three conditions: there is no record of a release on that day, the sky is clear at the release point, and ten earlier dates without a release exist within 120 days. For 76 dates there are five such images, for four dates there are two. In all there are 49 different images, so images repeat.
- **Insertion.** We insert a plume at the release point (the stack from which the methane was released) with the metered rate and the measured wind direction. We take the MethaNet regime with the closest wind speed, two fields, and three ways of insertion (10 m injection, 10 m response, sensor-consistent). The network receives the measured wind. If a methane column exceeds our absorption table, it is cut at the edge of the table, and we report how often this happens.
- **Decision rule.** Each image has ten earlier reference images, which form 252 different sets of five. In each set the score comes from the best reference, the one most similar to the image. The location is judged on the average of the five probability maps of the set. A set counts as a detection if the score is above 0.5 and at least half of the strongest region of the average map lies within a circle of 500 m around the release point. The result of an image is the share of sets with a detection. All this is the same as in our earlier analysis of the metered releases.
- **Comparison.** The expected share of a date is the mean over images and fields. We compare it with the observation on that date: expected minus observed, with a 95% interval from a bootstrap over dates. We do this separately for 0.5–1.0 t/h (39 dates) and 1.0–1.7 t/h (15 dates). The other 26 dates lie outside these two classes. Alongside we report the same without the condition on location, and for Casa Grande only. Casa Grande (Arizona, USA) is the site from which almost all these data come.
- **Interpretation.** If the interval excludes zero, the test predicts too much or too little. If it includes zero, no difference is established, but agreement is not proven either.
- **Limitations.** Almost all data come from this one site. Different dates share images without a release, so the interval is somewhat too narrow. The wind speed at 10 m height is taken as the transport speed. The weakest wind regime is 0.73 m/s, and some releases took place in weaker wind.

**Notes on the fixed code and lists.** While preparing this English version, we found four points on which the Russian text is less exact than the code and the lists that were fixed with it. We state them here. The code and the lists stay as they were fixed.

- *Wind.* The text speaks of the measured wind. For the dates of 2021–2022 the wind was not measured. It comes from a weather reanalysis (ERA5-Land) stored in the archive. This concerns 6 of the 15 dates at 1.0–1.7 t/h. In 2024–2025 the wind was measured at the site.
- *Missing wind.* The rule in Section 4 on images without wind data acts on the release dates. An image without a release needs no wind of its own, because the network receives the wind of the release date. In 8 of the 49 images this wind is missing; they serve 14 of the 80 dates. The rule removed 2 release dates, which are not among the 80.
- *Days without a release.* For 2021–2022 a day with less than 50 kg/h counts as a day without a release. One of the 49 images is from a day with a record of 4.9 kg/h.
- *Seed.* The bootstrap of Experiment C uses the seed 20261228 + 2, which is missing in the list of seeds in the Russian text. This number, 20261230, is also the seed of the texture patterns of Experiment B.

## 8. Experiment D: a network from another group

We search for up to two hours for open weights of a methane detector for Sentinel-2 from authors outside the MARS-S2L group. We need the weights, code or an exact description of the input, and a license that allows us to run the network. If we find such weights, we first check their size and license. We run the network only if the authors of this plan agree. We then score the five conditions of Experiment B on the images of Experiment A. The threshold comes from the publication of that network. If none is given, we use the threshold that lets 5% of the unchanged images through. There are no hypotheses. If we find nothing, we report what we checked, with links.

## 9. Experiment E: training with three kinds of insertion

**Starting point.** We start from the weights `MARSS2Lnosim_20250605`, which the developers released and which were trained without simulated plumes. Code, loss function, sampling and transformations come from the developers' package marss2l 0.2.14, and the settings from its configuration file: Adam, a weight of 10 for positive pixels, weighting by methane, a window of 192, rotations by 90°, and the developers' probability of insertion. We use only Sentinel-2. Landsat bands come from 30 m pixels, so the question of the 20 m grid does not apply to them.

| Variant | What happens to an image chosen for insertion |
|---|---|
| **N** | it stays without a plume, and its label is empty |
| **D10** | the developers' code, unchanged: the 10 m bands are multiplied and rounded |
| **C20** | the same call of the code (map, rotation, place, scale), but the absorption is averaged over 20 m pixels and applied to the recovered 20 m pixels, followed by bilinear interpolation and rounding |

- **Same random choices.** Before each example, the random generator is set from the number of the example and the seed. Image, crop, rotation, map and place are therefore the same in all three variants. D10 and C20 have the same labels. An image whose B11 or B12 cannot be recovered from 20 m pixels (about 6%) receives no plume in any variant.
- **Correction of the package.** In the released version of the package (0.2.14), cropping around a plume with a window of 192 causes a type error. The data loader catches the error and returns the image without the plume, so all insertions are lost silently. Our code passes one number to the cropping function instead of a pair. If an insertion is still lost, training stops. This does not tell us how the published network with simulated plumes was trained; the code version or the window may have been different. Our training does not repeat it exactly.
- **Equality of the three variants** was checked with the real data loader on 800 examples, some of them under clouds.
- **Check before training** (done on 282 pairs, without a network). The absorption of C20 relative to D10 is 0.9994 (median) and 0.9996 for the sum of all pairs. It is within 2% for 99% of the pairs. Outside the grid, D10 has 8.7% and C20 has 0.8%, which is not more than 0.1 DN. We repeat this check on the downloaded images before training. Training starts only if the sums over all pairs agree within 2% and the part of C20 outside the grid does not exceed 0.3 DN in any pair (the level of rounding).
- **Weight of the examples.** In training, the developers' code does not pass the map of inserted methane to the loss function. Inserted plumes therefore receive the lowest methane weight. We keep this, and it is the same for D10 and C20.
- **Images.** From the training split (`train_2023`) we take all 2598 images with plumes and up to 30 images without a plume per site. This gives 9889 images from 598 sites. With this selection, the proportions stay as in the full list: 24% real plumes, 23% insertions, 53% without a plume. No evaluation image is among them. Those come from the test split (`test_2023`, from 2024 on) or from the release sites, which are left out completely.
- **Amount.** Each run uses 200,000 examples (10 epochs of 20,000), a batch size of 16 (32 does not fit into memory) and a constant learning rate. This gives about 43,000 insertions per run.
- **Learning rate.** We try 5 × 10⁻⁵, 1.5 × 10⁻⁴ and 5 × 10⁻⁴ with variant N, seed 100 and 40,000 examples each. The measure is the AP per image on a validation list (267 images with a plume, 1000 without). We take the largest rate whose AP is not more than 1 pp below the best. The reason is that the starting network has already been trained without insertions, so this validation says little about how fast an insertion is learned.
- **Repeats.** The seeds are 101, 102 and 103. For one seed we run N, D10 and C20 in this order, then go to the next seed. The state is saved after each epoch, and the last epoch is evaluated. **No run is evaluated until all nine are finished.**
- **Time rule.** After the first run we set the number of epochs K for all nine runs. K is the largest whole number, not above 10, for which (time already spent) + 8·K·(time per epoch) + 3 h ≤ 48 h. The first run is then taken at epoch K. This decision depends only on time and is made before any evaluation.
- **Failure.** An interrupted run continues from the last saved state. Each example and the loss are checked at every step, and the weights before every save and every evaluation. An error inside the package's data loader, which hides errors, also stops training. If a value that is not a finite number appears, the run is repeated once with the same seed. If it fails again, it is shown as failed, no new seed replaces it, and H4–H6 count as undecided.

**Evaluation of each run**

1. The 373 images of Experiment A, threshold 0.5: unchanged, compatible, shifted, incompatible, outside both grids, 10 m injection, 10 m response and sensor-consistent. As a description, we also give the same shares at the threshold of the run from item 2.
2. Real labeled plumes: 1073 clear Sentinel-2 images with a plume and 3000 random clear images without a label, each with the developers' reference image from the same file. We report the AP and the share of plumes above the threshold that lets 5% of the images without a plume through (each run has its own threshold). Sites that are new to the network, at least 2.8 km from the training and validation places, are shown separately (112 plumes).
3. Real images of the metered releases (80 dates with a release and 49 without), scored by the rules of our earlier analysis, at the threshold 0.5 and at the threshold of the run from item 2. Nothing is inserted. This part is descriptive.

| Hypothesis (mean over three seeds) | Margin |
|---|---|
| **H4:** incompatible texture, share localized: D10 minus C20 | more than 30 pp |
| **H5:** share of real plumes found at 5% false alerts: C20 minus D10 | more than −5 pp |
| **H6:** the same share: C20 minus N | more than 0 |

**Interpretation**

- A variant "responds" if it localizes the incompatible texture more than 10 pp more often than N does (mean over seeds).
- If H4 is confirmed, insertion at 10 m is sufficient to create a response to texture in fine-tuning from this starting point. This supports the same cause for the published network but does not prove it. If both D10 and C20 respond and H4 is not confirmed, the explanation in our manuscript on the earlier experiments has to change.
- **A condition that overrides the test of H4.** If D10 localizes plumes made by 10 m injection not more than 10 pp more often than N does (mean over seeds), H4 is declared undecided at any p value. This would mean that training was too short for the network to learn the insertions. It is not evidence that the effect is absent.
- If N itself localizes the incompatible texture in more than 10% of images, the insertion is not the only cause.
- Fine-tuning is not the same as training from scratch. There is one starting point, and the seeds change only the order and choice of examples. The conclusion holds for this starting point, this architecture and this number of steps.
- Each run is shown as a separate point, also when the repeats disagree.

## 10. Statistics

- **Intervals.** The 95% intervals come from a bootstrap over groups of sites, where sites closer than 50 km belong to one group. In Experiment C we draw dates instead (Section 7). We draw 20,000 samples. In Experiment E, groups and the three seeds are drawn independently, and the threshold for 5% false alerts is calculated again in every sample. Three repeats are few, so the intervals of Experiment E are approximate.
- **Tests.** The hypotheses are one-sided, with a family level of 0.025. The p value is the share of bootstrap samples that lie on the wrong side of the margin (one is added to this number and to the number of samples). The Holm correction is applied separately to H1–H3 and to H4–H6. A hypothesis is **confirmed** if its corrected p value is not above 0.025 and the limit of the 95% interval lies on the required side of the margin.
- **Numerical safety.** The matrices of bootstrap weights are multiplied with a function that the fault in Apple Accelerate does not affect, and every result is checked to be finite.
- **Everything else** is descriptive and has no correction. A result that goes against our manuscript is reported in the same detail and changes its text.

| Seed | Use |
|---|---|
| 20261226 | the 300 training images and 300 methane maps of Section 3.2 |
| 270107 | texture patterns of Experiment A (as in the earlier experiment) |
| 20261227 and 20261227 + 2 | first seed: all randomly drawn image lists and the plume fields of Experiment B; second seed: plume fields of Experiment C |
| 20261230 | texture patterns of Experiment B, in the order of the rows of the lists |
| 20261228 and 20261228 + 1 | bootstrap samples (for Experiment C see the notes in Section 7) |
| 100; 101, 102, 103 | learning rate; three repeats |

## 11. Computer and time

We use a Mac M1 Pro with 16 GB of memory and 176 GB of free disk space. In a speed test, which measured only time and memory, an image took 0.054 s at a batch size of 16, with 6.7 GB of memory. Reading and insertion take about 0.01 s per example in one process and run in parallel.

| Part | Time | Disk |
|---|---|---|
| Experiments A to C | about 1–2 h | 0.54 GB, already downloaded |
| Download for Experiment E | about 1 h | 14 GB: images 13.5, maps 0.5 |
| Choice of the learning rate | 2 h | 1 GB |
| Nine runs of 3.0 h | 27 h | 20 GB |
| Evaluation of the nine runs | 1.5 h | 1 GB |
| **Experiment E in all** | **about 32 h; about 41 h with a reserve of 30%** | **about 36 GB** |

During Experiment E the computer needs mains power, sleep must be off, and demanding programs must be closed. In the speed test the system already held 13–17 GB in its swap file.

## 12. What is fixed, and how deviations are handled

**Fixed before scoring.** The attached file File_checksums.json holds SHA-256 checksums. They cover the Russian protocol and its first version, which we keep unchanged; the code for insertions, the amplified pair and its rule, lists, intervals, tests, conclusions, AP, choice of the learning rate, number of epochs and the comparison in Experiment C; the check for values that are not finite numbers, its tests and our report on the fault in the library; the image lists, the table with the dates of the metered releases of 2021–2022, and the tables of our measurements without a network; the network weights and the marss2l package; the input images of Experiments A to C, among them the 1072 downloaded files; and 92 image files from 2021–2022 (72 for Experiment C and 20 more for the real releases in Experiment E).

**Still to be written.** The programs that only load images, run the network and save scores will be written at the start of Experiments A to D and at the start of Experiment E. They begin with a test of the checksums. Their own SHA-256 checksums will be recorded before the first evaluation.

**Deviations.** Questions, samples, hypotheses and rules do not change after the plan was fixed. Every deviation will be recorded with its date, its reason, and a note on whether scores were already known. There was no external registration when the plan was fixed.

**No earlier scores.** We computed no new network score before the plan was fixed, and we ran no network between its first and its final version. This is our statement. We searched our files for anything that looks like a score, but such a search cannot prove it.

## 13. About this document

We changed the plan once, before the first new evaluation. We added the amplified pair to Experiment A, with its rule, so the conclusion of that experiment now follows from two rules. We added the stop at any value that is not a finite number; for training, this replaced a rule that covered only infinite losses. An undefined similarity to a reference image now stops the program and no longer excludes the image; in our earlier work with this rule, the case never occurred. We downloaded the archive images for Experiment B and added their checksums. We also added the checksums of 92 image files from 2021–2022 and of the table with the release dates of those years, which the first version had missed. We corrected one sentence, which had said that no earlier experiment varied the strength within one image. The questions, samples, earlier conditions, first rule of Experiment A, hypotheses H1–H6 with their margins, statistics and seeds did not change. Experiment E changed only in its failure rule and does not use the amplified pair. The code is written and run with Claude Code (Anthropic) under the instructions of the authors. This document is an English version of our original protocol in Russian, which is attached as Protocol_original_Russian.md (SHA-256: `d16f6565028792ddb89de5f96fc80566a3074e1998b5c1b0e65411a92a56b34e`). If the two differ, the Russian text applies, except for the four points in the notes of Section 7, where the fixed code and lists apply.
