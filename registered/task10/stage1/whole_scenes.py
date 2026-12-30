"""Bilinear or cubic (a = -0.5)? The whole-number test of images.py on the 374 target scenes of the injection experiment and on the 153 field images of 2B. No network.
Run: sh task10/run.sh -m task10.stage1.whole_scenes  ->  results/stage1/whole_scenes.csv"""
import numpy as np
import pandas as pd

from task10.stage1.images import B11, B12, OUT, ROOT, TIE, residuals, whole

rows = []
s = pd.read_csv(ROOT / "task7a/results/scenes.csv"); f = pd.read_csv(ROOT / "task10/results/lists/field.csv")
for sample, code, file, key in [("injection", c, ROOT / p, "target") for c, p in zip(s.code, s.file)] + [("field", c, ROOT / f"task5a/cache/real/{c}.npz", "blank") for c in f.code]:
    with np.load(file) as z: t = z[key]
    for n, b in (("B11", B11), ("B12", B12)):
        e, r, c = residuals(t[b])["bilinear"]
        rows.append(dict(sample=sample, code=code, band=n, residual=e, bilinear=whole(t[b], "bilinear", r, c), bicubic=whole(t[b], TIE, r, c)))
d = pd.DataFrame(rows); d["kernel"] = np.where(d.bilinear > np.maximum(.05, d.bicubic), "bilinear", np.where(d.bicubic > .05, "bicubic", "unclear"))
d.round(4).to_csv(OUT / "whole_scenes.csv", index=False)
print(pd.crosstab([d["sample"], d.band], d.kernel)); print(d.groupby("sample")[["residual", "bilinear", "bicubic"]].describe(percentiles=[.5]).round(3).T.to_string())

# When the 300 training images were written to the archive, by kernel
t = pd.read_csv(OUT / "interpolation_sample.csv").query("role == 'image'").pivot(index="id_loc_image", columns="band", values=["best", "rounding_only"])
same = t["rounding_only"].all(axis=1) & (t["best"].B11 == t["best"].B12)
kernel = t["best"].B11.where(same & t["best"].B11.isin(["bilinear", TIE]), "neither")
when = pd.read_csv(ROOT / "data/raw/marss2l/validated_images_all.csv", low_memory=False).set_index("id_loc_image").last_update.reindex(kernel.index).str[:7]
c = pd.crosstab(when.rename("last_update"), kernel.rename("kernel")); c.to_csv(OUT / "interpolation_dates.csv"); print(c)
