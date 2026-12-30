"""The training set of stage 3 on the 300 downloaded images and maps, no network: window 192, one draw at a time for N, D10 and C20. Cloud masks of training images are not on disk; two made-up ones are used
(clear; half of the image under cloud and percentage_clear 80, the case in which the developers' loader drops a plume).
Run: sh task10/run.sh -m task10.stage1.loader_check  ->  results/stage1/loader_check.csv"""
import collections

import loguru
import numpy as np
import pandas as pd
import torch

from marss2l.dataframe_image_plumes import process_images_and_plumes, read_csv_images, read_csv_plumes
from task10.stage1.images import OUT, ROOT, find
from task10.variants import Training

loguru.logger.remove(); torch.set_num_threads(1)
tmp = ROOT / "task10/cache/loader"; tmp.mkdir(exist_ok=True)
im, mp = pd.read_csv(OUT / "train_images_300.csv"), pd.read_csv(OUT / "train_maps_300.csv")
for name, key, keep in (("images", "id_loc_image", {*im.id_loc_image, *mp.id_loc_image}), ("plumes", "id_plume", set(mp.id_plume))):
    d = pd.read_csv(ROOT / f"data/raw/marss2l/validated_images_{'all' if name == 'images' else 'plumes'}.csv", low_memory=False, dtype=str); d[d[key].isin(keep)].to_csv(tmp / f"{name}.csv", index=False)
I = read_csv_images(str(tmp / "images.csv")); P = process_images_and_plumes(read_csv_plumes(str(tmp / "plumes.csv")), I)
for D in (I, P):
    for k in {"s2path", "ch4path"} & set(D): D[k] = [str(f) if isinstance(x, str) and (f := find(x)) else None for x in D[k]]
I, P = I[I.id_loc_image.isin(im.id_loc_image) & I.s2path.notna()].copy(), P[P.ch4path.notna()].copy()
rows = []
for sky in ("clear", "half cloudy"):
    mask = np.zeros((200, 200), np.uint8)
    if sky != "clear": mask[:, :100] = 1

    class Set(Training):
        def load_image_method(self, item, key):
            return mask if key == "cloudmaskpath" else super().load_image_method(item, key)
    J = I.assign(percentage_clear=100. if sky == "clear" else 80.)
    S = {h: Set(h, 1, image_dataframe=J.copy(), plume_dataframe=P.copy(), window_size_training=192, n_samples_per_epoch_train=400) for h in ("N", "D10", "C20")}
    count = collections.Counter()
    for i in range(400):
        g = {h: s[i] for h, s in S.items()}; kind = {h: s.kind for h, s in S.items()}; state = np.random.get_state()[1][:3].tolist()
        x = {h: v["y_context_ls0_0"] for h, v in g.items()}; rest = [1, 2, 3, 4, *range(7, 16)]  # every channel but mbmp, B11 and B12 of the image
        for h in ("N", "C20"): assert g[h]["id_loc_image"] == g["D10"]["id_loc_image"] and torch.equal(x[h][rest], x["D10"][rest]), (sky, i, kind)
        assert torch.equal(g["D10"]["y_target"], g["C20"]["y_target"]) and x["D10"].shape == (16, 192, 192)
        if kind["D10"] == "inserted": assert kind == dict(N="blank", D10="inserted", C20="inserted") and not g["N"]["y_target"].any() and g["D10"]["y_target"].any() and not torch.equal(x["D10"][5:7], x["N"][5:7]) and not torch.equal(x["D10"][5:7], x["C20"][5:7]), i
        else: assert len(set(kind.values())) == 1 and all(torch.equal(x[h], x["D10"]) for h in x), (i, kind)
        count[kind["D10"]] += 1
    assert count["inserted"] > 20, count
    rows.append(dict(sky=sky, draws=400) | count); print(rows[-1])
pd.DataFrame(rows).fillna(0).to_csv(OUT / "loader_check.csv", index=False)
print("same image, crop, turn, wind, cloud mask and reference in N, D10 and C20 in every draw")
