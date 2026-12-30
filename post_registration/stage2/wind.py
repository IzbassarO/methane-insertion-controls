"""2B again with the literal wind of the protocol at the field places: the networks get direction AND speed by the rule of Task 5A (task5a/real.py, wind_vector). Images, masks, random patterns, references and archive sites are those of run.py.
Written after the scores of 2B were known; see DEVIATIONS.md. The sealed result stays the main one, this one is shown next to it.
Run: sh task10/run.sh -m task10.stage2.wind"""
import time

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from task4a import common as tc
from task5a.real import wind_vector
from task7a import experiment as ex
from task10 import decide, finite
from task10.stage2 import analyse, run
from task10.variants import plumes, textures


def score():
    s = pd.read_csv(run.TABLES / "b_scenes.csv", keep_default_na=False); s = s[s.part == "field"]; assert len(s) == 153 and (s.excluded == "").all()
    w5, rng, net, rows = pd.read_csv(tc.ROOT / "task5a/cache/real_scenes.csv").set_index("code"), np.random.default_rng(run.SEED_2B), run.wc.networks(), []
    image, rows_of = finite.guarded(run.field_image), finite.guarded(run.rows_of)
    with finite.pool(run.HELPERS) as pool:
        for r in s.itertuples():
            t, bg, cloud, common, p = image(r.code); P, _, c = plumes(t, r, p); m, _ = ex.plume_mask(c * 1500, common)
            rim = binary_dilation(m, np.ones((5, 5))); X = P | textures(t, rim, P["10 m injection"], rng)
            rows += rows_of(net, pool, dict(part=r.part, code=r.code, group=r.group, strictly_new=False, cluster=r.cluster), {k: X[k] for k in run.SAME}, t, bg, cloud, np.array(wind_vector(w5.loc[r.code]), float), rim)
    run.save(rows, "b_scores_catalog_wind", 153 * 5 * 4)


def compare():
    old, new = pd.read_csv(run.OUT / "b_scores.csv"), pd.read_csv(run.OUT / "b_scores_catalog_wind.csv"); key = ["code", "model", "condition"]
    d = new.merge(old, on=key, suffixes=("", "_old"), validate="one_to_one"); assert len(d) == len(new); d["changed"] = ((d.score > .5) & (d.inside >= .5)) != ((d.score_old > .5) & (d.inside_old >= .5))
    x = d[d.model.str.startswith("CH4Net")]; assert (x.score == x.score_old).all() and (x.inside == x.inside_old).all(), "CH4Net gets no wind, so its scores must be the same"
    print(d.groupby(["model", "condition"], sort=False).changed.sum().unstack().to_string())
    a = pd.concat([new, old[old.part == "archive"]], ignore_index=True); finite.finite(a, "scores"); a = a.assign(alert=a.score > .5, localized=(a.score > .5) & (a.inside >= .5))
    t = decide.stage2b(a); t.to_csv(run.OUT / "b_tests_catalog_wind.csv", index=False); print(t.round(6).to_string(index=False))
    q = pd.DataFrame([r for k, y in {"all": a, "field places": a[a.part == "field"]}.items() for r in analyse.shares(y, places=k)]); q.round(6).to_csv(run.OUT / "b_shares_catalog_wind.csv", index=False); analyse.show(q[q.measure == "localized"], ["places", "condition"], "model")


if __name__ == "__main__":
    run.start("wind"); t0 = time.time(); score(); compare(); print(round(time.time() - t0), "s")
