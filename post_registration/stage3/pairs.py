"""Check before the training, on the downloaded files: every plume that the loader may take is put once by D10 and once by C20 (same turn, place and scale) into a different training image that may receive a plume. No network.
Two ways: "training" takes map, mask and window exactly as the loader hands them to the simulator; "stage 1" is the calculation of stage1/manipulation.py train (whole map, mask as yes/no). They differ because the package uses the mask, whole numbers 0 and 1, as an index when it smooths the edge of the plume: in the training the edge is smoothed less.
Rule of the protocol, for both ways: the absorbed radiance summed over all pairs agrees within 2 %, and the part of C20 outside the 20 m grid is at most 0.3 counts in every pair. Otherwise STOP and write to the author.
Run: sh task10/run.sh -m task10.stage3.pairs  ->  results/stage3/pairs.csv, pairs.json"""
import json

import numpy as np
import pandas as pd

from marss2l.sampling import get_window_from_item
from task7a.lattice import BANDS, on_lattice
from task10.stage1.manipulation import share
from task10.stage3 import common as c
from task10.variants import Simulator, rms

SEED = 20261231


def pairs():
    data = c.Examples("D10", 0); I, p = data.image_dataframe, data.plume_dataframe
    q = p[(p.ch4_fluxrate > data.min_fluxrate_sim) & (p.ch4_fluxrate < data.max_fluxrate_sim)].sort_values("id_plume")
    host = I[~I.isplume & (I.observability == "clear") & ~I.offshore & (I.wind_speed <= 9)].sort_values("id_loc_image")
    rng, sims, rows = np.random.default_rng(SEED), {k: Simulator(k) for k in ("N", "D10", "C20")}, []; host = host.iloc[rng.permutation(len(host))[:len(q)]]
    for n, ((_, r), (_, g)) in enumerate(zip(q.iterrows(), host.iterrows())):
        a, (ch, mask), w = data.load_image(g, "s2path"), data.load_plume_simulation(r), get_window_from_item(r, include_source=True); cut = np.s_[w.row_off:w.row_off + w.height, w.col_off:w.col_off + w.width]
        scale, seed = rng.uniform(.5, 1.5), int(rng.integers(1 << 31))
        for way, x, m in (("training", ch[cut], mask[cut]), ("stage 1", np.nan_to_num(ch.astype(float)), mask.astype(bool))):
            got = {}
            for k, s in sims.items():
                np.random.seed(seed); got[k] = s.simulate_plume(ch4=x * scale, plume_mask=m, wind_vector_ch4=[r.wind_u, r.wind_v], image=a, b11_index=4, b12_index=5, satellite=g.satellite, vza=g.vza, sza=g.sza, wind_vector_image=[g.wind_u, g.wind_v])
            assert sims["N"].blank and sims["D10"].blank == sims["C20"].blank and (got["D10"]["label"] == got["C20"]["label"]).all()
            row = dict(way=way, id_plume=r.id_plume, image=g.id_loc_image, usable=not sims["C20"].blank, pixels=int(got["D10"]["label"].sum()))
            if row["usable"]:
                d10, c20 = (a[BANDS].astype(float) - got[k]["image"][BANDS] for k in ("D10", "C20"))
                row |= dict(sum_d10=float(d10.sum()), sum_c20=float(c20.sum()), outside_d10=share(d10, a), outside_c20=share(c20, a), off_rms_c20=float(np.sqrt(((c20 - on_lattice(c20, a)) ** 2).mean())), rms_d10=float(rms(d10)[1, 0, 0]))
            rows.append(row)
        if n % 200 == 0: print(n, "of", len(q), flush=True)
    d, out = pd.DataFrame(rows), {}; d.to_csv(c.OUT / "pairs.csv", index=False)
    for way, z in d.groupby("way"):
        u = z[z.usable]; ratio = u.sum_c20.sum() / u.sum_d10.sum(); some = u[u.sum_d10 > 0]; one = some.sum_c20 / some.sum_d10
        out[way] = dict(pairs=len(z), usable=len(u), images_not_restorable=len(z) - len(u), pairs_without_absorption_in_D10=len(u) - len(some), total_c20_to_d10=float(ratio), median_c20_to_d10=float(one.median()), pairs_within_2_percent=float(((one - 1).abs() <= .02).mean()), outside_grid_d10_median=float(some.outside_d10.median()), outside_grid_c20_median=float(some.outside_c20.median()), largest_off_grid_counts_c20=float(u.off_rms_c20.max()))
        out[way]["passed"] = bool(abs(ratio - 1) <= .02 and out[way]["largest_off_grid_counts_c20"] <= .3)
    out["passed"] = all(out[w]["passed"] for w in ("training", "stage 1")); (c.OUT / "pairs.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    c.start(sealed=False); pairs()
