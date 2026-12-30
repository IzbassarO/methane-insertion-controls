"""Score pilot scenes with three methods and compute pilot metrics. No training anywhere.

  spectral : single-pass B12/B11 ratio, no reference scene
  mbmp     : target against reference scene (physical retrieval)
  mbmp_snr : the same, in units of scene noise
  mars_s2l : published MARS-S2L network, published threshold 0.5

Thresholds of the first three are fixed on 240 calibration images of 2021 (10 % false positives).
Run: python -m pilot.detect  ->  results/ai/pilot_scores.csv, results/pilot_metrics.csv
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

from pilot.common import HF_REV, PROC, RAW, RES, SEED, dump, hf_file, s2l_index
from pilot.physics import mbmp, norm_ratio, scene_score, scene_snr, threshold_at_fpr
from pilot.scenes import SCENES, chip

PHYSICAL = ["spectral", "mbmp", "mbmp_snr"]
METHODS = PHYSICAL + ["mars_s2l"]


def load_detector():
    from marss2l.mars_sentinel2.plume_detection_model import load_model
    w = RAW / "marss2l/weights"
    hf_file("MARS-S2L", HF_REV, "trained_models/MARSS2L_20250326/best_epoch", w / "IMEO_UNEP_MARS-S2L.ckpt")
    torch.manual_seed(SEED)
    m = load_model("MARS-S2L", weights_folder=str(w))
    m.corregister = False  # our references are aligned already; published chips are scored as they are
    return m


def run_detector(model, target, background, cloudmask, wind):
    """Scene score and pixel probabilities, with the evaluation-time preprocessing of marss2l."""
    from georeader.geotensor import GeoTensor
    from rasterio.transform import Affine
    tr = Affine(10, 0, 0, 0, -10, 0)
    gt = lambda a: GeoTensor(np.clip(np.nan_to_num(a), 0, 10000).astype(np.float32), tr, "EPSG:32632", fill_value_default=0)
    valid = GeoTensor(cloudmask == 0, tr, "EPSG:32632", fill_value_default=False)
    # Not model.predict(): that call also zeroes cloudy pixels, the published evaluation does not.
    prob = np.asarray(model._probabilities(gt(target), gt(background), np.array(wind, np.float32), valid)).squeeze()
    from marss2l.mars_sentinel2.plume_detection import threshold_cutoff_connected_components
    return threshold_cutoff_connected_components(prob, threshold_pixels=100, tol=1e-3), prob


def physical_scores(target, background, cloudmask):
    valid = cloudmask == 0
    r = mbmp(target, background, valid)
    return scene_score(*norm_ratio(target, valid)), scene_score(*r), scene_snr(*r)


def calibrate():
    f = PROC / "thresholds.json"
    if f.exists():
        return json.loads(f.read_text())
    cal = pd.read_csv(PROC / "calibration.csv")
    rows = [r for _, r in cal.iterrows()]

    def one(r):
        a = chip(r).values
        return physical_scores(a[:6], a[6:], chip(r, "cloudmaskpath").values.squeeze())

    with ThreadPoolExecutor(12) as pool:
        cal[PHYSICAL] = list(pool.map(one, rows))
    neg = cal[~cal.isplume]
    out = {"mars_s2l": 0.5, "calibration_negatives": len(neg), "calibration_positives": int(cal.isplume.sum())}
    for m in PHYSICAL:
        out[m] = threshold_at_fpr(neg[m])
        out[m + "_calibration_recall"] = float((cal[cal.isplume][m] > out[m]).mean())
        out[m + "_calibration_auc"] = float(np.mean(cal[cal.isplume][m].to_numpy()[:, None] > neg[m].to_numpy()))
        out[m + "_calibration_fpr"] = float((neg[m] > out[m]).mean())
    dump(out, f)
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def metrics(y, yhat, seed=SEED, n_boot=4000):
    """Confusion counts and rates with 95 % Wilson intervals; stratified bootstrap interval for F1."""
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    tp, fn = int((y & yhat).sum()), int((y & ~yhat).sum())
    fp, tn = int((~y & yhat).sum()), int((~y & ~yhat).sum())
    f1 = lambda a, b, c: 2 * a / (2 * a + b + c) if a + b + c else np.nan
    rng = np.random.default_rng(seed)
    P, N = tp + fn, fp + tn
    b_tp, b_fp = rng.binomial(P, tp / P, n_boot), rng.binomial(N, fp / N, n_boot)
    lo, hi = np.nanpercentile([f1(a, b, P - a) for a, b in zip(b_tp, b_fp)], [2.5, 97.5])
    out = dict(n_pos=P, n_neg=N, TP=tp, FP=fp, TN=tn, FN=fn, f1=f1(tp, fp, fn), f1_lo=lo, f1_hi=hi)
    for name, k, n in (("precision", tp, tp + fp), ("recall", tp, P), ("fpr", fp, N), ("fnr", fn, P)):
        out[name] = k / n if n else np.nan
        out[name + "_lo"], out[name + "_hi"] = wilson(k, n)
    return out


if __name__ == "__main__":
    inv, idx = pd.read_csv(RES / "pilot_inventory.csv"), s2l_index().drop_duplicates("id_loc_image").set_index("id_loc_image")
    thr, model = calibrate(), load_detector()
    pub = pd.read_csv(hf_file("MARS-S2L", HF_REV, "trained_models/MARSS2L_20250326/preds_test_2023th100.csv",
                              RAW / "marss2l/preds_marss2l_test.csv")).set_index("id_loc_image").scene_pred
    rows = []
    (PROC / "ai").mkdir(parents=True, exist_ok=True)
    for _, p in inv.iterrows():
        z = np.load(SCENES / f"{p.scene_code}.npz")
        meta = json.loads((SCENES / f"{p.scene_code}.json").read_text())
        r = dict(scene_code=p.scene_code)
        if "background" in z:
            r["spectral"], r["mbmp"], r["mbmp_snr"] = physical_scores(z["target"], z["background"], z["cloudmask"])
            r["mars_s2l"], prob = run_detector(model, z["target"], z["background"], z["cloudmask"], (meta["era5_u"], meta["era5_v"]))
            np.savez_compressed(PROC / "ai" / f"{p.scene_code}.npz", prob=prob.astype(np.float32))
        if "official" in z:
            o, cm = z["official"], z["official_cloudmask"]
            r["spectral_official"], r["mbmp_official"], r["mbmp_snr_official"] = physical_scores(o[:6], o[6:], cm)
            r["mars_s2l_official"], _ = run_detector(model, o[:6], o[6:], cm, (p.wind_u, p.wind_v))
            r["mars_s2l_published"] = pub.get(p.id_loc_image, np.nan)
        rows.append(r)
    s = pd.DataFrame(rows)
    (RES / "ai").mkdir(exist_ok=True)
    s.round(5).to_csv(RES / "ai/pilot_scores.csv", index=False)

    d = inv[["scene_code", "group"]].merge(s, on="scene_code")
    out = []
    for chain, suf in (("own_chain", ""), ("official_chip", "_official"), ("published_score", "_published")):
        for m in METHODS:
            c = m + suf
            if c not in d:
                continue
            q = d[d.group.isin(["positive", "negative"]) & d[c].notna()]
            out.append(dict(method=m, input=chain, threshold=thr[m], **metrics(q.group == "positive", q[c] > thr[m])))
    t = pd.DataFrame(out)
    t.round(4).to_csv(RES / "pilot_metrics.csv", index=False)
    print(json.dumps(thr, indent=1))
    print(t[["method", "input", "threshold", "TP", "FN", "FP", "TN", "precision", "recall", "f1", "fpr"]].round(3).to_string())
    print(pd.DataFrame({c: (d[c] > thr[c]).groupby(d.group).sum() for c in METHODS}).assign(n=d.group.value_counts()).to_string())
