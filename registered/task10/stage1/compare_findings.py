"""Item 2 of stage 1: every number of input/FINDINGS.md against the fresh output of input/analysis/stored_checks.py, and the CSV files of the new figures against the same output.
Tolerance from the task: 0.2 points for a share or difference, 1 point for an interval bound; 0.02 t/h (0.1 for the 5.8) for rates.
Run: sh task10/run.sh task10/stage1/compare_findings.py  ->  task10/results/stage1/findings_check.csv"""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; S, F, OUT = R / "results/stored_checks", R / "input/figures/data", R / "results/stage1"; OUT.mkdir(parents=True, exist_ok=True)
g = lambda n: pd.read_csv(S / f"{n}.csv")
rows = []
def add(what, told, got, tol, unit="points"): rows.append(dict(what=what, findings=told, recomputed=round(float(got), 3), difference=round(float(got) - told, 3), tolerance=tol, unit=unit, ok=abs(float(got) - told) <= tol + 1e-9))
def tri(what, told, e, lo, hi, k=100): [add(f"{what}, {n}", t, k * v, tol) for n, t, v, tol in zip(("estimate", "low", "high"), told, (e, lo, hi), (.2, 1, 1))]
c = g("release_classes").query("references == 'past'").set_index("rate_t_h")
for k, n, t in (("no release", 49, (3.4, 1.0, 6.4)), ("0.07-0.46", 23, (5.5, .8, 12.2)), ("0.54-0.99", 39, (17.3, 8.8, 26.9)), ("1.00-1.68", 15, (19.3, 7.1, 33.9)), ("3.5-7.2", 3, (100, 100, 100))):
    add(f"release class {k}, dates", n, c.overpasses[k], 0, "count"); tri(f"release class {k}", t, *c.loc[k, ["localized", "low", "high"]])
add("median rate of the 15 dates", 1.09, c.median_rate["1.00-1.68"], .006, "t/h")
q = g("release_comparison").set_index(["references", "pathway", "what"])
P, D = ["predicted", "predicted_low", "predicted_high"], ["difference", "difference_low", "difference_high"]
tri("10 m predicted", (94.0, 90.5, 97.4), *q.loc[("past", "A10", "localized"), P]); tri("10 m minus observed", (74.8, 60.2, 87.9), *q.loc[("past", "A10", "localized"), D])
tri("sensor-consistent predicted", (32.0, 22.7, 43.7), *q.loc[("past", "C20psf", "localized"), P]); tri("sensor-consistent minus observed", (12.7, -3.4, 29.5), *q.loc[("past", "C20psf", "localized"), D])
for w, r, v, t in (("any alert", "past", "A10", 70.8), ("any alert", "past", "C20psf", 12.2), ("localized, Casa Grande only", "past", "A10", 78.5), ("localized, Casa Grande only", "past", "C20psf", 15.1), ("localized", "any", "A10", 70.4), ("localized", "any", "C20psf", 8.4)): add(f"check {w}, {r} references, {v}", t, 100 * q.loc[(r, v, w), "difference"], .2)
for w, r, t in (("localized, Casa Grande only", "past", (.8, 31.2)), ("localized", "any", (-11.4, 27.6))): [add(f"check {w}, {r} references, C20psf, {n}", a, 100 * q.loc[(r, "C20psf", w), "difference_" + n], 1) for n, a in zip(("low", "high"), t)]
add("Casa Grande dates among the 15", 13, q.loc[("past", "C20psf", "localized, Casa Grande only"), "overpasses"], 0, "count")
o = pd.read_csv(S / "release_overpasses.csv"); m = o[(o.kgh >= 1000) & (o.kgh < 2000)]
add("release dates", 80, len(o), 0, "count"); add("release dates at Casa Grande", 71, (o.place == "Casa Grande").sum(), 0, "count")
add("lowest wind of the 15 dates", .5, m.wind.min(), .06, "m/s"); add("highest wind of the 15 dates", 3.9, m.wind.max(), .06, "m/s")
d = g("detection_curves").query("measure == 'detection'").set_index(["pathway", "detected"])
for k, t, tol in ((("A10", .9), (.87, .51, 1.11), .02), (("C20psf", .5), (1.77, 1.37, 2.20), .02), (("C20psf", .9), (5.8, 4.7, 8.2), .1)): [add(f"curve {k[0]} {k[1]:.0%}, {n}", a, d.loc[k, n], tol, "t/h") for n, a in zip(("rate_t_h", "low", "high"), t)]
rows.append(dict(what="curve A10 50% below 1 t/h", findings="<1", recomputed=round(d.loc[("A10", .5), "rate_t_h"], 3), unit="t/h", ok=d.loc[("A10", .5), "rate_t_h"] < 1))
s, e = g("equal_peak_shares").set_index("image"), g("equal_peak_differences").set_index(["first", "second"])
add("equal peak, 10 m lowered", 78.9, 100 * s.share["A, peak of C"], .2); add("equal peak, sensor-consistent", 42.1, 100 * s.share["C"], .2); add("no methane, 76 sites", 3.9, 100 * s.share["no methane"], .2)
for k, t in ((("A, peak of C", "C"), (36.8, 24.6, 46.2)), (("A", "C, peak of A"), (23.7, 14.7, 40.0)), (("A", "PA, peak of A"), (39.5, 22.5, 52.1))): tri(" - ".join(k), t, *e.loc[k, ["difference", "low", "high"]])
tri("rest of 10 m response alone", (27.6, 16.4, 44.2), *s.loc["off-lattice of D alone", ["share", "low", "high"]])
u = g("insertion_routine").set_index("what")["mean"]
for k, t in (("A", 26.6), ("D", 6.0), ("training code: not turned, package smoothing", 5.5), ("training code: turned 35 deg, package smoothing", 5.6), ("B", 2.1), ("C", 2.3)): add(f"outside the grid, {k}", t, 100 * u[k], .2)
for k, t in zip(g("passes").clear_passes, (1, 3, 6)): add("clear passes", t, k, 0, "count")
# figure data against the same output
f = pd.read_csv(F / "fig4a_metered_classes.csv").set_index("rate_class_t_h"); [tri(f"figure 4a, {k}", tuple(100 * f.loc[k, ["localized", "low", "high"]].astype(float)), *c.loc[k, ["localized", "low", "high"]]) for k in f.index]
f = pd.read_csv(F / "fig4b_expected.csv").set_index("item"); [tri(f"figure 4b, {k}", tuple(100 * f.loc[k, ["estimate", "low", "high"]].astype(float)), *q.loc[("past", v, "localized"), P]) for k, v in (("10 m injection, expected", "A10"), ("Sensor-consistent, expected", "C20psf"))]
f = pd.read_csv(F / "figS_equal_peak.csv").set_index("image"); N = {"10 m injection": "A", "its grid-compatible part, peak raised to 10 m injection": "PA, peak of A", "sensor-consistent, peak raised to 10 m injection": "C, peak of A", "10 m injection, peak lowered to sensor-consistent": "A, peak of C", "sensor-consistent": "C", "incompatible part of 10 m injection": "off-lattice of A alone", "incompatible part of 10 m response": "off-lattice of D alone", "nothing added": "no methane"}
[tri(f"figure S6a, {k}", tuple(100 * f.loc[k, ["share", "low", "high"]].astype(float)), *s.loc[v, ["share", "low", "high"]]) for k, v in N.items()]
f = pd.read_csv(F / "fig4a_metered_dates.csv"); a, b = np.sort(f.rate_t_h), np.sort(o.kgh / 1000); assert len(f) == len(o); add("figure 4a, largest rate mismatch", 0, np.abs(a - b).max(), .001, "t/h"); add("figure 4a, mean over dates", 100 * f.localized_share.mean(), 100 * o.detection.mean(), .2)
f = pd.read_csv(F / "figS_insertion_routine_scenes.csv").groupby("what").share.mean(); [add(f"figure S6b, {k}", 100 * f[k], 100 * u[k], .2) for k in f.index]
t = pd.DataFrame(rows); t.to_csv(OUT / "findings_check.csv", index=False)
print(len(t), "numbers, outside the tolerance:", int((~t.ok).sum())); print(t[~t.ok].to_string()); p = t[t.unit == "points"]; print("largest difference: estimates", p[p.tolerance == .2].difference.abs().max(), "bounds", p[p.tolerance == 1].difference.abs().max())
