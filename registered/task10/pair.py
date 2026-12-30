"""Second version of experiment 2A: the shifted texture at the strength at which its part outside the 20 m grid equals the incompatible texture, and the compatible texture amplified by the same factor. No network here.
amplify()   the two images changes; reading(), together() the rules of PROTOCOL_v2.md, written before any score
Run: sh task10/run.sh -m task10.pair [grid]   (without `grid`: checks only)  ->  results/v2/pair_grid.csv"""
import sys

import numpy as np
import pandas as pd

from task7a.lattice import BANDS, on_lattice
from task10.stage1.images import ROOT
from task10.variants import outside_both, rms

S, C = "shifted, amplified", "compatible, amplified"


def amplify(T, image):
    """T: the textures of variants.textures(). One factor per image and band, before rounding -> {condition: change}, factors (2 x 1 x 1)."""
    k = rms(T["incompatible"] - on_lattice(T["incompatible"], image)) / rms(T["shifted"] - on_lattice(T["shifted"], image))
    return {S: k * T["shifted"], C: k * T["compatible"]}, k


def reading(pair, control, rest=None):
    """pair: shifted minus compatible, both amplified. control: compatible, amplified, minus nothing. Both are rows of decide.row() for the published MARS-S2L, share found at the place.
    rest: incompatible minus shifted, amplified; above 10 points the strength outside the grid does not explain the whole response. 10 points or less proves nothing: both shares may be at the ceiling.
    The limits 20 and 5 points are those of the first rule. `firm`: the intervals lie in the same row of the table as the estimates."""
    a = lambda x: "high" if x > .20 else "low" if x < .05 else "between"
    b = lambda x: x > .20
    d, c = a(pair["estimate"]), b(control["estimate"])
    v = NOTICES if d == "high" else OPEN if d == "between" else SMOOTH if c else WEAK
    firm = all(a(pair[e]) == d for e in ("low", "high")) and (d != "low" or all(b(control[e]) == c for e in ("low", "high")))
    return dict(reading=v, firm=firm, texture_on_the_grid_responds=c, pattern_matters_too=None if rest is None else rest["estimate"] > .10)


NOTICES, OPEN = "the network notices the shifted grid at equal strength outside the grid", "undecided"
WEAK, SMOOTH = "a small strength outside the grid does not explain the weak response to the shifted texture", "a strong texture on the grid is enough for a response"


def together(first, pair):
    """The conclusion of 2A from decide.reading_2a() (first rule) and reading() (pair). Firm only if both are firm."""
    f, p = first["reading"], pair["reading"]
    v = {NOTICES: "grid violation" if f == "grid violation" else "grid violation, if it is strong enough", OPEN: f + "; whether the strength outside the grid matters stays open"}.get(p)
    if v is None: v = {"fine ripple": "fine ripple; the strength outside the grid does not explain it" if p == WEAK else "fine ripple; a strong texture on the grid causes a part of the response too", "undecided": "undecided", "grid violation": "undecided: the two rules disagree"}[f]
    return dict(conclusion=v, firm=first["firm"] and pair["firm"])


def grid():
    """What the pair does to the pixels of the 373 scenes, before and after rounding."""
    from task10.stage1.manipulation import scenes
    assert not (HERE / "freeze_v2.json").exists(), "the table is sealed"
    from task10.variants import apply
    rows, r = [], lambda x: float(np.sqrt((x ** 2).mean())); far = np.hypot(*np.meshgrid(*[np.fft.fftfreq(200)] * 2)) > .25
    fine = lambda x: float((q := np.abs(np.fft.fft2(x)) ** 2)[far].sum() / q.sum()) if np.abs(x).max() > 1e-6 else np.nan
    for i, p, _, z, t, rim, P, w, T in scenes():
        A, k = amplify(T, t)
        for name, x in {**{n: T[n] for n in ("compatible", "shifted", "incompatible")}, **A}.items():
            y = t[BANDS].astype(float) - apply(t, x)[BANDS]; o, q = x - on_lattice(x, t), y - on_lattice(y, t)
            for b, band in enumerate(("B11", "B12")):
                rows.append(dict(code=p.code, condition=name, band=band, factor=float(k[b, 0, 0]) if name in A else 1., rms=r(x[b]), rms_outside=r(o[b]), rms_outside_rounded=r(q[b]), rms_on_grid=r(x[b] - o[b]), rms_outside_in_mask=r(o[b] * rim), power_finer_than_4_pixels=fine(x[b]), same_outside=fine(o[b]), rms_outside_both=r(outside_both(x, t)[b]), largest_change=float(np.abs(x[b] / np.maximum(t[BANDS[b]], 1)).max()), energy_in_mask=float((x[b] ** 2 * rim).sum() / (x[b] ** 2).sum())))
    d = pd.DataFrame(rows); out = ROOT / "task10/results/v2"; out.mkdir(parents=True, exist_ok=True); d.round(6).to_csv(out / "pair_grid.csv", index=False)
    q = d.pivot(index=["code", "band"], columns="condition")
    for a in ("rms_outside", "rms_outside_rounded", "rms_outside_both", "rms_outside_in_mask"):
        e = q[a][S] / q[a]["incompatible"]; print(f"{a}, shifted amplified / incompatible: median {e.median():.4f}, smallest {e.min():.4f}, largest {e.max():.4f}")
    for a, u, v in (("part on the grid, shifted amplified / whole incompatible", q["rms_on_grid"][S], q["rms"]["incompatible"]), ("the same / control", q["rms_on_grid"][S], q["rms"][C])): print(a, (u / v).describe(percentiles=[.05, .5, .95]).round(3).to_dict())
    e = q["rms"][S] / q["rms"][C]; print(f"whole strength, shifted / compatible, both amplified: {e.min():.4f} to {e.max():.4f}")
    print("factor:", d[d.condition == S].factor.describe(percentiles=[.05, .5, .95]).round(3).to_dict()); print(d.groupby(["condition", "band"], sort=False).median(numeric_only=True).round(4).to_string()); print(d.code.nunique(), "scenes")


def selfcheck():
    from task7a import forward as fw
    from task10.variants import textures
    rng = np.random.default_rng(0); t = np.zeros((6, 200, 200)); rim = np.zeros((200, 200)); rim[60:120, 80:140] = 1
    for b in BANDS: t[b] = np.round(fw.HAT[.25][0] @ rng.uniform(2000, 3000, (fw.HAT[.25][0].shape[1], fw.HAT[.75][0].shape[1])) @ fw.HAT[.75][0].T)
    T = textures(t, rim, rng.normal(0, 5, (2, 200, 200)) * rim, rng); A, k = amplify(T, t); off = lambda x: x - on_lattice(x, t)
    assert np.allclose(rms(off(A[S])), rms(T["incompatible"])) and np.allclose(rms(off(T["incompatible"])), rms(T["incompatible"])) and (k > 1).all(), "strength outside the grid is not equal"
    assert np.allclose(rms(A[C]), k * rms(T["compatible"])) and np.abs(off(A[C])).max() < 1e-6 * np.abs(A[C]).max() and np.allclose(np.roll(A[C], (1, 1), (1, 2)), A[S]), "the control is not the same texture"
    x = lambda e, w=.02: dict(estimate=e, low=e - w, high=e + w); say = lambda d, c, w=.02, **q: reading(x(d, w), x(c, **q)); short = lambda r: (r["reading"], r["firm"], r["texture_on_the_grid_responds"])
    assert short(say(.6, .04)) == (NOTICES, True, False) and short(say(.6, .5)) == (NOTICES, True, True) and short(say(.21, .04)) == (NOTICES, False, False) and short(say(.1, .0)) == (OPEN, True, False) and not say(.1, 0., .2)["firm"]
    assert short(say(.01, .04)) == (WEAK, True, False) and short(say(.01, .6)) == (SMOOTH, True, True) and short(say(.01, .21)) == (SMOOTH, False, True) and short(say(-.4, .2, w=0)) == (WEAK, False, False) and reading(x(-.4), dict(estimate=.1, low=0., high=.2))["firm"]
    assert say(.2, 0.)["reading"] == say(.05, 0.)["reading"] == OPEN and reading(x(.4), x(0.), x(.5))["pattern_matters_too"] and not reading(x(.9), x(0.), x(.03))["pattern_matters_too"]
    F = [dict(reading=r, firm=True) for r in ("grid violation", "fine ripple", "undecided")]; go = lambda p: [together(f, p)["conclusion"] for f in F]; every = [go(dict(reading=p, firm=True)) for p in (NOTICES, WEAK, SMOOTH, OPEN)]
    assert every[0] == ["grid violation"] + ["grid violation, if it is strong enough"] * 2 and every[1][0] == every[2][0] == "undecided: the two rules disagree" and every[1][1] != every[2][1] and every[1][2] == every[2][2] == "undecided" and all(a.startswith(f["reading"]) for a, f in zip(every[3], F))
    assert together(F[0], say(.6, .04))["firm"] and not together(F[0], say(.21, .04))["firm"] and not together(F[0] | dict(firm=False), say(.6, .04))["firm"]
    print("pair: checks passed")


if __name__ == "__main__":
    selfcheck()
    if "grid" in sys.argv: grid()
