"""Changes of B11 and B12 used in stages 2 and 3. No network and no score here. Sealed by task10/freeze.py; described in task10/PROTOCOL.md.

textures()        stage 2A/2B, no methane: compatible, shifted, incompatible, outside both spaces; one random draw, one mask, one rms per band
plumes()          stage 2A/2B: 10 m injection, sensor-consistent injection and the same with the nodes of the 20 m grid moved by one 10 m pixel
Simulator, Training   stage 3: simulator and training set of marss2l 0.2.14 with the insertion N, D10 or C20; every random choice is the same in the three
Run the checks (no network): sh task10/run.sh -m task10.variants
"""
import numpy as np
import torch

from marss2l import loaders
from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator
from task7a import experiment as ex, forward as fw
from task7a.lattice import BANDS, on_lattice
from task10.stage1.images import basis

STEP = (1, 1)  # shift in 10 m pixels, rows and columns
KEYS = {p: basis("bicubic a=-0.75", p) for p in (.25, .75)}  # a = -0.5 spans the bilinear space at these phases (stage 1), so the other common cubic kernel is used


def rms(x):
    return np.sqrt((x ** 2).mean((-2, -1), keepdims=True))


def outside_both(x, image):
    """Least-squares residual of x from the SUM of the bilinear and the cubic (a = -0.75) space of this scene, band by band."""
    out = []
    for a, b in zip(x, BANDS):
        _, r, c, _ = fw.recover(image[b])
        q, w, k, l = fw.QR[r][0], fw.QR[c][0], KEYS[r], KEYS[c]
        free = lambda y: y - q @ (q.T @ y @ w) @ w.T
        (m, u), (n, v) = (np.linalg.eigh(g.T @ g) for g in (q.T @ k, w.T @ l))  # squared cosines between the two spaces, per axis
        gap = 1 - np.outer(np.clip(m, 0, 1), np.clip(n, 0, 1))
        y = free(a)
        z = u.T @ (k.T @ y @ l) @ v
        out.append(y - free(k @ (u @ np.where(gap > 1e-8, z / np.maximum(gap, 1e-8), 0) @ v.T) @ l.T))
    return np.array(out)


def textures(image, rim, injected, rng):
    """injected: change made by the 10 m injection, 2 x 200 x 200 -> {condition: change}. The draw and the first two textures are those of task9a/scripts/weights_control.py."""
    off = injected - on_lattice(injected, image)
    e = rng.standard_normal((2, 200, 200))
    on = on_lattice(e * rim, image)
    size = lambda x: x / rms(x) * rms(off)
    ok = size(on)
    return {"nothing": 0 * off, "compatible": ok, "shifted": np.roll(ok, STEP, (1, 2)), "incompatible": size(e * rim - on), "outside both": size(outside_both(e * rim, image))}


def plumes(image, r, p, kgh=1500):
    """r: row of a design table (field, off_row, off_col); p: scene. -> {condition: change}, wind factor, column at 1 kg/h"""
    base = image[BANDS].astype(float)
    c, w = ex.column(r.field, p, (r.off_row, r.off_col), image)
    moved, _ = ex.column(r.field, p, (r.off_row + 10 * STEP[0], r.off_col + 10 * STEP[1]), image)
    cut = lambda x, v: base - fw.insert(image, x * kgh, p, v)[BANDS]
    return {"10 m injection": cut(c, "A10"), "sensor-consistent": cut(c, "C20psf"), "sensor-consistent, shifted nodes": np.roll(cut(moved, "C20psf"), (-STEP[0], -STEP[1]), (1, 2))}, w, c


def apply(image, change):
    out = image.copy()
    out[BANDS] = np.clip(np.round(image[BANDS].astype(float) - change), 0, None)
    return out


def on_20m(band, transmittance):
    """C20 of stage 3: the absorption 1 - T given on 10 m pixels is averaged over each 20 m pixel, taken from the recovered 20 m pixels, then the bilinear interpolation of the archive and rounding.
    None if the band is not an interpolation of 20 m pixels (rms residual above 0.35 counts)."""
    e, r, c, n = fw.recover(band)
    if e > .35:
        return None
    s = np.pad(1 - np.asarray(transmittance, float), 2, mode="edge")
    mean = lambda i, j: (s[np.ix_(i, j)] + s[np.ix_(i + 1, j)] + s[np.ix_(i, j + 1)] + s[np.ix_(i + 1, j + 1)]) / 4
    first = [np.clip(fw.HAT[k][1] + 2, 0, s.shape[0] - 2) for k in (r, c)]
    return np.clip(np.round(band - fw.HAT[r][0] @ (n * mean(*first)) @ fw.HAT[c][0].T), 0, None).astype(band.dtype)


class Simulator(PlumeSimulator):
    """The developers' simulator, untouched for D10. C20: same map, turn, place and scale, absorbed on the 20 m pixels.
    blank is True when the image must stay without a plume: always for N, and in all three variants if B11 or B12 is no interpolation of 20 m pixels. Training acts on it."""

    def __init__(self, how, *a, **k):
        super().__init__(*a, **k)
        self.how, self.inserted, self.blank = how, False, False

    def simulate_plume(self, *a, **k):
        wanted = k.pop("return_transmittance_and_ch4", False)
        out, image = super().simulate_plume(*a, return_transmittance_and_ch4=True, **k), np.asarray(k["image"])
        new = {b: on_20m(image[b], out[f"transmittance_{n}"]) for n, b in (("b11", k["b11_index"]), ("b12", k["b12_index"]))}
        self.inserted, self.blank = True, self.how == "N" or any(x is None for x in new.values())
        if self.how == "C20" and not self.blank:
            out["image"] = image.copy()
            for b, x in new.items():
                out["image"][b] = x
        return out if wanted else {x: y for x, y in out.items() if not x.startswith("transmittance") and x != "ch4"}


_window = loaders.sample_window


def _sample_window(plume_window, window_size_training, window_size_data, add_jitter=True):
    """loaders.py of marss2l 0.2.14 hands over (rows, columns) where one number is expected. With a window of 192 every crop around a plume then raises TypeError, and the loader turns
    each inserted plume into an image without a plume. The images are square."""
    rows, cols = window_size_data if isinstance(window_size_data, tuple) else (window_size_data,) * 2
    assert rows == cols, "image is not square"
    return _window(plume_window, window_size_training, rows, add_jitter)


class Training(loaders.DatasetPlumes):
    """The developers' training set with one of the three insertions. Example i of a seed is the same image, crop, turn, map, place and scale in N, D10 and C20."""

    def __init__(self, how, seed, **k):
        loaders.sample_window = _sample_window
        super().__init__(mode="train", do_simulation=True, analysis_mode=False, **k)
        self.simulator, self.seed = Simulator(how), seed

    def __getitem__(self, i):
        self.simulator.inserted, self.kind = False, "none"
        np.random.seed([self.seed, i])
        return super().__getitem__(i)

    def postprocess_item(self, **k):
        s = self.simulator
        if s.inserted and not k["simulated"] and k.get("cm") is None:
            raise RuntimeError("an inserted plume was lost inside the loader")  # the loader catches every exception and goes on without the plume
        blank = k["simulated"] and s.blank
        if blank:  # all random choices are made as if the plume were there; only the pixels, the label and the weight are those of an image without a plume
            k |= dict(s2_data=k["s2_data_before_sim"], label=np.zeros_like(k["label"]), simulated=0)
        self.kind = "blank" if blank else "inserted" if k["simulated"] else "real" if k["isplume"] else "none"
        out = super().postprocess_item(**k)
        if blank:
            out["isplume"] = torch.zeros_like(out["isplume"])
        return out


def selfcheck():
    rng = np.random.default_rng(0)
    t = np.zeros((6, 200, 200))
    for b in BANDS:
        t[b] = fw.HAT[.25][0] @ rng.uniform(2000, 3000, (fw.HAT[.25][0].shape[1], fw.HAT[.75][0].shape[1])) @ fw.HAT[.75][0].T
    x = rng.normal(size=(2, 200, 200))
    y = outside_both(x, t)
    k = [KEYS[.25] @ (KEYS[.25].T @ a @ KEYS[.75]) @ KEYS[.75].T for a in y]
    assert np.abs(on_lattice(y, t)).max() < 1e-7 and np.abs(k).max() < 1e-7 and np.allclose(outside_both(y, t), y), "not orthogonal to both spaces"
    member = on_lattice(x, t) + np.array([KEYS[.25] @ (KEYS[.25].T @ a @ KEYS[.75]) @ KEYS[.75].T for a in x[::-1]])
    assert np.abs(outside_both(member, t)).max() < 1e-6, "a sum of members of the two spaces must vanish"
    flat = on_20m(np.round(t[BANDS[0]]), np.full((200, 200), .9))
    assert abs(flat / np.round(t[BANDS[0]]) - .9).max() < 2e-3 and on_20m(np.round(t[BANDS[0]] + 5 * x[0]), np.ones((200, 200))) is None
    print("variants: checks passed; share of white noise outside both spaces", round(float((rms(y) / rms(x)).mean()), 3), "outside the bilinear space", round(float((rms(x - on_lattice(x, t)) / rms(x)).mean()), 3))


if __name__ == "__main__":
    selfcheck()
