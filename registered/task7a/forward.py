"""Independent forward model: a column field on a fine grid -> a six-band Sentinel-2 chip with that methane in B11 and B12.

Written from the physics, without using task4a/plume.py, task5a/insertion.py, robust/plumes.py or the marss2l simulator.
Differences by construction: line-by-line absorption from HITRAN (task7a/absorption.py), mol/m2 instead of ppb, mass-conserving
placement of field cells (no interpolation of the field), spatial response applied in Fourier space per band and direction,
20 m pixels recovered by orthogonal projection.

Radiation      fine column (5 m) -> band loss 1 - T at the air mass of the scene -> averaging by the instrument. Always in this order.
Variants
  A10     image after interpolation x mean T of the 10 m pixel (no instrument blur)
  B20     recovered 20 m pixels x mean T of the 20 m pixel, then the bilinear interpolation of the archive
  C20psf  recovered 20 m pixels x T seen through the measured response (ESA; detector integration is already inside), then interpolation
  D10psf  as A10, but T seen through the same response as in C20psf
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
SIZE, PAD, CELL = 200, 8, 5.0  # chip pixels of 10 m, margin in the same pixels, fine cell in metres
N = (SIZE + 2 * PAD) * 2
BANDS = {"B11": 4, "B12": 5}  # position in the chips
M_CH4 = .01604246  # kg/mol
SUB = 8  # parcels per side of a field cell
VARIANTS = ("A10", "B20", "C20psf", "D10psf")


# ---------------------------------------------------------------- instrument
@lru_cache(None)
def sigma(sat, band):
    """Standard deviation in metres (along track = rows, across track = columns) of the ESA response, from its transfer function at 1/40 m."""
    d = HERE / f"cache/spectro/psf/{sat}"
    f = next(p for p in d.rglob("*.csv") if re.search(rf"{band}\.csv$", p.name))
    k = np.loadtxt(f, delimiter=",")
    k = k / k.sum()
    c = np.cos(2 * np.pi * (np.arange(33) - 16) * 4 / 40)  # 4 m steps
    return tuple(float(np.sqrt(-np.log(m) / 2) / np.pi * 40) for m in ((k.sum(1) * c).sum(), (k.sum(0) * c).sum()))


def blurred(field, s, extra_box=0.0):
    """Field through a Gaussian response, read half a cell further down and right: entry [i, j] is the value at the corner shared by cells i, i+1 and j, j+1.
    extra_box: side in metres of an additional square average (only for the double-blur test)."""
    f, g = np.fft.fftfreq(N, CELL), np.fft.rfftfreq(N, CELL)
    along = lambda f, s: np.exp(-2 * (np.pi * s * f) ** 2) * np.exp(1j * np.pi * f * CELL) * np.sinc(extra_box * f)
    return np.fft.irfft2(np.fft.rfft2(field) * along(f, s[0])[:, None] * along(g, s[1])[None], field.shape)


# ---------------------------------------------------------------- absorption
@lru_cache(None)
def _table():
    return dict(np.load(HERE / "results/absorption_lut.npz"))


@lru_cache(512)
def _curve(sat, band, amf, where):
    t = _table()
    y = CubicSpline(t["amf"], t[f"{sat}_{band}_{where}"], axis=0)(amf)
    x = np.linspace(0, t["extra"][-1] ** .5, 4000) ** 2
    return x, CubicSpline(t["extra"], y)(x)


def loss(column, sat, band, sza, vza, where="low"):
    """Share of the band radiance absorbed by `column` mol/m2."""
    amf = 1 / np.cos(np.radians(sza)) + 1 / np.cos(np.radians(vza))
    x, y = _curve(sat, band, round(float(amf), 4), where)
    assert column.max() <= x[-1], "column outside the absorption table"
    return np.interp(column, x, y)


# ---------------------------------------------------------------- geometry
def hat(phase):
    """Bilinear interpolation from 20 m pixels to the 200 chip pixels; second value: first chip pixel of every 20 m pixel."""
    t = np.arange(SIZE) / 2 + phase
    k = np.arange(SIZE // 2 + 2)
    m = np.maximum(0, 1 - np.abs(t[:, None] - k[None]))
    keep = m.any(0)
    return m[:, keep], np.round(2 * (k[keep] - phase) - .5).astype(int)


HAT = {p: hat(p) for p in (.25, .75)}
QR = {p: np.linalg.qr(HAT[p][0]) for p in HAT}


def recover(band):
    """20 m pixels behind a band: (rms residual, row phase, column phase, values)."""
    a, best = band.astype(float), None
    for r in HAT:
        for c in HAT:
            (q1, r1), (q2, r2) = QR[r], QR[c]
            core = q1.T @ a @ q2
            e = float(np.sqrt(((q1 @ core @ q2.T - a) ** 2).mean()))
            if best is None or e < best[0]:
                best = (e, r, c, np.linalg.solve(r1, np.linalg.solve(r2, core.T).T))
    return best


def place(field, cell, source, wind, at):
    """Field in mol/m2 with square cells of `cell` metres, downwind along the columns, -> fine grid of the chip, mol/m2.
    source: (row, column) in cells of the emitting point; wind: unit vector (east, north); at: (row, column) of the source in chip metres.
    Every cell is split into parcels that carry their mass to where rotation puts them; mass leaves only over the edge."""
    r, c = np.nonzero(field)
    o = (np.arange(SUB) + .5) / SUB
    y = ((r[:, None, None] + o[None, :, None]) - source[0]) * cell  # to the right of the wind
    x = ((c[:, None, None] + o[None, None, :]) - source[1]) * cell  # downwind
    u, v = wind
    # chip axes: rows to the south, columns to the east. Downwind = (-v, u), right of the wind = (u, v) in (row, column).
    row, col = at[0] - v * x + u * y, at[1] + u * x + v * y
    i, j = np.floor(row / CELL).astype(int) + 2 * PAD, np.floor(col / CELL).astype(int) + 2 * PAD
    ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
    w = np.broadcast_to((field[r, c] * cell ** 2 / SUB ** 2)[:, None, None], ok.shape)
    return np.bincount(i[ok] * N + j[ok], w[ok], N * N).reshape(N, N) / CELL ** 2


def source_position(image, pixel, offset):
    """Chip metres of a source `offset` metres from the upper left corner of the 20 m pixel that contains chip pixel `pixel`."""
    _, r, c, _ = recover(image[BANDS["B12"]])
    start = [max(s for s in HAT[p][1] if s <= k) for p, k in zip((r, c), pixel)]
    return start[0] * 10 + offset[0], start[1] * 10 + offset[1]


# ---------------------------------------------------------------- images
def _corner(b, first, n):
    """Entries of a `blurred` field at the centres of pixels of n fine cells that start at chip pixels `first`."""
    k = [(f + PAD) * 2 + n // 2 - 1 for f in first]
    return b[np.ix_(*k)]


def _mean(a, first, n):
    s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    i, j = [(f + PAD) * 2 for f in first]
    return (s[np.ix_(i + n, j + n)] - s[np.ix_(i, j + n)] - s[np.ix_(i + n, j)] + s[np.ix_(i, j)]) / n ** 2


def insert(image, column, p, variant, where="low", width=1.0, extra_box=0.0):
    """Chip with the fine field `column` (mol/m2). p: satellite, sza, vza. width: factor on the response width (sensitivity only)."""
    out, all10 = image.copy(), (np.arange(SIZE),) * 2
    for name, b in BANDS.items():
        fine = loss(column, p.satellite, name, p.sza, p.vza, where)
        s = tuple(width * v for v in sigma(p.satellite, name))
        if variant == "A10":
            new = image[b] * (1 - _mean(fine, all10, 2))
        elif variant == "D10psf":
            new = image[b] * (1 - _corner(blurred(fine, s, extra_box), all10, 2))
        else:
            _, r, c, n = recover(image[b])
            first = HAT[r][1], HAT[c][1]
            seen = _mean(fine, first, 4) if variant == "B20" else _corner(blurred(fine, s, extra_box), first, 4)
            new = image[b] - HAT[r][0] @ (n * seen) @ HAT[c][0].T  # keeps the rounding residual of the archive
        out[b] = np.clip(np.round(new), 0, None).astype(image.dtype)
    return out
