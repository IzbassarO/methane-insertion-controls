"""Which interpolation from 20 m to 10 m produced a SWIR band? (SI, Section S2)

An interpolated image lies in the space spanned by the shifted kernel. After the least-squares
projection on the right space only the rounding error remains, about 0.25 digital numbers; other
kernels leave much more.

Bilinear interpolation and cubic convolution with a = -0.5 cannot be told apart in this way at the
phases 0.25 and 0.75, because they span the same space. The original 20 m values are whole numbers,
however, so the 20 m pixels recovered with the right kernel gather at whole numbers. The phase is
the distance, in units of 20 m, of the first 10 m pixel from the center of the nearest 20 m pixel.
"""
from functools import lru_cache

import numpy as np

from insertion_controls.projection.grid import interpolation_matrix, kernel_basis

BILINEAR = "bilinear"
BICUBIC = "bicubic a=-0.5"
KERNEL_PHASES = {
    "nearest": (0.25, 0.75),
    BILINEAR: (0.0, 0.25, 0.5, 0.75),
    BICUBIC: (0.0, 0.25, 0.5, 0.75),
    "bicubic a=-0.75": (0.0, 0.25, 0.5, 0.75),
    "cubic B-spline": (0.0, 0.25, 0.5, 0.75),
}
SAME_SPACE_PHASES = (0.25, 0.75)
ROUNDING_LIMIT = 0.35  # digital numbers
WHOLE_NUMBER_LIMIT = 0.05  # about 0.19 for the right kernel, between -0.01 and 0.01 for a wrong one
EDGE = 8  # 20 m pixels left out at every edge

_basis = lru_cache(maxsize=None)(kernel_basis)


@lru_cache(maxsize=None)
def _inverse(kernel, phase):
    return np.linalg.pinv(interpolation_matrix(kernel, phase))


def project(image, kernel, phase_row, phase_col):
    """Part of the image that this kernel can produce."""
    rows, cols = _basis(kernel, phase_row), _basis(kernel, phase_col)
    return rows @ (rows.T @ image @ cols) @ cols.T


def residuals(band):
    """For every kernel (rms residual, row phase, column phase) at its best pair of phases."""
    image = band.astype(float)
    best = {}
    for kernel, phases in KERNEL_PHASES.items():
        candidates = []
        for phase_row in phases:
            for phase_col in phases:
                rest = image - project(image, kernel, phase_row, phase_col)
                candidates.append((float(np.sqrt((rest**2).mean())), phase_row, phase_col))
        best[kernel] = min(candidates, key=lambda candidate: candidate[0])
    return best


def whole_number_test(band, kernel, phase_row, phase_col):
    """How closely the recovered 20 m pixels gather at whole numbers: mean of cos(2 pi pixel).

    1 if all are whole numbers, about 0 if their fractions are spread evenly.
    """
    rows, cols = _inverse(kernel, phase_row), _inverse(kernel, phase_col)
    pixels = (rows @ band.astype(float) @ cols.T)[EDGE:-EDGE, EDGE:-EDGE]
    return float(np.exp(2j * np.pi * pixels).mean().real)


def share_outside_bilinear_grid(image):
    """Share of an image (root mean square) that bilinear interpolation cannot produce."""
    shares = []
    for phase_row in SAME_SPACE_PHASES:
        for phase_col in SAME_SPACE_PHASES:
            rest = image - project(image, BILINEAR, phase_row, phase_col)
            shares.append(np.sqrt((rest**2).sum() / (image**2).sum()))
    return min(shares)
