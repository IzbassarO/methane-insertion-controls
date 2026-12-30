"""The 20 m grid behind B11 and B12 of the archive images.

The archive stores B11 and B12 on the 10 m grid, as a bilinear interpolation of 20 m pixels:
band = U_rows @ pixels @ U_columns.T. This module holds the interpolation matrices, the recovery of
the 20 m pixels (Section S2) and the split of an inserted change into a grid-compatible and a
grid-incompatible part (equation 5).

Phase: 10 m pixel i lies at i / 2 + phase, in units of 20 m pixels. In the images of this study the
phase is 0.25 or 0.75 and can differ between rows and columns.
"""
from functools import partial

import numpy as np

IMAGE_SIZE = 200  # 10 m pixels per side
SWIR_BANDS = {"B11": 4, "B12": 5}  # position in the six-band images
SWIR_INDEX = list(SWIR_BANDS.values())
PHASES = (0.25, 0.75)

# In digital numbers. Rounding to integers alone leaves a root-mean-square residual of about 0.25.
LARGEST_ROUNDING_RESIDUAL = 0.35


# ---------------------------------------------------------------- interpolation kernels
def _nearest(distance):
    return (distance < 0.5).astype(float)


def _bilinear(distance):
    return np.maximum(0, 1 - distance)


def _cubic_convolution(distance, a):
    near = (a + 2) * distance ** 3 - (a + 3) * distance ** 2 + 1
    far = a * distance ** 3 - 5 * a * distance ** 2 + 8 * a * distance - 4 * a
    return np.where(distance < 1, near, np.where(distance < 2, far, 0))


def _cubic_spline(distance):
    near = (4 - 6 * distance ** 2 + 3 * distance ** 3) / 6
    far = (2 - distance) ** 3 / 6
    return np.where(distance < 1, near, np.where(distance < 2, far, 0))


KERNELS = {
    "nearest": _nearest,
    "bilinear": _bilinear,
    "bicubic a=-0.5": partial(_cubic_convolution, a=-0.5),
    "bicubic a=-0.75": partial(_cubic_convolution, a=-0.75),
    "cubic B-spline": _cubic_spline,
}
# All phases that are possible when the pixel size is halved.
KERNEL_PHASES = {kernel: (0.0, 0.25, 0.5, 0.75) for kernel in KERNELS}
KERNEL_PHASES["nearest"] = (0.25, 0.75)


def interpolation_matrix(kernel, phase, size=IMAGE_SIZE):
    """Matrix that interpolates a row of 20 m pixels to `size` pixels of 10 m."""
    position = np.arange(size) / 2 + phase
    coarse_pixels = np.arange(-3, size // 2 + 4)
    matrix = KERNELS[kernel](np.abs(position[:, None] - coarse_pixels[None]))
    contributes = np.abs(matrix).max(0) > 1e-12
    return matrix[:, contributes]


def kernel_basis(kernel, phase):
    """Orthonormal basis of everything that interpolation with this kernel can produce."""
    left, singular_values, _ = np.linalg.svd(
        interpolation_matrix(kernel, phase), full_matrices=False)
    return left[:, singular_values > 1e-9 * singular_values[0]]


def _bilinear_matrix(phase):
    """Interpolation matrix, and the first 10 m pixel covered by each 20 m pixel."""
    matrix = interpolation_matrix("bilinear", phase)
    coarse_pixels = np.arange(matrix.shape[1])
    first_pixels = np.round(2 * (coarse_pixels - phase) - 0.5).astype(int)
    return matrix, first_pixels


# phase -> (interpolation matrix U, first 10 m pixel of each 20 m pixel)
BILINEAR_MATRICES = {phase: _bilinear_matrix(phase) for phase in PHASES}
# phase -> (Q, R) of the reduced QR decomposition U = Q R
BILINEAR_BASES = {phase: np.linalg.qr(BILINEAR_MATRICES[phase][0]) for phase in PHASES}


# ---------------------------------------------------------------- recovery of the 20 m pixels
def recover_20m_pixels(band):
    """Least-squares 20 m pixels behind a 10 m band.

    Returns (root-mean-square residual, row phase, column phase, 20 m pixels) for the pair of
    phases with the smallest residual.
    """
    values = band.astype(float)
    best = None
    for row_phase in PHASES:
        for column_phase in PHASES:
            row_basis, row_triangle = BILINEAR_BASES[row_phase]
            column_basis, column_triangle = BILINEAR_BASES[column_phase]
            coefficients = row_basis.T @ values @ column_basis
            difference = row_basis @ coefficients @ column_basis.T - values
            residual = float(np.sqrt((difference ** 2).mean()))
            if best is None or residual < best[0]:
                half_solved = np.linalg.solve(column_triangle, coefficients.T).T
                pixels = np.linalg.solve(row_triangle, half_solved)
                best = (residual, row_phase, column_phase, pixels)
    return best


# ---------------------------------------------------------------- compatible and incompatible part
def _project(values, row_basis, column_basis):
    """P(X) = Q_r Q_r^T X Q_c Q_c^T (equation 5)."""
    return row_basis @ (row_basis.T @ values @ column_basis) @ column_basis.T


def compatible_part(change, image):
    """Grid-compatible part P(X) of a change of B11 and B12 (2 x 200 x 200) in this image.

    The grid-incompatible part is `change - compatible_part(change, image)`.
    """
    compatible = []
    for band_change, index in zip(change, SWIR_INDEX):
        _, row_phase, column_phase, _ = recover_20m_pixels(image[index])
        row_basis = BILINEAR_BASES[row_phase][0]
        column_basis = BILINEAR_BASES[column_phase][0]
        compatible.append(_project(band_change, row_basis, column_basis))
    return np.array(compatible)


# At phases 0.25 and 0.75 cubic convolution with a = -0.5 spans the same subspace as the bilinear
# kernel, so the other common cubic kernel is used to represent a second interpolation.
_CUBIC_BASES = {phase: kernel_basis("bicubic a=-0.75", phase) for phase in PHASES}


def outside_both_grids(change, image):
    """Part of a change that neither bilinear nor cubic (a = -0.75) interpolation can produce."""
    outside = []
    for band_change, index in zip(change, SWIR_INDEX):
        _, row_phase, column_phase, _ = recover_20m_pixels(image[index])
        outside.append(_outside_bilinear_and_cubic(band_change, row_phase, column_phase))
    return np.array(outside)


def _outside_bilinear_and_cubic(change, row_phase, column_phase):
    """Least-squares residual from the sum of the two subspaces.

    The subspaces overlap, so the two projections cannot simply be subtracted one after the other:
    only the part of the cubic subspace that is orthogonal to the bilinear one may be removed in
    the second step.
    """
    row_basis = BILINEAR_BASES[row_phase][0]
    column_basis = BILINEAR_BASES[column_phase][0]
    row_cubic = _CUBIC_BASES[row_phase]
    column_cubic = _CUBIC_BASES[column_phase]

    def outside_bilinear(values):
        return values - _project(values, row_basis, column_basis)

    # Eigenvalues are the squared cosines of the angles between the two subspaces, per axis.
    row_overlap = row_basis.T @ row_cubic
    column_overlap = column_basis.T @ column_cubic
    row_cosines, row_vectors = np.linalg.eigh(row_overlap.T @ row_overlap)
    column_cosines, column_vectors = np.linalg.eigh(column_overlap.T @ column_overlap)
    not_shared = 1 - np.outer(np.clip(row_cosines, 0, 1), np.clip(column_cosines, 0, 1))

    remainder = outside_bilinear(change)
    in_cubic = row_vectors.T @ (row_cubic.T @ remainder @ column_cubic) @ column_vectors
    # Directions that lie in both subspaces have been removed already.
    coefficients = np.where(not_shared > 1e-8, in_cubic / np.maximum(not_shared, 1e-8), 0)
    cubic_image = row_cubic @ (row_vectors @ coefficients @ column_vectors.T) @ column_cubic.T
    return remainder - outside_bilinear(cubic_image)


# ---------------------------------------------------------------- 20 m-grid insertion in training
def apply_on_20m_grid(band, transmittance):
    """Band after absorption applied to its 20 m pixels: the 20 m-grid insertion of the training.

    `transmittance` is given on 10 m pixels. The absorbed share is averaged over each 20 m pixel,
    taken from the recovered 20 m pixels and interpolated as in the archive. Returns None if the
    band is not a bilinear interpolation of 20 m pixels.
    """
    residual, row_phase, column_phase, pixels = recover_20m_pixels(band)
    if residual > LARGEST_ROUNDING_RESIDUAL:
        return None
    row_matrix, first_rows = BILINEAR_MATRICES[row_phase]
    column_matrix, first_columns = BILINEAR_MATRICES[column_phase]
    absorbed = _mean_over_20m(1 - np.asarray(transmittance, float), first_rows, first_columns)
    changed = band - row_matrix @ (pixels * absorbed) @ column_matrix.T
    return np.clip(np.round(changed), 0, None).astype(band.dtype)


def _mean_over_20m(values, first_rows, first_columns):
    """Mean over 2 x 2 pixels of 10 m. Values are repeated beyond the edge of the image."""
    margin = 2
    padded = np.pad(values, margin, mode="edge")
    rows = np.clip(first_rows + margin, 0, padded.shape[0] - 2)
    columns = np.clip(first_columns + margin, 0, padded.shape[0] - 2)
    upper_left = padded[np.ix_(rows, columns)]
    lower_left = padded[np.ix_(rows + 1, columns)]
    upper_right = padded[np.ix_(rows, columns + 1)]
    lower_right = padded[np.ix_(rows + 1, columns + 1)]
    return (upper_left + lower_left + upper_right + lower_right) / 4
