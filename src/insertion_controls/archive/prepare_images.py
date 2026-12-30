"""Prepare archive images for the injection of plumes: references, source position and masks.

This happens before any network runs. For each target image the reference images are aligned to it,
the source is placed on the clear pixel nearest to the center, and the image is excluded if clouds
cover the source or the plume, or if the 20 m pixels cannot be recovered (SI, Sections "Samples" and
"Recovery of 20 m pixels").
"""
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter, shift

from insertion_controls.archive.download import (
    BANDS,
    array_sha256,
    fetch_archive_file,
    read_archive_image,
)
from insertion_controls.forward.gaussian_plume import gaussian_ppb, plume_core, recover_20m
from insertion_controls.forward.instrument import IMAGE_SIZE, SWIR_INDEX

RATE_KG_H = 1500
WIND_SPEED_M_S = 4.0
CENTER = (100, 100)
MAX_SOURCE_OFFSET = 40  # pixels from the center of the image
MIN_WIND_M_S = 1  # below this speed the logged direction is not used
CONTROL_SHIFT = 60  # pixels between the plume mask and the control mask beside it
MAX_RECOVERY_RMS = 1.0  # digital numbers; rounding alone leaves about 0.25
SIMILARITY_BANDS = [0, 1, 2, 4]  # B02, B03, B04 and B11: bands that methane hardly changes


def wind_direction(candidate):
    """Unit vector (east, north) of the logged wind, and whether it was used.

    In weak wind the direction is undefined; then a direction drawn during the selection is used.
    """
    wind = np.array([candidate.archive_wind_u_m_s, candidate.archive_wind_v_m_s])
    speed = np.hypot(*wind)
    if speed >= MIN_WIND_M_S:
        return wind / speed, True
    angle = candidate.random_direction_rad
    return np.array([np.cos(angle), np.sin(angle)]), False


def clear_pixel_nearest_center(clear):
    """The pixel nearest to the center whose 5 x 5 neighborhood is clear, or None."""
    allowed = minimum_filter(clear.astype(np.uint8), 5, mode="constant") > 0
    if not allowed.any():
        return None
    row, col = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    distance = np.where(allowed, np.hypot(row - CENTER[0], col - CENTER[1]), np.inf)
    return tuple(int(v) for v in np.unravel_index(distance.argmin(), distance.shape))


def mirrored_at_source(mask, source):
    """The mask reflected at the source: the same shape, but upwind."""
    row, col = np.nonzero(mask)
    row, col = 2 * source[0] - row, 2 * source[1] - col
    inside = (row >= 0) & (row < IMAGE_SIZE) & (col >= 0) & (col < IMAGE_SIZE)
    mirrored = np.zeros_like(mask)
    mirrored[row[inside], col[inside]] = True
    return mirrored


def moved_across_wind(mask, direction, side):
    """The mask moved to the left (side = 1) or right (side = -1) of the wind."""
    # Rows grow to the south and columns to the east.
    offset = (-CONTROL_SHIFT * direction[0] * side, -CONTROL_SHIFT * direction[1] * side)
    return shift(mask.astype(np.uint8), offset, order=0, mode="constant") > 0


def plume_and_control_masks(source, wind, clear):
    """Masks of clear pixels (plume, upwind, beside), and the plume mask with clouds ignored."""
    plume = plume_core(gaussian_ppb(RATE_KG_H, *wind, source=source))
    upwind = mirrored_at_source(plume, source)
    direction = np.array([wind[0], wind[1]]) / np.hypot(*wind)
    left, right = (moved_across_wind(plume, direction, side) & ~plume for side in (1, -1))
    beside = left if (left & clear).sum() >= (right & clear).sum() else right
    return np.stack([plume & clear, upwind & clear & ~plume, beside & clear]), plume


def compare_with_reference(target, target_clear, reference, reference_clear):
    """Mean difference from the target, the aligned reference, and its clear pixels."""
    from marss2l.mars_sentinel2.mixing_ratio_methane import difference_bands
    from marss2l.mars_sentinel2.utils import align_images

    difference = difference_bands(
        target,
        reference,
        SIMILARITY_BANDS,
        valid_mask_curr=target_clear,
        valid_mask_bg=reference_clear,
        corregister=True,
    )
    values = difference.values[difference.values != difference.fill_value_default]
    # Given a mask, align_images also sets cloudy pixels of the image to zero, which the published
    # evaluation does not do. The image is therefore aligned without the mask.
    target, reference = target.astype(np.float32), reference.astype(np.float32)
    aligned = align_images(target, reference, corregister=True).values.astype(np.float32)
    _, aligned_mask = align_images(target, reference, reference_clear, corregister=True)
    clear = np.asarray(aligned_mask.values).squeeze().astype(bool) & (aligned > 0).all(0)
    return float(values.mean()) if values.size else np.inf, aligned, clear


def reason_for_exclusion(source, plume_mask, full_plume_mask, recovery_rms, differences):
    if np.hypot(source[0] - CENTER[0], source[1] - CENTER[1]) > MAX_SOURCE_OFFSET:
        return "source would be more than 400 m from the centre"
    if plume_mask.sum() < 0.5 * full_plume_mask.sum():
        return "less than half of the plume mask is clear on all dates"
    if recovery_rms > MAX_RECOVERY_RMS:
        return "20 m grid of B11 or B12 cannot be recovered"
    if not np.isfinite(differences).all():
        return "similarity of a reference is undefined"
    return ""


def prepare_image(candidate, references, folder, threads):
    """Prepare one target image and save its arrays as folder/<site>.npz.

    candidate: row of a table of candidates; references: table of its references in their order.
    Returns a dict (source, reason for exclusion, digests) and the differences of the references.
    Arrays: target; cloudmask (1 = cloud); refs (aligned references); common (clear on all dates);
    masks (plume, upwind, beside the plume); src (row and column of the source);
    uv (wind direction).
    """
    paths = [
        candidate.image_path,
        candidate.cloud_mask_path,
        *references.image_path,
        *references.cloud_mask_path,
    ]
    list(threads.map(fetch_archive_file, paths))
    target = read_archive_image(candidate.image_path)[: len(BANDS)]
    target_mask = read_archive_image(candidate.cloud_mask_path, is_mask=True)

    def compare(paths_of_reference):
        image_path, mask_path = paths_of_reference
        reference = read_archive_image(image_path)[: len(BANDS)]
        reference_mask = read_archive_image(mask_path, is_mask=True)
        return compare_with_reference(target, target_mask, reference, reference_mask)

    pairs = zip(references.image_path, references.cloud_mask_path)
    compared = list(threads.map(compare, pairs))
    differences = [difference for difference, _, _ in compared]
    aligned = np.stack([image for _, image, _ in compared])
    references_clear = np.stack([clear for _, _, clear in compared])

    target_clear = np.asarray(target_mask.values).squeeze().astype(bool)
    clear = target_clear & (target.values > 0).all(0) & references_clear.all(0)
    direction, wind_known = wind_direction(candidate)
    recovery_rms = max(recover_20m(target.values[band])[0] for band in SWIR_INDEX)
    source = clear_pixel_nearest_center(clear)
    if source is None:
        source = CENTER
        masks = np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), bool)
        excluded = "no 5x5 neighbourhood clear on all dates"
    else:
        wind = direction * WIND_SPEED_M_S
        masks, full_plume_mask = plume_and_control_masks(source, wind, clear)
        excluded = reason_for_exclusion(
            source, masks[0], full_plume_mask, recovery_rms, differences
        )

    np.savez(
        folder / f"{candidate.site}.npz",
        target=target.values,
        cloudmask=(~target_clear).astype(np.uint8),
        refs=aligned,
        common=clear,
        masks=masks,
        src=source,
        uv=direction,
    )
    description = {
        "wind_known": wind_known,
        "wind_u_m_s": direction[0],
        "wind_v_m_s": direction[1],
        "source_row": source[0],
        "source_col": source[1],
        "clear_share": clear.mean(),
        "plume_pixels": int(masks[0].sum()),
        "upwind_pixels": int(masks[1].sum()),
        "across_pixels": int(masks[2].sum()),
        "recovery_rms_dn": recovery_rms,
        "excluded": excluded,
        "target_sha256": array_sha256(target.values),
        "references_sha256": array_sha256(aligned),
    }
    return description, differences


def prepare_candidates(candidates, reference_lists, folder, threads, images_per_site=None):
    """Prepare the candidate images of all sites; returns the tables of sites and of references.

    A site stops when `images_per_site` of its images are usable; without a limit all are prepared.
    """
    folder.mkdir(parents=True, exist_ok=True)
    references_of = dict(list(reference_lists.groupby("site")))
    order = ["site"] if images_per_site is None else ["attempt", "site"]
    usable = {}
    sites, references = [], []
    for candidate in candidates.sort_values(order).itertuples(index=False):
        place = candidate.archive_site_id
        if images_per_site is not None and usable.get(place, 0) == images_per_site:
            continue
        own_references = references_of[candidate.site].sort_values("reference_number")
        description, differences = prepare_image(candidate, own_references, folder, threads)
        sites.append(candidate._asdict() | description)
        references.append(own_references.assign(difference=differences))
        usable[place] = usable.get(place, 0) + (not description["excluded"])
        print(candidate.site, description["excluded"] or "kept", flush=True)
    return pd.DataFrame(sites), pd.concat(references)
