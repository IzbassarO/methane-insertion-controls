"""The controls for your own detector: one image in, five test images out.

Give a real image without a plume and one simulated plume. You get the same image with the plume
inserted in two ways, and with two textures that contain no methane. A detector that finds the
incompatible texture but not the compatible one responds to the insertion and not to methane.
Section "Controls without Methane" of the article; examples/test_your_detector.py shows the use.
"""
import numpy as np

from insertion_controls.forward.instrument import insert_plume
from insertion_controls.injection.plumes_in_scenes import plume_mask, with_margin
from insertion_controls.names import (
    COMPATIBLE_TEXTURE,
    INCOMPATIBLE_TEXTURE,
    INJECTION_10M,
    NOTHING_ADDED,
    SENSOR_CONSISTENT,
)
from insertion_controls.projection.grid import (
    IMAGE_SIZE,
    LARGEST_ROUNDING_RESIDUAL,
    SWIR_BANDS,
    SWIR_INDEX,
    recover_20m_pixels,
)
from insertion_controls.projection.textures import apply_change, make_textures


def check_image(image):
    """Stop with a clear message if the controls cannot be used with this image."""
    if image.shape != (6, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"the image has the shape {image.shape}; needed are the bands B2, B3, B4, "
                         f"B8, B11, B12 with {IMAGE_SIZE} x {IMAGE_SIZE} pixels of 10 m")
    if not np.issubdtype(image.dtype, np.integer):
        raise ValueError("the image must hold digital numbers as integers (reflectance x 10000)")
    for name, index in SWIR_BANDS.items():
        residual = recover_20m_pixels(image[index])[0]
        if residual > LARGEST_ROUNDING_RESIDUAL:
            raise ValueError(
                f"{name} is not a bilinear interpolation of 20 m pixels (residual {residual:.2f}, "
                f"at most {LARGEST_ROUNDING_RESIDUAL} expected). The split into compatible and "
                "incompatible parts holds only for this interpolation")


def control_images(image, column, scene, clear=None, seed=0):
    """Test images made from one image, as {name: image}, and the mask that marks a hit.

    image: B2, B3, B4, B8, B11, B12 as integers, 6 x 200 x 200 pixels of 10 m.
    column: methane column of the plume in mol/m2 from forward.instrument.place_field. The article
        uses 1500 kg/h. The mask is made from the same column.
    scene: needs satellite ("S2A", "S2B" or "S2C"), sun_zenith_deg and view_zenith_deg.
    clear: True where the image is free of clouds; None means everywhere.
    """
    check_image(image)
    if clear is None:
        clear = np.ones((IMAGE_SIZE, IMAGE_SIZE), bool)
    mask = with_margin(plume_mask(column, clear)[0])

    injected = insert_plume(image, column, scene, INJECTION_10M)
    change = image[SWIR_INDEX].astype(float) - injected[SWIR_INDEX]
    textures = make_textures(image, mask, change, np.random.default_rng(seed))
    images = {
        NOTHING_ADDED: image,
        INJECTION_10M: injected,
        SENSOR_CONSISTENT: insert_plume(image, column, scene, SENSOR_CONSISTENT),
        COMPATIBLE_TEXTURE: apply_change(image, textures[COMPATIBLE_TEXTURE]),
        INCOMPATIBLE_TEXTURE: apply_change(image, textures[INCOMPATIBLE_TEXTURE]),
    }
    return images, mask
