"""Downloaded Level-1C windows of the overpasses near cataloged plumes, and the viewing geometry of
their references (Section S1.4).
"""
import re
from pathlib import Path

import numpy as np

from insertion_controls.archive.sentinel2_l1c import L1C_FOLDER, window_around


def image_window(overpass):
    """Map projection and transform of the 2 km image around the cataloged source."""
    crs, transform, _ = window_around(overpass.lat, overpass.lon, overpass.tile)
    return crs, transform


def stored_window(overpass, date):
    """File with the window of one day, or None. The newest processing if there are several."""
    _, transform = image_window(overpass)
    day = date.replace("-", "")
    corner = f"{int(transform.c)}_{int(transform.f)}"
    files = sorted(L1C_FOLDER.glob(f"S2?_MSIL1C_{day}T*_T{overpass.tile}_*_{corner}.npz"))
    return files[-1] if files else None


def product_name(file: Path):
    """Name of the Level-1C product from which a window was cut."""
    return re.fullmatch(r"(.*)_-?\d+_-?\d+", file.stem)[1]


def geometry_of_references(overpass):
    """(satellite, sun zenith, view zenith) of the six dates before the overpass, newest first.

    The first five are the references of the catalog day. The newest is also the earlier image,
    whose references are the other five.
    """
    geometry = []
    for date in overpass.reference_days.split():
        file = stored_window(overpass, date)
        stored = np.load(file)
        geometry.append((file.name[:3], float(stored["sza"]), float(stored["vza"])))
    return geometry
