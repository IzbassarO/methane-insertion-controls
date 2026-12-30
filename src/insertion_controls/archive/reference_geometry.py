"""Satellite and zenith angles of the reference images in the archive, which the MBMP retrieval
needs (Section S6.2).
"""
import numpy as np
import pandas as pd

from insertion_controls.archive.image_index import load_image_index
from insertion_controls.archive.reference_scenes import CALIBRATION, SITES_133

# Sun and view zenith in degrees, for images without angles in the index.
ANGLES_IF_UNKNOWN = (40.0, 0.0)


def geometry_of(scene, prefix=""):
    """(satellite, sun zenith, view zenith) of a target image; prefix "earlier_" for the earlier day
    of an overpass.
    """
    return (
        getattr(scene, f"{prefix}satellite"),
        float(getattr(scene, f"{prefix}sun_zenith_deg")),
        float(getattr(scene, f"{prefix}view_zenith_deg")),
    )


def geometry_in_archive():
    """{(archive site, tile name): (satellite, sun zenith, view zenith)}"""
    index = load_image_index()
    index = index[index.s2]
    angles = index[["sza", "vza"]].apply(pd.to_numeric, errors="coerce")
    index = index[np.isfinite(angles).all(axis=1)]
    angles = angles.loc[index.index]
    places = zip(index.id_location, index.tile)
    return dict(zip(places, zip(index.satellite, angles.sza, angles.vza)))


def geometries_of_references(sample, scenes, references):
    """{image: (rows of the references that MBMP uses, their geometries)}

    These are the ten earlier references of the 209 sites, and five earlier references elsewhere.
    """
    in_archive = geometry_in_archive()
    chosen = {}
    for scene in scenes.itertuples():
        own_references = references[scene.image]
        if sample != SITES_133:
            own_references = own_references[own_references.among_ten_nearest_earlier]
        if sample == CALIBRATION:
            own_references = own_references[:5]
        geometries = [
            in_archive.get((scene.site, tile), (satellite, *ANGLES_IF_UNKNOWN))
            for tile, satellite in zip(own_references.tile, own_references.satellite)
        ]
        chosen[scene.image] = own_references, geometries
    return chosen
