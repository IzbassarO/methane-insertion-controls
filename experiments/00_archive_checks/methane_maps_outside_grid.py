"""Measure how much of 300 methane maps of the archive lies outside the 20 m grid.

The training code of the detector inserts such maps: it keeps the part under the plume label and
fades it out toward the edge. The share is given for the whole map and for this part, before
rotation.
Reads   data/results/00_archive_checks/sample_300_methane_maps.csv; the maps, the index and the
        table of plumes of the MARS-S2L archive (downloaded)
Writes  data/results/00_archive_checks/methane_maps_outside_grid.csv
Supports the text of SI Section "Recovery of 20 m pixels" (median 7.3 %).
"""
import numpy as np
import pandas as pd
import rasterio
from georeader import rasterize
from marss2l.dataframe_image_plumes import fake_reader
from scipy.ndimage import distance_transform_edt
from shapely import wkt

from insertion_controls.archive.download import fetch_archive_file
from insertion_controls.archive.image_index import load_image_index
from insertion_controls.archive.interpolation import share_outside_bilinear_grid
from insertion_controls.paths import results

TABLES = results("00_archive_checks")
LARGEST_COLUMN_PPB = 16000  # columns are cut here before the insertion


def plume_label(outline, image_row):
    """Pixels touched by the outline of a plume, on the grid of its image."""
    label = rasterize.rasterize_geometry_like(
        wkt.loads(outline),
        fake_reader(image_row),
        crs_geometry="EPSG:4326",
        all_touched=True,
        return_only_data=True,
    )
    return np.asarray(label).astype(bool)


def inserted_part(methane_map, label):
    """The part that marss2l inserts (option smooth_ch4 of its function simulate_plume)."""
    distance_to_edge = distance_transform_edt(label)
    weight = np.clip(distance_to_edge / max(distance_to_edge[label].mean(), 1e-6), 0, 1)
    return np.clip(methane_map * weight, 0, LARGEST_COLUMN_PPB)


def measure_map(sample_row, outline, image_row):
    with rasterio.open(fetch_archive_file(sample_row.methane_map_path)) as file:
        methane_map = np.nan_to_num(file.read(1).astype(float))
    label = plume_label(outline, image_row)
    inserted = inserted_part(methane_map, label)
    return {
        "archive_plume_id": sample_row.archive_plume_id,
        "archive_site_id": sample_row.archive_site_id,
        "rate_kg_h": sample_row.rate_kg_h,
        "plume_pixels": int(label.sum()),
        "outside_grid_whole_map": share_outside_bilinear_grid(methane_map),
        "outside_grid_inserted_part": share_outside_bilinear_grid(inserted),
    }


def main():
    sample = pd.read_csv(TABLES / "sample_300_methane_maps.csv")
    index = load_image_index().set_index("id_loc_image")
    plumes = pd.read_csv(fetch_archive_file("validated_images_plumes.csv"), low_memory=False)
    outlines = plumes.set_index("id_plume").geometry
    rows = [
        measure_map(row, outlines[row.archive_plume_id], index.loc[row.archive_image_id])
        for row in sample.itertuples()
    ]
    table = pd.DataFrame(rows).round(5)
    table.to_csv(TABLES / "methane_maps_outside_grid.csv", index=False)
    shares = table[["outside_grid_whole_map", "outside_grid_inserted_part"]]
    print((100 * shares).describe(percentiles=[0.05, 0.5, 0.95]).round(1).to_string())


if __name__ == "__main__":
    main()
