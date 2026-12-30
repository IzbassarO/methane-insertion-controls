"""Mass check: how much of the injected methane can be read back from B12 after each pathway?

Every plume field is inserted into a bright uniform scene at 1.5 and 5 t/h. The added column is then
retrieved from the loss of B12 with the same absorption curve and compared with what was injected.
Reads   data/image_lists/plume_fields.csv, work/01_injection_pathways/plume_fields.npz
Writes  data/results/01_injection_pathways/recovered_mass.csv
Gives   Table S4
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from insertion_controls.forward.instrument import (
    CELLS_PER_10M,
    FINE_CELL_M,
    FINE_SIZE,
    IMAGE_SIZE,
    MARGIN,
    SWIR_BANDS,
    absorption,
    insert_plume,
    place_field,
)
from insertion_controls.forward.plume_fields import load_field, load_field_table
from insertion_controls.names import (
    AVERAGING_20M,
    INJECTION_10M,
    RESPONSE_10M,
    SENSOR_CONSISTENT,
)
from insertion_controls.paths import results

UNIFORM_VALUE = 30000  # digital numbers; so bright that rounding to integers hardly matters
SCENE = SimpleNamespace(satellite="S2A", sun_zenith_deg=45.0, view_zenith_deg=5.0)
RATES_KG_H = (1500, 5000)
PATHWAYS = (INJECTION_10M, AVERAGING_20M, SENSOR_CONSISTENT, RESPONSE_10M)  # order of the table

WIND_ANGLE_DEG = 23  # any direction that is not aligned with the pixels
SOURCE_M = (1003.0, 707.0)  # row, column

PIXEL_AREA_M2 = 100


def place_in_scene(field):
    """Column at 1 kg/h of one field, turned to the chosen wind direction."""
    angle = -np.radians(field.rotation_deg) + np.radians(WIND_ANGLE_DEG)
    return place_field(load_field(field.Index), field.cell_m, (field.source_row, field.source_col),
                       (np.cos(angle), np.sin(angle)), SOURCE_M)


def injected_mol(column):
    """Methane inside the image, without the margin of the fine grid."""
    inside = slice(CELLS_PER_10M * MARGIN, FINE_SIZE - CELLS_PER_10M * MARGIN)
    return column[inside, inside].sum() * FINE_CELL_M ** 2


def main():
    uniform = np.full((6, IMAGE_SIZE, IMAGE_SIZE), UNIFORM_VALUE, np.uint16)
    columns = np.linspace(0, 40, 200_000)  # mol/m2
    absorbed = absorption(
        columns, SCENE.satellite, "B12", SCENE.sun_zenith_deg, SCENE.view_zenith_deg)

    rows = []
    for field in load_field_table().itertuples():
        column = place_in_scene(field)
        injected = injected_mol(column)
        for rate in RATES_KG_H:
            for pathway in PATHWAYS:
                image = insert_plume(uniform, column * rate, SCENE, pathway)
                reduction = 1 - image[SWIR_BANDS["B12"]].astype(float) / UNIFORM_VALUE
                recovered = np.interp(reduction, absorbed, columns).sum() * PIXEL_AREA_M2
                rows.append({
                    "plume_source": field.plume_source,
                    "wind_regime": field.wind_regime,
                    "field": field.Index,
                    "rate_kg_h": rate,
                    "pathway": pathway,
                    "recovered_mass_share": recovered / (injected * rate),
                    "peak_reduction_b12": reduction.max(),
                    "pixels_above_1_percent": int((reduction > 0.01).sum()),
                    "pixels_above_2_percent": int((reduction > 0.02).sum()),
                    "pixels_above_half_percent": int((reduction > 0.005).sum()),
                })
    pd.DataFrame(rows).round(5).to_csv(
        results("01_injection_pathways") / "recovered_mass.csv", index=False)


if __name__ == "__main__":
    main()
