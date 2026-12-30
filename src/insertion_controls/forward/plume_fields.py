"""The simulated plume fields of the injection experiment (Table S3).

Written by experiments/01_injection_pathways/build_plume_fields.py. Every field is a column of
methane in mol/m2 at a rate of 1 kg/h, on 5 m cells, with the wind towards increasing columns.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from insertion_controls.paths import IMAGE_LISTS, work

FIELD_TABLE = IMAGE_LISTS / "plume_fields.csv"
FIELD_ARRAYS = work("01_injection_pathways") / "plume_fields.npz"


@lru_cache(None)
def load_field_table():
    """One row per field: source, wind regime, transport speed, position of the emitting point."""
    return pd.read_csv(FIELD_TABLE).set_index("field")


@lru_cache(None)
def _open_field_arrays():
    return np.load(FIELD_ARRAYS)


def load_field(field):
    """Column of one field, by its number in the table."""
    return _open_field_arrays()[str(field)].astype(float)
