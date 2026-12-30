"""Holm correction, and stored results recomputed from stored scores."""
import numpy as np
import pandas as pd
import pytest

from insertion_controls.names import INJECTION_10M, SENSOR_CONSISTENT
from insertion_controls.paths import results
from insertion_controls.stats.holm import holm


def test_holm_example_calculated_by_hand():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_primary_difference_from_the_stored_scores():
    folder = results("01_injection_pathways")
    scores = pd.read_csv(folder / "scores.csv.gz")
    main = scores[(scores.experiment == "main") & (scores.rate_kg_h == 1500)]
    share = main.groupby("pathway").localized.mean()
    difference = share[INJECTION_10M] - share[SENSOR_CONSISTENT]

    primary = pd.read_csv(folder / "hypotheses.csv").set_index("hypothesis").loc["H1"]
    assert difference == pytest.approx(primary.estimate, abs=1e-5)
