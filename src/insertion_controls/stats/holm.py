"""Holm correction for several hypotheses (Section "Statistics and Registration" of the article)."""
import numpy as np


def holm(p_values):
    """Adjusted p values in the order of the input."""
    p_values = np.asarray(p_values, float)
    count = len(p_values)
    order = np.argsort(p_values)
    stepwise = (count - np.arange(count)) * p_values[order]
    adjusted = np.empty(count)
    adjusted[order] = np.minimum(np.maximum.accumulate(stepwise), 1)
    return adjusted
