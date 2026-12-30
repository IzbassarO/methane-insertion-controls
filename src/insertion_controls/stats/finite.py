"""Stop at numbers that are not finite, and helper processes and threads that do the same.

Some matrix products of numpy on macOS returned stray NaN during this study, and a NaN compares as
False with every threshold, so it would silently count as "no alert". The programs of the registered
experiments therefore check their inputs and outputs.
"""

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd


class NotFinite(RuntimeError):
    """A number is NaN or infinite, or an entry of a table is missing."""


def finite(values, what):
    """Return `values` unchanged if every number in it is finite.

    `what` names the values in the error message.
    """
    if isinstance(values, pd.DataFrame):
        for position, column in enumerate(values.columns):
            finite(values.iloc[:, position], f"{what}, column {column}")
    elif isinstance(values, dict):
        for key, value in values.items():
            finite(value, f"{what}, {key}")
    elif isinstance(values, (list, tuple)):
        for position, value in enumerate(values):
            finite(value, f"{what}, entry {position}")
    else:
        _check_array(values, what)
    return values


def _check_array(values, what):
    if hasattr(values, "detach"):  # a tensor of torch, possibly on the graphics processor
        values = values.detach().cpu()
    array = np.asarray(values)
    wrong = ~np.isfinite(array) if array.dtype.kind in "fc" else pd.isna(array)
    if np.any(wrong):
        raise NotFinite(
            f"{what}: {int(np.sum(wrong))} of {array.size} values are missing or not finite"
        )


def _raise_at_invalid_operations():
    np.seterr(invalid="raise")


def worker_pool(processes):
    """Helper processes in which 0/0 and similar operations raise an error."""
    return get_context("spawn").Pool(processes, initializer=_raise_at_invalid_operations)


def limit_threads(threads):
    """Pool of at most `threads` threads in which 0/0 and similar operations raise an error."""
    return ThreadPoolExecutor(threads, initializer=_raise_at_invalid_operations)
