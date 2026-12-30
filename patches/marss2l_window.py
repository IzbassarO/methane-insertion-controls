# SPDX-License-Identifier: LGPL-3.0-or-later
"""Correction of the training window in marss2l 0.2.14, applied while a program runs.

It does the same as marss2l_0.2.14_window_192.patch but leaves the installed package as it is.
README.md in this folder describes the error.
"""

from marss2l import loaders
from marss2l.sampling import sample_window


def sample_window_in_image(plume_window, window_size_training, window_size_data, add_jitter=True):
    """Call sample_window with one image size where the data loader passes (rows, columns)."""
    if isinstance(window_size_data, tuple):
        window_size_data = min(window_size_data)
    return sample_window(plume_window, window_size_training, window_size_data, add_jitter)


def apply():
    """Make the data loader of marss2l use the corrected call."""
    loaders.sample_window = sample_window_in_image
