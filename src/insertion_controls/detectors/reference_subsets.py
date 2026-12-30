"""Choices of reference images: every set of five out of ten, and every subset of five.

The ten references are numbered from the nearest date.
"""
from itertools import combinations

import numpy as np

# 252 rows. In this order the complement of row i is row 251 - i.
SETS_OF_FIVE = np.array(list(combinations(range(10), 5)))
SUBSETS_OF_FIVE_REFERENCES = [
    subset for size in range(1, 6) for subset in combinations(range(5), size)
]
