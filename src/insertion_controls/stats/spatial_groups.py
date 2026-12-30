"""Order of the spatial groups in the random draws.

A bootstrap draw belongs to the first, second, third ... group in sorted order. The public tables
name the groups by random codes such as "g7z5c8", but the draws of the article were made with the
groups numbered from 1 to 104, as in the registered list of images. With the codes, the limits of
intervals would change slightly, in the way they change with another random seed.
"""

import pandas as pd

from insertion_controls.paths import IMAGE_LISTS, REGISTERED


def registered_group_numbers(codes):
    """Series of group codes -> Series of the registered numbers of the same groups."""
    registered = pd.read_csv(REGISTERED / "task10/results/lists/grid.csv")
    number_of_site = registered.set_index("code").group
    sites = pd.read_csv(IMAGE_LISTS / "injection_sites.csv")
    code_of_site = sites.set_index("site").spatial_group
    number_of_code = dict(zip(code_of_site[number_of_site.index], number_of_site))
    numbers = codes.map(number_of_code)
    if numbers.isna().any():
        raise ValueError("a spatial group is not one of the 104 groups of the injection experiment")
    return numbers.astype(int)
