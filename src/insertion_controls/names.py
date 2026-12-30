"""Names used in the tables and in the code, and the short codes of the registered programs.

The article speaks of four insertion pathways and of texture controls. The programs in registered/
and post_registration/ call them A10, C20psf, noise_off and so on. This module is the only place
where both sets of names meet.
"""

INJECTION_10M = "10 m injection"
RESPONSE_10M = "10 m response"
AVERAGING_20M = "20 m averaging"
SENSOR_CONSISTENT = "sensor-consistent"
PATHWAYS = (INJECTION_10M, RESPONSE_10M, AVERAGING_20M, SENSOR_CONSISTENT)

NOTHING_ADDED = "nothing added"
COMPATIBLE_TEXTURE = "compatible texture"
INCOMPATIBLE_TEXTURE = "incompatible texture"
SHIFTED_TEXTURE = "shifted texture"

PUBLISHED_NETWORK = "MARS-S2L"
MARS_S2L_WITHOUT_SIMULATION = "MARS-S2L, trained without simulated plumes"
CH4NET_WITH_SIMULATION = "CH4Net, trained with simulated plumes"
CH4NET_WITHOUT_SIMULATION = "CH4Net, trained without simulated plumes"

# Ways to insert plumes during training (registered codes N, D10, C20).
NO_INSERTION = "no insertion"
INSERTION_10M = "10 m insertion"
INSERTION_20M_GRID = "20 m-grid insertion"
TRAINING_VARIANTS = (NO_INSERTION, INSERTION_10M, INSERTION_20M_GRID)


def compatible_part_label(pathway):
    """The part of the inserted change that interpolation from 20 m pixels can produce."""
    return f"{pathway}, compatible part"


def incompatible_part_label(pathway):
    """The rest of the inserted change, put into a scene without methane."""
    return f"incompatible part of {pathway}"


REGISTERED_PATHWAYS = {
    "A10": INJECTION_10M,
    "A": INJECTION_10M,
    "D10psf": RESPONSE_10M,
    "D": RESPONSE_10M,
    "B20": AVERAGING_20M,
    "B": AVERAGING_20M,
    "C20psf": SENSOR_CONSISTENT,
    "C": SENSOR_CONSISTENT,
}

REGISTERED_IMAGES = REGISTERED_PATHWAYS | {
    "PA": compatible_part_label(INJECTION_10M),
    "PD": compatible_part_label(RESPONSE_10M),
    "offA": incompatible_part_label(INJECTION_10M),
    "incompatible part": incompatible_part_label(INJECTION_10M),
    "off-lattice of A alone": incompatible_part_label(INJECTION_10M),
    "off-lattice of D alone": incompatible_part_label(RESPONSE_10M),
    "random off-lattice alone": INCOMPATIBLE_TEXTURE,
    "C+offA": f"{SENSOR_CONSISTENT} + {incompatible_part_label(INJECTION_10M)}",
    "C + off-lattice of A": f"{SENSOR_CONSISTENT} + {incompatible_part_label(INJECTION_10M)}",
    "C + off-lattice of D": f"{SENSOR_CONSISTENT} + {incompatible_part_label(RESPONSE_10M)}",
    "C + random off-lattice (rms of A)": f"{SENSOR_CONSISTENT} + {INCOMPATIBLE_TEXTURE}",
    "C + random on-lattice (same rms)": f"{SENSOR_CONSISTENT} + {COMPATIBLE_TEXTURE}",
    "none": NOTHING_ADDED,
    "nothing": NOTHING_ADDED,
    "unchanged": NOTHING_ADDED,
    "no plume": NOTHING_ADDED,
    "no methane": NOTHING_ADDED,
    "noise_off": INCOMPATIBLE_TEXTURE,
    "noise off": INCOMPATIBLE_TEXTURE,
    "incompatible": INCOMPATIBLE_TEXTURE,
    "incompatible noise": INCOMPATIBLE_TEXTURE,
    "noise_on": COMPATIBLE_TEXTURE,
    "noise on": COMPATIBLE_TEXTURE,
    "compatible": COMPATIBLE_TEXTURE,
    "compatible noise": COMPATIBLE_TEXTURE,
    "compatible, amplified": f"{COMPATIBLE_TEXTURE}, amplified",
    "shifted": SHIFTED_TEXTURE,
    "shifted, amplified": f"{SHIFTED_TEXTURE}, amplified",
    "outside both": "texture outside both grids",
    "sensor-consistent, shifted nodes": "sensor-consistent, shifted 20 m grid",
    "incompatible noise, disk": f"{INCOMPATIBLE_TEXTURE} in a disk",
    "incompatible noise, B12 only": f"{INCOMPATIBLE_TEXTURE} in B12 only",
    "A on the lattice": compatible_part_label(INJECTION_10M),
    "training code: turned 35 deg, package smoothing": (
        "insertion routine of the detector, plume rotated"
    ),
    "training code: not turned, package smoothing": (
        "insertion routine of the detector, not rotated"
    ),
}

REGISTERED_DETECTORS = {
    "MARS": PUBLISHED_NETWORK,
    "MARS-S2L, no simulation": MARS_S2L_WITHOUT_SIMULATION,
    "CH4Net, simulation": CH4NET_WITH_SIMULATION,
    "CH4Net": CH4NET_WITHOUT_SIMULATION,
}

REGISTERED_TRAINING = {"N": NO_INSERTION, "D10": INSERTION_10M, "C20": INSERTION_20M_GRID}


def translate(code):
    """Name in the article for a registered code, also for "X - Y" and "X, peak of Y"."""
    known = REGISTERED_IMAGES | REGISTERED_DETECTORS | REGISTERED_TRAINING
    if code in known:
        return known[code]
    if code.startswith("compatible noise x"):
        return f"{COMPATIBLE_TEXTURE}, amplitude x{code[18:]}"
    if ", peak of " in code:
        image, source = code.split(", peak of ")
        return f"{translate(image)}, peak of {translate(source)}"
    if " - " in code:
        return " - ".join(translate(part) for part in code.split(" - "))
    if code.startswith("no plume, "):
        return translate(code.removeprefix("no plume, "))
    variant, _, seed = code.partition("_")
    if variant in REGISTERED_TRAINING and seed.isdigit():
        return f"{REGISTERED_TRAINING[variant]}, seed {seed}"
    return code
