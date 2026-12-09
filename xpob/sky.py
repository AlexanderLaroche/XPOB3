"""
Sky regions excluded from the sample.

Magellanic Clouds: fit stars toward the Clouds are mostly
Cloud members with spurious, crowding-affected parallaxes (only ~1/3 move with
the LMC, and ~1,600 excess stars even have parallax S/N > 10). Within the
radii below the fit-star density is 30-400 times that of a mirror field at the
same Galactic latitude (l -> 360 - l); just outside it is ~1.1-1.4 times. Of
the ~7,000 stars the cut removes, ~260 are expected to be Galactic (mirror-field
counts).
"""

import numpy as np

# name: (l, b) of the centre [deg], exclusion radius [deg]
MAGELLANIC = {"LMC": (280.47, -32.89, 8.0), "SMC": (302.80, -44.30, 3.0)}


def angsep(l1, b1, l2, b2):
    """Angular separation [deg] of (l1, b1) and (l2, b2), all in degrees."""
    l1, b1, l2, b2 = (np.radians(np.asarray(x, float)) for x in (l1, b1, l2, b2))
    s = np.sin(b1) * np.sin(b2) + np.cos(b1) * np.cos(b2) * np.cos(l1 - l2)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def magellanic(l, b):
    """True where (l, b) [deg] lies within the LMC or SMC exclusion radius."""
    out = np.zeros(np.shape(l), bool)
    for l0, b0, r in MAGELLANIC.values():
        out |= angsep(l, b, l0, b0) < r
    return out
