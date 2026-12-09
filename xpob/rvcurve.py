"""
Per-star extinction-curve shape (R_V) direction, for the R_V diagnostic column (step 15b; from the research
code's R_V test, xp-ob analysis/catalog/rv_test/xpob/rvcurve.py, 2026-11-30). Only the G23 family is shipped
(rv_data/g23_ab.txt).

    A(lam; R_V) = A0(lam) + (R_V - 3.1) B(lam)          per unit E

A0 is the release's empirical curve (unchanged). B is the R_V derivative of a published R_V-dependent family
(default Gordon+23, tabulated in rv_data/g23_ab.txt as A/A_V = a + b (1/R_V - 1/3.1)) at FIXED E(B-V):

    A(lam) = E(B-V) [b + R_V (a - b/3.1)]      =>      dA/dR_V |_E(B-V) = E(B-V) (a - b/3.1)

which is exactly linear in R_V. In our units E(B-V) = s E with s = A0(540 nm) / 3.1 (Paper I: A_V = 2.779 E), so

    D(lam) = s (a - b/3.1)        [mag per unit E per unit R_V]

The fitter already has dE (scale of A0) and u (grey), so D is decomposed by unweighted least squares on the XP
pixels,  D = alpha A0 + beta + B_perp,  B_perp orthogonal to A0 and to a constant. "orth" (default) keeps B_perp
only: the nuisance rho = E (R_V - 3.1) then changes the curve SHAPE only, and the map E is read as the
A0-projection of the star's reddening. "grey" keeps B_perp + beta (the grey extinction that the family ties to
the shape change at fixed reddening projection); "full" keeps D itself (fixed E(B-V)).
Returned as an optical depth (x ln10/2.5), like xpob.io.load_extinction_curve.
"""
from pathlib import Path

import numpy as np

from .io import EXT_TAU_PER_MAG, SAMPLING

RV0 = 3.1
RV_DATA = Path(__file__).resolve().parent / "rv_data"
MODES = ("orth", "grey", "full")


def rv_direction(curve_path, law="g23", mode="orth", sampling=SAMPLING, weights=None):
    """(B (L,) optical depth per unit rho, info dict). curve_path: the release's extinction curve file (mag),
    or a (wavelength nm, A mag per E) pair of arrays."""
    if mode not in MODES:
        raise ValueError(f"rv mode {mode!r}: one of {MODES}")
    if isinstance(curve_path, tuple):
        lam0, A0m = (np.asarray(x, float) for x in curve_path)
    else:
        lam0, A0m = np.loadtxt(curve_path, skiprows=1).T
    A0 = np.interp(sampling, lam0, A0m)                      # mag per E (as xio.load_extinction_curve: linear)
    lam, a, b = np.loadtxt(RV_DATA / f"{law}_ab.txt").T
    a, b = np.interp(sampling, lam, a), np.interp(sampling, lam, b)
    s = float(np.interp(540.0, lam0, A0m)) / RV0             # E(B-V) per unit E
    D = s * (a - b / RV0)                                    # mag per E per R_V at fixed E(B-V)
    w = np.ones_like(D) if weights is None else np.asarray(weights, float)
    X = np.stack([A0, np.ones_like(A0)], 1)
    coef = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ D)
    Bp = D - X @ coef
    B = {"orth": Bp, "grey": Bp + coef[1], "full": D}[mode]
    # how well s x G23(3.1) reproduces A0 (the family is only used for its derivative)
    k31 = s * RV0 * a
    info = {"law": law, "mode": mode, "s_EBV_per_E": s, "alpha": float(coef[0]), "beta_mag": float(coef[1]),
            "rms_D_mag": float(np.sqrt(np.mean(D ** 2))), "rms_Bperp_mag": float(np.sqrt(np.mean(Bp ** 2))),
            "max_abs_Bperp_mag": float(np.abs(Bp).max()),
            "rms_A0_minus_G23_mag": float(np.sqrt(np.mean((A0 - k31) ** 2))),
            "D_mag": D, "Bperp_mag": Bp, "A0_mag": A0, "a": a, "b": b}
    return B * EXT_TAU_PER_MAG, info
