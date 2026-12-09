"""
The empirical template at a point of the dereddened colour-magnitude diagram: mean XP spectrum and covariance.

    from xpob.templates import template_at
    t = template_at(-0.25, -1.0, grid="xpob3_templates.h5")   # (BP-RP)_0, M_G,0 -> dict
    t["flux"], t["cov"], t["wavelength"]          # (60,), (60, 60), (60,) nm

Grid: any grid file (grid=PATH), such as xpob3_templates.h5 of the Zenodo deposit (the Paper I templates; needs
numpy, scipy and astropy only, no torch and no repository data); or, inside the repository, the release's
calibrated MS grid (RELEASES[release]["ms_grid_cal"]; r34: 2,021 templates) or with hot=True its hot grid (the same
templates plus 124 of IACOB O and B stars with spectroscopic labels; r34: 2,145 = xpob3_templates.h5).
xpob3_templates.h5 is the r34 hot grid row for row: use its empirical rows (iacob == False) for the fit's own grid. Each template is the mean dereddened XP spectrum of the single main-sequence members of one
cell of the dereddened CMD, scaled to 10 pc (flux in 1e-18 W m^-2 nm^-1 at the 60 XP pixels, 392-982 nm).

Covariance: the template's own uncertainty as the fitter uses it, cov = kappa_0 diag(f) F diag(f), with F the
grid's fractional covariance (intrinsic shape scatter of the members plus the uncertainty of their mean), already
scaled per colour band by the calibrated kappa (column kappa; kappa_0 = FitConfig.tcov_scale = 0.02). To compare
the template with an observed spectrum, add the spectrum's own XP covariance (both at 10 pc, dereddened).

Methods:
  "cell"    (default) the template whose CMD cell contains the point; outside every cell, the one whose cell
            edge is nearest, in units of each cell's half-widths (cell_distance > 1 then). This is a template the fitter can choose.
  "linear"  linear interpolation of ln flux and of F between the templates around the point (Delaunay
            triangulation of the labels); outside their convex hull, "cell". Smooth, but not a template the fit
            uses: interpolation across sparse cells averages different stars.
The result also gives the chosen template's index, labels, cell, member count and kappa ("cell"), or the three
templates and weights ("linear").
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

KAPPA0 = 0.02                       # FitConfig.tcov_scale: the scale the calibrated F is relative to


@lru_cache(maxsize=4)
def _grid(path):
    from astropy.table import Table
    from . import io as xio
    flux, params, F = xio.load_ms_grid(path)
    if F is None:
        raise ValueError(f"{path} has no template covariance (scatter_frac / mean_cov_frac)")
    t = Table.read(path)
    g = {"flux": flux, "F": F, "bp_rp": params["bp_rp"], "mg": params["mg"], "count": params["count"],
         "c0": np.asarray(t["bp_rp_bin"], float), "m0": np.asarray(t["mg_bin"], float),
         "hw_c": 0.5 * np.asarray(t["bp_rp_width"], float), "hw_m": 0.5 * np.asarray(t["mg_width"], float),
         "kappa": np.asarray(t["kappa"], float) if "kappa" in t.colnames else np.full(len(flux), KAPPA0),
         "path": str(path)}
    return g


def grid_path(release="r34", hot=False):
    """The calibrated MS grid (or, hot=True, the hot grid) of a release."""
    from . import io as xio
    key = "hot_grid" if hot else "ms_grid_cal"
    p = xio.product(key, release)
    if p is None:
        raise ValueError(f"release {release} has no {key}")
    return p


def _cov(f, F):
    return KAPPA0 * f[:, None] * F * f[None, :]


def _cell(g, c, m):
    d = np.maximum(np.abs(c - g["c0"]) / g["hw_c"], np.abs(m - g["m0"]) / g["hw_m"])   # <= 1: inside the cell
    inside = d <= 1 + 1e-12
    if inside.any():                    # cells do not overlap after merging; ties: the nearer label
        cand = np.nonzero(inside)[0]
        j = cand[np.argmin(np.hypot((c - g["bp_rp"][cand]) / g["hw_c"][cand], (m - g["mg"][cand]) / g["hw_m"][cand]))]
    else:                               # nearest cell edge-to-point, in units of each cell's half-widths
        e = np.hypot(np.clip(np.abs(c - g["c0"]) / g["hw_c"] - 1, 0, None),
                     np.clip(np.abs(m - g["m0"]) / g["hw_m"] - 1, 0, None))
        j = int(np.argmin(e))
    return int(j), float(d[j])


@lru_cache(maxsize=4)
def _tri(path):
    from scipy.spatial import Delaunay
    g = _grid(path)
    return Delaunay(np.c_[g["bp_rp"], g["mg"]])


def template_at(bp_rp0, mg0, release="r34", hot=False, grid=None, method="cell"):
    """Mean template flux (60,) and covariance (60, 60) at (BP-RP)_0 = bp_rp0, M_G,0 = mg0 (module docstring)."""
    from . import io as xio
    path = str(Path(grid) if grid is not None else grid_path(release, hot))
    g = _grid(path)
    c, m = float(bp_rp0), float(mg0)
    out = {"wavelength": xio.SAMPLING.astype(float), "grid": path, "method": method}
    if method == "linear":
        tri = _tri(path)
        s = int(tri.find_simplex([[c, m]])[0])
        if s >= 0:
            v = tri.simplices[s]
            b = tri.transform[s, :2] @ (np.array([c, m]) - tri.transform[s, 2])
            w = np.r_[b, 1 - b.sum()]
            f = np.exp(w @ np.log(np.clip(g["flux"][v], 1e-30, None)))
            F = np.tensordot(w, g["F"][v], axes=1)
            out.update(flux=f, cov=_cov(f, F), index=v, weights=w, inside=True)
            return out
        method = "cell"                                   # outside the hull of the labels
        out["method"] = "cell (outside the label hull)"
    if method != "cell":
        raise ValueError(f"method {method!r}: 'cell' or 'linear'")
    j, d = _cell(g, c, m)
    f = g["flux"][j]
    out.update(flux=f.copy(), cov=_cov(f, g["F"][j]), index=j, bp_rp=g["bp_rp"][j], mg=g["mg"][j],
               cell=(g["c0"][j], g["m0"][j], 2 * g["hw_c"][j], 2 * g["hw_m"][j]), count=int(g["count"][j]),
               kappa=g["kappa"][j], cell_distance=d, inside=d <= 1 + 1e-12)
    return out
