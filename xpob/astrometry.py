"""
Gaia (E)DR3 parallax corrections of Maíz Apellániz (2022, A&A 657, A130;
arXiv:2110.01475), ported line by line from the IDL in its Appendix A:

  zero_point()      Table A.2 (ZPEDR3): parallax zero point in µas. The new
                    zero point is the Lindegren+21 one plus a correction, in
                    the same functional form (G, nu_eff, ecliptic latitude);
                    lindegren=True gives the original Lindegren coefficients.
                    Six-parameter solutions always use Lindegren's.
  external_error()  Table A.1 (SPICOR): external parallax uncertainty in mas,
                    sigma_ext = sqrt((k sigma_int)^2 + sigma_s^2),
                    sigma_s = 10.3 µas (Maíz Apellániz+21), k(G) from a cubic
                    spline, inflated for RUWE > 1.4 and by 1.25 for
                    six-parameter solutions.

Corrected parallax: parallax_raw - zero_point()/1000 (mas).
"""

import numpy as np
from scipy.interpolate import CubicSpline

# ---- Table A.2 coefficients --------------------------------------------------
G5_NEW = [6.0, 7.4, 9.2, 10.8, 11.2, 11.8, 12.2, 12.9, 13.1, 15.9, 16.1, 17.5, 18.0, 19.0, 20.0, 21.0]
Q5_NEW = {
    "q00": [-54.33, -8.17, -27.11, -20.03, -33.38, -36.95, -16.99, -26.49, -37.51, -32.82, -33.18, -25.02, -22.88, -18.40, -12.65, -18.22],
    "q01": [-11.97, -10.06, -7.60, -2.78, -12.21, -11.55, -3.67, -10.63, +3.33, +5.15, -1.31, +5.83, 0.40, +5.98, -4.57, -15.24],
    "q02": [+25.39, +24.12, +22.48, +10.48, +5.51, -1.65, +15.81, +21.77, +20.41, +6.50, +5.48, +6.57, -5.10, -6.46, -7.46, -18.54],
    "q10": [-31.1, -13.4, +9.3, +11.6, -132.3, -158.7, -109.9, -76.0, -2.9, -9.10, -56.8, -39.2, -46.5, 0, 0, 0],
    "q11": [+19.1, +23.7, +29.6, +34.8, -10.2, +13.2, +63.2, +43.2, +29.6, +12.2, -38.1, -29.1, -35.4, +5.5, +97.9, +128.2],
    "q20": [-2529., -2529., -2529., -2529., -2529., -2529., -3625., -4353., -1675., -1341., -1705., -1284., -896., 0, 0, 0],
    "q30": [0, 0, 0, 0, 0, 0, 0, 0, +32.1, +168.0, +112.1, +196.3, +126.5, 0, 0, 0],
    "q40": [-358.1, -358.1, -358.1, -78.6, +203.1, -155.3, -144.2, +23.6, +99.5, +129.3, +153.1, +218.0, +190.2, +276.6, 0, 0],
}
G5_LIN = [6.0, 10.8, 11.2, 11.8, 12.2, 12.9, 13.1, 15.9, 16.1, 17.5, 19.0, 20.0, 21.0]
Q5_LIN = {
    "q00": [-26.98, -27.23, -30.33, -33.54, -13.65, -19.53, -37.99, -38.33, -31.05, -29.18, -18.40, -12.65, -18.22],
    "q01": [-9.62, -3.07, -9.23, -10.08, -0.07, -1.64, +2.63, +5.61, +2.83, -0.09, +5.98, -4.57, -15.24],
    "q02": [+27.40, +23.04, +9.08, +13.28, +9.35, +15.86, +16.14, +15.42, +8.59, +2.41, -6.46, -7.46, -18.54],
    "q10": [-25.1, +35.3, -88.4, -126.7, -111.4, -66.8, -5.7, 0, 0, 0, 0, 0, 0],
    "q11": [-0.0, +15.7, -11.8, +11.6, +40.6, +20.6, +14.0, +18.7, +15.5, +24.5, +5.5, +97.9, +128.2],
    "q20": [-1257., -1257., -1257., -1257., -1257., -1257., -1257., -1189., -1404., -1165., 0, 0, 0],
    "q30": [0, 0, 0, 0, 0, 0, +107.9, +243.8, +105.5, +189.7, 0, 0, 0],
    "q40": [0, 0, 0, 0, 0, 0, +104.3, +155.2, +170.7, +325.0, +276.6, 0, 0],
}
G6 = [6.0, 10.8, 11.2, 11.8, 12.2, 12.9, 13.1, 15.9, 16.1, 17.5, 19.0, 20.0, 21.0]
Q6 = {
    "q00": [-27.85, -28.91, -26.72, -29.04, -12.39, -18.99, -38.29, -36.83, -28.37, -24.68, -15.32, -13.73, -29.53],
    "q01": [-7.78, -3.57, -8.74, -9.69, -2.16, -1.93, +2.59, +4.20, +1.99, -1.37, +4.01, -10.92, -20.34],
    "q02": [+27.47, +22.92, +9.36, +13.63, +10.23, +15.90, +16.20, +15.76, +9.28, +3.52, -6.03, -8.30, -18.74],
    "q10": [-32.1, +7.7, -30.3, -49.4, -92.6, -57.2, -10.5, +22.3, +50.4, +86.8, +29.2, -74.4, -39.5],
    "q11": [+14.4, +12.6, +5.6, +36.3, +19.8, -8.0, +1.4, +11.1, +17.2, +19.8, +14.1, +196.4, +326.8],
    "q12": [+9.5, +1.6, +17.2, +17.7, +27.6, +19.9, +0.4, +10.0, +13.7, +21.3, +0.4, -42.0, -262.3],
    "q20": [-67., -572., -1104., -1129., -365., -554., -960., -1367., -1351., -1380., -563., +536., +1598.],
}

# ---- Table A.1 coefficients --------------------------------------------------
G_K = [6.50, 7.50, 8.50, 9.50, 10.25, 10.75, 11.25, 11.75, 12.25, 12.75,
       13.25, 13.75, 14.25, 14.75, 15.25, 15.75, 16.25, 16.75, 17.25, 17.75]
K_REF = [2.62, 2.38, 2.06, 1.66, 1.22, 1.41, 1.76, 1.76, 1.90, 1.92,
         1.61, 1.50, 1.39, 1.35, 1.24, 1.20, 1.19, 1.18, 1.18, 1.14]
G_KE = [6.00, 12.50, 13.50, 14.50, 15.50, 16.50, 17.50]
KE_REF = [0.50, 0.50, 1.01, 1.28, 1.38, 1.44, 1.32]
SIGMA_S = 0.0103                                   # mas


def zero_point(gmag, nueff, ecl_lat, npar, lindegren=False):
    """Parallax zero point in µas (subtract from the catalogue parallax).
    nueff: nu_eff_used_in_astrometry for 5-parameter solutions, pseudocolour
    for 6-parameter ones (µm^-1); ecl_lat in degrees; npar 5 or 6 (else 0)."""
    g = np.asarray(gmag, float)
    nu = np.asarray(nueff, float)
    npar = np.asarray(npar)
    g5, q5 = (G5_LIN, Q5_LIN) if lindegren else (G5_NEW, Q5_NEW)
    gc = np.clip(np.where(np.isfinite(g), g, 21.0), min(g5), max(g5))   # non-valid G -> faint

    c0 = np.ones_like(nu)
    c1 = (-0.24 * (nu <= 1.24) + (nu - 1.48) * ((nu > 1.24) & (nu <= 1.72))
          + 0.24 * (nu > 1.72))
    c2 = 0.24 ** 3 * (nu <= 1.24) + (1.48 - nu) ** 3 * ((nu > 1.24) & (nu <= 1.48))
    c3 = (nu - 1.24) * (nu <= 1.24)
    c4 = (nu - 1.72) * (nu > 1.72)
    b0 = np.ones_like(nu)
    s = np.sin(np.deg2rad(np.asarray(ecl_lat, float)))
    b1, b2 = s, s * s - 1.0 / 3

    def q(table, grid, key):
        return np.interp(gc, grid, table[key])

    z5 = (q(q5, g5, "q00") * c0 * b0 + q(q5, g5, "q01") * c0 * b1 + q(q5, g5, "q02") * c0 * b2
          + q(q5, g5, "q10") * c1 * b0 + q(q5, g5, "q11") * c1 * b1 + q(q5, g5, "q20") * c2 * b0
          + q(q5, g5, "q30") * c3 * b0 + q(q5, g5, "q40") * c4 * b0)
    z6 = (q(Q6, G6, "q00") * c0 * b0 + q(Q6, G6, "q01") * c0 * b1 + q(Q6, G6, "q02") * c0 * b2
          + q(Q6, G6, "q10") * c1 * b0 + q(Q6, G6, "q11") * c1 * b1 + q(Q6, G6, "q12") * c1 * b2
          + q(Q6, G6, "q20") * c2 * b0)
    z = np.where(npar == 5, z5, 0.0) + np.where(npar == 6, z6, 0.0)
    return np.where(np.isfinite(z), z, 0.0)


def external_error(sigma_int, gmag, ruwe, npar):
    """External parallax uncertainty (mas) from the catalogue one (mas)."""
    g = np.clip(np.asarray(gmag, float), 6.0, 18.0)
    # IDL INTERPOL(/SPLINE) is a natural cubic spline through the points.
    k = CubicSpline(G_K, K_REF, bc_type="natural")(g)
    ke = np.maximum(CubicSpline(G_KE, KE_REF, bc_type="natural")(g), 0.5)
    k = k * (1 + ke * (np.asarray(ruwe, float) > 1.4))
    k = k * (1 + 0.25 * (np.asarray(npar) == 6))
    return np.sqrt((np.asarray(sigma_int, float) * k) ** 2 + SIGMA_S ** 2)


def selection_error(sigma_ext, gmag, ruwe):
    """
    External parallax error without MA22's RUWE > 1.4 inflation (1 + ke), for
    the parallax S/N cut of step 7b and of the fit's pre-filter only (Quintana+25/26
    apply MA21/22 but not the RUWE factor). The 6-parameter x1.25 factor is kept.
    The fit's distance prior keeps the full MA22 error.
    """
    g = np.clip(np.asarray(gmag, float), 6.0, 18.0)
    ke = np.maximum(CubicSpline(G_KE, KE_REF, bc_type="natural")(g), 0.5)
    s = np.asarray(sigma_ext, float)
    undo = np.sqrt(np.maximum(s ** 2 - SIGMA_S ** 2, 0.0)) / (1 + ke)
    return np.where(np.asarray(ruwe, float) > 1.4, np.sqrt(undo ** 2 + SIGMA_S ** 2), s)


def npar_from_solved(astrometric_params_solved):
    """Gaia astrometric_params_solved: 31 -> 5 parameters, 95 -> 6, 3 -> 2."""
    a = np.asarray(astrometric_params_solved)
    return np.select([a == 31, a == 95, a == 3], [5, 6, 2], 0)


def add_parallax_columns(t):
    """Add parallax_raw, parallax_l21 (official Lindegren+21 package),
    parallax_ma22 and parallax_error_ext (this module) to a Gaia table, in
    mas; `parallax` is set to parallax_l21 (fitter <= 0.2 convention)."""
    from zero_point import zpt
    zpt.load_tables()
    npar = npar_from_solved(np.asarray(t["astrometric_params_solved"]))
    g = np.asarray(t["phot_g_mean_mag"], float)
    nu = np.where(npar == 6, np.asarray(t["pseudocolour"], float),
                  np.asarray(t["nu_eff_used_in_astrometry"], float))
    raw = np.asarray(t["parallax"], float)
    ok = np.isin(npar, (5, 6))
    z_l21 = np.zeros(len(t))
    z_l21[ok] = zpt.get_zpt(*[np.asarray(t[k])[ok] for k in (
        "phot_g_mean_mag", "nu_eff_used_in_astrometry", "pseudocolour",
        "ecl_lat", "astrometric_params_solved")], _warnings=False)
    t["parallax_raw"] = raw
    t["parallax_l21"] = raw - z_l21
    t["parallax_ma22"] = raw - zero_point(g, nu, np.asarray(t["ecl_lat"], float), npar) / 1000.0
    t["parallax_error_ext"] = external_error(np.asarray(t["parallax_error"], float), g,
                                             np.asarray(t["ruwe"], float), npar)
    t["parallax"] = t["parallax_l21"]
