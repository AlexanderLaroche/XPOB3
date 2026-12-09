"""
Gaia G, BP, RP band extinctions from E (Zhang, Green & Rix 2023 units), for
CMD placement only (the fit dereddens each XP pixel directly).

    A_X = -2.5 log10( int lam pb(lam) exp(-E A(lam)) dlam / int lam pb(lam) dlam )

with A(lam) the optical depth per unit E (curve file in mag x ln10/2.5; see
xpob.io.read_extinction_curve),

i.e. a flat F_lam source through the passband. passband.dat is a photon
response, so the weight is lam * pb. A flat F_lam
behaves like a ~5000 K star and underestimates A_G of reddened OB stars by
~0.5 mag at E = 1. With T_bb the source is a blackbody instead (weight
lam * pb * B_lam(T_bb)): step 7 uses T_bb = 20000 K for every star, within
0.07 mag (E = 1) and 0.11 mag (E = 2) in A_G of the MS-template SED for OB stars
((BP-RP)_0 -0.40 to -0.09), and up to 0.27 mag in A_G (0.16 in E(BP-RP)) too
large for A/F stars at E = 1 (cuts err toward inclusion). xpob.select (fitted E)
uses the MS-template SED at the star's solved colour.
"""

H_PLANCK, C_LIGHT, K_BOLTZ = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def blackbody_flam(lam_nm, T):
    """Planck B_lam(T) up to a constant, at lam_nm (nm)."""
    lm = np.asarray(lam_nm, float) * 1e-9
    return lm ** -5 / np.expm1(H_PLANCK * C_LIGHT / (lm * K_BOLTZ * T))

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PASSBANDS = ROOT / "calibration/gaia_passbands/passband.dat"   # Gaia EDR3 passbands (Riello+21, VizieR J/A+A/649/A3)
BANDS = ("G", "BP", "RP")


def read_passbands(path=PASSBANDS):
    """Gaia DR3 passbands (nm). 99.99 marks undefined transmission."""
    import pandas as pd
    df = pd.read_csv(path, sep=r"\s+", header=None,
                     names=["wavelength", "G", "e_G", "BP", "e_BP", "RP", "e_RP"])
    return {b: (df["wavelength"].values[df[b].values < 99], df[b].values[df[b].values < 99])
            for b in BANDS}


def band_extinction(lam, pb, A_lam, E, chunk=100_000, desc=None):
    """A_X for every E (exact integral), processed in chunks to bound memory.
    desc: show a tqdm progress bar with this label."""
    E = np.asarray(E, float)
    pb = pb / np.trapezoid(pb, lam)
    out = np.empty(len(E))
    starts = range(0, len(E), chunk)
    if desc is not None:
        from tqdm import tqdm
        starts = tqdm(starts, desc=desc, unit="chunk", mininterval=5)
    for s in starts:
        # int f pb (pb normalised), not 1 - int (1 - f) pb: the latter cancels
        # catastrophically at E >~ 10 (A_BP >~ 25 mag; error 0.04 mag at E = 15).
        f_ext = np.exp(-np.outer(E[s:s + chunk], A_lam))
        out[s:s + chunk] = -2.5 * np.log10(np.trapezoid(f_ext * pb, lam, axis=1))
    return out


# A_X(E) is smooth and monotonic, so the exact integral is evaluated on a grid
# of E and interpolated with a cubic spline (max error < 1e-8 mag; checked in
# tests/test_bands.py). 7.45M stars: seconds instead of ~20 min.
E_STEP = 0.002


def band_extinctions(E, curve_path, passband_path=PASSBANDS, exact=False, progress=False,
                     T_bb=None):
    """{'A_G', 'A_BP', 'A_RP'} for every E, with the extinction curve at curve_path.
    exact: integrate per star instead of interpolating the E grid;
    progress: tqdm bar over bands (and chunks when exact);
    T_bb: blackbody source of this temperature (K) instead of a flat F_lam."""
    from scipy.interpolate import CubicSpline, interp1d
    E = np.asarray(E, float)
    from .io import read_extinction_curve
    lam_c, A_c = read_extinction_curve(curve_path)     # optical depth per E
    A_of = interp1d(lam_c, A_c, kind="linear", fill_value="extrapolate")
    bands = read_passbands(passband_path).items()
    if progress and not exact:
        from tqdm import tqdm
        bands = tqdm(list(bands), desc="band extinction", unit="band")
    out = {}
    for b, (lam, pb) in bands:
        w = pb * lam * (blackbody_flam(lam, T_bb) if T_bb else 1.0)               # photon weight
        if exact:
            out[f"A_{b}"] = band_extinction(lam, w, A_of(lam), E, desc=f"A_{b}" if progress else None)
            continue
        hi = max(float(np.nanmax(E, initial=0.0)), 0.0) + 2 * E_STEP
        grid = np.arange(0.0, hi + E_STEP, E_STEP)
        A = CubicSpline(grid, band_extinction(lam, w, A_of(lam), grid))(E)
        out[f"A_{b}"] = np.where(np.isfinite(E), A, np.nan)
    return out


# --- SED-weighted band extinctions -------------------------------------------
# The flat-SED A_X above underestimates E(BP-RP) of OB stars by 0.09-0.24 mag
# at E = 1-2: a blue SED puts more of
# the band's photons where the extinction is larger. Here each star's A_X uses
# the intrinsic SED of its best single-MS template colour: Gaia passbands count
# photons, so the weight is F_lam * lam * S(lam).
SED_DC = 0.02          # template-colour bin width of the SED library (mag)
SED_EMAX = 10.0        # A_X(E) tables cover 0 <= E <= SED_EMAX
SED_ESTEP = 0.01


def sed_library(ms_grid_path, dc=SED_DC):
    """Intrinsic SEDs vs template (BP-RP)_0, from the MS template grid: the
    count-weighted mean of the normalised templates in each colour bin.
    Returns (colour centres (K,), F_lam on xpob.io.SAMPLING (K, 60))."""
    from astropy.table import Table
    t = Table.read(ms_grid_path)
    c = np.asarray(t["bp_rp"], float)
    f = np.asarray(t["mean_flux"], float)
    w = np.asarray(t["count"], float)
    f = f / np.mean(f, axis=1, keepdims=True)
    edges = np.arange(np.floor(c.min() / dc) * dc, c.max() + dc, dc)
    k = np.digitize(c, edges) - 1
    cen, sed = [], []
    for j in range(len(edges) - 1):
        m = k == j
        if m.any():
            cen.append(np.average(c[m], weights=w[m]))
            sed.append(np.average(f[m], axis=0, weights=w[m]))
    return np.array(cen), np.array(sed)


def _sed_on(lam, sed_sampling):
    """SED from the XP sampling (392-982 nm) onto passband wavelengths:
    linear inside; outside, log-linear extrapolation of the 3 edge pixels
    (BP below 392 nm and RP above 982 nm carry little weight)."""
    from .io import SAMPLING
    x, y = SAMPLING.astype(float), np.log(np.clip(sed_sampling, 1e-30, None))
    out = np.interp(lam, x, y)
    lo, hi = lam < x[0], lam > x[-1]
    a = np.polyfit(x[:3], y[:3], 1)
    b = np.polyfit(x[-3:], y[-3:], 1)
    out[lo] = np.polyval(a, lam[lo])
    out[hi] = np.polyval(b, lam[hi])
    return np.exp(out)


def sed_tables(curve_path, ms_grid_path, passband_path=PASSBANDS):
    """A_X(colour_k, E) tables: (colour centres (K,), E grid (NE,),
    {'A_G', 'A_BP', 'A_RP'}: (K, NE))."""
    from scipy.interpolate import interp1d
    from .io import read_extinction_curve
    lam_c, A_c = read_extinction_curve(curve_path)     # optical depth per E
    A_of = interp1d(lam_c, A_c, kind="linear", fill_value="extrapolate")
    cen, sed = sed_library(ms_grid_path)
    grid = np.arange(0.0, SED_EMAX + SED_ESTEP / 2, SED_ESTEP)
    tab = {}
    for b, (lam, pb) in read_passbands(passband_path).items():
        tab[f"A_{b}"] = np.array([band_extinction(lam, pb * _sed_on(lam, s) * lam, A_of(lam), grid)
                                  for s in sed])
    return cen, grid, tab


def _sed_lookup(E, colour0, cen, grid, tab):
    """A_X from sed_tables: the library SED nearest in colour (cen sorted), linear in
    E on the uniform E grid. NaN where E or colour0 is not finite or E is outside
    [0, grid[-1]]."""
    E = np.asarray(E, float)
    colour0 = np.asarray(colour0, float)
    good = np.isfinite(E) & np.isfinite(colour0) & (E >= 0) & (E <= grid[-1])
    k = np.searchsorted(0.5 * (cen[1:] + cen[:-1]), np.nan_to_num(colour0))   # nearest centre
    x = np.clip(np.nan_to_num(E), 0.0, grid[-1]) / (grid[1] - grid[0])
    i = np.clip(x.astype(np.int64), 0, len(grid) - 2)
    w = x - i
    return {key: np.where(good, T[k, i] * (1 - w) + T[k, i + 1] * w, np.nan) for key, T in tab.items()}


EXTRAP = 0.15        # mag of linear extrapolation beyond the SED library ends (_sed_lookup_interp)


SLOPE_MIN = 0.05     # least d/dc [c + (A_BP - A_RP)(E, c)] a library segment may have at any grid E (_monotone_range)


def _monotone_range(cen, grid, tab, slope_min=SLOPE_MIN):
    """Colour range for _sed_lookup_interp in which c + (A_BP - A_RP)(E, c) rises with c at every E of the grid.
    Default: the library extrapolated EXTRAP mag past both ends. Where end segments of the library are too steep
    (k = (A_BP - A_RP)/E falling faster than 1/E with colour; the hot IACOB library's three bluest bins fall by
    ~0.7 per mag), that side is clamped at the first centre inside them, with no extrapolation: past the clamp the
    lookup is constant in colour, so the solve's left side rises with slope 1 and bisection has a single root
    (without the clamp the outer root put hot-pass rows at (BP-RP)_0,fit ~ -0.8 above
    E ~ 1.5). Raises if a segment inside the library fails."""
    D = tab["A_BP"] - tab["A_RP"]
    ok = (1 + np.diff(D, axis=0) / np.diff(cen)[:, None]).min(axis=1) >= slope_min
    lo, hi = cen[0] - EXTRAP, cen[-1] + EXTRAP
    if ok.all():
        return lo, hi
    bad = np.nonzero(~ok)[0]
    blue, red = bad[bad < len(ok) // 2], bad[bad >= len(ok) // 2]
    if len(blue):
        lo = cen[blue.max() + 1]
    if len(red):
        hi = cen[red.min()]
    inner = (np.arange(len(ok)) > (blue.max() if len(blue) else -1)) & (np.arange(len(ok)) < (red.min() if len(red) else len(ok)))
    if not ok[inner].all():
        raise ValueError(f"SED library not monotonic inside its colour range (segments {np.nonzero(inner & ~ok)[0]})")
    return lo, hi


def _sed_lookup_interp(E, colour0, cen, grid, tab, crange=None):
    """As _sed_lookup, but LINEAR in colour between the library's colour centres (extrapolated EXTRAP mag past its ends) instead of
    the nearest bin. The nearest-bin step (~0.005 E per bin in E(BP-RP)) imprints the template-label lattice on
    (BP-RP)_0,fit at high E (CMD stripes). crange: colour clip (default the EXTRAP range; band_extinctions_sed_solve
    passes _monotone_range)."""
    E = np.asarray(E, float)
    colour0 = np.asarray(colour0, float)
    good = np.isfinite(E) & np.isfinite(colour0) & (E >= 0) & (E <= grid[-1])
    # beyond the library's colour range: linear extrapolation of the end segment (up to EXTRAP mag), not a clamp;
    # a clamp kinks the colour mapping at the library edge and piles stars up there when solving (solve)
    clo, chi = (cen[0] - EXTRAP, cen[-1] + EXTRAP) if crange is None else crange
    cc = np.clip(np.nan_to_num(colour0, nan=cen[0]), clo, chi)
    k = np.clip(np.searchsorted(cen, cc), 1, len(cen) - 1)
    t = (cc - cen[k - 1]) / (cen[k] - cen[k - 1])
    x = np.clip(np.nan_to_num(E), 0.0, grid[-1]) / (grid[1] - grid[0])
    i = np.clip(x.astype(np.int64), 0, len(grid) - 2)
    w = x - i
    out = {}
    for key, T in tab.items():
        lo = T[k - 1, i] * (1 - w) + T[k - 1, i + 1] * w
        hi = T[k, i] * (1 - w) + T[k, i + 1] * w
        out[key] = np.where(good, lo * (1 - t) + hi * t, np.nan)
    return out


def band_extinctions_sed_solve(E, bp_rp, curve_path, ms_grid_path, passband_path=PASSBANDS,
                               n_iter=40, progress=False):
    """SED-weighted {'A_G', 'A_BP', 'A_RP'} at the intrinsic colour c solved from the OBSERVED colour:
    c + (A_BP - A_RP)(E, c) = bp_rp, with the library interpolated linearly in colour (_sed_lookup_interp), by
    bisection (the left side increases with c while 1 + E dk/dc > 0; dk/dc ~ -0.26 per mag, so up to E ~ 3.8).
    Continuous in bp_rp and E: no template label enters, so the label lattice cannot stripe (BP-RP)_0,fit.
    Library ends too steep for a single root (the hot IACOB library's blue end) are clamped (_monotone_range); for a
    library that rises everywhere (the base grid) the result is unchanged."""
    E, y = np.asarray(E, float), np.asarray(bp_rp, float)
    cen, grid, tab = sed_tables(curve_path, ms_grid_path, passband_path)
    cr = _monotone_range(cen, grid, tab)
    lo = np.full(E.shape, cen[0] - 1.0)
    hi = np.full(E.shape, cen[-1] + 1.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        A = _sed_lookup_interp(E, mid, cen, grid, tab, cr)
        pos = mid + (A["A_BP"] - A["A_RP"]) - y > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    out = _sed_lookup_interp(E, 0.5 * (lo + hi), cen, grid, tab, cr)
    bad = ~(np.isfinite(y) & np.isfinite(E))
    return {k: np.where(bad, np.nan, v) for k, v in out.items()}


def band_extinctions_sed_iter(E, bp_rp, curve_path, ms_grid_path, passband_path=PASSBANDS,
                              iters=4, chunk=5_000_000, progress=False):
    """SED-weighted {'A_G', 'A_BP', 'A_RP'} when the intrinsic colour is unknown: start from the flat-SED (BP-RP)_0 = bp_rp - (A_BP - A_RP)_flat, look up
    the SED at the current (BP-RP)_0 and update it, `iters` times. Flat-SED values
    where the lookup is undefined (no BP-RP, E outside [0, SED_EMAX])."""
    E = np.asarray(E, float)
    bp_rp = np.asarray(bp_rp, float)
    flat = band_extinctions(E, curve_path, passband_path, progress=progress)
    cen, grid, tab = sed_tables(curve_path, ms_grid_path, passband_path)
    out = {k: v.copy() for k, v in flat.items()}
    n_sed = n_moving = 0
    for c0 in range(0, len(E), chunk):
        sl = slice(c0, c0 + chunk)
        col = bp_rp[sl] - (flat["A_BP"][sl] - flat["A_RP"][sl])
        for _ in range(iters):
            A = _sed_lookup(E[sl], col, cen, grid, tab)
            new = bp_rp[sl] - (A["A_BP"] - A["A_RP"])
            moving = np.abs(new - col) > 0.01
            col = new
        ok = np.isfinite(A["A_G"]) & np.isfinite(A["A_BP"]) & np.isfinite(A["A_RP"])
        for k in out:
            out[k][sl] = np.where(ok, A[k], flat[k][sl])
        n_sed += ok.sum()
        n_moving += (moving & ok).sum()
    if progress:
        print(f"SED-weighted A_X: {n_sed:,} of {len(E):,} (flat elsewhere); (BP-RP)_0 still "
              f"moving by > 0.01 mag after {iters} iterations: {n_moving:,}", flush=True)
    return out


# --- band fluxes of XP spectra -------------------------------------------------
def xp_band_weights(bands=BANDS, passband_path=PASSBANDS):
    """{band: (60,) weights}: photon counts of a sampled XP spectrum F (xpob.io.SAMPLING) in a Gaia band,
    counts = F @ w, with F linearly interpolated onto the passband and the band cut to the XP range
    (392-982 nm). Linear in F, so the counts of a sum of spectra are the sum of their counts. Used for
    colour changes (ratios of counts), not absolute photometry."""
    from .io import SAMPLING
    x = SAMPLING.astype(float)
    out = {}
    for b, (lam, pb) in read_passbands(passband_path).items():
        if b not in bands:
            continue
        m = (lam >= x[0]) & (lam <= x[-1])
        lm, wl = lam[m], (pb * lam)[m]
        tw = np.zeros(len(lm))
        dl = np.diff(lm)
        tw[:-1] += dl / 2
        tw[1:] += dl / 2
        interp = np.stack([np.interp(lm, x, np.eye(len(x))[j]) for j in range(len(x))], 1)   # (L_b, 60)
        out[b] = (tw * wl) @ interp
    return out
