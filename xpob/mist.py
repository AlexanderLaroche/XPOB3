"""
MIST v1.2 bolometric correction, initial mass and age at (Teff, log L), for step 16 (the Paper I catalogue).

Files (calibration/):
  mist_bc_gaia.npz       MIST v1 bolometric corrections, [Fe/H] = 0, A_V = 0 (Teff, log g, Gaia EDR3 G/BP/RP).
  mist_ext_eep480.npz    MIST v1.2 [Fe/H] = 0, v/vcrit = 0.4 tracks >= 1 Msun, EEP 202-480 (the main sequence and just
                         beyond): initial mass m, star_age, log_Teff (lt), log_L (ll), Gaia BP-RP and M_G. Built in
                         the research repository (xp-ob analysis/catalog/iacob_mist.py) from mist.science's
                         MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_EEPS.txz and BC table UBVRIplus.txz (2026-10-12).

bc_g()                   BC_G(log Teff) at log g = 4 (linear in log Teff).
mist_mass_age_tracks(T, L)
  inside the track domain (polygon: ZAMS, most massive track, EEP 480 locus, 1 Msun track): linear interpolation over
      the track points (Delaunay triangulation of (log T, log L); evaluated at each star);
  below the ZAMS (log L < L_ZAMS(Teff), Teff inside the ZAMS range): log age NaN (the star is on or below the ZAMS
      within its errors), mass = the ZAMS mass at the star's Teff (below_zams True);
  elsewhere (redder than the EEP 480 locus): the triangulation's value (a thin sliver between EEP 480 points of
      neighbouring tracks).
  The plain triangulation would also cover a wedge BELOW the ZAMS (the ZAMS is concave in the HRD) with long
  triangles from the 1 Msun ZAMS (log age 7.62) to the hot ZAMS, giving stars there spurious log ages of 6.9-7.4.
mist_mass_age_grid(logT, L)
  the same tabulated on a regular 0.001 dex x 0.005 dex (log T, log L) grid, nearest grid point (mass error < 0.2%):
  for the Monte Carlo draws of step 16. The table is built once (about a minute) and cached as
  runs/cache/mist_tracks_grid_0.001_0.005.npz (set_cache_dir to move it).

Ported from xp-ob analysis/catalog/mist_interp.py and analysis/paper1_figs/common.py (bc_g) at xp-ob aa3e325.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIST = ROOT / "calibration/mist_ext_eep480.npz"
BC = ROOT / "calibration/mist_bc_gaia.npz"
GRID_LT = (3.85, 4.85, 0.001)        # log T axis of the tabulated version (start, stop, step)
GRID_LL = (-1.0, 7.0, 0.005)         # log L axis
_CACHE = {"dir": ROOT / "runs/cache"}


def set_cache_dir(path):
    """Directory of the tabulated mass/age grid (default runs/cache)."""
    _CACHE["dir"] = Path(path)
    _CACHE.pop("g", None)


def bc_g(path=BC):
    """BC_G(log Teff) at log g = 4 from the MIST table (linear in log Teff)."""
    z = np.load(path)
    m = z["logg"] == 4.0
    o = np.argsort(z["Teff"][m])
    lt, bc = np.log10(z["Teff"][m][o]), z["Gaia_G_EDR3"][m][o]
    return lambda logt: np.interp(logt, lt, bc)


def tracks():
    if "M" not in _CACHE:
        z = np.load(MIST)
        _CACHE["M"] = {k: z[k] for k in z.files}
    return _CACHE["M"]


def zams():
    """(log T, log L, mass, log age) at EEP 202 for every track, ordered by mass."""
    M = tracks()
    return M["lt"][:, 0], M["ll"][:, 0], M["m"], np.log10(M["age"][:, 0])


def _zams_of_logt():
    """The part of the ZAMS where log T rises with mass (stops at the first turn, ~4.75 for > 100 Msun)."""
    lt, ll, m, la = zams()
    k = np.argmax(np.diff(lt) <= 0) + 1 if np.any(np.diff(lt) <= 0) else len(lt)
    return lt[:k], ll[:k], m[:k], la[:k]


def l_zams(T):
    """MIST ZAMS log L at Teff (NaN outside the ZAMS log T range)."""
    zt, zl, _, _ = _zams_of_logt()
    return np.interp(np.log10(T), zt, zl, left=np.nan, right=np.nan)


def domain():
    """matplotlib Path of the area covered by the tracks (EEP 202-480, 1 Msun to the most massive)."""
    from matplotlib.path import Path as MPath
    M = tracks()
    lt, ll = M["lt"], M["ll"]
    last = [np.flatnonzero(np.isfinite(lt[i]))[-1] for i in range(len(M["m"]))]
    i_top = len(M["m"]) - 1
    top = np.flatnonzero(np.isfinite(lt[i_top]))
    bot = np.flatnonzero(np.isfinite(lt[0]))
    x = np.r_[lt[:, 0], lt[i_top, top], [lt[i, last[i]] for i in range(i_top, -1, -1)], lt[0, bot[::-1]]]
    y = np.r_[ll[:, 0], ll[i_top, top], [ll[i, last[i]] for i in range(i_top, -1, -1)], ll[0, bot[::-1]]]
    return MPath(np.c_[x, y])


def _interp():
    if "f" not in _CACHE:
        from scipy.interpolate import LinearNDInterpolator
        M = tracks()
        mm = np.repeat(M["m"][:, None], M["age"].shape[1], 1)
        ok = np.isfinite(M["lt"]) & np.isfinite(M["ll"]) & (M["age"] > 0)
        _CACHE["f"] = LinearNDInterpolator(np.c_[M["lt"][ok], M["ll"][ok]],
                                           np.c_[np.log10(mm[ok]), np.log10(M["age"][ok])])
    return _CACHE["f"]


def mist_mass_age_tracks(T, L, chunk=200_000):
    """(initial mass [Msun], log10 age [yr], below_zams) at (Teff [K], log L). See the module docstring."""
    T = np.asarray(T, float)
    L = np.asarray(L, float)
    lt = np.log10(np.where(T > 0, T, np.nan))
    n = len(T)
    mass, lage = np.full(n, np.nan), np.full(n, np.nan)
    ok = np.isfinite(lt) & np.isfinite(L)
    inside = np.zeros(n, bool)
    idx = np.flatnonzero(ok)
    P = domain()
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        inside[j] = P.contains_points(np.c_[lt[j], L[j]])
    f = _interp()
    zt, zl, zm, _ = _zams_of_logt()
    with np.errstate(invalid="ignore"):
        below = ok & ~inside & (lt >= zt[0]) & (lt <= zt[-1]) & (L < np.interp(lt, zt, zl))
    use = np.flatnonzero(ok & ~below)          # inside the domain, or red of EEP 480
    for s in range(0, len(use), chunk):
        j = use[s:s + chunk]
        q = f(np.c_[lt[j], L[j]])
        mass[j], lage[j] = 10 ** q[:, 0], q[:, 1]
    mass[below] = 10 ** np.interp(lt[below], zt, np.log10(zm))
    return mass, lage, below


def _grid():
    """mist_mass_age_tracks tabulated on the regular (log T, log L) grid; cached in the cache directory."""
    if "g" not in _CACHE:
        cp = _CACHE["dir"] / f"mist_tracks_grid_{GRID_LT[2]:g}_{GRID_LL[2]:g}.npz"
        if cp.exists() and cp.stat().st_mtime >= MIST.stat().st_mtime:
            z = np.load(cp)
            _CACHE["g"] = (z["lm"], z["la"], z["below"])
        else:
            gt = np.arange(GRID_LT[0], GRID_LT[1] + GRID_LT[2] / 2, GRID_LT[2])
            gl = np.arange(GRID_LL[0], GRID_LL[1] + GRID_LL[2] / 2, GRID_LL[2])
            X, Y = np.meshgrid(gt, gl, indexing="ij")
            m, a, b = mist_mass_age_tracks(10 ** X.ravel(), Y.ravel())
            with np.errstate(divide="ignore", invalid="ignore"):
                lm = np.log10(m).reshape(X.shape)
            la, below = a.reshape(X.shape), b.reshape(X.shape)
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cp, lm=lm, la=la, below=below, gt=gt, gl=gl)
            _CACHE["g"] = (lm, la, below)
    return _CACHE["g"]


def mist_mass_age_grid(logT, L):
    """Fast mist_mass_age_tracks for Monte Carlo draws: the nearest point of the 0.001 dex x 0.005 dex grid. Takes
    log Teff (not Teff). NaN outside log T 3.85-4.85 and log L -1..7. Returns (mass, log age, below_zams)."""
    lm, la, below = _grid()
    i = np.rint((np.asarray(logT, float) - GRID_LT[0]) / GRID_LT[2])
    j = np.rint((np.asarray(L, float) - GRID_LL[0]) / GRID_LL[2])
    ok = np.isfinite(i) & np.isfinite(j) & (i >= 0) & (i < lm.shape[0]) & (j >= 0) & (j < lm.shape[1])
    i = np.where(ok, i, 0).astype(np.intp)
    j = np.where(ok, j, 0).astype(np.intp)
    mass = np.where(ok, 10 ** lm[i, j], np.nan)
    lage = np.where(ok, la[i, j], np.nan)
    return mass, lage, ok & below[i, j]
