"""
Step 15a: the calibration step 15 uses: the colour-Teff relation and the per-map extinction error sigma_E.

    python pipeline/15a_teff_calibration.py SELECT.fits --fit FIT.fits [--out calibration/teff_colour_relation.json]

Reference temperatures (calibration/, small tables kept in the repository):
  teff_ref_iacob.fits  IACOB spectroscopic Teff (Holgado+25 > Holgado+20 > de Burgos+24 > Simon-Diaz+17; one row per
                       star, Gaia DR3 id from SIMBAD), with luminosity class, log g and Teff limits;
  teff_ref_q25.fits    Quintana et al. (2025) SED Teff (Gaia DR3 id, log Teff).
Both are matched to the selection table by Gaia DR3 source_id. A reference star is used if its extinction was fitted
(E_from_fit), -0.1 < E_fit < 3 and bp_rp0_fit is finite; IACOB stars with a Teff limit are not used.

Relation: bp_rp0_fit = polyval(coeffs, log Teff - 4.3), a cubic fitted with iterative 3-sigma clipping (sMAD) to
the IACOB stars plus the Q25 stars cooler than log Teff 4.3 that are not in IACOB (Q25 - IACOB = -0.006 dex there),
both on Edenhofer23 sightlines only (d <= 1.25 kpc, the map with the smallest extinction errors). teff_kK: the range
of log Teff, from 10 kK to the hottest IACOB star used, on which the cubic is monotonic (step 15 inverts it there).

sigma_E: E_true = E_fit - dE with dE = (c_MIST - bp_rp0_fit) / (dE(BP-RP)/dE), c_MIST the MIST v1 ([Fe/H] = 0, A_V = 0)
intrinsic BP-RP at the IACOB Teff and log g (log g missing: 4.0 / 3.5 / 2.8 / 3.8 for classes V-IV / III-II / I /
none), dE(BP-RP)/dE = (A_BP_fit - A_RP_fit) / E_fit (its median for E_fit <= 0.05). On the even-numbered IACOB stars
(table order; the odd ones are left for validation): sigma_E = sqrt(a^2 + (f E_fit)^2) per dust map, a = sMAD(dE) at
E_fit < 0.3, f = sMAD(dE / E_fit) at E_fit >= 0.3; a map needs 15 stars on each side, else it uses "all" (5 each).

Output: JSON with coeffs, x0, form, teff_kK, n_q25, n_iacob, sigma_E {map: {a, f, n}} and the input files.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

X0 = 4.3
CAL = ROOT / "calibration"
LC_GROUPS = {"V-IV": ("V", "IV"), "III-II": ("III", "II"), "I": ("I",)}
LOGG_DEFAULT = {"V-IV": 4.0, "III-II": 3.5, "I": 2.8, "?": 3.8}
DUST_MAPS = ("Edenhofer23", "Bayestar19", "DECaPS", "SFD")
Q25_LOGT_MAX = 4.3


def smad(x):
    x = np.asarray(x)[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def lookup(sid, ids):
    """Row of each id in sid, or -1."""
    o = np.argsort(sid)
    k = np.clip(np.searchsorted(sid[o], ids), 0, len(sid) - 1)
    return np.where(sid[o][k] == ids, o[k], -1)


def robust_poly(x, y, deg=3, clip=3.0, nit=10):
    """Polynomial in x - X0 with iterative clipping at clip x sMAD of the residuals. Returns (coeffs, kept, sMAD)."""
    m = np.isfinite(x) & np.isfinite(y)
    for _ in range(nit):
        p = np.polyfit(x[m] - X0, y[m], deg)
        r = y - np.polyval(p, x - X0)
        s = smad(r[m])
        new = np.isfinite(x) & np.isfinite(y) & (np.abs(r) < clip * s)
        if np.array_equal(new, m):
            break
        m = new
    return p, m, s


def monotonic_range(p, lo, hi):
    """The longest stretch of [lo, hi] (log Teff) where colour(log Teff) decreases."""
    g = np.linspace(lo, hi, 2001)
    dc = np.gradient(np.polyval(p, g - X0), g)
    best, cur, start = (0, 0), 0, 0
    for i, ok in enumerate(dc < 0):
        if ok:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[1] - best[0]:
                best = (start, i + 1)
        else:
            cur = 0
    return g[best[0]], g[best[1] - 1]


def bc_interp(path):
    """MIST BC_X(Teff, log g) interpolators from calibration/mist_bc_gaia.npz (A_V = 0)."""
    from scipy.interpolate import RegularGridInterpolator
    z = np.load(path)
    lt, lg = np.unique(z["Teff"]), np.unique(z["logg"])
    o = np.lexsort((z["logg"], z["Teff"]))
    return {b: RegularGridInterpolator((lt, lg), z[b][o].reshape(len(lt), len(lg)), bounds_error=False,
                                       fill_value=None) for b in ("Gaia_G_EDR3", "Gaia_BP_EDR3", "Gaia_RP_EDR3")}


def rows(sel, fitf, ids):
    """Selection and fit columns of the reference stars (row of each id, -1 = not in the selection)."""
    from astropy.io import fits
    with fits.open(sel, memmap=True) as h:
        d = h[1].data
        j = lookup(np.asarray(d["source_id"], np.int64), ids)
        jj = j[j >= 0]
        r = {c: np.asarray(d[c][jj]) for c in ("bp_rp0_fit", "E_fit", "E_from_fit", "A_BP_fit", "A_RP_fit")}
    with fits.open(fitf, memmap=True) as h:
        d = h[1].data
        assert np.array_equal(np.asarray(d["source_id"][jj], np.int64), ids[j >= 0]), "--fit not row-aligned"
        r["dust_map"] = np.char.strip(np.asarray(d["dust_map"][jj]).astype(str))
    return j, r


def usable(r):
    E = r["E_fit"].astype(float)
    return r["E_from_fit"].astype(bool) & np.isfinite(r["bp_rp0_fit"].astype(float)) & (E > -0.1) & (E < 3)


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("select", help="xpob.select table")
    ap.add_argument("--fit", required=True, help="the fit table the selection was made from (row-aligned)")
    ap.add_argument("--iacob", default=str(CAL / "teff_ref_iacob.fits"))
    ap.add_argument("--q25", default=str(CAL / "teff_ref_q25.fits"))
    ap.add_argument("--bc", default=str(CAL / "mist_bc_gaia.npz"))
    ap.add_argument("--out", default=str(CAL / "teff_colour_relation.json"))
    a = ap.parse_args()

    # IACOB, in table order
    u = Table.read(a.iacob)
    ids = np.asarray(u["source_id"], np.int64)
    lt = np.log10(np.asarray(u["teff"], float))
    lim = np.asarray(u["teff_limit"], bool)
    lcs = np.array(["" if np.ma.is_masked(x) else str(x) for x in u["lum_class"]])
    grp = np.full(len(u), "?", dtype="U6")
    for g, members in LC_GROUPS.items():
        grp[np.isin(lcs, members)] = g
    j, r = rows(a.select, a.fit, ids)
    hit = j >= 0
    T, L, G = lt[hit], lim[hit], grp[hit]
    E = r["E_fit"].astype(float)
    c_fit = r["bp_rp0_fit"].astype(float)
    good = usable(r) & ~L
    print(f"IACOB: {len(u)} stars, {hit.sum()} in the selection, {good.sum()} usable")

    # Q25, cooler than log Teff 4.3 and not in IACOB
    q = Table.read(a.q25)
    qid = np.asarray(q["Gaia"], np.int64)
    jq, rq = rows(a.select, a.fit, qid)
    qh = jq >= 0
    qlt = np.asarray(q["logTeff"], float)[qh]
    qs = usable(rq) & (qlt < Q25_LOGT_MAX) & ~np.isin(qid[qh], ids)
    print(f"Q25: {len(q)} stars, {qh.sum()} in the selection, {qs.sum()} usable below log Teff {Q25_LOGT_MAX}")

    # relation on Edenhofer23 sightlines
    qe = qs & (rq["dust_map"] == "Edenhofer23")
    ge = good & (r["dust_map"] == "Edenhofer23")
    p, kept, s = robust_poly(np.concatenate([qlt[qe], T[ge]]),
                             np.concatenate([rq["bp_rp0_fit"].astype(float)[qe], c_fit[ge]]))
    glo, ghi = monotonic_range(p, 4.0, np.nanmax(T[ge]))
    print(f"relation (Q25 {qe.sum()} + IACOB {ge.sum()}, Edenhofer23): coeffs " + ", ".join(f"{x:+.4f}" for x in p)
          + f"; {kept.sum()} kept; colour sMAD {s:.4f} mag; monotonic {10 ** glo / 1e3:.1f}-{10 ** ghi / 1e3:.1f} kK")

    # sigma_E from IACOB spectroscopy, even-numbered usable stars
    ebr = r["A_BP_fit"].astype(float) - r["A_RP_fit"].astype(float)
    big = good & (E > 0.05)
    kbr = np.where(big, ebr / np.where(E > 0, E, 1), np.median(ebr[big] / E[big]))
    lgg = np.asarray(u["logg"], float)[hit]
    lgg = np.where(np.isfinite(lgg), lgg, np.array([LOGG_DEFAULT[g] for g in G]))
    bc = bc_interp(a.bc)
    xb = np.c_[10 ** T, lgg]
    dE = (bc["Gaia_RP_EDR3"](xb) - bc["Gaia_BP_EDR3"](xb) - c_fit) / kbr
    idx = np.flatnonzero(good)
    train = np.zeros(hit.sum(), bool)
    train[idx[0::2]] = True
    sig = {}
    for lbl, m in [("all", train)] + [(dm, train & (r["dust_map"] == dm)) for dm in DUST_MAPS]:
        lo, hi = m & (E < 0.3), m & (E >= 0.3)
        nmin = 5 if lbl == "all" else 15
        if lo.sum() >= nmin and hi.sum() >= nmin:
            sig[lbl] = {"a": float(smad(dE[lo])), "f": float(smad(dE[hi] / E[hi])), "n": int(m.sum())}
    if "all" not in sig:
        raise SystemExit(f"too few IACOB stars for sigma_E ({train.sum()} even-numbered)")
    print("sigma_E = sqrt(a^2 + (f E)^2): " + ", ".join(f"{k} a {v['a']:.3f} f {v['f']:.3f} (N {v['n']})"
                                                       for k, v in sig.items()))

    out = {"coeffs": [float(x) for x in p], "x0": X0, "form": "bp_rp0_fit = polyval(coeffs, logTeff - x0)",
           "teff_kK": [10 ** glo / 1e3, 10 ** ghi / 1e3],
           "calibrators": "IACOB spectroscopic Teff and Quintana et al. (2025) SED Teff, Edenhofer23 sightlines",
           "n_q25": int(qe.sum()), "n_iacob": int(ge.sum()),
           "sigma_E": sig, "sigma_E_form": "sqrt(a^2 + (f E_fit)^2); maps not listed use 'all'",
           "inputs": {"select": str(a.select), "fit": str(a.fit), "iacob": Path(a.iacob).name,
                      "q25": Path(a.q25).name, "bc": Path(a.bc).name}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
