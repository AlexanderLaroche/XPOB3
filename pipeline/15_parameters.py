"""
Step 15: derived parameters, colour Teff and luminosity for every star of the selection table.

    python pipeline/15_parameters.py SELECT.fits --fit FIT.fits --release r31 --out SELECT_params.fits

Inputs: the selection table (xpob.select) and the fit table it was made from (dust_map), row-aligned; the
release's EDSD distances (r_lo / r_med / r_hi, 16/50/84%); the colour-Teff relation
calibration/teff_colour_relation.json ((BP-RP)_0,fit as a cubic in log Teff, calibrated on spectroscopic and
SED temperatures of stars with Edenhofer23 extinctions); the MIST v1 bolometric corrections
calibration/mist_bc_gaia.npz ([Fe/H] = 0, A_V = 0; used at log g = 4).
Output: all columns of the selection table plus
  Teff, b_Teff, B_Teff [K]  colour Teff from inverting the relation at bp_rp0_fit; b_/B_ = 16/84% of the Monte Carlo
                            below. Reported for 10-20 kK. NaN where E was not fitted, E_fit is outside [-0.1, 3],
                            bp_rp0_fit is not finite or is redder than the relation at 10 kK (not OB).
  Teff_lowerlimit           (BP-RP)_0 bluer than the relation at 20 kK (colour Teff >= 20 kK): Teff = 15000 is the
                            catalogued lower limit (Teff >= 15 kK, because "> 20 kK" holds for only a third of
                            faint, reddened B stars with spectroscopic temperatures). b_Teff is then the MC 16th
                            percentile (a statistical lower bound including the E error) and B_Teff is NaN.
  flag_supergiant           mg0_fit < -5.0 (luminous). Colour Teff (and the >= 20 kK limits) of supergiants are
                            unreliable.
  flag_template_edge        bp_rp0_fit <= -0.44: on the grid's bluest templates.
  BC_G                      MIST BC_G at Teff (log g = 4; at 15 kK for lower limits, so logL is a lower limit too)
  logL, b_logL, B_logL      log L/Lsun = (4.74 - mg0_fit - BC_G) / 2.5 (mg0_fit at the median distance); b_/B_ =
                            16/84% of the Monte Carlo; for Teff lower limits logL is a lower limit (b_/B_ NaN)

Monte Carlo (N_DRAW per star): E_true = E_fit + dE, dE ~ N(0, sigma_E), sigma_E = sqrt(a^2 + (f E_fit)^2) per dust map
(a, f from the relation file's sigma_E, step 15a: IACOB spectroscopic OB stars); colour and A_G move together through the star's own
dE(BP-RP)/dE = (A_BP_fit - A_RP_fit)/E_fit and dA_G/dE = A_G_fit/E_fit; an intrinsic colour scatter sigma_int about the
relation (--sigma-int); distance from a split normal through r_lo/r_med/r_hi.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402

MSUN_BOL = 4.74
T_LO, T_HI = 1e4, 2e4
T_LIM = 1.5e4     # catalogued lower-limit value: colour Teff >= 20 kK -> Teff >= 15 kK
SG_MG, EDGE_C = -5.0, -0.44
N_DRAW = 100
CHUNK = 200_000


def bc_g(path):
    """BC_G(log Teff) at log g = 4 from the MIST table."""
    z = np.load(path)
    m = z["logg"] == 4.0
    o = np.argsort(z["Teff"][m])
    lt, bc = np.log10(z["Teff"][m][o]), z["Gaia_G_EDR3"][m][o]
    return lambda logt: np.interp(logt, lt, bc)


def inverse(p, x0, lo, hi):
    """log Teff(colour) on the largest stretch of [lo, hi] where colour(log Teff) = polyval(p, log Teff - x0)
    decreases monotonically. Colours beyond that range are clamped to its ends."""
    g = np.linspace(lo, hi, 2001)
    c = np.polyval(p, g - x0)
    mono = np.gradient(c, g) < 0
    best, cur, start = (0, 0), 0, 0
    for i, ok in enumerate(mono):
        if ok:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[1] - best[0]:
                best = (start, i + 1)
        else:
            cur = 0
    g, c = g[best[0]:best[1]], c[best[0]:best[1]]
    o = np.argsort(c)
    return lambda col: np.where(np.isfinite(col), np.interp(col, c[o], g[o]), np.nan)


def relation(path):
    """(inverse relation, colour at 20 kK, colour at 10 kK, sigma_E {map: (a, f)}) from the step-15a file."""
    rel = json.loads(Path(path).read_text())
    if "sigma_E" not in rel:
        raise SystemExit(f"{path} has no sigma_E: make it with pipeline/15a_teff_calibration.py")
    sig = {m: (v["a"], v["f"]) for m, v in rel["sigma_E"].items()}
    p = np.array(rel["coeffs"])
    inv = inverse(p, rel["x0"], 4.0, np.log10(rel["teff_kK"][1] * 1e3))
    c_lo = np.polyval(p, np.log10(T_HI) - rel["x0"])           # colour at 20 kK (bluer = lower limit)
    c_hi = np.polyval(p, np.log10(T_LO) - rel["x0"])           # colour at 10 kK (redder = not OB)
    return inv, c_lo, c_hi, sig


def edsd(ids, release):
    """(N, 3) r_lo, r_med, r_hi [pc] for source ids (any order) from the release's distances; NaN if absent."""
    from xpob.tables import lookup, read_columns
    d = read_columns(xio.product("distances", release), ["source_id", "r_lo", "r_med", "r_hi"])
    return np.stack([lookup(d, ids, c) for c in ("r_lo", "r_med", "r_hi")], 1)


def derive(c0, mg0, E, kbr, kg, dmap, r, inv, c_lo, c_hi, bcf, sig_int, rng, sig_E):
    """Teff, b_/B_, lower-limit flag, BC_G, logL, b_/B_ for arrays of stars (one chunk)."""
    n = len(c0)
    ok = np.isfinite(c0) & np.isfinite(mg0) & (E > -0.1) & (E < 3) & (c0 <= c_hi)
    lim = ok & (c0 < c_lo)
    lt = np.where(ok, inv(c0), np.nan)
    lt = np.where(lim, np.log10(T_LIM), lt)
    bc = np.where(ok, bcf(lt), np.nan)
    logl = (MSUN_BOL - mg0 - bc) / 2.5
    a = np.array([sig_E.get(m, sig_E["all"])[0] for m in dmap]) if n else np.zeros(0)
    f = np.array([sig_E.get(m, sig_E["all"])[1] for m in dmap]) if n else np.zeros(0)
    sE = np.hypot(a, f * np.clip(E, 0, None))
    dE = rng.standard_normal((n, N_DRAW)) * sE[:, None]
    cd = c0[:, None] - kbr[:, None] * dE + sig_int * rng.standard_normal((n, N_DRAW))
    u = rng.standard_normal((n, N_DRAW))
    rr = np.where(u > 0, r[:, 1:2] + u * (r[:, 2:3] - r[:, 1:2]), r[:, 1:2] + u * (r[:, 1:2] - r[:, 0:1]))
    rr = np.clip(rr, 0.2 * r[:, 1:2], None)
    dmu = 5 * np.log10(r[:, 1:2] / rr)                              # mu_med - mu_draw
    ltd = inv(cd)
    mgd = mg0[:, None] + dmu - kg[:, None] * dE
    lld = (MSUN_BOL - mgd - bcf(ltd)) / 2.5
    tq = 10 ** np.nanpercentile(ltd, [16, 84], axis=1)
    lq = np.nanpercentile(lld, [16, 84], axis=1)
    rep = ok & ~lim
    out = {
        "Teff": np.where(ok, 10 ** lt, np.nan),
        # lower limits: Teff = T_LIM (15000) and b_Teff = the MC 16th percentile (a statistical lower bound)
        "b_Teff": np.where(rep | lim, tq[0], np.nan), "B_Teff": np.where(rep, tq[1], np.nan),
        "Teff_lowerlimit": lim,
        "BC_G": bc, "logL": np.where(ok, logl, np.nan),
        "b_logL": np.where(rep, lq[0], np.nan), "B_logL": np.where(rep, lq[1], np.nan),
    }
    return out


def load_rows(sel, fitf, rows=None):
    """Columns needed for derive() (all rows or the given row indices)."""
    with fits.open(sel, memmap=True) as h:
        d = h[1].data
        sl = slice(None) if rows is None else rows
        x = {c: np.asarray(d[c][sl]) for c in ("source_id", "bp_rp0_fit", "mg0_fit", "E_fit", "E_from_fit",
                                                "A_G_fit", "A_BP_fit", "A_RP_fit", "d_kpc")}
    with fits.open(fitf, memmap=True) as h:
        d = h[1].data
        x["dust_map"] = np.asarray(d["dust_map"][sl]).astype(str)
        assert np.array_equal(np.asarray(d["source_id"][sl], np.int64), x["source_id"].astype(np.int64))
    E = x["E_fit"].astype(float)
    x["E"] = np.where(x["E_from_fit"].astype(bool), E, np.nan)
    big = np.isfinite(x["E"]) & (x["E"] > 0.05)
    ebr = x["A_BP_fit"].astype(float) - x["A_RP_fit"].astype(float)
    kbr0 = np.nanmedian(ebr[big] / x["E"][big]) if big.any() else 1.5
    kg0 = np.nanmedian(x["A_G_fit"][big] / x["E"][big]) if big.any() else 2.7
    x["kbr"] = np.where(big, ebr / np.where(big, x["E"], 1), kbr0)
    x["kg"] = np.where(big, x["A_G_fit"] / np.where(big, x["E"], 1), kg0)
    return x


def run(x, r, inv, c_lo, c_hi, bcf, sig_int, sig_E, seed=1):
    rng = np.random.default_rng(seed)
    n = len(x["source_id"])
    res = {k: np.full(n, np.nan) for k in ("Teff", "b_Teff", "B_Teff", "BC_G", "logL", "b_logL", "B_logL")}
    res["Teff_lowerlimit"] = np.zeros(n, bool)
    for a in range(0, n, CHUNK):
        s = slice(a, min(a + CHUNK, n))
        o = derive(x["bp_rp0_fit"][s].astype(float), x["mg0_fit"][s].astype(float), x["E"][s],
                   x["kbr"][s], x["kg"][s], x["dust_map"][s], r[s], inv, c_lo, c_hi, bcf, sig_int, rng, sig_E)
        for k in res:
            res[k][s] = o[k]
    res["flag_supergiant"] = x["mg0_fit"].astype(float) < SG_MG
    res["flag_template_edge"] = x["bp_rp0_fit"].astype(float) <= EDGE_C
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("select", help="selection table (xpob.select)")
    ap.add_argument("--fit", required=True, help="the fit table the selection was made from")
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--relation", default=str(ROOT / "calibration/teff_colour_relation.json"))
    ap.add_argument("--bc", default=str(ROOT / "calibration/mist_bc_gaia.npz"))
    ap.add_argument("--sigma-int", type=float, default=0.0, help="intrinsic colour scatter [mag]")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    assert out.resolve() != Path(a.select).resolve(), "refusing to overwrite the selection table"
    out.parent.mkdir(parents=True, exist_ok=True)
    inv, c_lo, c_hi, sig_E = relation(a.relation)
    bcf = bc_g(a.bc)
    print(f"relation {Path(a.relation).name}: colour at 20 kK {c_lo:+.3f}, at 10 kK {c_hi:+.3f}; "
          f"BC_G(log g 4) at 10/15/20 kK: {bcf(4.0):+.3f}/{bcf(np.log10(15e3)):+.3f}/{bcf(np.log10(2e4)):+.3f}")
    x = load_rows(a.select, a.fit)
    print(f"stars: {len(x['source_id']):,}; reading EDSD distances")
    r = edsd(x["source_id"].astype(np.int64), a.release)
    print(f"  EDSD found {np.isfinite(r[:, 1]).sum():,}; r_med / d_kpc median "
          f"{np.nanmedian(r[:, 1] / (x['d_kpc'].astype(float) * 1e3)):.4f}")
    res = run(x, r, inv, c_lo, c_hi, bcf, a.sigma_int, sig_E)
    T, lim = res["Teff"], res["Teff_lowerlimit"]
    print(f"  Teff reported (10-20 kK): {np.sum(np.isfinite(T) & ~lim):,}; lower limits (Teff >= 15 kK): {lim.sum():,}; "
          f"NaN: {np.sum(~np.isfinite(T)):,}; flag_supergiant {res['flag_supergiant'].sum():,}; "
          f"flag_template_edge {res['flag_template_edge'].sum():,}")
    units = {"Teff": "K", "b_Teff": "K", "B_Teff": "K", "BC_G": "mag", "logL": "log(Lsun)", "b_logL": "log(Lsun)",
             "B_logL": "log(Lsun)"}
    with fits.open(a.select, memmap=True) as h:
        cols = list(h[1].columns)
        for kname in ("Teff", "b_Teff", "B_Teff", "Teff_lowerlimit", "flag_supergiant", "flag_template_edge", "BC_G",
                      "logL", "b_logL", "B_logL"):
            v = res[kname]
            fmt = "L" if v.dtype == bool else "E"
            cols.append(fits.Column(name=kname, format=fmt, unit=units.get(kname),
                                    array=v.astype(np.float32) if fmt == "E" else v))
        hdu = fits.BinTableHDU.from_columns(cols)
        hdu.header["PARAMS"] = "pipeline/15_parameters.py; relation " + Path(a.relation).name
        hdu.header["SIGINT"] = (a.sigma_int, "intrinsic colour scatter in the MC [mag]")
        hdu.writeto(out, overwrite=a.overwrite)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
