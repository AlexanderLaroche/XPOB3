"""
Step 15b: the per-star R_V diagnostic column and the R_V term of the log L error (input of step 16 --rv-table).

    python pipeline/15b_rv_column.py --release r33 --fit runs/r33/fit_merged.fits --select runs/r33/select.fits \
        --out runs/r33/rv_column.fits [--threads 8] [--ids IDS.npy] [--limit N] [--rix RIX.fits]

A one-template conditional refit, CPU (about 1.3 ms per star with 8 threads; ~25 min for the r3.3 catalogue). For
every catalogue star keep the fit's single-MS best template (ms_idx; hot-pass rows index the hot grid) and refit
(a, dE, rho, u) for that template alone, with the same priors as the fit (FitConfig sint_ms, tcov_scale, n_iter from
the fit table's FITCFG header, else the release's) plus a Gaussian prior on rho = E (R_V - 3.1) of width
max(sigma_RV |E_map|, 1e-3) (--sigma, default 0.3, as Rix et al.). The curve-shape direction is the R_V derivative
of Gordon+23 at fixed A0-projected E ("orth": xpob.rvcurve), so the fitted E stays the A0 projection and the A_X of
the fit stay the R_V = 3.1 values: the column only adds shape information. No template search, no screen
(xpob.rvrefine; with rho off it reproduces the fit's chi2, column chi2_0_minus_run). The fit itself never uses R_V.

Inputs: the merged fit table and its selection table (row-aligned): parallax, ms_idx, ms_a, ms_dE, ms_lnk, ms_chi2,
E_map, sigma_E, m_u, s_u, dust_map, hot_pass; bp_rp0_fit, E_fit, mg0_fit, gof_p_emp. The MS grid of the fit (header
MSGRIDP, else the release's ms_grid_cal; --ms-grid), the hot grid of the hot pass (the release's hot_grid; --hot-grid;
checked against the fit header HOTGRID), the release's extinction curve (--ext-curve), the XP spectra (the release's
xp_processed; a virtual HDF5 file is replaced by its source files; --xp: comma list), the Gaia passbands
(calibration/gaia_passbands) for k_L. Optional --rix: the Rix et al. (2026) catalogue; its stars that pass the quality cut
(BOSS spectrum, not bad, S/N > 20, not in the Magellanic Clouds) are refitted too, for validation (in_rix).

Rows: the OB catalogue ((BP-RP)_0,fit < +0.0074, i.e. 10 kK; parallax S/N > 2; ms_idx >= 0; no fit-quality cut), plus
the --rix stars; --ids keeps only these source ids; --limit N a contiguous block of N rows from the middle (timing).
The S/N is step 16's: parallax over the fit table's parallax_error, with MA22's RUWE > 1.4 factor (--snr-error fit,
default; xp-ob 0a4f3ab). --snr-error selection drops the factor (xpob.astrometry.selection_error, G and RUWE from the
release's xp_metadata or --metadata; the reverted 519055c rule). --add-ids IDS.npy adds these source ids
(ms_idx >= 0) to the catalogue rows (as xp-ob rv_column.py).

Output (--out, FITS), one row per refitted star:
  source_id, in_cat, in_rix
  R_V, R_V_err           3.1 + rho/E_rv, rho_sd/E_rv (posterior, prior included; NaN at E_rv <= 0.05)
  flag_rv                R_V constrained by the data: E_rv > 0.5 and R_V_err < 0.7 sigma_RV
  rho, rho_sd, rho_cE    the nuisance, its posterior sd and its correlation with dE
  E_rv, dE_rv, dE_0      E_map + dE of the refit with rho (the A0 projection); dE with and without rho
  dchi2, dlnZ            chi2 and ln Z gain of freeing rho for the one template
  chi2_0_minus_run       chi2 of the refit without rho minus the fit's ms_chi2 (sanity: ~1e-12)
  E_fit, bp_rp0_fit, mg0_fit, gof_p_emp, E_map, dust_map, hot_pass   copied from the inputs
  R_V_err_cal            hypot(R_V_err, 0.15): the formal error is 1.5-4x too small against Rix; a 0.15 floor in
                         quadrature matches the implied scatter at every E
  dlogL_RV               log L correction for the star's R_V: f k_L rho; k_L = 0.4 dA_G/drho (G23, 20 kK blackbody,
                         header K_LOGL), f = 0.42 the grey factor measured with 2MASS against our own R_V
  sigma_logL_RV          f k_L E_rv R_V_err_cal (the R_V term of the error of log L + dlogL_RV)
  sigma_logL_RV_nocorr   f k_L |E_rv| 0.3 (the R_V term of the error of the uncorrected log L: sightline R_V spread);
                         step 16 adds it to logL_err
  sigma_logL_RV_formal   f k_L rho_sd
Header: RVERRFL, F_GREY, RV_POP, FITTAB, MSGRID, HOTGRID, XPFILES, SIGMA_RV, LAW, MODE, K_LOGL, DAG_DRHO, MS_PSTAR,
THREADS; <out>.json provenance sidecar.
Ported from xp-ob analysis/catalog/rv_column/rv_column.py (2026-12-02); identical numerics.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

C0_OB = 0.0074                    # (BP-RP)_0,fit at 10 kK, relation v1
RV_ERR_FLOOR = 0.15
F_GREY = 0.42                     # grey part tied to R_V, as a fraction of G23's (2MASS; 2026-12-02)
RV_POP = 0.3                      # sightline R_V spread (Rix close pairs 0.28-0.33)
RHO_MIN = 1e-3                    # floor of the rho prior sd


def k_logL(B_info, teff=2.0e4):
    """0.4 dA_G/drho at fixed A0-projected E for a hot blackbody: the G-band mean of (beta + B_perp), mag."""
    from xpob import io as xio
    from xpob.bands import PASSBANDS
    pb = np.loadtxt(PASSBANDS)
    wl, S = pb[:, 0], np.where(pb[:, 1] > 50, 0, pb[:, 1])
    lam = xio.SAMPLING
    h, c, k = 6.626e-27, 2.998e10, 1.381e-16
    Bb = 1 / (lam * 1e-7) ** 5 / np.expm1(h * c / (lam * 1e-7 * k * teff))
    w = np.interp(lam, wl, S) * Bb * lam
    g = B_info["beta_mag"] + B_info["Bperp_mag"]
    dAG = float(np.sum(w * g) / np.sum(w))
    return 0.4 * dAG, dAG


def column(path, name, rows):
    """One column of a FITS table at the given (sorted, unique) rows, read through the memmap."""
    with fits.open(path, memmap=True) as h:
        return np.asarray(h[1].data[name][rows])


def add_cal(c, kL):
    """Calibrated R_V error, the log L correction and its error terms. kL: G23's 0.4 dA_G/drho."""
    E, err = c["E_rv"].astype(float), c["R_V_err"].astype(float)
    cal = np.hypot(err, RV_ERR_FLOOR)
    k = F_GREY * kL

    def f32(x):
        return np.asarray(x, np.float32)
    return {"R_V_err_cal": f32(cal), "dlogL_RV": f32(k * c["rho"].astype(float)),
            "sigma_logL_RV": f32(k * E * cal), "sigma_logL_RV_nocorr": f32(k * np.abs(E) * RV_POP),
            "sigma_logL_RV_formal": f32(k * c["rho_sd"].astype(float))}


def xp_sources(paths):
    """Contiguous, source_id-sorted spectra files: a virtual HDF5 file is replaced by the files it maps."""
    import h5py
    out = []
    for p in paths:
        with h5py.File(p, "r") as h:
            if h["flux"].is_virtual:
                for vs in h["flux"].virtual_sources():
                    f = vs.file_name if Path(vs.file_name).is_absolute() else str(Path(p).parent / vs.file_name)
                    if f not in out:
                        out.append(f)
            else:
                out.append(str(p))
    return out


def fit_config(fitf, release):
    """sint_ms, tcov_scale, n_iter of the fit: its FITCFG header, else the release's FitConfig."""
    from xpob.fitargs import fit_defaults
    cfg = fit_defaults(release if release in __import__("xpob.io", fromlist=["RELEASES"]).RELEASES else None)
    out = {"sint_ms": cfg.sint_ms, "tcov_scale": cfg.tcov_scale, "n_iter": cfg.n_iter}
    h = fits.getheader(fitf, 1)
    if "FITCFG" in h:
        fc = json.loads(h["FITCFG"])
        out.update({k: type(out[k])(fc[k]) for k in out if k in fc})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True)
    ap.add_argument("--fit", required=True, help="merged fit table")
    ap.add_argument("--select", required=True, help="its selection table")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sigma", type=float, default=0.3, help="prior width of R_V (rho sd = sigma |E_map|)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="a contiguous block of N rows from the middle (timing test)")
    ap.add_argument("--snr-error", choices=("fit", "selection"), default="fit", help="parallax error of the catalogue "
                    "S/N, as step 16: fit (default) = parallax_error with the RUWE > 1.4 factor; selection = without it")
    ap.add_argument("--metadata", default=None, help="xp_metadata HDF5 for G and RUWE (default: the release's)")
    ap.add_argument("--add-ids", default=None, help=".npy of source ids added to the catalogue rows (ms_idx >= 0)")
    ap.add_argument("--ids", default=None, help=".npy of source ids: refit only these (of the catalogue + Rix rows)")
    ap.add_argument("--rix", default=None, help="Rix et al. (2026) catalogue: its quality stars are refitted too")
    ap.add_argument("--ms-grid", default=None, help="MS grid of the fit (default: fit header MSGRIDP, else the "
                    "release's ms_grid_cal)")
    ap.add_argument("--hot-grid", default=None, help="hot grid of the hot pass (default: the release's hot_grid)")
    ap.add_argument("--ext-curve", default=None, help="extinction curve (default: the release's)")
    ap.add_argument("--xp", default=None, help="comma list of processed XP files (default: the release's "
                    "xp_processed; virtual files are expanded to their sources)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"{out} exists; pass --overwrite to replace it")

    import h5py
    import torch
    from xpob import fit as xf
    from xpob import io as xio
    from xpob.linalg import whitener
    from xpob.provenance import run_record, write_sidecar
    from xpob.rvcurve import rv_direction
    from xpob.rvrefine import prior_matrix, refine
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    in_reg = a.release in xio.RELEASES

    def product(opt, key):
        if opt:
            return opt
        if not in_reg:
            sys.exit(f"release {a.release} is not in xpob.io.RELEASES: pass the {key} path")
        return str(xio.product(key, a.release))

    t0 = time.time()
    fitf, self_ = a.fit, a.select
    with fits.open(self_, memmap=True) as h:
        sid = np.asarray(h[1].data["source_id"], np.int64)
        c0 = np.asarray(h[1].data["bp_rp0_fit"], float)
    obc = c0 < C0_OB
    with fits.open(fitf, memmap=True) as h:
        assert np.array_equal(np.asarray(h[1].data["source_id"], np.int64), sid), "fit and select rows differ"
        plx = np.asarray(h[1].data["parallax"], float)
        eplx = np.asarray(h[1].data["parallax_error"], float)
        msidx = np.asarray(h[1].data["ms_idx"], np.int64)
        hasp = "hot_pass" in h[1].columns.names
    snr = plx / eplx
    snr_err = a.snr_error
    if snr_err == "selection":                 # step 16's S/N: no RUWE > 1.4 factor in sigma
        from xpob.astrometry import selection_error
        from xpob.tables import lookup_h5
        k = np.flatnonzero(obc & (msidx >= 0))
        meta = lookup_h5(product(a.metadata, "xp_metadata"), sid[k], ["phot_g_mean_mag", "ruwe"])
        snr_k = plx[k] / selection_error(eplx[k], meta["phot_g_mean_mag"], meta["ruwe"])
        print(f"parallax S/N without the RUWE > 1.4 factor (selection_error): "
              f"{int(((snr[k] <= 2) & (snr_k > 2)).sum()):,} OB-colour rows move above S/N = 2", flush=True)
        snr = snr.copy()
        snr[k] = snr_k
    in_cat = obc & (snr > 2) & (msidx >= 0)
    if a.add_ids:
        in_cat |= np.isin(sid, np.load(a.add_ids)) & (msidx >= 0)
    in_rix = np.zeros(len(sid), bool)
    if a.rix:
        r = fits.getdata(a.rix, 1)
        q = r["has_boss"] & ~r["boss_bad"] & (r["snr"] > 20) & ~r["in_MCs"]
        in_rix = np.isin(sid, np.asarray(r["gaia_dr3_source_id"][q], np.int64)) & (msidx >= 0)
    rows = np.flatnonzero(in_cat | in_rix)
    if a.ids:
        rows = rows[np.isin(sid[rows], np.load(a.ids))]
    if a.limit:
        rows = rows[len(rows) // 2: len(rows) // 2 + a.limit]
    n = len(rows)
    print(f"catalogue {in_cat.sum():,}; Rix-quality matched {in_rix.sum():,}; refit {n:,} ({time.time() - t0:.0f} s)", flush=True)

    cols = ["E_map", "sigma_E", "m_u", "s_u", "parallax", "ms_idx", "ms_a", "ms_dE", "ms_lnk", "ms_chi2", "dust_map"]
    if hasp:
        cols.append("hot_pass")
    A_ = {c: column(fitf, c, rows) for c in cols}
    s = {c: column(self_, c, rows) for c in ("E_fit", "bp_rp0_fit", "mg0_fit", "gof_p_emp")}
    print(f"columns read ({time.time() - t0:.0f} s)", flush=True)

    # --- grids, curve, R_V direction
    cfg = fit_config(fitf, a.release)
    hdr = fits.getheader(fitf, 1)
    curve = product(a.ext_curve, "extinction_curve")
    A = xio.load_extinction_curve(curve)
    msg = a.ms_grid or str(hdr.get("MSGRIDP", "")).strip() or product(None, "ms_grid_cal")
    if str(hdr.get("MSGRID", "")).strip():
        assert Path(str(hdr["MSGRID"]).strip()).name == Path(msg).name, f"fit header MSGRID {hdr['MSGRID']} != {Path(msg).name}: pass --ms-grid"
    print("MS grid", msg, flush=True)
    ms, mp, mc = xio.load_ms_grid(msg)
    G = xf.Grids(ms, A, "cpu", mc, mp["count"])
    Bl, binfo = rv_direction(curve, "g23", "orth")
    B64 = torch.as_tensor(Bl, dtype=torch.float64)
    Gh, hg = None, ""
    if hasp and np.any(A_["hot_pass"]):
        hg = product(a.hot_grid, "hot_grid")
        hh = str(hdr.get("HOTGRID", "")).strip()
        assert not hh or Path(hh).name == Path(hg).name, f"fit header HOTGRID {hh} != {Path(hg).name}: pass --hot-grid"
        print("hot grid", hg, flush=True)
        msh, mph, mch = xio.load_ms_grid(hg)
        Gh = xf.Grids(msh, A, "cpu", mch, mph["count"])
    kL, dAG = k_logL(binfo)
    print(f"G23 orth direction: rms B_perp {binfo['rms_Bperp_mag']:.4f} mag, beta {binfo['beta_mag']:+.4f} mag; "
          f"dA_G/drho = {dAG:+.4f} mag (20 kK) -> k_L = {kL:.4f} dex per unit rho", flush=True)

    # --- XP rows (each file sorted by source_id; contiguous datasets -> memmap)
    xp_files = xp_sources((a.xp.split(",") if a.xp else [product(None, "xp_processed")]))
    srcs, xf_i, xr = [], np.full(n, -1), np.full(n, -1)
    for k, fx in enumerate(xp_files):
        fx = Path(fx) if Path(fx).is_absolute() else ROOT / "data/xp_data" / fx
        with h5py.File(fx, "r") as h:
            xsid = h["source_id"][:]
            off_f, off_c = h["flux"].id.get_offset(), h["flux_covariance"].id.get_offset()
        assert off_f is not None and off_c is not None, f"{fx}: not contiguous: list its source files with --xp"
        assert np.all(np.diff(xsid) > 0), f"{fx}: not sorted by source_id"
        nx = len(xsid)
        j = np.clip(np.searchsorted(xsid, sid[rows]), 0, nx - 1)
        hit = (xsid[j] == sid[rows]) & (xf_i < 0)
        xf_i[hit], xr[hit] = k, j[hit]
        srcs.append((np.memmap(fx, np.float32, "r", off_f, (nx, 60)), np.memmap(fx, np.float32, "r", off_c, (nx, 60, 60))))
        print(f"XP {fx.name}: {hit.sum():,} rows", flush=True)
    assert np.all(xf_i >= 0), f"{np.sum(xf_i < 0)} stars missing from the XP files"

    def read_xp(sl):
        fl = np.empty((sl.stop - sl.start, 60), np.float32)
        cv = np.empty((sl.stop - sl.start, 60, 60), np.float32)
        for k, (mf, mcv) in enumerate(srcs):
            m = xf_i[sl] == k
            if m.any():
                fl[m], cv[m] = mf[xr[sl][m]], mcv[xr[sl][m]]
        return torch.as_tensor(fl), torch.as_tensor(cv)

    f64 = dict(dtype=torch.float64)
    E_map = A_["E_map"].astype(float)
    sR_all = np.maximum(a.sigma * np.abs(np.asarray(E_map, np.float64)), RHO_MIN)
    res_ = {k: np.full(n, np.nan) for k in ("rho", "rho_sd", "chi2", "chi2_0", "lnZ", "lnZ_0", "dE", "dE_0", "rho_cE")}
    t1 = time.time()
    for b0 in range(0, n, a.batch):
        sl = slice(b0, min(n, b0 + a.batch))
        flux, cov = read_xp(sl)

        def t(c):
            return torch.as_tensor(np.asarray(A_[c][sl], np.float64), **f64)
        E, m_u, s_u, sE, px = t("E_map"), t("m_u"), t("s_u"), t("sigma_E"), t("parallax")
        sR = torch.as_tensor(sR_all[sl], **f64)
        f, C = xf.prepare(flux, cov, px, E, G.A64)
        gg = torch.exp(m_u)
        f, C = f * gg[:, None], C * (gg * gg)[:, None, None]
        W, bad, Lc = whitener(C)
        qa = torch.ones_like(m_u) / cfg["sint_ms"] ** 2
        idx = torch.as_tensor(A_["ms_idx"][sl].astype(np.int64))
        hp = torch.as_tensor(A_["hot_pass"][sl].astype(bool)) if Gh is not None else torch.zeros(len(idx), dtype=torch.bool)
        i0 = torch.where(hp, 0, idx.clamp_min(0))                          # hot-pass rows index the hot grid
        T = G.ms64[i0]
        Fm = cfg["tcov_scale"] * G.msF[i0]
        if hp.any():
            T[hp] = Gh.ms64[idx[hp]]
            Fm[hp] = cfg["tcov_scale"] * Gh.msF[idx[hp]]
        T, Fm = T[:, None], Fm[:, None]
        a0, dE0, u0 = t("ms_a"), t("ms_dE"), m_u - t("ms_lnk")
        for rv in (False, True):
            th = torch.stack([a0, dE0] + ([torch.zeros_like(a0)] if rv else []) + [u0], -1)[:, None, :]
            mu = torch.tensor([1.0, 0.0] + ([0.0] if rv else []) + [0.0], **f64)
            Lam = prior_matrix(qa, 1 / sE ** 2, 1 / s_u ** 2, 1 / sR ** 2 if rv else None)
            res = refine(W, Lc, f, G.A64, T, None, th, Lam, mu, cfg["n_iter"], F1=Fm, lnk=True, B=B64 if rv else None)
            if rv:
                res_["rho"][sl] = res["theta"][:, 0, 2].numpy()
                res_["rho_sd"][sl] = res["rho_sd"][:, 0].numpy()
                res_["rho_cE"][sl] = res["rho_cE"][:, 0].numpy()
                res_["chi2"][sl] = res["chi2"][:, 0].numpy()
                res_["lnZ"][sl] = res["lnZ"][:, 0].numpy()
                res_["dE"][sl] = res["theta"][:, 0, 1].numpy()
            else:
                res_["chi2_0"][sl] = res["chi2"][:, 0].numpy()
                res_["lnZ_0"][sl] = res["lnZ"][:, 0].numpy()
                res_["dE_0"][sl] = res["theta"][:, 0, 1].numpy()
        if (b0 // a.batch) % 100 == 0:
            el = time.time() - t1
            print(f"{sl.stop:,}/{n:,}  {el:.0f} s  ({1e3 * el / sl.stop:.2f} ms/star)", flush=True)
    el = time.time() - t1
    print(f"refit {n:,} stars in {el:.0f} s ({1e3 * el / max(n, 1):.2f} ms/star, {a.threads} threads)", flush=True)

    E_rv = E_map + res_["dE"]
    Eok = np.where(E_rv > 0.05, E_rv, np.nan)
    RV = 3.1 + res_["rho"] / Eok
    RVe = res_["rho_sd"] / Eok
    d0 = res_["chi2_0"] - A_["ms_chi2"].astype(float)
    print(f"sanity (rho off vs the run's chi2): median |d chi2| {np.nanmedian(np.abs(d0)):.2e}, 99th pct "
          f"{np.nanpercentile(np.abs(d0), 99):.2e}" + (f"; hot-pass rows {int(np.sum(A_['hot_pass']))}" if hasp else ""), flush=True)
    C = fits.Column
    cl = [C("source_id", "K", array=sid[rows]), C("in_cat", "L", array=in_cat[rows]), C("in_rix", "L", array=in_rix[rows]),
          C("R_V", "E", array=RV.astype(np.float32)), C("R_V_err", "E", array=RVe.astype(np.float32)),
          C("flag_rv", "L", array=(E_rv > 0.5) & (RVe < 0.7 * a.sigma)),
          C("rho", "E", array=res_["rho"].astype(np.float32)), C("rho_sd", "E", array=res_["rho_sd"].astype(np.float32)),
          C("rho_cE", "E", array=res_["rho_cE"].astype(np.float32)), C("E_rv", "E", array=E_rv.astype(np.float32)),
          C("dE_rv", "E", array=res_["dE"].astype(np.float32)), C("dE_0", "E", array=res_["dE_0"].astype(np.float32)),
          C("dchi2", "E", array=(res_["chi2_0"] - res_["chi2"]).astype(np.float32)),
          C("dlnZ", "E", array=(res_["lnZ"] - res_["lnZ_0"]).astype(np.float32)),
          C("chi2_0_minus_run", "E", array=d0.astype(np.float32)),
          C("E_fit", "E", array=s["E_fit"].astype(np.float32)), C("bp_rp0_fit", "E", array=s["bp_rp0_fit"].astype(np.float32)),
          C("mg0_fit", "E", array=s["mg0_fit"].astype(np.float32)), C("gof_p_emp", "E", array=s["gof_p_emp"].astype(np.float32)),
          C("E_map", "E", array=E_map.astype(np.float32)),
          C("dust_map", "8A", array=np.char.strip(np.asarray(A_["dust_map"]).astype(str)))]
    if hasp:
        cl.append(C("hot_pass", "L", array=A_["hot_pass"].astype(bool)))
    new = add_cal({"E_rv": E_rv, "R_V_err": RVe, "rho_sd": res_["rho_sd"], "rho": res_["rho"]}, kL)
    cl += [C(k, "E", array=v) for k, v in new.items()]
    hdu = fits.BinTableHDU.from_columns(cl)
    for kk, v in (("RVERRFL", RV_ERR_FLOOR), ("F_GREY", F_GREY), ("RV_POP", RV_POP), ("FITTAB", Path(fitf).name),
                  ("MSGRID", Path(msg).name), ("HOTGRID", Path(hg).name if hg else ""),
                  ("XPFILES", ",".join(Path(x).name for x in xp_files)), ("SIGMA_RV", a.sigma), ("LAW", binfo["law"]),
                  ("MODE", binfo["mode"]), ("K_LOGL", round(kL, 5)), ("DAG_DRHO", round(dAG, 5)),
                  ("MS_PSTAR", round(1e3 * el / max(n, 1), 3)), ("THREADS", a.threads)):
        hdu.header[kk] = v
    hdu.writeto(out, overwrite=a.overwrite)
    write_sidecar(out, run_record(ROOT, vars(a), {"fit": a.fit, "select": a.select, "ms_grid": msg, "hot_grid": hg,
                                                  "curve": curve, "xp": xp_files},
                                  {"n": int(n), "n_cat": int(in_cat[rows].sum()), "seconds_refit": el, "k_logL": kL,
                                   "dA_G_drho": dAG, "fit_config": cfg, "snr_error": snr_err}))
    print("wrote", out, f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
