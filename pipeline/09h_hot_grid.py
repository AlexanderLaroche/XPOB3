"""
Step 9h: the IACOB hot grid of the hot second pass (xpob.hotpass): the release's calibrated template grid plus
124 empirical templates of IACOB / Holgado+25 O and B stars with spectroscopic labels.

The empirical grid has few members bluer than (BP-RP)_0 ~ -0.30 and no supergiants, so its hottest templates are
broad averages. The hot pass refits the hottest first-pass stars with this grid. Three stages:

  stars       the IACOB star table (xp-ob analysis/physpar/hot_iacob/sample.py): the 847 IACOB / Holgado+25 stars of
              the r3 test batch (calibration/iacob/stars_r3.txt; = the IACOB stars of the r2 fit sample fit_sample_r2_a540) with
              the spectroscopic labels of calibration/iacob/iacob_merged_h25.fits (Teff priority Holgado+25 >
              Holgado+20 > de Burgos+24 > Simon-Diaz+17; Gaia DR3 ids from SIMBAD), the fit inputs of release
              hot_frame (XP spectrum, parallax_ma22 / parallax_error_ext, photometry, RUWE, prior E) and flags:
              emission-line or composite spectral type, SB2/SB3 (de Burgos+23, Holgado+18 notes), Gaia NSS,
              membership of the step-8 mask. E_use = A_V,H25 / 2.779 where H25 gives A_V and d, else E_col = the E
              that brings BP-RP to the MIST v1 model colour at the spectroscopic (Teff, log g) through the
              SED-weighted band extinctions (0 for stars up to 0.06 mag bluer than the model); d_use = d_H25, else
              1000 / parallax.
  templates   the IACOB templates from the star table: Recipe v2 (xp-ob analysis/physpar/hot_iacob/
              build_templates.py --final --tag _v2 --de-max 0.08 --no-fallback --c-clip 0.15, variant V3sg):
                stars: spectroscopic Teff (not a lower limit), E_use and d_use finite, RUWE < 1.4, parallax S/N >= 5,
                  no emission-line or composite spectral type, no SB2/SB3, no Gaia NSS; H25 stars only where the
                  H25 A_V agrees with the star's colour (|E_h25 - E_col| <= 0.08); Gaia id from SIMBAD's DR3
                  identifier only. Set dw: classes V-III at Teff >= 20 kK; set sg: classes II-I at >= 10 kK.
                frame: each star dereddened with E_use (A_V,H25 / 2.779, else the model-colour E) and scaled to 10 pc
                  with d_use, exactly as step 9; (BP-RP)_0 and M_G,0 with SED-weighted band extinctions (the
                  r3.1 grid as SED library, xpob.bands.band_extinctions_sed_iter);
                groups: log-Teff bins, then consecutive runs of 4 stars (3-5) in M_G,0; a run wider than 1 mag is
                  cut at its largest gap, pieces with fewer than 3 stars dropped;
                curve-shape clip: a star whose R_V-direction residual about its template (Gordon+23 b(lambda),
                  calibration/g23_ab.txt) exceeds 0.15 and 3 sigma is dropped (the worst per template and pass,
                  regroup, up to 4 passes);
                template = member mean; covariance on step 9's footing with the member scatter and measurement
                  covariance POOLED over the set (3-5 stars cannot estimate their own): shape = a own + (1 - a) pool
                  (a = (n-1)/(n-1+20)), mean = pooled member covariance / n; kappa 0.02.
              Output (npz): the grid columns of the 124 rows (58 dw, then 66 sg), the labels (logteff, teff_sd, logg,
              logl, n_h25, E_mean, set, lc), each set's pooled shape scatter pool_<set> (the D2 term) and the member
              source_ids per template.
  grid        base grid + IACOB rows:
                rows: the template file's rows in the base grid's column types; if the base grid has the D8 covariance
                  form (meta TCOVFORM, step 9r --tcov d8), the IACOB rows are put in the same form: scatter x kappa_t
                  / KAPPA0, mean term / KAPPA0, kappa_t = the base's per-band kappa (meta KAPBANDS, KAPEDGES) at the
                  row's colour (xp-ob apply_d8_hot.py);
                D2 (--d2 SIG; r34: 0.02; Paper I Sec. 3.1): a fixed regulariser added to the IACOB rows' scatter,
                  (SIG^2 / KAPPA0) x the set's pooled shape scatter normalised to unit mean diagonal, i.e. SIG rms per
                  pixel after the fitter's kappa: not a calibrated error, so it is NOT rescaled by D8's kappa. It
                  is formed on the kappa = 0.02 rows (F0 = PSD(scatter + mean term), add = (F0 + term) - F0, stored in
                  float32 on those rows, as the research code's write_grid.py) and that float32 increment is
                  added unscaled to the D8 rows (xp-ob add_d2_on_d8.py);
                labels sidecar (<grid>.template_mass.npz): the base's step-9c sidecar for the base rows; for the IACOB
                  rows teff = the spectroscopic label, logl, logg, the evidence weight iacob = 1, iacob_sg, and as
                  placeholders mass, frac_age, dist, teff_cmd of the nearest base template with finite labels (metric
                  (BP-RP)_0 / 0.012, M_G,0 / 0.1); base rows get logl and logg from M_G,0, the MIST BC_G (log g = 4)
                  and the 9c mass (xp-ob append_rej3.py).

    python pipeline/09h_hot_grid.py stars --release r33 [--out STARS.npz] [--overwrite]
    python pipeline/09h_hot_grid.py templates --release r33 [--stars STARS.npz] [--out TEMPLATES.npz] [--overwrite]
    python pipeline/09h_hot_grid.py grid --release r34 [--base CAL.h5] [--templates TEMPLATES.npz] [--d2 SIG]
        [--out HOT_CAL.h5] [--overwrite]

Inputs: stars: calibration/iacob/ (iacob_merged_h25.fits, the IACOB / H25 VizieR tables merged and crossmatched
to Gaia DR3 by xp-ob analysis/catalog/fetch_iacob.py + xmatch_iacob.py on 2026-10-12/15; deburgos23.fits,
holgado18.fits for the SB2 flags; stars_r3.txt), and of release hot_frame (r31): xp_metadata, extinction_params,
xp_processed, ms_mask, the extinction curve and ms_grid_cal (SED library), plus the step-6c table the r3.1 grid was
built with (r33's ms_member_inputs extinction_params; only for the membership flag); calibration/mist_bc_gaia.npz
(MIST v1 BC table) and calibration/g23_ab.txt (Gordon+23 a, b of A(lambda)/A_V). templates: product "hot_stars".
grid: the release's ms_grid_cal and its .template_mass.npz (step 9c), hot_templates, hot_d2.
Outputs: hot_stars (stage stars); hot_templates (stage templates); hot_grid and <hot_grid stem>.template_mass.npz
(stage grid). CPU; stars reads the r3.1 metadata and spectra files once (~10 min), the others take seconds.
Check (2026-12-03, exact): stars reproduces xp-ob's sample.npz; templates the 124 IACOB rows of the r3.2 hot grid and
the research templates_{dw,sg}_v2.npz; grid the r3.2, r3.3 and r3.4 hot grids (ms_r3p1_a10b1c3_iacobV3sg_v2_cal.h5,
ms_af_rej3_iacobV3sg_v2_cal.h5, ms_af_rej3d8_iacobV3sg_v2_D2p0_cal.h5) and their sidecars.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402

KAPPA0 = 0.02
SETS = ("dw", "sg")
T_EDGES = {"dw": np.array([20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 43, 55]) * 1e3,
           "sg": np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35, 40, 55]) * 1e3}
LC = {"dw": ("V", "IV", "III"), "sg": ("II", "I")}
T_MIN = {"dw": 20e3, "sg": 10e3}
N_T, N_MIN, MAX_W = 4, 3, 1.0     # stars per template (3-5), minimum stars, largest M_G,0 range (mag)
NU0 = 20.0                        # step 9's shrinkage weight
MBOL_SUN = 4.74
R540 = 2.779
RECIPE_V2 = {"de_max": 0.08, "no_fallback": True, "emax": None, "c_clip": 0.15}
BC_FILE = ROOT / "calibration/mist_bc_gaia.npz"
G23_FILE = ROOT / "calibration/g23_ab.txt"
GRID_COLS = ("bp_rp", "mg", "bp_rp_bin", "mg_bin", "bp_rp_width", "mg_width", "mean_flux", "count", "scatter_frac",
             "mean_cov_frac", "kappa")
LAB_COLS = ("logteff", "teff_sd", "logg", "logl", "n_h25", "E_mean")
RELEASE_MEMBER_EXT = "data/extinction/extinction_params_r3.h5"    # the E of the r3.1 grid's members (flag only)


# ---------------------------------------------------------------------------------------------------------------
# stage stars
# ---------------------------------------------------------------------------------------------------------------
IACOB_DIR = ROOT / "calibration/iacob"
LOGG_FALLBACK = {"V": 4.0, "IV": 3.9, "III": 3.6, "II": 3.3, "I": 3.0, "": 3.8}


def rows_by_id(path, ids, cols=None):
    """Rows (structured array) of an astropy HDF5 table for the sorted ids, every id required."""
    import h5py
    with h5py.File(path, "r") as h:
        d = h["__astropy_table__"]
        s = d.fields(["source_id"])[:]["source_id"]
        o = np.argsort(s)
        k = o[np.clip(np.searchsorted(s[o], ids), 0, len(o) - 1)]
        assert np.array_equal(s[k], ids), path
        r = np.argsort(k)
        a = d[np.sort(k)] if cols is None else d.fields(cols)[np.sort(k)]
    out = np.empty_like(a)
    out[r] = a
    return out


def norm_name(s):
    import re
    return re.sub(r"\s+", "", str(s)).upper()


def model_colour(teff, logg):
    """(BP-RP)_0 of the MIST v1 BC table at (Teff, log g) (linear in log Teff, log g)."""
    from scipy.interpolate import griddata
    z = np.load(BC_FILE)
    pts = np.c_[np.log10(z["Teff"]), z["logg"]]
    col = -(z["Gaia_BP_EDR3"] - z["Gaia_RP_EDR3"])
    return griddata(pts, col, np.c_[np.log10(teff), logg], method="linear")


def stage_stars(a, rel):
    import re
    import h5py
    from astropy.table import Table
    from xpob.bands import _sed_lookup, sed_tables
    out = Path(a.out) if a.out else xio.product("hot_stars", a.release)
    if out is None:
        raise SystemExit(f"release {a.release} has no hot_stars: pass --out")
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    fr = rel["hot_frame"]
    ia = np.sort(np.loadtxt(IACOB_DIR / "stars_r3.txt", dtype=np.int64))
    t = Table.read(IACOB_DIR / "iacob_merged_h25.fits")
    t = t[np.asarray(t["source_id"], np.int64) > 0]
    _, first = np.unique(np.asarray(t["source_id"], np.int64), return_index=True)
    t = t[first]
    t = t[np.isin(np.asarray(t["source_id"], np.int64), ia)]
    sid = np.asarray(t["source_id"], np.int64)
    assert np.array_equal(sid, ia), "every star of the list must be in the IACOB table"
    print(f"{len(sid)} IACOB stars; reading the {fr} inputs", flush=True)
    meta = rows_by_id(xio.product("xp_metadata", fr), sid)
    ext = rows_by_id(xio.product("extinction_params", fr), sid, ["source_id", "E_param", "E_param_error", "dust_map"])
    ext3 = rows_by_id(ROOT / RELEASE_MEMBER_EXT, sid, ["source_id", "E_param"])
    with h5py.File(xio.product("xp_processed", fr), "r") as h:
        xid = h["source_id"][:]
        o = np.argsort(xid)
        k = o[np.searchsorted(xid[o], sid)]
        assert np.array_equal(xid[k], sid)
        s = np.argsort(k)
        flux = np.empty((len(k), 60), np.float32)
        cov = np.empty((len(k), 60, 60), np.float32)
        flux[s] = h["flux"][k[s]]
        cov[s] = h["flux_covariance"][k[s]]

    S = lambda c: np.char.strip(np.asarray(t[c]).astype(str))            # noqa: E731
    teff = np.asarray(t["teff"], float)
    logg = np.asarray(t["logg"], float)
    lgh = np.asarray(t["logg_h25"], float)
    logg = np.where(np.isfinite(lgh), lgh, logg)
    lc, spt = S("lum_class"), S("spt")
    logg_use = np.where(np.isfinite(logg), logg, [LOGG_FALLBACK[x] for x in lc])
    o = dict(
        source_id=sid, flux=flux, cov=cov,
        parallax=meta["parallax_ma22"].astype(float), parallax_error=meta["parallax_error_ext"].astype(float),
        phot_g=meta["phot_g_mean_mag"].astype(float),
        bp_rp=(meta["phot_bp_mean_mag"] - meta["phot_rp_mean_mag"]).astype(float),
        ruwe=meta["ruwe"].astype(float), l=meta["l"].astype(float), b=meta["b"].astype(float),
        E_map=ext["E_param"].astype(float), sigma_E_map=ext["E_param_error"].astype(float),
        dust_map=np.char.strip(ext["dust_map"].astype(str)), E_map_r3=ext3["E_param"].astype(float),
        teff=teff, e_teff=np.asarray(t["e_teff"], float), teff_limit=np.asarray(t["teff_limit"], bool),
        logg=logg, logg_use=logg_use, lum_class=lc, spt=spt, cat=S("cat"), name=S("name"),
        av_h25=np.asarray(t["av_h25"], float), e_av_h25=np.asarray(t["e_av_h25"], float),
        d_h25=np.asarray(t["d_h25"], float), logl_h25=np.asarray(t["logl_h25"], float),
        e_logl_h25=np.asarray(t["e_logl_h25"], float), sb_h25=S("sb_h25"),
        id_fallback=S("gaia_src") != "simbad_dr3")
    o["E_h25"] = o["av_h25"] / R540
    o["has_h25"] = np.isfinite(o["E_h25"]) & np.isfinite(o["d_h25"]) & (o["d_h25"] > 0)
    nss = np.asarray(meta["non_single_star"]) if "non_single_star" in meta.dtype.names else np.zeros(len(sid), int)
    o["nss"] = np.asarray(nss, int) > 0
    clean = np.array([x.replace("Nwk", "").replace("N-weak", "").replace("var", "").replace("_He", "") for x in spt])
    o["emission"] = np.array([bool(re.search(r"e", x)) for x in clean])
    o["composite"] = np.array([bool(re.search(r"\+\s*[OB]\d", x)) for x in spt])
    d23 = Table.read(IACOB_DIR / "deburgos23.fits")
    bad23 = {norm_name(n) for n, f in zip(d23["SimbadName"], np.asarray(d23["SB2+"]).astype(str))
             if "SB2" in f or "SB3" in f} | \
            {norm_name(n) for n, f in zip(d23["Name"], np.asarray(d23["SB2+"]).astype(str)) if "SB2" in f or "SB3" in f}
    h18 = Table.read(IACOB_DIR / "holgado18.fits")
    bad18 = {norm_name(n) for n, x, y in zip(h18["Target"], np.asarray(h18["Notes"]).astype(str),
                                             np.asarray(h18["OWNNote"]).astype(str)) if "SB2" in x or "SB2" in y}
    o["sb2"] = np.array([bool({norm_name(x), norm_name(y)} & (bad23 | bad18))
                         for x, y in zip(S("name"), S("simbad_name"))])
    with h5py.File(xio.product("ms_mask", fr), "r") as h:
        d = h["__astropy_table__"]
        msid = d.fields("source_id")[:]
        k = np.clip(np.searchsorted(msid, sid), 0, len(msid) - 1)
        if not np.all(msid[1:] >= msid[:-1]):
            oo = np.argsort(msid)
            k = oo[np.clip(np.searchsorted(msid[oo], sid), 0, len(msid) - 1)]
        hit = msid[k] == sid
        sm, c0m, mgm = np.zeros(len(sid), bool), np.full(len(sid), np.nan), np.full(len(sid), np.nan)
        for j in np.nonzero(hit)[0]:
            r = d[int(k[j])]
            sm[j], c0m[j], mgm[j] = bool(r["SINGLE_MS"]), r["BP_RP_0"], r["M_G_0"]
    o["prod_member"] = sm & (o["E_map_r3"] < 0.65)
    o["mask_bp_rp0"], o["mask_mg0"] = c0m, mgm
    c_mod = model_colour(teff, np.clip(logg_use, 2.0, 5.0))
    cen, grid, tab = sed_tables(xio.product("extinction_curve", fr), xio.product("ms_grid_cal", fr))
    Eg = np.arange(0.0, 8.0, 0.001)
    Ec = np.full(len(sid), np.nan)
    for i in range(len(sid)):
        if np.isfinite(c_mod[i] + o["bp_rp"][i]):
            A = _sed_lookup(Eg, np.full_like(Eg, c_mod[i]), cen, grid, tab)
            dc = o["bp_rp"][i] - c_mod[i]
            Ec[i] = 0.0 if -0.06 <= dc < 0 else np.interp(dc, A["A_BP"] - A["A_RP"], Eg, left=np.nan, right=np.nan)
    o["c_model"], o["E_col"] = c_mod, Ec
    o["E_use"] = np.where(o["has_h25"], o["E_h25"], Ec)
    o["d_use"] = np.where(o["has_h25"], o["d_h25"], 1000.0 / o["parallax"])
    o["poe"] = o["parallax"] / o["parallax_error"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **o)
    print(f"wrote {out}: {len(sid)} stars, {o['has_h25'].sum()} with H25 A_V and d; flags: emission "
          f"{o['emission'].sum()}, composite {o['composite'].sum()}, SB2/SB3 {o['sb2'].sum()}, NSS {o['nss'].sum()}, "
          f"step-8 members {o['prod_member'].sum()}")


# ---------------------------------------------------------------------------------------------------------------
# stage templates
# ---------------------------------------------------------------------------------------------------------------
def bc_g():
    """BC_G(log Teff) of the MIST v1 table at log g = 4."""
    z = np.load(BC_FILE)
    m = z["logg"] == 4.0
    o = np.argsort(z["Teff"][m])
    lt, bc = np.log10(z["Teff"][m][o]), z["Gaia_G_EDR3"][m][o]
    return lambda logt: np.interp(logt, lt, bc)


def rv_direction():
    """d ln flux per unit A_V (1/R_V - 1/3.1) on the XP sampling (Gordon+23 b(lambda); the curve stays R_V = 3.1)."""
    lam, _, b = np.loadtxt(G23_FILE).T
    return np.interp(xio.SAMPLING.astype(float), lam, b) * np.log(10.0) / 2.5


def usable(S, opt):
    m = (np.isfinite(S["teff"]) & ~S["teff_limit"] & np.isfinite(S["E_use"]) & np.isfinite(S["d_use"])
         & (S["d_use"] > 0) & (S["ruwe"] < 1.4) & (S["poe"] >= 5) & ~S["emission"] & ~S["composite"]
         & ~S["sb2"] & ~S["nss"])
    if opt["de_max"] is not None:
        m &= ~(S["has_h25"] & ~(np.abs(S["E_h25"] - S["E_col"]) <= opt["de_max"]))
    if opt["no_fallback"]:
        m &= ~S["id_fallback"]
    if opt["emax"] is not None:
        m &= S["E_use"] <= opt["emax"]
    return m


def star_frame(S, A, curve, sed_grid):
    """Dereddened 10 pc spectra and covariances, (BP-RP)_0 and M_G,0 of every star (NaN-safe for unused ones)."""
    from xpob.bands import band_extinctions_sed_iter
    E = np.where(np.isfinite(S["E_use"]), S["E_use"], 0.0)
    d = np.where(np.isfinite(S["d_use"]) & (S["d_use"] > 0), S["d_use"], 1000.0)
    g = (d / 10.0) ** 2
    e = np.exp(A[None, :] * E[:, None])
    f = S["flux"].astype(float) * g[:, None] * e
    C = S["cov"].astype(float) * (g ** 2)[:, None, None] * e[:, :, None] * e[:, None, :]
    ax = band_extinctions_sed_iter(E, S["bp_rp"], curve, sed_grid)
    c0 = S["bp_rp"] - (ax["A_BP"] - ax["A_RP"])
    mg0 = S["phot_g"] - ax["A_G"] + 5 - 5 * np.log10(d)
    return f, C, c0, mg0


def group(teff, mg0, idx, edges):
    """Star groups: log-Teff bins (a bin with fewer than N_MIN stars merged into the next cooler one, the coolest
    into the next hotter), then consecutive runs of N_T in M_G,0; runs wider than MAX_W cut at the largest gap."""
    bins = [list(idx[(teff[idx] >= lo) & (teff[idx] < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    for b in range(len(bins) - 1, 0, -1):
        if 0 < len(bins[b]) < N_MIN:
            bins[b - 1] += bins[b]
            bins[b] = []
    if 0 < len(bins[0]) < N_MIN:
        nxt = next((b for b in range(1, len(bins)) if bins[b]), None)
        if nxt is not None:
            bins[nxt] += bins[0]
            bins[0] = []
    groups = []
    for k in bins:
        k = np.array(k, int)
        if len(k) < N_MIN:
            continue
        k = k[np.argsort(mg0[k])]
        todo = [list(x) for x in np.array_split(k, max(1, len(k) // N_T))]
        while todo:
            g = todo.pop(0)
            if len(g) < N_MIN:
                continue
            if np.ptp(mg0[g]) <= MAX_W:
                groups.append(g)
                continue
            j = int(np.argmax(np.diff(mg0[g]))) + 1
            todo = [g[:j], g[j:]] + todo
    return groups


def psd_one(M):
    ev, U = np.linalg.eigh(0.5 * (M + M.T))
    return (U * np.clip(ev, 0, None)) @ U.T


def covariances(f, C, groups, A):
    """(shape, mean, pooled shape, pooled member covariance) of the groups (module docstring)."""
    L = len(A)
    Q, _ = np.linalg.qr(np.stack([np.ones(L), A], 1))
    P = np.eye(L) - Q @ Q.T
    own, Sp, Np, w = [], np.zeros((L, L)), np.zeros((L, L)), 0.0
    for g in groups:
        n = len(g)
        m = f[g].mean(0)
        r = f[g] / m - 1.0
        S_t = r.T @ r / max(n - 1, 1)
        N_t = (C[g] / np.outer(m, m)).mean(0)
        own.append(psd_one(P @ (S_t - N_t) @ P))
        Sp += (n - 1) * S_t
        Np += (n - 1) * N_t
        w += n - 1
    Sp, Np = Sp / w, Np / w
    pool = psd_one(P @ (Sp - Np) @ P)
    n = np.array([len(g) for g in groups], float)
    a = (n - 1) / (n - 1 + NU0)
    shape = a[:, None, None] * np.array(own) + (1 - a)[:, None, None] * pool
    mean = Sp[None] / n[:, None, None]
    return shape, mean, pool, Sp


def rv_terms(f, C, groups, A, pool_diag, B):
    """Per star: coefficient c of B in ln(f_star / f_template) = a + b A + c B (weighted least squares) and its error."""
    out = {}
    X = np.stack([np.ones(len(A)), A, B], 1)
    for g in groups:
        m = f[g].mean(0)
        for i in g:
            y = np.log(f[i] / m)
            W = 1.0 / (np.diag(C[i]) / f[i] ** 2 + pool_diag)
            N = X.T @ (W[:, None] * X)
            out[i] = (np.linalg.solve(N, X.T @ (W * y))[2], np.sqrt(np.linalg.inv(N)[2, 2]))
    return out


def build_set(S, which, frame, A, opt, kappa=KAPPA0):
    """Templates of one set: (grid columns dict, labels dict, groups, pool, n_clip)."""
    f, C, c0, mg0 = frame
    idx = np.nonzero(usable(S, opt) & np.isin(S["lum_class"], LC[which]) & (S["teff"] >= T_MIN[which]))[0]
    groups = group(S["teff"], mg0, idx, T_EDGES[which])
    shape, mean, pool, _ = covariances(f, C, groups, A)
    n_clip = 0
    if opt["c_clip"] is not None:
        B = rv_direction()
        for _ in range(4):
            cc = rv_terms(f, C, groups, A, np.diag(pool), B)
            bad = [i for i, (c, e) in cc.items() if abs(c) > opt["c_clip"] and abs(c) > 3 * e]
            if not bad:
                break
            worst = {}
            for g in groups:
                gb = [i for i in g if i in bad]
                if gb:
                    worst[max(gb, key=lambda i: abs(cc[i][0]))] = 1
            n_clip += len(worst)
            idx = np.array([i for i in idx if i not in worst])
            groups = group(S["teff"], mg0, idx, T_EDGES[which])
            shape, mean, pool, _ = covariances(f, C, groups, A)
    bc = bc_g()
    logl_star = np.where(np.isfinite(S["logl_h25"]), S["logl_h25"], (MBOL_SUN - mg0 - bc(np.log10(S["teff"]))) / 2.5)
    t = {"bp_rp": np.array([c0[g].mean() for g in groups]), "mg": np.array([mg0[g].mean() for g in groups])}
    t["bp_rp_bin"], t["mg_bin"] = np.round(t["bp_rp"], 3), np.round(t["mg"], 3)
    t["bp_rp_width"] = np.array([np.ptp(c0[g]) for g in groups])
    t["mg_width"] = np.array([np.ptp(mg0[g]) for g in groups])
    t["mean_flux"] = np.array([f[g].mean(0) for g in groups])
    t["count"] = np.array([len(g) for g in groups], np.int64)
    s = kappa / KAPPA0
    t["scatter_frac"] = (shape * s).astype(np.float32)
    t["mean_cov_frac"] = (mean * s).astype(np.float32)
    t["kappa"] = np.full(len(groups), kappa, np.float64)
    lab = {"logteff": np.array([np.log10(S["teff"][g]).mean() for g in groups]),
           "teff_sd": np.array([np.std(S["teff"][g]) for g in groups]),
           "logg": np.array([np.nanmean(S["logg_use"][g]) for g in groups]),
           "logl": np.array([np.nanmean(logl_star[g]) for g in groups]),
           "n_h25": np.array([int(S["has_h25"][g].sum()) for g in groups]),
           "E_mean": np.array([S["E_use"][g].mean() for g in groups]),
           "set": np.array([which] * len(groups)),
           "lc": np.array(["/".join(f"{c}:{int(np.sum(S['lum_class'][g] == c))}" for c in LC[which]
                                    if np.sum(S["lum_class"][g] == c)) for g in groups])}
    return t, lab, groups, pool, n_clip


def stage_templates(a, rel):
    out = Path(a.out) if a.out else xio.product("hot_templates", a.release)
    stars = Path(a.stars) if a.stars else xio.product("hot_stars", a.release)
    if out is None or stars is None:
        raise SystemExit(f"release {a.release} has no hot_templates / hot_stars: pass --out / --stars")
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    S = dict(np.load(stars, allow_pickle=False))
    frame_rel = rel["hot_frame"]
    curve = xio.product("extinction_curve", frame_rel)
    sed_grid = xio.product("ms_grid_cal", frame_rel)
    A = xio.load_extinction_curve(curve)
    frame = star_frame(S, A, curve, sed_grid)
    parts = {w: build_set(S, w, frame, A, RECIPE_V2) for w in SETS}
    res = {c: np.concatenate([parts[w][0][c] for w in SETS]) for c in GRID_COLS}
    res.update({c: np.concatenate([parts[w][1][c] for w in SETS]) for c in LAB_COLS + ("set", "lc")})
    for w in SETS:
        _, _, groups, pool, n_clip = parts[w]
        res[f"pool_{w}"] = pool
        res[f"members_{w}"] = np.array([S["source_id"][g].tolist() + [0] * (8 - len(g)) for g in groups], np.int64)
        print(f"set {w}: {len(groups)} templates from {sum(len(g) for g in groups)} stars "
              f"(curve-shape clip removed {n_clip})")
    res["recipe"] = np.array(str(RECIPE_V2))
    res["stars"] = np.array(stars.name)
    res["frame"] = np.array(f"{frame_rel}: {Path(curve).name}, SED grid {Path(sed_grid).name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **res)
    print(f"wrote {out}: {len(res['count'])} IACOB templates")


# ---------------------------------------------------------------------------------------------------------------
# stage grid
# ---------------------------------------------------------------------------------------------------------------
def psd_batch(F):
    ev, U = np.linalg.eigh(0.5 * (F + np.swapaxes(F, -1, -2)))
    return (U * np.clip(ev, 0, None)[..., None, :]) @ np.swapaxes(U, -1, -2)


def kappa_of(col, kband, edges):
    cen = 0.5 * (edges[1:] + edges[:-1])
    return np.exp(np.interp(col, cen, np.log(kband)))


def d2_increment(sc, mc, sets, pools, sig):
    """D2's float32-stored increment of the kappa = 0.02 rows' scatter_frac (module docstring)."""
    F0 = psd_batch(np.asarray(sc, np.float32).astype(float) + np.asarray(mc, np.float32).astype(float))
    Fv = F0.copy()
    for w in SETS:
        Pi = pools[w] / np.mean(np.diag(pools[w]))
        m = sets == w
        fac = (sig ** 2 / KAPPA0) * np.ones(m.sum())
        Fv[m] += fac[:, None, None] * Pi[None]
    add = Fv - F0
    sc_d2 = (np.asarray(sc).astype(float) + add).astype(np.float32)
    return sc_d2.astype(float) - np.asarray(sc).astype(float)


def sidecar(base_side, base, hot, lab):
    """Labels sidecar for base rows + IACOB rows (module docstring)."""
    n0 = len(base)
    pc, pm = np.asarray(base["bp_rp"], float), np.asarray(base["mg"], float)
    okb = np.isfinite(base_side["mass"]) & np.isfinite(base_side["teff"]) & np.isfinite(pc) & np.isfinite(pm)
    cand = np.nonzero(okb)[0]
    hc, hm = np.asarray(hot["bp_rp"], float), np.asarray(hot["mg"], float)
    near = np.array([cand[np.argmin(((pc[cand] - c) / 0.012) ** 2 + ((pm[cand] - m) / 0.1) ** 2)]
                     for c, m in zip(hc, hm)], int)
    hot_vals = {"bp_rp": hc, "mg": hm, "count": np.asarray(hot["count"]), "mg_bin": np.asarray(hot["mg_bin"], float),
                "teff": 10 ** np.asarray(lab["logteff"], float), "inside": np.zeros(len(hc), bool),
                "edge": np.array(["iacob"] * len(hc))}
    out = {}
    for k in base_side.files:
        v = base_side[k]
        if v.ndim == 1 and len(v) == n0:
            add = v[near] if k in ("mass", "frac_age", "dist") else hot_vals[k]
            out[k] = np.concatenate([v, np.asarray(add).astype(v.dtype)])
        else:
            out[k] = v
    out["teff_cmd"] = np.concatenate([base_side["teff"], base_side["teff"][near]])
    out["logteff"] = np.log10(out["teff"])
    out["iacob"] = np.r_[np.zeros(n0), np.ones(len(hc))]
    out["iacob_sg"] = np.r_[np.zeros(n0), (np.asarray(lab["set"]) == "sg").astype(float)]
    bc = bc_g()
    with np.errstate(invalid="ignore", divide="ignore"):
        pl = (MBOL_SUN - pm - bc(np.log10(base_side["teff"]))) / 2.5
        pg = 4.438 + np.log10(base_side["mass"]) - pl + 4 * np.log10(base_side["teff"] / 5772.0)
    out["logl"] = np.r_[pl, np.asarray(lab["logl"], float)]
    out["logg"] = np.r_[pg, np.asarray(lab["logg"], float)]
    for k in ("teff", "logteff", "logl", "logg", "mass", "frac_age", "dist", "teff_cmd"):
        assert np.isfinite(out[k][n0:]).all(), k
    return out


def stage_grid(a, rel):
    from astropy.table import Table, vstack
    base_p = Path(a.base) if a.base else xio.product("ms_grid_cal", a.release)
    tmpl_p = Path(a.templates) if a.templates else xio.product("hot_templates", a.release)
    out = Path(a.out) if a.out else xio.product("hot_grid", a.release)
    sig = a.d2 if a.d2 is not None else rel.get("hot_d2")
    if out is None or tmpl_p is None:
        raise SystemExit(f"release {a.release} has no hot_grid / hot_templates: pass --out / --templates")
    side_out = out.with_suffix(".template_mass.npz")
    for p in (out, side_out):
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists; pass --overwrite to replace it")
    base = Table.read(base_p)
    n0 = len(base)
    z = np.load(tmpl_p, allow_pickle=False)
    hot = Table({c: z[c] for c in GRID_COLS})
    for c in base.colnames:
        hot[c] = np.asarray(hot[c]).astype(np.asarray(base[c]).dtype)
    hot = hot[base.colnames]
    sets = np.asarray(z["set"]).astype(str)
    lab = {c: z[c] for c in LAB_COLS}
    lab["set"] = sets
    sc0, mc0 = np.asarray(hot["scatter_frac"]), np.asarray(hot["mean_cov_frac"])     # kappa = 0.02 rows
    d8 = str(base.meta.get("TCOVFORM", "")).startswith("kappa_t S_t + M_t")
    note = []
    if d8:
        kb = np.array([float(x) for x in base.meta["KAPBANDS"].split(",")])
        edges = np.array([float(x) for x in base.meta["KAPEDGES"].split(",")])
        s_old = (np.asarray(hot["kappa"], float) / KAPPA0)[:, None, None]
        S, M = sc0.astype(float) / s_old, mc0.astype(float) / s_old
        kt = kappa_of(np.asarray(hot["bp_rp"], float), kb, edges)
        hot["scatter_frac"] = (S * (kt / KAPPA0)[:, None, None]).astype(np.float32)
        hot["mean_cov_frac"] = (M / KAPPA0).astype(np.float32)
        hot["kappa"] = kt
        note.append("IACOB rows in the base's D8 form (kappa_t of its bands at their colour)")
    if sig:
        T = d2_increment(sc0, mc0, sets, {w: z[f"pool_{w}"] for w in SETS}, sig)
        hot["scatter_frac"] = (np.asarray(hot["scatter_frac"]).astype(float) + T).astype(np.float32)
        note.append(f"D2: IACOB rows + ({sig:g}^2/{KAPPA0:g}) x unit-diagonal pooled shape scatter of the set, "
                    "formed on the kappa = 0.02 rows and added unscaled")
    t = vstack([base, hot], metadata_conflicts="silent")
    t.meta.clear()
    t.meta.update(base.meta)
    t.meta.update({"HOTIACOB": "IACOB templates dw+sg, all stars, kappa [0.02, 0.02]", "NPROD": n0, "NHOT": len(hot),
                   "PRODGRID": base_p.name, "HOTFROM": tmpl_p.name, "HOTBUILD": "pipeline/09h_hot_grid.py",
                   "HOTNOTE": "; ".join(note) or "IACOB rows as built (kappa 0.02)"})
    if sig:
        t.meta["IACOBREG"] = f"D2: sig {sig:g}"
    side = sidecar(np.load(base_p.with_suffix(".template_mass.npz"), allow_pickle=True), base, hot, lab)
    side["grid"] = np.array(str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, serialize_meta=True, compression="lzf", chunks=True, overwrite=a.overwrite)
    np.savez(side_out, **side)
    print(f"wrote {out}: {n0} base rows ({base_p.name}) + {len(hot)} IACOB rows; " + ("; ".join(note) or "as built"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("stars", help="the IACOB star table")
    p.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    p.add_argument("--out", default=None, help="default: the release's hot_stars")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("templates", help="IACOB templates from the IACOB star table")
    p.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    p.add_argument("--stars", default=None, help="IACOB star table (default: the release's hot_stars)")
    p.add_argument("--out", default=None, help="default: the release's hot_templates")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("grid", help="base grid + IACOB rows (D8 form if the base has it, D2 term)")
    p.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    p.add_argument("--base", default=None, help="base calibrated grid (default: the release's ms_grid_cal)")
    p.add_argument("--templates", default=None, help="stage templates' output (default: the release's hot_templates)")
    p.add_argument("--d2", type=float, default=None, help="D2 regulariser rms per pixel (default: the release's hot_d2)")
    p.add_argument("--out", default=None, help="default: the release's hot_grid")
    p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    {"stars": stage_stars, "templates": stage_templates, "grid": stage_grid}[a.stage](a, rel)


if __name__ == "__main__":
    main()
