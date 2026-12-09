"""
Selection: turn a fit catalogue into model posteriors, goodness-of-fit and
sample flags. Separate from fitting; nothing here changes the fit.

    python -m xpob.select runs/<run>.fits --out runs/<run>_select.fits
           [--prior 1,1] [--p-min 0.8] [--gof-pmin 1e-3] [--gof-ref gof_ref.npz]
           [--thresholds thresholds.json]

Per star:
  P_ms, P_msms   posterior of each model from lnZ_model (marginalised over
                 templates) and model priors (--prior, default equal).
  best_model     argmax posterior; P_best; log10 odds best vs the other model.
  gof_p          chi2 survival probability of the best model's fit
                 (dof = 60 - n_par).
  gof_p_emp      with --gof-ref (step 14): empirical p of the best model's
                 chi2 among held-out template members of the same
                 (BP-RP)_0 x G cell (xpob.gof); chi2_58 is not the member
                 distribution, so this replaces gof_p in the secure flags.
  secure_<m>     best == m, P_m >= p_min and GOF p >= gof_pmin (gof_p_emp
                 when --gof-ref is given, else gof_p). Not calibrated: P_m is
                 the probability column, secure_<m> a convenience cut.
  detected_msms  (with --thresholds; default: the release's "thresholds") the
                 calibrated binary detection of step 13
                 (pipeline/13_thresholds.py; xpob.holdout.detected): best by
                 evidence == msms, log10_odds_msms = log10 Z_MSMS/Z_MS > T_msms,
                 GOF p >= its gof_min (the GOF step 13 used: empirical needs
                 --gof-ref) and msms_secfrac >= its secfrac_min. T_msms is the
                 step-13 T* of the star's bp_rp0_fit bin; step 13 calibrates on
                 the same colour (select.fitted_colour) and its end bins are
                 open, so every star with a finite bp_rp0_fit has a T*. The
                 false-positive / completeness numbers of the thresholds file
                 describe this column.

  candidate_msms (--msms-candidate, off by default; r3.3) the same rule as
                 detected_msms at the looser step-13 threshold T_msms_cand of
                 the star's bin (13_thresholds.py --fp-msms-cand: 10% member
                 false positives, bins at (BP-RP)_0 >= -0.1 only; NaN, never a
                 candidate, elsewhere). The null holds real binaries, so that
                 rate is not a purity.
  Single-model runs (a fit table fitted with --models ms, header MODELS):
                 the columns of the one model only; log10_odds is NaN, there
                 are no detections, and ms_fit_ok has no MS+MS test.

Quintana-style flags (Q25: arXiv:2503.08286, Q26: arXiv:2607.07068); flags,
not cuts, so any combination can be applied downstream:
  dist_kpc, within_5kpc   1/parallax (the fit's parallax)
  d_kpc                   median distance d (step 5 r_med)
  bp_rp, bp_rp0, mg0      observed colour; dereddened colour / M_G (step 7 A_X), M_G,0 at
                          the median distance d
  mg0_r84                 M_G,0 (step 7 A_X) at the 84th-percentile distance r_84
                          (step 5 r_hi), as the step-7b candidate cuts; reproduces
                          the cut, not a catalogue column
  cstar, sigma_cstar, cstar_ok
                          corrected BP/RP excess C* = C - f(BP-RP) (Riello+21
                          Table 2) and sigma_C*(G) = 0.0059898 +
                          8.817481e-12 G^7.618399 (Eq. 18); ok if |C*| < 3 sigma
  ob_colour               (BP-RP)_0 < OB_BPRP0_MAX with the map extinction (step 7)
  ob_template             same threshold on the best single-MS template's
                          (BP-RP)_0 label
  ms_fit_ok               single-MS fit usable: finite ms_dE and not a failed
                          refinement (ms_chi2 > 10x the MS+MS chi2 and > 1000)
  E_fit, E_from_fit       E_map + ms_dE_marg (the evidence-weighted dE over the
                          refined candidates; ms_dE of the best template where
                          that is not finite) where ms_fit_ok, else E_map.
  A_G_fit, A_BP_fit, A_RP_fit
                          band extinctions from E_fit (below); stored so A_X need not be
                          back-derived from mg0_fit and a distance
  bp_rp0_fit, mg0_fit     as bp_rp0, mg0 with band extinctions from E_fit,
                          weighted by the intrinsic SED at the colour solved from
                          the observed colour, the SED library of the MS grid the
                          fit used interpolated in colour (header MSGRIDP;
                          xpob.bands.band_extinctions_sed_solve; photon-counting
                          passbands, F_lam lam S). Continuous in colour, so the
                          template lattice leaves no stripes in the CMD.
                          Systematic: SED extrapolation below 392 nm, 0.02-0.04
                          mag in E(BP-RP) at E = 1-2.
  ob_classifiable         E_from_fit, E_fit <= E_FIT_MAX (5) and single-MS
                          chi2/dof <= MS_CHI2DOF_MAX (100)
  sfd_only                the extinction prior came from SFD (step 6's last
                          resort: a 2D total column, i.e. an upper limit).
                          Low-confidence flag, not a cut.
  ob_colour_fit           bp_rp0_fit < OB_BPRP0_MAX and ob_classifiable: the
                          catalogue's OB flag. Stars that are not classifiable
                          are unclassified, not "not OB".
  flag_E_unvalidated      DECaPS sightline and step-6 map E (E_param_step6) > HIE_EMIN:
                          the domain where the fitted E could not be validated
                          against spectroscopic samples or clusters.
  flag_hiE_decaps         its hot-fit subset (ob_colour_fit or ob_template): uncertain
                          E_fit, colour, Teff and model preference.
  flag_red_edge           (releases with a "red_edge" colour, or --red-edge) E_from_fit
                          and bp_rp0_fit >= red_edge: outside the fit sample's colour
                          limit (step 7c cuts the map colour at 0.5), where the sample is
                          incomplete and the MS grid ends (F/G stars, subgiants, giants,
                          binaries on the reddest templates). A flag; nothing else changes.
"""

import argparse
from pathlib import Path

import numpy as np

from .holdout import MODELS            # ("ms", "msms")
# Data-constrained parameters per model (amplitude(s) x distance factor, dE):
# the fitted u = ln k is degenerate with the amplitudes, so it adds none.
NPAR = {"ms": 2, "msms": 3}
N_PIX = 60
OB_BPRP0_MAX = -0.09     # OB colour threshold on (BP-RP)_0
E_FIT_MAX = 5.0          # ob_classifiable: sane fitted extinction (A_V ~ 13)
MS_CHI2DOF_MAX = 100.0   # ob_classifiable: single-MS chi2/dof


def excess_correction(bp_rp):
    """Riello+21 Table 2: expected flux excess f(BP-RP) for good photometry."""
    x = np.asarray(bp_rp, float)
    return np.select(
        [x < 0.5, x < 4.0],
        [1.154360 + 0.033772 * x + 0.032277 * x ** 2,
         1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3],
        1.057572 + 0.140537 * x)


def sigma_cstar(g):
    """Riello+21 Eq. 18: 1-sigma scatter of C* as a function of G."""
    return 0.0059898 + 8.817481e-12 * np.asarray(g, float) ** 7.618399


def posteriors(lnZ, prior):
    """lnZ (n_models, N) -> posterior probabilities (n_models, N)."""
    lp = lnZ + np.log(np.asarray(prior, float) / np.sum(prior))[:, None]
    lp = np.where(np.isfinite(lp), lp, -np.inf)
    m = np.max(lp, axis=0)
    w = np.exp(lp - np.where(np.isfinite(m), m, 0.0))
    return w / np.where(w.sum(0) > 0, w.sum(0), np.nan)


HIE_MAP, HIE_EMIN = "DECaPS", 2.0      # flag_E_unvalidated, flag_hiE_decaps


def load_thresholds(path):
    """Step-13 thresholds JSON (pipeline/13_thresholds.py) with its path."""
    import json
    d = json.loads(Path(path).read_text())
    d["path"] = str(path)
    return d


def fit_models(fit):
    """The models a fit table holds: header MODELS (written by xpob.fit), else both."""
    m = tuple(x for x in str(fit.meta.get("MODELS", ",".join(MODELS))).split(",") if x)
    assert m and set(m) <= set(MODELS), f"fit header MODELS {m}: subset of {MODELS}"
    return tuple(x for x in MODELS if x in m)


def add_detections(t, fit, thr, gof_use, candidate=False):
    """detected_msms, log10_odds_msms, T_msms (module docstring), in place, with step-13 thresholds thr
    (load_thresholds). gof_use: the GOF p matching thr's criteria. Same rule as xpob.holdout.detected, so the
    thresholds file's false-positive / completeness numbers describe these columns. candidate: also
    T_msms_cand and candidate_msms (thr needs the step-13 candidate tier)."""
    from .diagnostics import col
    crit = thr["criteria"]
    cb = np.asarray(thr["colour_bins"], float)
    c = np.asarray(t["bp_rp0_fit"], float)
    if thr.get("open_end_bins"):        # step 13 >= 1.1: the end bins are open (every finite colour has a T*)
        c = np.clip(c, cb[0], np.nextafter(cb[-1], -np.inf))
    k = np.digitize(c, cb) - 1                                           # NaN -> len(cb) - 1: outside
    inb = (k >= 0) & (k < len(cb) - 1)
    if tuple(crit["models"]) != MODELS:
        raise ValueError(f"{thr['path']} was calibrated with models {crit['models']}, not {MODELS}")
    lnZ = np.vstack([col(fit, f"{m}_lnZ_model") for m in MODELS])
    lnZ = np.where(np.isfinite(lnZ), lnZ, -np.inf)
    best_ev = np.where(np.isfinite(lnZ.max(0)), np.argmax(lnZ, 0), -1)   # by evidence, as holdout.classify
    gof_use = np.asarray(gof_use, float)
    Tb = np.array([np.nan if r["T_star"] is None else r["T_star"] for r in thr["models"]["msms"]["per_bin"]], float)
    T = np.where(inb, Tb[np.clip(k, 0, len(Tb) - 1)], np.nan)
    odds = (col(fit, "msms_lnZ_model") - col(fit, "ms_lnZ_model")) / np.log(10)
    with np.errstate(invalid="ignore"):
        det = ((best_ev == MODELS.index("msms")) & (odds > T) & (gof_use >= crit["gof_min"])
               & (col(fit, "msms_secfrac") >= crit["secfrac_min"]))
    t["log10_odds_msms"], t["T_msms"], t["detected_msms"] = odds, T, det
    if candidate:
        cand = thr["models"]["msms"].get("candidate")
        if cand is None:
            raise ValueError(f"{thr['path']} has no MS+MS candidate tier (13_thresholds.py --fp-msms-cand)")
        Tcb = np.array([np.nan if r.get("T_cand") is None else r["T_cand"] for r in thr["models"]["msms"]["per_bin"]],
                       float)
        Tc = np.where(inb, Tcb[np.clip(k, 0, len(Tcb) - 1)], np.nan)
        with np.errstate(invalid="ignore"):
            t["T_msms_cand"] = Tc
            t["candidate_msms"] = ((best_ev == MODELS.index("msms")) & (odds > Tc) & (gof_use >= crit["gof_min"])
                                   & (col(fit, "msms_secfrac") >= crit["secfrac_min"]))
        t.meta.update({"THRFPCND": cand["target_fp"], "THRCCMIN": cand["colour_min"]})
    # THRCAL: the colour the thresholds were calibrated on; older files (no "colour" key) used the members'
    # map-E colour of step 8 while detections bin by bp_rp0_fit
    t.meta.update({"THRESH": Path(thr["path"]).name, "THRCOL": "bp_rp0_fit",
                   "THRCAL": thr.get("colour", "BP_RP_0 (step-8 map E)"), "THRGOF": crit["gof"],
                   "THRFPMM": thr["models"]["msms"]["target_fp"]})


def select(fit, meta, A_X, dist, e_raw, ext_curve, ms_grid, prior=None, p_min=0.8, gof_pmin=1e-3, gof_ref=None,
           thresholds=None, red_edge=None, msms_candidate=False):
    """fit: fit catalogue (Table); meta, A_X, dist: tables sorted by source_id that contain the fitted
    stars (dist: step-5 distances, r_med and r_hi in pc); e_raw: (N,) step-6 map E (E_param_step6) per fit
    row; ext_curve: extinction curve of the fit's release; ms_grid: the MS template grid the fit used (SED
    library of the band extinctions); prior: one weight per model (None: equal); gof_ref: xpob.gof
    reference (step 14) or None; thresholds: step-13 thresholds (load_thresholds) for detected_msms (None:
    no such columns); red_edge: (BP-RP)_0,fit of flag_red_edge (None: no such column); msms_candidate: also
    candidate_msms (thresholds with a step-13 candidate tier). A fit of one model only (header MODELS) gets that
    model's columns and no detections."""
    from astropy.table import Table
    from scipy.stats import chi2

    from .diagnostics import col

    sid = np.asarray(fit["source_id"])
    i = np.searchsorted(np.asarray(meta["source_id"]), sid)
    assert np.array_equal(np.asarray(meta["source_id"])[i], sid)
    assert np.array_equal(np.asarray(A_X["source_id"])[i], sid)
    assert np.array_equal(np.asarray(dist["source_id"])[i], sid)

    models = fit_models(fit)
    prior = np.ones(len(models)) if prior is None else np.asarray(prior, float)
    if len(prior) != len(models):
        raise ValueError(f"prior {list(prior)} needs one weight per model in {models}")
    lnZ = np.vstack([col(fit, f"{m}_lnZ_model") for m in models])
    P = posteriors(lnZ, prior)
    has = np.isfinite(P).all(0)
    best = np.where(has, np.argmax(np.nan_to_num(P, nan=-1), 0), -1)
    Ps = np.sort(np.nan_to_num(P, nan=0), 0)
    if len(models) > 1:
        log_odds = np.log10(np.maximum(Ps[-1], 1e-300) / np.maximum(Ps[-2], 1e-300))
    else:                         # single-model run (r3.3 single-star pass): no model comparison
        log_odds = np.full(len(sid), np.nan)

    chi2_best = np.full(len(sid), np.nan)
    dof = np.full(len(sid), np.nan)
    for k, m in enumerate(models):
        s = best == k
        chi2_best[s] = col(fit, f"{m}_chi2")[s]
        dof[s] = N_PIX - NPAR[m]
    gof_p = chi2.sf(chi2_best, dof)

    t = Table({"source_id": sid})
    for k, m in enumerate(models):
        t[f"P_{m}"] = P[k]
    t["best_model"] = np.array(models + ("",))[best]            # best = -1 -> ""
    t["P_best"] = np.where(best >= 0, Ps[-1], np.nan)
    t["log10_odds"] = np.where(best >= 0, log_odds, np.nan)
    t["chi2_best"], t["dof_best"], t["gof_p"] = chi2_best, dof, gof_p

    g = np.asarray(meta["phot_g_mean_mag"], float)[i]
    bp_rp = (np.asarray(meta["phot_bp_mean_mag"], float) - np.asarray(meta["phot_rp_mean_mag"], float))[i]
    bp_rp0 = bp_rp - (np.asarray(A_X["A_BP"], float) - np.asarray(A_X["A_RP"], float))[i]
    gof_use = gof_p
    if gof_ref is not None:
        from .gof import empirical_p
        t["gof_p_emp"] = empirical_p(chi2_best, N_PIX - dof, bp_rp0, g, gof_ref)
        gof_use = np.asarray(t["gof_p_emp"])
    for k, m in enumerate(models):
        t[f"secure_{m}"] = (best == k) & (P[k] >= p_min) & (gof_use >= gof_pmin)

    plx = col(fit, "parallax")
    t["dist_kpc"] = 1.0 / plx
    t["within_5kpc"] = plx > 0.2
    t["bp_rp"] = bp_rp
    t["bp_rp0"] = bp_rp0
    r_med = np.asarray(dist["r_med"], float)[i]      # catalogue M_G,0 at d (r_med); the 7b cuts used r_84
    t["d_kpc"] = r_med / 1000.0
    dmod = 5 * np.log10(r_med / 10.0)
    dmod84 = 5 * np.log10(np.asarray(dist["r_hi"], float)[i] / 10.0)
    t["mg0"] = g - dmod - np.asarray(A_X["A_G"], float)[i]
    t["mg0_r84"] = g - dmod84 - np.asarray(A_X["A_G"], float)[i]
    cstar = np.asarray(meta["phot_bp_rp_excess_factor"], float)[i] - excess_correction(bp_rp)
    t["cstar"], t["sigma_cstar"] = cstar, sigma_cstar(g)
    t["cstar_ok"] = np.abs(cstar) < 3 * t["sigma_cstar"]
    t["ob_colour"] = t["bp_rp0"] < OB_BPRP0_MAX
    t["ob_template"] = col(fit, "ms_bp_rp") < OB_BPRP0_MAX

    t["ms_fit_ok"] = ms_fit_ok(fit)
    add_fitted_extinction(t, fit, bp_rp, g, dmod, ext_curve, ms_grid)

    dm = np.char.strip(np.asarray(fit["dust_map"]).astype(str))
    hot = np.asarray(t["ob_template"], bool) | np.asarray(t["ob_colour_fit"], bool)
    with np.errstate(invalid="ignore"):
        unval = (dm == HIE_MAP) & (np.asarray(e_raw, float) > HIE_EMIN)
    t["flag_E_unvalidated"] = unval
    t["flag_hiE_decaps"] = unval & hot
    t.meta["HIEFLAG"] = f"{HIE_MAP} & E_param_step6 > {HIE_EMIN} & (ob_colour_fit | ob_template)"
    t.meta["EUNVAL"] = f"{HIE_MAP} & E_param_step6 > {HIE_EMIN} (any fit)"
    if red_edge is not None:
        with np.errstate(invalid="ignore"):
            t["flag_red_edge"] = np.asarray(t["E_from_fit"], bool) & (np.asarray(t["bp_rp0_fit"], float) >= red_edge)
        t.meta["REDEDGE"] = red_edge
    if thresholds is not None and models != MODELS:
        raise ValueError(f"detections need both models; the fit has {models} (pass --thresholds none)")
    if thresholds is not None:
        g_thr = thresholds["criteria"]["gof"]
        if g_thr == "empirical" and gof_ref is None:
            raise ValueError(f"{thresholds['path']} was calibrated with the empirical GOF: pass gof_ref (--gof-ref)")
        add_detections(t, fit, thresholds, np.asarray(t["gof_p_emp"]) if g_thr == "empirical" else gof_p,
                       candidate=msms_candidate)
    elif msms_candidate:
        raise ValueError("msms_candidate needs step-13 thresholds")

    t.meta.update({"MGDIST": "r_med (50%)", "FITFILE": fit.meta.get("FILENAME", ""),
                   "PRIOR": ",".join(map(str, prior)), "MODELS": ",".join(models),
                   "PMIN": p_min, "GOFPMIN": gof_pmin, "OBBPRP0": OB_BPRP0_MAX,
                   "GOFREF": "" if gof_ref is None else str(gof_ref.get("meta_source", "")),
                   "FITGIT": fit.meta.get("GITHASH", "")})
    return t


def ms_fit_ok(fit):
    """Single-MS fit usable (module docstring, ms_fit_ok)."""
    from .diagnostics import col
    ms_chi2, ms_dE = col(fit, "ms_chi2"), col(fit, "ms_dE")
    pair = col(fit, "msms_chi2") if "msms" in fit_models(fit) else np.full(len(ms_chi2), np.inf)
    return np.isfinite(ms_dE) & ~((ms_chi2 > 10 * pair) & (ms_chi2 > 1000))


def fitted_E(fit, ok):
    """E_fit: E_map + the single-MS fitted dE (evidence-weighted ms_dE_marg, else ms_dE) where ok, else E_map."""
    from .diagnostics import col
    ms_dE = col(fit, "ms_dE")
    dm = col(fit, "ms_dE_marg")
    ms_dE = np.where(np.isfinite(dm), dm, ms_dE)
    E_map = col(fit, "E_map")
    return np.where(ok, E_map + np.nan_to_num(ms_dE), E_map)


def fitted_band_extinctions(E_fit, bp_rp, ext_curve, ms_grid):
    """A_G, A_BP, A_RP at E_fit (floored at 0), SED-weighted at the solved colour."""
    from .bands import band_extinctions_sed_solve
    return band_extinctions_sed_solve(np.maximum(np.asarray(E_fit), 0.0), bp_rp, ext_curve, ms_grid)


def fitted_colour(fit, bp_rp, ext_curve, ms_grid):
    """bp_rp0_fit of a fit table's stars with observed colours bp_rp: the colour detected_msms is binned
    by. Step 13 bins its null and injections with this same function."""
    E_fit = fitted_E(fit, ms_fit_ok(fit))
    A = fitted_band_extinctions(E_fit, bp_rp, ext_curve, ms_grid)
    return bp_rp - (A["A_BP"] - A["A_RP"])


def add_fitted_extinction(t, fit, bp_rp, g, dmod, ext_curve, ms_grid):
    """E_fit, E_from_fit, A_X_fit, bp_rp0_fit, mg0_fit, ob_classifiable, ob_colour_fit, sfd_only
    (module docstring), in place; t must already have ms_fit_ok. dmod: distance modulus for mg0_fit."""
    from .diagnostics import col
    ms_chi2 = col(fit, "ms_chi2")
    t["E_from_fit"] = np.asarray(t["ms_fit_ok"])
    t["E_fit"] = fitted_E(fit, t["E_from_fit"])
    A = fitted_band_extinctions(t["E_fit"], bp_rp, ext_curve, ms_grid)
    for b in ("G", "BP", "RP"):
        t[f"A_{b}_fit"] = A[f"A_{b}"]
    t["bp_rp0_fit"] = bp_rp - (A["A_BP"] - A["A_RP"])
    t["mg0_fit"] = g - dmod - A["A_G"]
    # Classify only where E was fitted and the fit is sane: E_fit > E_FIT_MAX or single-MS
    # chi2/dof > MS_CHI2DOF_MAX are failed fits (the fit cannot move off a map value that
    # extinguishes the whole spectrum; mostly SFD sightlines).
    t["ob_classifiable"] = (np.asarray(t["E_from_fit"]) & (np.asarray(t["E_fit"]) <= E_FIT_MAX)
                            & (ms_chi2 / (N_PIX - NPAR["ms"]) <= MS_CHI2DOF_MAX)
                            & np.isfinite(np.asarray(t["bp_rp0_fit"])))
    t["ob_colour_fit"] = (np.asarray(t["bp_rp0_fit"]) < OB_BPRP0_MAX) & t["ob_classifiable"]
    t["sfd_only"] = np.char.strip(np.asarray(fit["dust_map"]).astype(str)) == "SFD"
    t.meta.update({"OBBPRP0": OB_BPRP0_MAX, "EFITMAX": E_FIT_MAX, "MSCHI2MX": MS_CHI2DOF_MAX,
                   "BANDSED": Path(ms_grid).name, "COLMODE": "solve", "EMODE": "marg"})


def fit_ms_grid(fit):
    """The MS grid a fit used: header MSGRIDP (its path). Never another grid: the SED-weighted band
    extinctions need the grid the fit used, so a grid that cannot be found is an error."""
    from . import io as xio
    p = str(fit.meta.get("MSGRIDP", ""))
    path = Path(p) if Path(p).is_absolute() else xio.ROOT / p
    if not p or not path.exists():
        raise SystemExit(f"the fit's MS grid (header MSGRIDP = {p!r}) is not found")
    return path


def summarize(t):
    print(f"{len(t):,} stars")
    models = tuple(str(t.meta.get("MODELS", ",".join(MODELS))).split(","))
    print("best model:", {m: int(np.sum(t["best_model"] == m)) for m in models})
    print("secure (P>=p_min, gof ok):", {m: int(np.sum(t[f"secure_{m}"])) for m in models})
    if "detected_msms" in t.colnames:
        print(f"calibrated MS+MS detections ({t.meta['THRESH']}): {int(np.sum(t['detected_msms'])):,}; "
              f"no threshold for the star's colour: {int(np.sum(~np.isfinite(np.asarray(t['T_msms'], float)))):,}")
    if "candidate_msms" in t.colnames:
        print(f"MS+MS candidate tier (FP {t.meta.get('THRFPCND')}, (BP-RP)_0 >= {t.meta.get('THRCCMIN')}): "
              f"{int(np.sum(t['candidate_msms'])):,}; also detected: "
              f"{int(np.sum(t['candidate_msms'] & t['detected_msms'])):,}")
    print(f"gof_p < 1e-3: {np.mean(np.asarray(t['gof_p']) < 1e-3):.3f}")
    if "gof_p_emp" in t.colnames:
        print(f"gof_p_emp < 1e-3: {np.mean(np.asarray(t['gof_p_emp']) < 1e-3):.3f}")
    q = t["within_5kpc"] & t["cstar_ok"]
    print(f"Quintana-style flags: within 5 kpc {int(np.sum(t['within_5kpc'])):,}, "
          f"C* ok {int(np.sum(t['cstar_ok'])):,}, both {int(np.sum(q)):,}; "
          f"OB by colour {int(np.sum(q & t['ob_colour'])):,}, by template {int(np.sum(q & t['ob_template'])):,}")
    print(f"single-MS fit ok {int(np.sum(t['ms_fit_ok'])):,}; classifiable "
          f"{int(np.sum(t['ob_classifiable'])):,}; OB by colour with fitted E "
          f"{int(np.sum(q & t['ob_colour_fit'])):,}")
    if "flag_red_edge" in t.colnames:
        print(f"flag_red_edge (fitted (BP-RP)_0 >= {t.meta['REDEDGE']}): {int(np.sum(t['flag_red_edge'])):,}")
    print(f"flag_hiE_decaps (DECaPS, E_raw > {HIE_EMIN}, hot fit): {int(np.sum(t['flag_hiE_decaps'])):,}; "
          f"flag_E_unvalidated (any fit): {int(np.sum(t['flag_E_unvalidated'])):,}")


# input columns select needs (main reads only these: the full tables are ~23 GB)
META_COLS = ("phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "phot_bp_rp_excess_factor")
AX_COLS = ("A_G", "A_BP", "A_RP")
DIST_COLS = ("r_med", "r_hi")


def _product_rows(path, cols, sid):
    """Columns cols (plus source_id) of an astropy HDF5 product, rows for the sorted source ids sid
    (xpob.io.read_table, subset_rows)."""
    import h5py
    from . import io as xio
    with h5py.File(path, "r") as f:
        names = f["__astropy_table__"].dtype.names
    missing = [c for c in cols if c not in names]
    if missing:
        raise SystemExit(f"{path}: no column(s) {missing}")
    return xio.subset_rows(xio.read_table(path, list(cols)), sid)


def main(argv=None):
    from astropy.table import Table
    from . import io as xio
    from .gof import load_reference
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior", default=None, help="model priors ms,msms (default equal)")
    ap.add_argument("--p-min", type=float, default=0.8)
    ap.add_argument("--gof-pmin", type=float, default=1e-3)
    ap.add_argument("--gof-ref", default=None, help="step 14 reference (gof_ref.npz)")
    ap.add_argument("--thresholds", default=None,
                    help="step-13 thresholds JSON for detected_msms (pipeline/13_thresholds.py), or 'none'. "
                         "Default: the release's (skipped with a warning while that file does not exist)")
    ap.add_argument("--red-edge", default=None,
                    help="flag_red_edge at fitted (BP-RP)_0 >= this, or 'none'. Default: the release's red_edge")
    ap.add_argument("--msms-candidate", action="store_true",
                    help="also candidate_msms, the step-13 MS+MS candidate tier (needs a thresholds file made with "
                         "13_thresholds.py --fp-msms-cand)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    fit = Table.read(a.fit)
    fit.meta["FILENAME"] = Path(a.fit).name
    # inputs of the fit's release (header RELEASE), restricted to the fitted stars
    # (A_X and distances cover every queried star)
    if fit.meta.get("RELEASE") not in xio.RELEASES:
        raise SystemExit(f"{a.fit}: header RELEASE {fit.meta.get('RELEASE')!r} is not a release of xpob.io.RELEASES")
    release = str(fit.meta["RELEASE"])
    sid = np.unique(np.asarray(fit["source_id"], np.int64))
    meta = _product_rows(xio.product("xp_metadata", release), META_COLS, sid)
    A_X = _product_rows(xio.product("A_X", release), AX_COLS, sid)
    dist = _product_rows(xio.product("distances", release), DIST_COLS, sid)          # step 5
    ext = _product_rows(xio.product("extinction_params", release), ("E_param_step6",), sid)
    k = np.searchsorted(np.asarray(ext["source_id"], np.int64), np.asarray(fit["source_id"], np.int64))
    e_raw = np.asarray(ext["E_param_step6"], float)[k]
    ref = load_reference(a.gof_ref) if a.gof_ref else None
    thr = None
    single = fit_models(fit) != MODELS
    if single and a.thresholds is not None and a.thresholds.lower() != "none":
        raise SystemExit(f"{a.fit} holds only {fit_models(fit)}: no detections, pass --thresholds none")
    if single:
        print(f"fit of {','.join(fit_models(fit))} only: no model comparison, no detections")
    elif a.thresholds is None:
        p = xio.product("thresholds", release)
        if p.exists():
            thr = load_thresholds(p)
        else:
            print(f"WARNING: the release's thresholds {p} do not exist yet: no detected_msms column")
    elif a.thresholds.lower() != "none":
        thr = load_thresholds(a.thresholds)
    if thr is not None and thr["criteria"]["gof"] == "empirical" and ref is None:
        raise SystemExit(f"{thr['path']} was calibrated with the empirical GOF: pass --gof-ref (step 14) "
                         f"or --thresholds none")
    t = select(fit, meta, A_X, dist, e_raw, xio.product("extinction_curve", release), fit_ms_grid(fit),
               None if a.prior is None else [float(x) for x in a.prior.split(",")],
               a.p_min, a.gof_pmin, ref, thresholds=thr,
               red_edge=(xio.RELEASES[release].get("red_edge") if a.red_edge is None
                         else None if a.red_edge.lower() == "none" else float(a.red_edge)),
               msms_candidate=a.msms_candidate or (thr is not None
                                                   and bool(xio.RELEASES[release].get("msms_candidate"))))
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, overwrite=a.overwrite)
    summarize(t)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
