"""Inputs: the release registry, star tables, XP spectra (prefetched), extinction curve, MS template grid."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def gaia_mirror(*parts):
    """A local copy of the Gaia DR3 bulk files (the ESA CDN layout below cdn.gea.esac.esa.int/Gaia/), at
    $XPOB_GAIA_MIRROR (default: data/gaia_mirror in the repository): gaia_mirror("gaia_source") ->
    <mirror>/gdr3/gaia_source. Used by steps 1c, 1d and 2/2b."""
    import os
    return Path(os.environ.get("XPOB_GAIA_MIRROR", ROOT / "data/gaia_mirror")).joinpath("gdr3", *parts)
SAMPLING = np.arange(392, 992, 10)          # XP pixel centres, nm (60 pixels)
FLUX_SCALE = 1e-18                          # XP flux unit, W m^-2 nm^-1 (step 3)
PARALLAX_SNR_MIN = 5.0


# ---------------------------------------------------------------------------
# Data releases. Every data product belongs to a release; scripts and the
# fitter take --release (required), so products of different releases never
# mix or overwrite each other. Paths are relative to the repository root
# (data/, grids/ and runs/ are not tracked).
#
# "query" is every step-1 star (steps 5-7 run on it). "xp_metadata" holds all
# step-1 columns of the stars that get XP spectra: the step-7b candidates plus
# the member-only stars of step 7g. Distances and extinction tables cover
# "query"; consumers subset them to their stars by source_id (subset_rows).
# ---------------------------------------------------------------------------
RELEASES = {
    "r31": {
        # --- steps 1, 5: query and distances ---------------------------------------------------
        "emax_map": "data/extinction/emax_sfd_ranges_hpx5_r2.vot",   # per-sightline SFD ceiling of the query
        "query": "data/xp_metadata/query_r2.h5",                # slim columns, all ~94M stars
        "plx_col": "parallax_ma22", "plx_err_col": "parallax_error_ext",
        "snr_min": 2.0,                                         # parallax S/N of candidates and fits
        "distances": "data/distances/distances_r2.h5",          # EDSD posterior (r_lo, r_med, r_hi)
        # --- steps 6, 6c, 7: extinction ----------------------------------------------------------
        # curve in magnitudes per unit E, A(540 nm) = 2.779 (shape-corrected Zhang, Green & Rix 2023; shipped in
        # calibration/, the only external curve input)
        "extinction_curve": "calibration/extinction_curve_r2.txt",
        "extinction_step6": "data/extinction/extinction_params_r2_a540.h5",   # step 6: map E per star
        # step 6c, per-map prior on the step-6 E: E = s_m(d, E_raw) E_raw,
        # sigma^2 = (s_m sigma_raw)^2 + (f_m E)^2. Rules in pipeline/06c_extinction_prior.py:
        # Edenhofer floor 0.02 rising to 0.10 over E 0.65-2 (sigma only), SFD saturation level
        # E_c(d) rising with distance (satd), fractional floor 0.35.
        "ext_prior_scale": "Edenhofer23:1,Bayestar19:1.10@0.92,DECaPS:pw@0.85,SFD:satd",
        "ext_prior_frac": "Edenhofer23:0.02/0.10,Bayestar19:0.15,DECaPS:0.15,SFD:0.35",
        "ext_prior_sfd_ec": ((1.45, 1.90, 2.60, 3.50, 4.70), (0.75, 1.20, 1.35, 1.50, 1.80)),
        "ext_prior_glue": None,                                 # coefficients of the 'glue' rule (none in r31)
        "extinction_params": "data/extinction/extinction_params_r31.h5",     # step 6c, all ~94M rows
        "A_X_Tbb": 20000.0,                                     # step 7: 20 kK blackbody source
        "A_X": "data/extinction/A_X_r31.h5",                    # step 7, all ~94M rows (cuts and CMD)
        # --- steps 7b-7g: candidates, fit sample, XP targets ---------------------------------------
        "candidates": "data/candidates/candidates_r31.h5",      # 7b
        "fit_sample": "data/candidates/fit_sample_r31.npy",     # 7c (Magellanic Clouds removed)
        "xp_targets": "data/candidates/xp_targets_r31.npy",     # 7d
        "member_targets": "data/candidates/member_targets_r3b.npy",   # 7g: member-only stars to M_G,0 ~ 3
        "xp_metadata_candidates": "data/xp_metadata/xp_metadata_r3.h5",   # 7b: all step-1 columns
        "xp_metadata": "data/xp_metadata/xp_metadata_r3b.h5",   # 7g: 7b + member-only rows
        # --- steps 2-4: XP spectra -------------------------------------------------------------------
        "xp_chunks": "data/xp_data/chunks_r2",
        "xp_tmp": "data/xp_data/tmp_processed_r3_addon",
        "xp_processed": "data/xp_data/xp_processed_r3b.h5",     # 60 pixels + covariance, sorted by source_id
        # --- steps 8, 9, 9b: MS template grid ----------------------------------------------------------
        # members (step 8): RUWE < 1.4; parallax S/N > 10 (S/N > 5 at M_G,0 < -3, where S/N > 10
        # would leave too few); E_map < 0.65; band extinctions from the template SED at the member's colour
        "ms_mask_ruwe": 1.4, "ms_mask_snr": 10.0, "ms_mask_snr_bright": (-3.0, 5.0),
        "ms_grid_emax": 0.65,
        "ms_mask": "grids/main_sequence_stars/single_ms_r3b_it1.h5",
        # grid (step 9): 2D merge to n_min 25 members per template, 10 bluer than (BP-RP)_0 = -0.25;
        # cell box (BP-RP)_0 -0.6..1.008, M_G,0 -7..4; shape-scatter cap 3x the CMD neighbours
        "ms_grid_nmin": 25, "ms_grid_nmin_hot": 10, "ms_grid_hot_colour": -0.25,
        "ms_grid_box": (-0.6, 1.008, -7.0, 4.0),
        "ms_grid_scatter_cap": 3.0,
        "ms_grid": "grids/main_sequence_stars/r3p1/ms_r3p1_a10b1c3.h5",
        "ms_grid_cal": "grids/main_sequence_stars/r3p1/ms_r3p1_a10b1c3_cal.h5",   # step 9b: the fitted grid
        # --- steps 9p-9r: the rejection grid (r33 on; pipeline/run_grid_reject.sh) -------------------------
        "ms_member_inputs": None,                               # 9p: {mask, xp_processed, xp_metadata, extinction_params}
        "ms_member_cache": None,                                # 9p: every member's spectrum and covariance
        "ms_reject_ref": None,                                  # 9q: reference calibrated grid (the kappa target)
        "ms_reject_chi2_ref": None,                             # 9q: member chi2 against the reference grid
        "ms_grid_reject": None,                                 # 9r: rejection ratio R
        "ms_grid_tcov": None,                                   # 9r: template covariance form (None = kappa (S + M); "d8")
        # --- fit and selection ---------------------------------------------------------------------------
        "fit": {},                                              # FitConfig overrides (xpob.fitargs)
        # step-13 thresholds of the calibrated detected_msms column (xpob.select)
        "thresholds": "runs/r31/holdout_s0/thresholds.json",
        "red_edge": None,                                       # xpob.select flag_red_edge colour (none)
        "hot_grid": None, "hot_gate": None,                     # hot second pass (xpob.hotpass; none)
        # step 9h: the hot grid = ms_grid_cal + IACOB templates (from the IACOB star table, built in the frame of
        # release hot_frame), D8 form if ms_grid_cal has it, D2 regulariser rms hot_d2 (None: no D2 term)
        "hot_stars": None, "hot_templates": None, "hot_frame": None, "hot_d2": None,
        "msms_candidate": False,                                # xpob.select candidate_msms by default (no)
        # --- steps 1b-1d, 7h: re-query without a parallax floor (pre-selection releases only) ---------
        "requery": None,                                        # 1b/1c: every new star, slim columns
        "requery_parts": None,                                  # 1b/1c: per-part files, all columns
        "requery_ap": None, "requery_ap_parts": None,           # 1d: Gaia AP pre-filter, row-aligned with requery
        "requery_base": None,                                   # release whose step-1 query is excluded
        "requery_far": None,                                    # release of the far-distance tables (7h far)
        # --- step 7j: extra fits (P1) and the metadata rows they lack (r34) ------------------------------
        "extra_fits": None,                                     # 7j select: sorted source_ids
        "extra_fits_frozen": None,                              # 7j select: frozen id list (copied, not derived)
        "xp_metadata_base": None,                               # 7j meta: metadata the add-on extends
        "xp_metadata_addon_source": None,                       # 7j meta: table the add-on rows come from
        # --- step 7i: tables merged from two releases -------------------------------------------------
        "merge_from": None,                                     # (base release, re-query release)
        "merge_ext": None,                                      # (base, re-query) extinction_params to merge
    },
}
# r32 = the Paper I refit: r31's query, candidates, fit sample and template grid, with
#  - the glued extinction prior g1 for Bayestar19 and DECaPS (step 6c 'glue' rule, calibration/glue_coeff_g1.json);
#    Edenhofer23, SFD and ZeroNearby as r31. The fit sample stays r31's (7b/7c cut on r31's A_X);
#  - the tempered template pick (FitConfig.pick_temper, T <= 3);
#  - flag_red_edge in the selection at fitted (BP-RP)_0 >= 0.5 (the fit sample's map-colour limit, step 7c);
#  - a hot second pass with the IACOB grid (r31's grid plus 124 templates of IACOB O and B stars with
#    spectroscopic labels: 58 of classes V-III above 20 kK, 66 of classes I-II above 10 kK) for stars the first
#    pass puts at (BP-RP)_0,fit < -0.30 and E_fit < 1.1, merged row by row (xpob.hotpass; column hot_pass).
RELEASES["r32"] = {
    **RELEASES["r31"],
    "ext_prior_scale": "Edenhofer23:1,Bayestar19:glue,DECaPS:glue,SFD:satd",
    "ext_prior_frac": "Edenhofer23:0.02/0.10,Bayestar19:0.15,DECaPS:0.18,SFD:0.35",
    "ext_prior_glue": "calibration/glue_coeff_g1.json",
    "extinction_params": "data/extinction/extinction_params_r32.h5",
    "A_X": "data/extinction/A_X_r32.h5",
    "fit": {"pick_temper": True, "pick_tmax": 3.0},
    "red_edge": 0.5,
    "hot_grid": "grids/main_sequence_stars/hot_iacob/ms_r3p1_a10b1c3_iacobV3sg_v2_cal.h5",
    "hot_gate": (-0.30, 1.1),                                   # (BP-RP)_0,fit and E_fit of the first pass
    # step 9h: the IACOB star table (stars: calibration/iacob + r31's tables; = xp-ob analysis/physpar/hot_iacob/
    # sample.npz) and the IACOB templates are built in r31's frame (curve, r3.1 grid as SED library), shared by r32-r34
    "hot_stars": "data/hot_iacob/iacob_stars_r3.npz",
    "hot_templates": "grids/main_sequence_stars/hot_iacob/iacob_templates_V3sg_v2.npz",
    "hot_frame": "r31",
    "thresholds": "runs/r32/holdout_s0/thresholds.json",
}
# r33 = the Paper I pipeline settings (r3.3). r32's options with
#  - the fit sample: r31's (7,059,988) plus the 1,488,670 stars of the 2026-12 re-query (no parallax floor, to
#    20 kpc) with parallax S/N > 2: 8,548,658. The tables cover r31's 94.4M step-1 stars plus the 15.7M re-query
#    rows that pass the astrophysical pre-filter;
#  - the blended extinction prior g2b: g1 times an E-dependent seam factor fading out from 1.25 to 2.0 kpc, and a
#    per-star blend of Edenhofer23 and the glued deep map over 1.0-1.4 kpc (step 6d); step 7 on it;
#  - the template grid with own-template member rejection at R = 3 and per-band kappa (step 9r), and its IACOB
#    hot grid; binary thresholds from a held-out run on that grid, with the 10% MS+MS candidate tier.
# Ported: steps 1b-1d/7h (re-query, releases r33ext*), 6d (the g2b blend; coefficients calibration/glue_coeff_g2.json),
# 7i (the r33 input merge) and 9p-9r (the rejection grid; checked 2026-12-03: rej3 and its half A rebuild exactly).
# The grid paths below name xp-ob's products.
RELEASES["r33"] = {
    **RELEASES["r32"],
    "query": "data/xp_metadata/query_r33.h5",
    "distances": "data/distances/distances_r33.h5",
    "extinction_step6": None,                                   # step-6 E and sigma are columns of extinction_params
    "ext_prior_glue": None,                                     # g2b: step 6d (calibration/glue_coeff_g2.json)
    "extinction_params": "data/extinction/extinction_params_r33.h5",
    "A_X": "data/extinction/A_X_r33.h5",
    "candidates": None, "xp_targets": None, "member_targets": None, "xp_metadata_candidates": None,
    "xp_metadata": "data/xp_metadata/xp_metadata_r33.h5",
    "xp_tmp": None,
    "xp_processed": "data/xp_data/xp_processed_r33.h5",         # virtual HDF5 over r3b + re-query spectra
    "fit_sample": "data/candidates/fit_sample_r33.npy",
    "ms_grid": "grids/main_sequence_stars/attr_fix/ms_af_rej3.h5",
    "ms_grid_cal": "grids/main_sequence_stars/attr_fix/ms_af_rej3_cal.h5",
    # steps 9p-9r: r3.1's members (step-8 mask single_ms_r3b_it1, its spectra and parallaxes) with the r3 E the r3.1
    # grid was built with (not r33's fit prior); kappa target = the r3.1 grid; R = 3. Step 11's half A of these
    # members gives runs/r33/holdout_s0/ms_grid_holdA_cal.h5 (xp-ob attr_fix/ms_af_rej3A_cal.h5).
    "ms_member_inputs": {"xp_processed": "data/xp_data/xp_processed_r3b.h5",
                         "xp_metadata": "data/xp_metadata/xp_metadata_r3b.h5",
                         "extinction_params": "data/extinction/extinction_params_r3.h5"},
    "ms_member_cache": "grids/members/members_r33.h5",
    "ms_reject_ref": "grids/main_sequence_stars/r3p1/ms_r3p1_a10b1c3_cal.h5",
    "ms_reject_chi2_ref": "grids/members/chi2_ref_r33.npz",
    "ms_grid_reject": 3.0,
    "hot_grid": "grids/main_sequence_stars/hot_iacob/ms_af_rej3_iacobV3sg_v2_cal.h5",
    "thresholds": "runs/r33/holdout_s0/thresholds.json",
    "msms_candidate": True,
    # step 7i: query, distances, xp_metadata, xp_processed and the fit sample merged from r31 and r33ext; the
    # extinction prior from the two g2b tables of step 6d
    "merge_from": ("r31", "r33ext"),
    "merge_ext": ("data/extinction/extinction_params_r31_g2b.h5", "data/extinction/extinction_params_r33ext_g2b.h5"),
}
# r33ext: the PRE-SELECTION of the r3.3 re-query, not a fit release. Step 1c (or 1b) keeps every star with an XP
# spectrum that passes step 1's cuts at the far end of its parallax, max(plx - 2 sigma, 0.05 mas), and not step 1's
# own cuts (no parallax floor or S/N cut; to 20 kpc); step 1d's AP pre-filter and 7h subset keep 15.7M of the 57.4M.
# r32's conversions, curve, A_X weighting and glued prior g1 (6c). r33extfar: the same stars with the maps queried
# at the far distance d_far = min(1 / (plx - 2 sigma), 20 kpc) (7h far). 7h select makes the XP targets.
RELEASES["r33ext"] = {
    **RELEASES["r32"],
    "requery": "data/xp_metadata/query_r33ext.h5",
    "requery_parts": "data/xp_metadata/parts_r33ext",
    "requery_ap": "data/xp_metadata/ap_r33ext.h5",
    "requery_ap_parts": "data/xp_metadata/parts_r33ext_ap",
    "requery_base": "r31",
    "requery_far": "r33extfar",
    "query": "data/xp_metadata/query_r33ext_ap.h5",             # 7h subset: the AP-kept rows of requery
    "distances": "data/distances/distances_r33ext.h5",          # 5
    "extinction_step6": "data/extinction/extinction_step6_r33ext.h5",
    "extinction_params": "data/extinction/extinction_params_r33ext.h5",   # 6c (g1)
    "A_X": "data/extinction/A_X_r33ext.h5",
    "candidates": "data/candidates/candidates_r33ext.h5",       # 7h select: every AP-kept row, cut columns
    "fit_sample": None,
    "xp_targets": "data/candidates/xp_targets_r33ext.npy",      # 7h select
    "member_targets": None, "xp_metadata_candidates": None,
    "xp_metadata": "data/xp_metadata/xp_metadata_r33ext.h5",    # 7h select: all 1c columns of the targets
    "xp_tmp": "data/xp_data/tmp_processed_r33ext",              # 2b
    "xp_processed": "data/xp_data/xp_processed_r33ext.h5",      # 4
}
RELEASES["r33extfar"] = {
    **RELEASES["r33ext"],
    "requery_far": None,
    "distances": "data/distances/distances_r33extfar.h5",       # 7h far: r_med = d_far
    "extinction_step6": "data/extinction/extinction_step6_r33extfar.h5",
    "extinction_params": "data/extinction/extinction_params_r33extfar.h5",
    "A_X": "data/extinction/A_X_r33extfar.h5",
    "candidates": None, "xp_targets": None, "xp_metadata": None, "xp_tmp": None, "xp_processed": None,
}
# The pre-selection tables with r3.3's blended prior g2b (step 6d), for step 7 and a re-selection count (7h select
# without metadata: how many targets the g2b prior would add without a spectrum). The XP targets stay r33ext's (g1).
RELEASES["r33extb"] = {**RELEASES["r33ext"],
                       "requery_far": "r33extfarb",
                       "extinction_params": "data/extinction/extinction_params_r33ext_g2b.h5",
                       "A_X": "data/extinction/A_X_r33ext_g2b.h5",
                       "candidates": "data/candidates/candidates_r33ext_g2b.h5",
                       "xp_targets": "data/candidates/xp_targets_r33ext_g2b.npy",
                       "xp_metadata": None}
RELEASES["r33extfarb"] = {**RELEASES["r33extfar"],
                          "extinction_params": "data/extinction/extinction_params_r33extfar_g2b.h5",
                          "A_X": "data/extinction/A_X_r33extfar_g2b.h5"}
# r3.4 = the Paper I run (catalogue version r3.4): r33's
# inputs, fitter >= 1.3.1 with the fused MS x MS screen and float32 refinement, and the D8 template
# covariance kappa_t S_t + M_t (kappa on the scatter only; the template-mean term with weight 1), kappa recalibrated
# per colour band on the same members and targets as rej3 (analysis/catalog/attr_fix/build_d8.py in xp-ob). The hot
# grid is the r3.3 IACOB grid with the same D8 form (analysis/physpar/hot_iacob/apply_d8_hot.py); swap in the D2 hot
# grid's D8 version when it is decided. The binary thresholds must be recalibrated on this grid and fitter (steps
# 11-14; until then select with r33's, which are calibrated on kappa (S + M) and fitter 1.2.0's evidence).
# Also in r3.4: the D2 hot grid in D8 form (xp-ob analysis/physpar/hot_iacob/add_d2_on_d8.py:
# the D8 IACOB grid plus D2's fixed 2%-rms regulariser term, copied unscaled), the hot gate without an E_fit limit
# (as the D2 preview, gate_ids --e 1e9), and the r3.4 metadata = r33's + 122,280 P1 extra-fit stars whose rows
# exist only in xp_metadata_r2_a540 (xp-ob analysis/runs/r34/build_meta_r34.py; HDF5 virtual table, r33 rows first).
# Grid steps (9p-9r, 9h, 7j): r33's inputs and members with the D8 template covariance
# kappa_t S_t + M_t (kappa on the member scatter only; the template-mean term with weight 1), kappa recalibrated
# per colour band on the same members and targets as rej3 (step 9r --tcov d8; xp-ob attr_fix/ms_af_rej3d8_cal.h5,
# half A: runs/r34/holdout_s0/ms_grid_holdA_cal.h5 = xp-ob attr_fix/ms_af_rej3Ad8_cal.h5); the D2 hot grid in D8
# form (the D8 IACOB grid plus D2's fixed 2%-rms regulariser term copied unscaled), the hot gate without an E_fit
# limit, and the r3.4 metadata (r33's + the P1 extra-fit stars' rows). The raw grid 9r writes is r33's
# ms_af_rej3.h5 column for column (same members and rejection), under its own name so 9r does not overwrite r33's.
RELEASES["r34"] = {
    **RELEASES["r33"],
    "fit": {**RELEASES["r33"]["fit"], "fused_screen": True, "fused_refine": True},  # fitter >= 1.3.1
    "ms_grid": "grids/main_sequence_stars/attr_fix/ms_af_rej3d8.h5",
    "ms_grid_cal": "grids/main_sequence_stars/attr_fix/ms_af_rej3d8_cal.h5",
    "ms_grid_tcov": "d8",
    "hot_grid": "grids/main_sequence_stars/hot_iacob/ms_af_rej3d8_iacobV3sg_v2_D2p0_cal.h5",
    "hot_gate": (-0.30, float("inf")),
    "hot_d2": 0.02,                                             # step 9h: D2 term, 2% rms per pixel
    "xp_metadata": "data/xp_metadata/xp_metadata_r34.h5",      # 7j meta: virtual, r33's rows + the add-on
    "thresholds": "runs/r34/holdout_s0/thresholds.json",
    # step 7j: P1 = colour at E + 2 sigma_E < 0.5, M_G,0(r_hi) < 0, S/N > 2, not MC, not in fit_sample, with a spectrum
    # (xp-ob analysis/runs/r34/ids_p1_extra.npy, 403,043); the fit sample of r3.4 is r33's margin plus these.
    # The list is a FROZEN input: its spectra are earlier-selection leftovers in xp_processed_r3b,
    # so a fresh query cannot re-derive it; 07j select copies it (--from-rule recomputes, --check verifies)
    "extra_fits": "data/candidates/extra_fits_r34.npy",
    "extra_fits_frozen": "calibration/p1/ids_p1_extra_r34.npy",
    "xp_metadata_base": "data/xp_metadata/xp_metadata_r33.h5",
    "xp_metadata_addon_source": "data/xp_metadata/xp_metadata_r2_a540.h5",
}


def product(name, release, root=ROOT):
    """Path of a data product of a release (None if the release has none)."""
    rel = RELEASES[release][name]
    return None if rel is None else Path(root) / rel


def input_paths(release, root=ROOT, ms_grid=None):
    """Fitter inputs for a release. ms_grid overrides the release's calibrated grid (a path, or a
    name inside grids/main_sequence_stars/)."""
    root = Path(root)
    p = {k: product(k, release, root) for k in ("xp_metadata", "extinction_params", "xp_processed",
                                                "extinction_curve")}
    p["ms_grid"] = (root / "grids/main_sequence_stars" / ms_grid if ms_grid
                    else product("ms_grid_cal", release, root))
    return p


# The curve file is in MAGNITUDES per unit E: A_lam [mag] = E * curve (Zhang, Green & Rix 2023,
# Zenodo README). Every model applies flux * exp(-E A), so A must be an optical depth:
# A_tau = curve * ln10 / 2.5.
EXT_TAU_PER_MAG = np.log(10.0) / 2.5


def read_extinction_curve(path):
    """(lam nm, A per unit E as an optical depth): the file's magnitudes x ln10/2.5."""
    lam, A = np.loadtxt(path, skiprows=1).T
    return lam, A * EXT_TAU_PER_MAG


# Dust-map units -> E (the curve's units): A_V = R(540 nm) E = 2.779 E (Edenhofer+24), with A_V
# per map unit from the dustmaps documentation: 2.74 for Bayestar19 and SFD (Schlafly &
# Finkbeiner 2011 Table 6, R_V = 3.1) and 3.32 for DECaPS (Zucker+25, R_V = 3.32); so
# E = 0.986 E_B19, 1.195 E_DC, 0.986 E_SFD. SFD gives no uncertainty: sigma_SFD = 0.01, and the
# step-6c prior adds its fractional floor.
MAP_AV = {"Bayestar19": 2.74, "DECaPS": 3.32, "SFD": 2.74}


def map_to_E(release, curve_path=None):
    """(factors, sfd_sigma): E = factors[map] x native map value (Bayestar19 / DECaPS
    posterior samples, SFD E(B-V)); sfd_sigma(native SFD) is the SFD uncertainty in E."""
    lam, A = np.loadtxt(curve_path or product("extinction_curve", release), skiprows=1).T   # mag per E
    a540 = float(np.interp(540.0, lam, A))
    c = {k: v / a540 for k, v in MAP_AV.items()}
    return c, lambda sfd: np.full(np.shape(sfd), 0.01)


def load_extinction_curve(path):
    """A_lam per unit E on the XP sampling, as an optical depth (flux * exp(-E A))."""
    from scipy.interpolate import interp1d
    lam, A = read_extinction_curve(path)
    return interp1d(lam, A, kind="linear", fill_value="extrapolate")(SAMPLING)


def load_ms_grid(path):
    """Returns (flux (M, L), params, F) where F (M, L, L) is the fractional
    template covariance (intrinsic shape scatter + template-mean uncertainty),
    or None for grids built without it."""
    from astropy.table import Table
    t = Table.read(path)
    flux = np.asarray(t["mean_flux"], dtype=np.float64)
    params = {k: np.asarray(t[k], dtype=np.float64)
              for k in ("bp_rp", "mg", "count")}
    F = None
    if "scatter_frac" in t.colnames:
        F = np.asarray(t["scatter_frac"], np.float64) + np.asarray(t["mean_cov_frac"], np.float64)
        # Sparse templates have rank-deficient member covariances and float32
        # storage adds tiny negative eigenvalues: project onto PSD.
        ev, U = np.linalg.eigh(0.5 * (F + F.transpose(0, 2, 1)))
        F = (U * np.clip(ev, 0, None)[:, None, :]) @ U.transpose(0, 2, 1)
    return flux, params, F


def subset_rows(table, source_ids):
    """Rows of `table` for the given sorted source_ids, in that order; every
    id must be present. The table is sorted by source_id first if needed."""
    sid = np.asarray(table["source_id"])
    if np.any(sid[1:] < sid[:-1]):
        order = np.argsort(sid, kind="stable")
        table, sid = table[order], sid[order]
    rows = np.searchsorted(sid, source_ids)
    assert np.all(rows < len(sid)) and np.array_equal(sid[rows], source_ids)
    return table[rows]


def read_table(path, columns=None):
    """An astropy HDF5 table. With columns, only those fields (plus source_id) are read, with h5py: no units, meta
    or masks, i.e. np.asarray of what Table.read gives, and much faster for a few columns of a wide or long table."""
    from astropy.table import Table
    if columns is None:
        return Table.read(path)
    import h5py
    with h5py.File(path, "r") as f:
        return Table(f["__astropy_table__"].fields(list(dict.fromkeys(["source_id", *columns])))[:])


def load_star_tables(paths, xp_data, meta_cols=None, ext_cols=None):
    """Metadata and extinction tables restricted to the stars of the XP spectra
    file and row-aligned with it (subset_rows; the stored tables need not be sorted).
    meta_cols / ext_cols: read only these columns (read_table); None = all."""
    xp_ids = xp_data["source_id"][:]
    meta = read_table(paths["xp_metadata"], meta_cols)
    ext = read_table(paths["extinction_params"], ext_cols)
    # Spectra files can hold stars that are not in the metadata (rows left over from earlier
    # selections, none of them targets). Give those a placeholder row
    # with NaN parallax columns, so tables stay row-aligned with the spectra file and the
    # stars are never selected (select_parallax needs a finite parallax).
    msid = np.asarray(meta["source_id"], np.int64)
    missing = ~np.isin(xp_ids, msid)
    if missing.any():
        import warnings
        from astropy.table import vstack
        filler = meta[np.zeros(int(missing.sum()), int)]          # copies of one row
        filler["source_id"] = np.asarray(xp_ids, np.int64)[missing]
        for c in filler.colnames:
            if c != "source_id" and filler[c].dtype.kind == "f":
                filler[c] = np.nan
        warnings.warn(f"{int(missing.sum()):,} spectra rows have no metadata: placeholder rows "
                      "with NaN parallax (never selected)")
        meta = vstack([meta, filler], metadata_conflicts="silent")
    # extinction covers every step-1 star; keep the XP stars' rows
    meta, ext = subset_rows(meta, xp_ids), subset_rows(ext, xp_ids)
    return meta, ext


def select_parallax(meta, snr_min=PARALLAX_SNR_MIN, plx_col="parallax", err_col="parallax_error"):
    """Rows with positive parallax and S/N > snr_min, from the given columns."""
    plx = np.asarray(meta[plx_col], dtype=np.float64)
    eplx = np.asarray(meta[err_col], dtype=np.float64)
    ok = (np.isfinite(plx) & np.isfinite(eplx) & (plx > 0) & (eplx > 0)
          & (plx / np.where(eplx > 0, eplx, 1.0) > snr_min))
    return np.where(ok)[0]


# ------------------------------------------------------------------
# Prefetching HDF5 reader
# ------------------------------------------------------------------
def _read_rows(dset, idx, span_factor=6.0):
    """
    Read rows `idx` (sorted ascending). One contiguous slice + numpy
    subselection when the span is not much larger than the request: h5py
    fancy indexing is slow and holds the GIL.
    """
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    if (hi - lo) <= span_factor * len(idx):
        block = dset[lo:hi]
        return np.ascontiguousarray(block[idx - lo])
    return dset[idx]


class Prefetcher:
    """Reads super-batches on a worker thread into two reused pinned buffers."""

    def __init__(self, xp_data, sel, io_chunk):
        self.flux_ds = xp_data["flux"]
        self.cov_ds = xp_data["flux_covariance"]
        self.sel = sel
        self.io_chunk = io_chunk
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.buf = [None, None]

    def _load(self, s0, s1, slot):
        idx = self.sel[s0:s1]
        flux = np.asarray(_read_rows(self.flux_ds, idx), dtype=np.float32)
        cov = np.asarray(_read_rows(self.cov_ds, idx), dtype=np.float32)
        n = len(idx)
        import torch                    # lazy: xpob.io (grids, releases) works without torch
        if self.buf[slot] is None:
            pin = torch.cuda.is_available()
            fb = torch.empty((self.io_chunk,) + flux.shape[1:], dtype=torch.float32)
            cb = torch.empty((self.io_chunk,) + cov.shape[1:], dtype=torch.float32)
            self.buf[slot] = (fb.pin_memory(), cb.pin_memory()) if pin else (fb, cb)
        fb, cb = self.buf[slot]
        fb[:n].copy_(torch.from_numpy(flux))
        cb[:n].copy_(torch.from_numpy(cov))
        return fb[:n], cb[:n]

    def __iter__(self):
        n = len(self.sel)
        bounds = [(s0, min(s0 + self.io_chunk, n))
                  for s0 in range(0, n, self.io_chunk)]
        fut = self.pool.submit(self._load, *bounds[0], 0)
        for i, (s0, s1) in enumerate(bounds):
            flux, cov = fut.result()
            if i + 1 < len(bounds):
                fut = self.pool.submit(self._load, *bounds[i + 1], (i + 1) % 2)
            yield s0, s1, flux, cov

    def close(self):
        self.pool.shutdown(wait=False)
