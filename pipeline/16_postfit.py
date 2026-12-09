"""
Step 16: fit table + selection table -> the Paper I OB catalogue (XPOB3 main table; with --full-out also the same
columns for every fitted star).

    python pipeline/16_postfit.py --release r33 --fit runs/r33/fit_merged.fits --select runs/r33/select.fits \
        --rv-table runs/r33/rv_column.fits --keep-sfd --e-pocket 2 --out runs/r33/xpob3_main.fits
    r3.4 (the Paper I run) adds the hot-pass options and the preselection flag:
        --sys-hot 0.06 --label-all-blue -0.36 --hot-unval-e 3 --hot-unval-mg0 -2 --o-veto-zams --o-veto-mg0 -3.5 \
        --extra-ids IDS_P1.npy --first-select runs/r34/select_p1.fits

Inputs: the merged fit table (python -m xpob.fit, xpob.hotpass merge) and its selection table (python -m
xpob.select, xpob.hotpass merge), row-aligned; the release's xp_metadata (ra, dec, G), distances (step 5: r_lo,
r_hi) and extinction_params (step 6: E_param_step6), or the paths given by --metadata, --distances, --ext-params;
calibration/colour_teff_relation_v1.json, calibration/mist_bc_gaia.npz, calibration/mist_ext_eep480.npz (xpob.mist);
optional: the R_V column table of step 15b (--rv-table), the first-pass selection (--first-select), the ids of the
looser preselection (--extra-ids), the hot-pass selection (--hot-select), a reference-temperature cross-match
(--xmatch: purity and completeness in the count file).

Rules (Paper I Sec. 4; ported from the research code's postfit_r32.py at aa3e325):
  OB        (BP-RP)_0,fit < OB_CUT = +0.007, i.e. Teff > 10 kK on the colour-Teff relation v1.
  parallax  S/N = parallax / parallax_error of the fit table, WITH MA22's RUWE > 1.4 factor (the fit sample's own
            S/N cut omits it; Paper I Sec. 4.1): the 40,305 high-RUWE OB stars that pass only without the factor
            stay out of the main table (78% fail C*, 73% hot on R26).
            --snr-error selection gives the reverted rule (xpob.astrometry.selection_error, G and RUWE from
            xp_metadata), for tests only. The output holds S/N > --plx-snr (default 2); bit 256 marks 2 < S/N <= 5.
  quality   CUTS: usable fitted E (E_from_fit and a finite (BP-RP)_0,fit), gof_p_emp >= 1e-3, and not SFD-only
            (dust_map == SFD or sfd_only); --keep-sfd keeps the SFD-only stars with bit 1 (r3.3/r3.4: --keep-sfd
            --e-pocket 2). --e-pocket X drops stars with E_fit >= X E_map at E_map > 0.2, on every map (fitted E far
            above the map: mostly cool stars reddened too much; 20-25% pure on Rix+26 / LAMOST). FLAGS only: C*
            excess, E not validated, high-E DECaPS, MS+MS strict and candidate, red edge.
  Teff      colour stars: log T = poly(c0), c0 = (BP-RP)_0,fit, valid -0.36 <= c0 <= +0.40 (17.8 to 7.2 kK).
            hot-pass stars (hot_pass of the merged fit table): the IACOB template label ms_teff_marg, joined to the
            colour value in log T with a weight w set by the label (--join label, default): w = 0 (colour) where the
            label is <= 20 kK, w = 1 (label) where it is >= 22 kK, linear in log T between (bit 128 = a blend). The
            IACOB dwarf templates start at 20 kK, so a 15-18 kK star in the hot pass gets a label of 18-21 kK, too
            hot, while its colour still measures Teff. --join c0: the first r3.2 join, w from 0 at c0 = -0.30 to 1
            at -0.36. Stars bluer than -0.36 WITHOUT a hot pass get the lower limit T(-0.36) = 17.8 kK (bit 32);
            their log L and mass are lower limits, P_O, logL_err and logAge are empty.
  Teff_err  sigma(log T)^2 = [(1-w) dlogT/dc0 sigma_c0]^2 + [w sigma_label]^2 + sys^2, with
            sigma_c0^2 = (k ms_dE_sd)^2 + 0.01^2 (k = E(BP-RP)/E of the star, 1.32 if undefined; ms_dE_sd 0.03 if not
            positive), sigma_label = ms_teff_sd in dex, sys = 0.04 dex for the colour relation (LAMOST-Rix scale
            difference), rising linearly with w to --sys-hot (default 0.10 dex) for a pure label.
  p_OB      P(Teff > 10 kK) = Phi((log T - 4) / sigma(log T));  P_O = P(Teff > 30 kK), same Gaussian.
  A_V       2.779 E_fit.   d = d_kpc of the selection table (step-5 median distance).
  log L     (4.74 - M_G,0,fit - BC_G(Teff)) / 2.5, MIST BC_G at log g = 4.
  logL_err  sigma(log L)^2 = (0.4 sigma_MG0)^2 + (0.4 dBC_G/dlogT sigma(log T))^2, sigma_MG0^2 = (1.086 s_u)^2 +
            sigma_AG^2: s_u is the fit's sd of u = ln k, k = (parallax x distance)^2, so the distance-modulus error
            is 5/ln10 x s_u/2; sigma_AG = (A_G_fit / E_fit) ms_dE_sd. Empty for Teff lower limits. The E-Teff
            covariance is neglected. With --rv-table (step 15b) the extinction-curve term sigma_logL_RV_nocorr (the
            R_V error of the uncorrected log L, f k_L E x 0.3) is added in quadrature and written as logL_err_RV.
  mass      initial mass and log age, MIST v1.2 solar tracks at (Teff, log L), single-star values for every star
            (xpob.mist.mist_mass_age_tracks): linear interpolation over the track points inside the area the tracks
            cover; below the ZAMS logAge = NaN and mass = ZAMS mass at the star's Teff (bit 2048). Teff lower limits:
            logAge NaN (mass stays, a lower limit).
            mass_p16/mass_p84, logAge_p16/logAge_p84 (--mass-mc N, default 200 draws; Paper I Sec. 3.3): Monte Carlo
            percentiles. Each draw perturbs the error sources of Teff and log L as above: one extinction offset
            dE ~ N(0, ms_dE_sd) that moves c0 (bluer) and M_G,0 (brighter) together, so the Teff and L errors are
            correlated; the 0.01 mag c0 floor; the label spread; the Teff systematic; s_u; and the R_V term. Mass and
            age come from xpob.mist.mist_mass_age_grid. Draws below the ZAMS have mass = ZAMS mass and count as
            younger than every track, so logAge_p16 is empty when >= 16% of the draws fall below the ZAMS (logAge_p84
            is then an upper limit on the age; both empty at >= 84%). Empty for Teff lower limits, and where fewer
            than half of the draws land on the tracks.
  flags     bit mask, FLAG_BITS. Two MS+MS tiers: bit 16 = strict (detected_msms, 1% single-star false-positive
            rate), bit 1024 = candidate tier (candidate_msms, 10%, defined at (BP-RP)_0 >= -0.1 only); a star can
            carry both, either or none; selection tables without the columns (single-star runs) leave them 0.
            Bit 32768 (--extra-ids FILE, r3.4; Paper I Sec. 2.5): the star was added to the fit sample
            by the looser preselection (colour at E + 2 sigma_E < 0.5, M_G,0(r_hi) < 0); 68% pure on Rix+26 on the
            12-03 test (main table 87%). Cuts apply to them like to every other star. flags is int32.
  IACOB fit p_iacob = ms_iacob_marg of the hot pass (weight of the IACOB template rows in the label marginalisation),
            p_iacob_sg = ms_iacob_sg_marg (the IACOB supergiant rows, <= p_iacob); NaN without a hot pass. Bit 8192 =
            well fit by an IACOB template: hot pass, p_iacob > 0.5 and the HOT PASS's gof_p_emp >= 1e-3. Selection
            tables whose merge kept the first-pass gof_p_emp (header HOTKEEP "first-pass model choice...", r3.2) read
            it from the hot-pass selection (--hot-select; default the header HOTPASS). Fit tables without
            ms_iacob_marg: no p_iacob columns, bit 8192 never set.
  hot pass  options for the regularised IACOB hot grid (D2p0; r3.4; Paper I Sec. 3.1, 3.3), all OFF by default:
            --sys-hot S: systematic of a pure label (D2p0: 0.06 dex).
            --first-select P1: the first-pass selection table (gate variables c0, E_fit, M_G,0), needed by:
            --label-all-blue C: hot-pass stars with first-pass c0 < C (D2p0: -0.36) take the label at every Teff
              (w = 1) instead of the colour relation (clamped at 17.8 kK) for labels <= 20 kK.
            --hot-unval-e E, --hot-unval-mg0 M (--hot-unval-t T, default 30 kK): bit 16384 "hot-pass Teff not
              validated" for hot-pass stars with first-pass E_fit >= E (D2p0: 3) or a label >= T at first-pass
              M_G,0 > M (D2p0: -2). Teff is kept.
            --o-veto-zams, --o-veto-mg0 M (--o-veto-e E, default 1.1): O-label veto. Hot-pass stars with Teff >= 30 kK
              below the MIST ZAMS (bit 2048), or with first-pass E_fit >= E and M_G,0 >= M (this selection; D2: -3.5),
              get bit 16384 and an empty P_O. Teff is kept.
            --o-keep AV1 AV2 MG0 (OFF by default): purity rule for the O label, so that the O label is pure
              (Paper I Sec. 3.3 and 5.2; r3.4: 2.5 5.5 -4.25).
              A hot-pass label >= 30 kK (not a limit) stays an O label only if A_V <= AV1, or A_V <= AV2 and
              M_G,0 <= MG0 (hot-pass fit); the others join the O veto (bit 16384, P_O empty).
            --o-demote: every vetoed O label takes the colour Teff (hot-pass weight w = 0, as without a hot pass): a
              lower limit (bit 32) where (BP-RP)_0,fit is bluer than the relation, with log L, mass and age from that
              Teff. hot_pass (bit 64), bit 8192 and p_iacob still describe the hot pass. No star leaves the catalogue.
            --o-sfd RATIO DMIN (OFF by default; Paper I Sec. 3.3; r3.4: 2 3): a hot-pass O label
              (>= 30 kK, not a limit) on an SFD-only star (bit 1) with E_fit >= RATIO * E_map and d_kpc > DMIN joins
              the O veto (with --o-demote: colour Teff). With --e-pocket-3d these stars enter the catalogue; on r34s
              the distant ones are F/G bright giants on Rix+26.
            --e-pocket-3d [--e-pocket-3d-dmax D] (OFF by default; Paper I Sec. 4.1; r3.4: D = 5): the --e-pocket
              drop applies to 3D-map priors only, because SFD is a total column; SFD-only stars (bit 1) are exempt, at
              d_kpc < D only when D is given. --e-pocket-3d-nobase (likely cool giants stay out): rows with
              bit 131072 (--base-misfit) are never exempt; the flagged SFD-only entrants are ~92% late type by 2MASS.
            --hot-recolour GRID (OFF by default; xpob/bands.py _monotone_range):
              the hot-pass rows' A_G_fit, bp_rp0_fit and mg0_fit are solved again with
              band_extinctions_sed_solve(max(E_fit, 0), bp_rp, curve, GRID), the colour solve that clamps a library end
              too steep for one root, before anything else uses them. GRID = the hot select's BANDSED
              (hot_iacob/ms_af_rej3d8_iacobV3sg_v2_D2p0_cal.h5). Without the clamp the hot library sent rows above
              E_fit ~ 1.5 to bp_rp0_fit ~ -0.8 (A_G 0.1-0.3 mag too large). Teff (blend), log L, mass and age follow.
              Order: recolour, then the O rule, then --hot-misfit.
            --hot-misfit E CHI (OFF by default; Paper I Sec. 4.1; r3.4: 2 3): hot-pass rows with E_fit >= E and
              hot-pass chi2/dof >= CHI (ms_chi2 of the
              merged fit table / 52 dof) are likely cool giants posing as reddened hot stars (2MASS Q index: 92% late
              type on r34s). They get flag bit 65536 (flag_hot_misfit in the full table) and leave the main table.
              As in xp-ob, they are dropped only when the table is written: the mass/age Monte Carlo draws of every
              other row are those of the table without the drop.
            --base-misfit E CHI (OFF by default; Paper I Sec. 4.1; r3.4: 2.5 3; needs
              --first-select): rows NOT in the hot pass with E_fit >= E and first-pass chi2_best / 52 >= CHI (the
              --first-select table, matched by source_id) get flag bit 131072 (flag_highE_misfit): possibly cool giants
              (68% late type by 2MASS on r34s). Flag only: the rows stay in the main table, no column changes.
              Header key FLGBIT17 (FITS keys hold 8 characters).
            --cool-drop T (OFF by default; Paper I Sec. 4.1, Teff > 10 kK; r3.4: 1e4): rows whose final
              Teff < T get flag bit 262144 (flag_cool_refit in the full table) and leave the main table, dropped when
              the table is written, like bit 65536 (r34s: 381 hot-pass rows at 6-10 kK, all p_OB < 0.5). Header keys
              COOLDROP and FLGBIT18. In the full table the bit is set on catalogue and hot-pass rows only (not on the
              fitted A/F stars, whose colour Teff is below 10 kK anyway).
            --base-misfit-drop (OFF by default; needs --base-misfit; Paper I Sec. 4.1, likely cool giants): the
              bit-131072 rows also leave the main table at write time, like bits
              65536 / 262144 (r34o: 9,619 rows). flag_highE_misfit then moves to the full table only (it would be
              False on every main row). Header key BMISDROP.

Outputs:
  --out              the main table, RELEASE column names (RELEASE_COLUMNS below; units and descriptions in the FITS
                     header, one TCOMM per column), sorted by source_id; header keys record the cuts and options.
                     --internal-names writes the research code's column names instead (source_id, ra, dec, G, Teff,
                     Teff_err, A_V, d, logL, logL_err, [logL_err_RV], mass, logAge, mass_p16, mass_p84, logAge_p16,
                     logAge_p84, p_OB, P_O, [p_iacob, p_iacob_sg], flags, bp_rp0_fit, e_bp_rp0_fit, plx_snr): the
                     acceptance check against xp-ob's postfit output.
  --full-out PATH    the same columns for EVERY row of the fit table, plus OB (1: (BP-RP)_0,fit < +0.007, 0: redder,
                     -1: unclassified, no usable fitted E) and in_main (the row is in the main table). Main-table rows
                     carry the main table's values (the same Monte Carlo draws); the other rows draw with seed + 1.
  <out>.counts.txt   counts for the three parallax options (no cut, > 2, > 5); with --xmatch purity and completeness
                     against Rix+26, LAMOST (Xiang+22) and IACOB by G, E and distance, p_OB reliability, Teff residuals.
  <out>.json         provenance sidecar (git state, inputs, options).
Not computed here: flag_template_edge of the paper's column table (no definition for this catalogue yet).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REL = ROOT / "calibration/colour_teff_relation_v1.json"
OB_CUT = 0.007
GOF_MIN = 1e-3
AV_PER_E = 2.779
SG_MG = -5.0                       # flag_supergiant: M_G,0 < -5
C_JOIN = (-0.30, -0.36)            # --join c0: hot-pass weight 0 -> 1 in colour
T_JOIN = (2.0e4, 2.2e4)            # --join label: hot-pass weight 0 -> 1 in label Teff
SYS_COL, SYS_HOT = 0.04, 0.10      # dex
K_DEFAULT = 1.32
FLAG_BITS = {1: "SFD-only extinction prior (written only with --keep-sfd)", 2: "flag_E_unvalidated", 4: "flag_hiE_decaps",
             8: "C* excess (cstar_ok False)", 16: "MS+MS binary, strict (detected_msms, 1% FP); mass is single-star",
             32: "Teff, logL, mass are lower limits (bluer than the relation, no hot pass); logAge NaN",
             64: "hot pass (IACOB templates)", 128: "Teff is a colour/label blend", 256: "parallax S/N <= 5",
             512: "red edge (flag_red_edge)",
             1024: "MS+MS candidate tier (candidate_msms, 10% FP, c0 >= -0.1)",
             2048: "below the MIST ZAMS: logAge NaN, mass = ZAMS mass at Teff (--age-interp tracks)",
             4096: "best template on the empirical grid's blue or bright edge (flag_template_edge)",
             8192: "well fit by an IACOB template (p_iacob > 0.5, hot-pass gof_p_emp >= 1e-3)",
             32768: "added by the looser preselection (E + 2 sigma_E rule, r3.4); 68% pure on R26 (--extra-ids)"}
# Bit 65536 (--hot-misfit, r3.4) is written to the header only when the option is used (FLG65536 below), so tables
# made without it keep xp-ob's header cards.
XP_DOF = 52                        # degrees of freedom of the XP chi2 (ms_chi2), as in the hot-pass 2MASS check
# Bit 4096 (Paper I App. C; was the research R_V rescue --gof-rv, never set in a release): flag_template_edge = the
# single-star fit's best template is an edge template of the empirical MS grid (the bluest at its M_G or the
# brightest at its colour; edge_templates()); hot-pass rows on IACOB templates are not flagged. Release schema only
# (--internal-names reproduces the research table, which has no such bit).

# Release schema: (release name, internal / source name, unit, description). Order of the paper's column table
# (xp-ob analysis/paper1_figs/tab_columns.py), plus e_BPRP0, n_eff, flag_RV, below_ZAMS, plx_snr_le5,
# flag_hot_unvalidated and flags. Sources: "t:" the internal table, "F:" the fit table, "S:" the selection table,
# "X:" computed or looked up here.
RELEASE_COLUMNS = [
    ("source_id", "t:source_id", "", "Gaia DR3 source_id"),
    ("RA_ICRS", "t:ra", "deg", "Right ascension (Gaia DR3, epoch 2016.0)"),
    ("DE_ICRS", "t:dec", "deg", "Declination (Gaia DR3, epoch 2016.0)"),
    ("Gmag", "t:G", "mag", "Gaia DR3 G magnitude"),
    ("plx", "F:parallax", "mas", "Parallax corrected for the zero point, as used in the fit"),
    ("e_plx", "F:parallax_error", "mas", "Parallax uncertainty (inflated, external), as used in the fit"),
    ("plx_snr", "t:plx_snr", "", "Parallax S/N, plx / e_plx (e_plx with the RUWE > 1.4 factor); the main table has "
                                 "plx_snr > 2"),
    ("dist", "t:d", "kpc", "Distance: median of the parallax posterior (step 5)"),
    ("b_dist", "X:b_dist", "kpc", "Distance 16th percentile (step 5)"),
    ("B_dist", "X:B_dist", "kpc", "Distance 84th percentile (step 5)"),
    ("dust_map", "F:dust_map", "", "Dust map that sets the extinction prior (Edenhofer23, Bayestar19, DECaPS or SFD)"),
    ("E_m", "X:E_m", "", "Map extinction E_m (step 6 E_param_step6), in Zhang+23 units, before gluing"),
    ("E_map", "F:E_map", "", "Prior extinction from the dust map at the star's distance (glued)"),
    ("e_E_map", "F:sigma_E_map", "", "Width of the extinction prior"),
    ("E_fit", "S:E_fit", "", "Fitted extinction E_map + dE of the single-star fit (evidence-weighted over templates)"),
    ("e_E_fit", "F:ms_dE_sd", "", "Uncertainty of E_fit (spread over templates)"),
    ("AV", "t:A_V", "mag", "A_V = 2.779 E_fit (mean extinction curve, R_V = 3.1)"),
    ("e_AV", "X:e_AV", "mag", "Uncertainty of AV, 2.779 e_E_fit"),
    ("RV", "X:RV", "", "R_V diagnostic from a one-template refit with R_V free; empty where the data do not "
                       "constrain it (flag_RV false). Not used for any other column"),
    ("e_RV", "X:e_RV", "", "Uncertainty of RV (formal error with a 0.15 floor in quadrature); empty where RV is"),
    ("flag_RV", "X:flag_RV", "", "R_V constrained by the data: E_rv > 0.5 and formal error < 0.21"),
    ("e_logL_RV", "t:logL_err_RV", "[Lsun]", "R_V term of the logL uncertainty (population spread 0.3); in e_logL"),
    ("BPRP0", "t:bp_rp0_fit", "mag", "(BP-RP)_0 with the fitted extinction; OB = BPRP0 < +0.007 (10 kK)"),
    ("e_BPRP0", "t:e_bp_rp0_fit", "mag", "Uncertainty of BPRP0 (fitted-E spread and a 0.01 mag floor)"),
    ("MG0", "S:mg0_fit", "mag", "M_G,0 with the fitted extinction at the median distance"),
    ("Teff", "t:Teff", "K", "Effective temperature (colour relation v1, IACOB hot-pass label, or their blend)"),
    ("e_Teff", "t:Teff_err", "K", "Teff uncertainty, including the scale systematic"),
    ("Teff_lowerlimit", "X:Teff_lowerlimit", "", "Teff, logL, Mass are lower limits (bluer than the colour relation, "
                                                 "BPRP0 < -0.36, without a usable hot-pass label: no hot pass, a label "
                                                 "below 20 kK, or a vetoed O label); logAge, e_logL and P_O empty (flag bit 32)"),
    ("Teff_method", "X:Teff_method", "", "colour (relation v1) / IACOB (hot-pass label) / blend / colour_lim "
                                         "(lower limit)"),
    ("BC_G", "X:BC_G", "mag", "MIST bolometric correction at Teff and log g = 4"),
    ("logL", "t:logL", "[Lsun]", "log10 luminosity, (4.74 - MG0 - BC_G) / 2.5"),
    ("e_logL", "t:logL_err", "[Lsun]", "Uncertainty of logL (distance, extinction, Teff and the R_V term)"),
    ("Mass", "t:mass", "Msun", "Initial mass, MIST v1.2 [Fe/H] = 0 tracks at (Teff, L), single star"),
    ("b_Mass", "t:mass_p16", "Msun", "Mass 16th percentile (Monte Carlo)"),
    ("B_Mass", "t:mass_p84", "Msun", "Mass 84th percentile (Monte Carlo)"),
    ("logAge", "t:logAge", "[yr]", "log10 age from the same tracks; empty below the ZAMS and for Teff lower limits"),
    ("b_logAge", "t:logAge_p16", "[yr]", "logAge 16th percentile; empty when >= 16% of the draws fall below the "
                                         "ZAMS (B_logAge is then an upper limit)"),
    ("B_logAge", "t:logAge_p84", "[yr]", "logAge 84th percentile; empty when >= 84% of the draws fall below the ZAMS"),
    ("flag_supergiant", "X:flag_supergiant", "", "MG0 < -5: likely supergiant, whose colour Teff is too hot"),
    ("flag_template_edge", "X:flag_template_edge", "", "Best single-star template is on the empirical grid's blue edge (bluest at its M_G) or bright edge (brightest at its colour) (flag bit 4096)"),
    ("hot_pass", "X:hot_pass", "", "Refitted with the IACOB hot-star templates (flag bit 64)"),
    ("p_iacob", "t:p_iacob", "", "Weight of the IACOB templates in the hot-pass fit; empty without hot_pass"),
    ("p_iacob_sg", "t:p_iacob_sg", "", "Weight of the IACOB supergiant templates in the hot-pass fit"),
    ("flag_iacob_fit", "X:flag_iacob_fit", "", "Well fit by an IACOB template: p_iacob > 0.5 and hot-pass empirical "
                                               "p >= 1e-3 (flag bit 8192)"),
    ("P_MSMS", "X:P_MSMS", "", "Posterior probability of the binary (MS+MS) model, equal model priors; empty for "
                               "single-star runs"),
    ("logZ_ratio", "X:logZ_ratio", "", "log10 (Z_MSMS / Z_MS); empty for single-star runs"),
    ("flag_binary", "X:flag_binary", "", "Strict binary candidate (1% of held-out members pass); -1 = not computed"),
    ("cand_binary", "X:cand_binary", "", "Binary candidate tier (10% of held-out members pass; BPRP0 >= -0.1 "
                                         "only); independent of flag_binary; -1 = not computed"),
    ("gof_p", "S:gof_p_emp", "", "Empirical goodness-of-fit p-value of the best model (held-out members)"),
    ("n_eff", "F:ms_neff", "", "Effective number of templates in the single-star fit"),
    ("p_OB", "t:p_OB", "", "Probability that Teff > 10 kK, from Teff and its uncertainty"),
    ("P_O", "t:P_O", "", "Probability that Teff > 30 kK; empty for Teff lower limits and vetoed O labels"),
    ("Cstar_ok", "X:Cstar_ok", "", "Reliable BP/RP photometry, |C*| < 3 sigma_C* (Riello+21); flag bit 8 if false"),
    ("flag_E_unvalidated", "X:flag_E_unvalidated", "", "DECaPS sightline with E_m > 2, where no reference tests the "
                                                       "extinction (flag bit 2)"),
    ("flag_hiE_decaps", "X:flag_hiE_decaps", "", "flag_E_unvalidated for a hot fit (flag bit 4)"),
    ("sfd_only", "X:sfd_only", "", "Extinction prior from SFD only (flag bit 1)"),
    ("flag_presel", "X:flag_presel", "", "Added by the looser preselection, colour below 0.5 at E + 2 sigma_E of the "
                                         "prior (flag bit 32768); lower purity"),
    ("flag_hot_unvalidated", "X:flag_hot_unvalidated", "", "Second-fit temperature not trusted: a vetoed O-type "
                                                           "label, now with the color temperature (P_O empty), or a "
                                                           "refitted star with first-fit E_fit >= 3, or with an O-type "
                                                           "label at M_G,0 > -2 (flag bit 16384)"),
    ("flag_highE_misfit", "X:flag_highE_misfit", "", "Possibly a cool giant: base-grid fit at high E_fit with a poor fit "
                                                 "(2MASS check, ~2/3 late type; flag bit 131072); in the main table only without --base-misfit-drop"),
    ("flag_hot_misfit", "X:flag_hot_misfit", "", "Likely cool giant posing as a reddened hot star: hot pass with "
                                                 "high E_fit and a poor fit (2MASS check); not in the main table "
                                                 "(flag bit 65536)"),
    ("flag_cool_refit", "X:flag_cool_refit", "", "Refitted star whose final Teff is below 10 kK (p_OB < 0.5); not in "
                                                 "the main table (flag bit 262144)"),
    ("below_ZAMS", "X:below_ZAMS", "", "Below the MIST ZAMS: no logAge, Mass = ZAMS mass at Teff (flag bit 2048)"),
    ("plx_snr_le5", "X:plx_snr_le5", "", "Parallax S/N <= 5 (flag bit 256)"),
    ("flag_noMS", "X:flag_noMS", "", "No usable single-star fit (no fitted E); stellar parameters not given"),
    ("flag_poorMS", "X:flag_poorMS", "", "Poor fit, empirical p < 1e-3"),
    ("flags", "t:flags", "", "Bit mask (FLAGn header keys)"),
]
FLAG_COLUMNS = {"sfd_only": 1, "flag_E_unvalidated": 2, "flag_hiE_decaps": 4, "Teff_lowerlimit": 32, "hot_pass": 64, "flag_template_edge": 4096,
                "plx_snr_le5": 256, "below_ZAMS": 2048, "flag_iacob_fit": 8192, "flag_hot_unvalidated": 16384,
                "flag_presel": 32768, "flag_hot_misfit": 65536,
                "flag_highE_misfit": 131072, "flag_cool_refit": 262144}
# The main table (xpob3_main) keeps these core columns (Paper I App. C; flag_hot_unvalidated and flag_highE_misfit
# are there because the paper's column table and text put them in the catalog; every column of
# RELEASE_COLUMNS stays in the full table). Columns absent from a run (e.g. the binary ones of a single-star run)
# are left out.
MAIN_COLUMNS = ("source_id", "RA_ICRS", "DE_ICRS", "Gmag", "plx", "e_plx", "plx_snr", "dist", "b_dist", "B_dist",
                "E_m", "E_fit", "e_E_fit", "AV", "BPRP0", "e_BPRP0", "Teff", "e_Teff", "logL", "e_logL",
                "Mass", "b_Mass", "B_Mass", "logAge", "b_logAge", "B_logAge", "p_OB", "P_O",
                "P_MSMS", "logZ_ratio", "flag_binary", "cand_binary",
                "flags", "Teff_lowerlimit", "hot_pass", "sfd_only", "flag_E_unvalidated", "flag_presel", "flag_hot_unvalidated", "flag_highE_misfit")


def cols(path, names, optional=()):
    out = {}
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        have = d.columns.names
        for c in list(names) + [c for c in optional if c in have]:
            v = np.array(d[c])
            out[c] = np.char.strip(v.astype(str)) if v.dtype.kind == "S" else v
    return out


def match(path, names, ids, what):
    """Columns of a source_id table at ids (all must be present)."""
    T = cols(path, ["source_id"] + list(names))
    o = np.argsort(T["source_id"])
    j = np.clip(np.searchsorted(T["source_id"][o], ids), 0, len(o) - 1)
    assert np.all(T["source_id"][o][j] == ids), f"{what} does not cover every star"
    return {c: T[c][o][j] for c in names}


def parameters(S, F, join="label", sys_hot=SYS_HOT, w_one=None):
    """Teff, error, probabilities, luminosity, mass for every row. Returns a dict of arrays."""
    from xpob import mist as MI
    rel = json.loads(REL.read_text())
    p = np.array(rel["poly_logT_of_c0"])
    dp = np.polyder(p)
    lo, hi = rel["c0_range"]
    c0 = S["bp_rp0_fit"].astype(float)
    E = S["E_fit"].astype(float)
    n = len(c0)
    hot = F["hot_pass"].astype(bool) if "hot_pass" in F else np.zeros(n, bool)
    Th = F["ms_teff_marg"].astype(float)
    hot &= np.isfinite(Th) & (Th > 5e3)
    cc = np.clip(c0, lo, hi)
    ltc = np.polyval(p, cc)
    slope = np.polyval(dp, cc)
    with np.errstate(invalid="ignore", divide="ignore"):
        lth = np.where(hot, np.log10(Th), 0.0)
    if join == "c0":
        w = np.where(hot, np.clip((C_JOIN[0] - c0) / (C_JOIN[0] - C_JOIN[1]), 0, 1), 0.0)
    else:
        l0, l1 = np.log10(T_JOIN)
        w = np.where(hot, np.clip((lth - l0) / (l1 - l0), 0, 1), 0.0)
    if w_one is not None:                         # --label-all-blue: the label at every Teff for these hot-pass stars
        w = np.where(hot & w_one, 1.0, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (S["bp_rp"].astype(float) - c0) / E
        k = np.where((E > 0.05) & (k > 0.9) & (k < 1.7), k, K_DEFAULT)
        sE = F["ms_dE_sd"].astype(float)
        sE = np.where(np.isfinite(sE) & (sE > 0), sE, 0.03)
        s_c0 = np.sqrt((k * sE) ** 2 + 0.01 ** 2)
        s_lab = np.where(hot, F["ms_teff_sd"].astype(float) / (Th * np.log(10)), 0.0)
        s_lab = np.where(np.isfinite(s_lab), s_lab, 0.05)
    lt = (1 - w) * ltc + w * lth
    sys_ = SYS_COL + w * (sys_hot - SYS_COL)
    s_lt = np.sqrt(((1 - w) * slope * s_c0) ** 2 + (w * s_lab) ** 2 + sys_ ** 2)
    ok = np.isfinite(c0) & (c0 <= hi)
    # Teff lower limit: colour Teff clipped at the blue end of the relation (17.8 kK at c0 = lo). A hot-pass star
    # whose IACOB label is below T_JOIN[0] has w = 0 and keeps that clipped colour Teff, so it is a limit too
    # (before this, 834 main-table stars at 17,775.8 K were unflagged)
    lim = ok & (c0 < lo) & ~(hot & (w > 0))
    lt = np.where(ok, lt, np.nan)
    T = 10 ** lt
    bc = MI.bc_g()
    BC = bc(lt)
    L = (4.74 - S["mg0_fit"].astype(float) - BC) / 2.5
    with np.errstate(invalid="ignore", divide="ignore"):
        dbc = (bc(lt + 0.005) - bc(lt - 0.005)) / 0.01
        s_ag = np.where(E > 0.05, S["A_G_fit"].astype(float) / E, 2.4) * sE
        s_mg = np.sqrt((2.5 / np.log(10) * F["s_u"].astype(float)) ** 2 + s_ag ** 2)
        s_L = np.where(lim, np.nan, np.sqrt((0.4 * s_mg) ** 2 + (0.4 * dbc * s_lt) ** 2))
    mass, lage, below = MI.mist_mass_age_tracks(T, L)
    lage = np.where(lim, np.nan, lage)              # no age for a Teff lower limit
    return {"Teff": T, "Teff_err": T * np.log(10) * s_lt, "logT": lt, "s_logT": s_lt, "e_c0": s_c0, "BC_G": BC,
            "p_hot": ndtr((lt - 4.0) / s_lt), "P_O": np.where(lim, np.nan, ndtr((lt - np.log10(3e4)) / s_lt)),
            "logL": L, "logL_err": s_L, "e_mg0": s_mg, "mass": mass, "logAge": lage, "lim": lim, "below_zams": below,
            "hot": hot, "blend": hot & (w > 0) & (w < 1), "w": w,
            "logT_col": np.where(ok, ltc, np.nan), "logT_lab": np.where(hot, lth, np.nan),
            "_mc": {"c0": c0, "k": k, "sE": sE, "w": w, "lth": lth, "s_lab": s_lab, "sys": sys_,
                    "mg0": S["mg0_fit"].astype(float),
                    "agE": np.where(E > 0.05, S["A_G_fit"].astype(float) / np.where(E > 0.05, E, 1.0), 2.4),
                    "s_u": 2.5 / np.log(10) * F["s_u"].astype(float), "poly": p, "c0_range": (lo, hi)}}


def mass_age_mc(P, rows, eRV, ndraw, seed, chunk=20_000):
    """16th/84th percentiles of initial mass and log age for the output rows, by Monte Carlo through the same
    Teff and log L formulas as parameters(), one draw of each error source per star and draw (module doc).
    Returns (m16, m84, a16, a84); NaN for Teff lower limits and where < half the draws land on the tracks.
    log age: draws below the ZAMS count as younger than every track age, so a16 is NaN when >= 16% of the
    draws fall below the ZAMS (a84 then still bounds the age)."""
    from xpob import mist as MI
    q = P["_mc"]
    bc = MI.bc_g()
    lo, hi = q["c0_range"]
    rng = np.random.default_rng(seed)
    n = len(rows)
    out = [np.full(n, np.nan) for _ in range(4)]
    eRV = np.where(np.isfinite(eRV), eRV, 0.0)
    for s in range(0, n, chunk):
        r = rows[s:s + chunk]
        m = len(r)
        z = rng.standard_normal((6, ndraw, m))
        dE = q["sE"][r] * z[0]
        c0 = q["c0"][r] - q["k"][r] * dE + 0.01 * z[1]
        w = q["w"][r]
        lt = ((1 - w) * np.polyval(q["poly"], np.clip(c0, lo, hi)) + w * (q["lth"][r] + q["s_lab"][r] * z[2])
              + q["sys"][r] * z[3])
        mg0 = q["mg0"][r] - q["agE"][r] * dE + q["s_u"][r] * z[4]
        L = (4.74 - mg0 - bc(lt)) / 2.5 + eRV[s:s + chunk] * z[5]
        mass, lage, below = MI.mist_mass_age_grid(lt, L)
        good = np.isfinite(mass).sum(0) >= ndraw / 2
        with np.errstate(invalid="ignore"):
            mq = np.nanpercentile(np.where(good, mass, 1.0), (16, 84), axis=0)
            lage = np.where(below, -np.inf, lage)
            ok_a = (np.isfinite(lage) | below).sum(0) >= ndraw / 2
            aq = np.nanpercentile(np.where(ok_a, lage, 0.0), (16, 84), axis=0, method="nearest")   # no inf arithmetic
        aq = np.where(np.isfinite(aq), aq, np.nan)
        lim = P["lim"][r]
        for o, v, g in ((out[0], mq[0], good), (out[1], mq[1], good), (out[2], aq[0], ok_a), (out[3], aq[1], ok_a)):
            o[s:s + chunk] = np.where(g & ~lim & np.isfinite(P["logL"][r]), v, np.nan)
    return out


# ---------------------------------------------------------------------------------------------------------------
# count file
def reference(xmatch, ids):
    """Spectroscopic Teff for the given ids: dict name -> Teff (NaN where absent). Rix stars that fail the He-line
    gate count as cool (Teff capped at 9 kK). Also returns the full reference lists."""
    x = cols(xmatch, ["source_id", "rix", "rix_has_boss", "rix_boss_bad", "rix_snr", "rix_in_MCs", "rix_hot_confirmed",
                      "rix_Teff_fit", "xiang", "xiang_snrg", "xiang_Teff", "iacob", "iacob_teff"])
    q = x["rix"] & x["rix_has_boss"] & ~x["rix_boss_bad"] & (x["rix_snr"] > 20) & ~x["rix_in_MCs"]
    T = {"Rix": np.where(q, np.where(x["rix_hot_confirmed"], x["rix_Teff_fit"], np.minimum(x["rix_Teff_fit"], 9e3)), np.nan),
         "LAMOST": np.where(x["xiang"] & (x["xiang_snrg"] > 30), x["xiang_Teff"], np.nan),
         "IACOB": np.where(x["iacob"], x["iacob_teff"], np.nan)}
    o = np.argsort(x["source_id"])
    sid = x["source_id"][o]
    j = np.clip(np.searchsorted(sid, ids), 0, len(sid) - 1)
    hit = sid[j] == ids
    ref = {k: np.where(hit, v[o][j], np.nan) for k, v in T.items()}
    tot = {k: (sid[np.isfinite(v[o])], v[o][np.isfinite(v[o])]) for k, v in T.items()}
    return ref, tot


def frac(a, b):
    return f"{a / b:.3f}" if b >= 20 else "  -  "


def report(S, F, P, base, ob, snr, sfd, min_snr, xmatch, log):
    ids = S["source_id"].astype(np.int64)
    opts = (("no cut", np.ones(len(snr), bool)), ("S/N > 2", snr > 2), ("S/N > 5", snr > 5))
    log(f"OB = usable E & gof_p_emp >= {GOF_MIN:g} & (BP-RP)_0,fit < {OB_CUT:+.3f}. Fit table rows {len(ids):,}; usable {base.sum():,}.")
    det = S["detected_msms"].astype(bool)
    has_cand = "candidate_msms" in S
    cand = S["candidate_msms"].astype(bool) if has_cand else np.zeros(len(det), bool)
    log("\n## Counts\nparallax   N main(not SFD)  N SFD-only  sum p_hot(main)  hot pass  Teff>20kK  P_O>0.5  lower limits  MS+MS strict  MS+MS cand.tier  either")
    for nm, m in opts:
        a = ob & m & ~sfd
        log(f"{nm:9s} {a.sum():14,d} {(ob & m & sfd).sum():11,d} {P['p_hot'][a].sum():16,.0f} {(a & P['hot']).sum():9,d} "
            f"{(a & (P['Teff'] > 2e4)).sum():10,d} {(a & (P['P_O'] > 0.5)).sum():8,d} {(a & P['lim']).sum():13,d} "
            f"{(a & det).sum():12,d} {(f'{(a & cand).sum():,d}' if has_cand else 'n/a'):>16s} {(a & (det | cand)).sum():7,d}")
    if not has_cand:
        log("(no candidate_msms column: the candidate tier is not available for this run)")
    if not xmatch:
        log("\n(no --xmatch: purity, completeness and Teff residuals not computed)")
        return
    ref, tot = reference(xmatch, ids)
    log("\n## Purity and completeness (main table, not SFD; hot = T_spec > 10 kK)\n"
        "purity = hot fraction of our OB stars with a spectrum; compl(fit) = fraction of the hot reference stars in this\n"
        "fit table (usable, same S/N cut, not SFD) that we call OB; compl(all) = fraction of ALL hot reference stars in the catalogue.")
    log("reference parallax   N_spec  purity  compl(fit)  compl>12kK(fit)  compl(all)  N_hot(all)")
    for rn in ("Rix", "LAMOST", "IACOB"):
        T = ref[rn]
        has = np.isfinite(T)
        hot = has & (T > 1e4)
        tid, tT = tot[rn]
        nall = int((tT > 1e4).sum())
        for nm, m in opts:
            g = base & m & ~sfd
            a = g & ob
            incat = np.isin(tid[tT > 1e4], ids[a]).sum()
            log(f"{rn:8s} {nm:9s} {(a & has).sum():7,d}  {frac((a & hot).sum(), (a & has).sum())}   {frac((a & hot).sum(), (g & hot).sum())}"
                f"       {frac((a & has & (T > 1.2e4)).sum(), (g & has & (T > 1.2e4)).sum())}          {frac(incat, nall)}   {nall:8,d}")
    dflt = base & (snr > min_snr) & ~sfd
    G = S.get("G", np.full(len(ids), np.nan))
    log(f"\n## Purity / completeness(fit) by G, E_fit, distance (parallax S/N > {min_snr:g})")
    for qn, x, bins in (("G", G, [5, 10, 12, 13, 14, 15, 16, 17, 19]), ("E_fit", S["E_fit"], [0, 0.3, 0.65, 1.0, 1.5, 2.5, 6]),
                        ("d_kpc", S["d_kpc"], [0, 0.5, 1, 2, 3, 5, 8, 30]), ("plx S/N", snr, [2, 3, 5, 10, 20, 1e5])):
        log(f"{qn:8s} bin        N_OB     | Rix: N_spec purity compl | LAMOST: N_spec purity compl")
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = dflt & (x >= lo) & (x < hi)
            a = b & ob
            r = f"  {lo:>5g}-{hi:<6g} {a.sum():9,d}  |"
            for rn in ("Rix", "LAMOST"):
                T = ref[rn]
                has = np.isfinite(T)
                hot = has & (T > 1e4)
                r += f" {(a & has).sum():7,d} {frac((a & hot).sum(), (a & has).sum())} {frac((a & hot).sum(), (b & hot).sum())} |"
            log(r)
    log("\n## p_hot reliability (usable, not SFD, S/N > %g, c0 < 0.40): mean p_hot against the measured hot fraction" % min_snr)
    log("p_hot bin      Rix: N  mean p  frac hot | LAMOST: N  mean p  frac hot")
    pb = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 1.0001]
    for lo, hi in zip(pb[:-1], pb[1:]):
        r = f"  {lo:.2f}-{min(hi, 1):.2f}  |"
        for rn in ("Rix", "LAMOST"):
            T = ref[rn]
            b = dflt & np.isfinite(T) & (P["p_hot"] >= lo) & (P["p_hot"] < hi)
            r += f" {b.sum():7,d}  {P['p_hot'][b].mean() if b.sum() else np.nan:.3f}   {frac((T[b] > 1e4).sum(), b.sum())}  |"
        log(r)
    log("\n## Teff residuals, log T_ours - log T_spec: median (robust sigma) N, by T_spec; main OB table")
    a = dflt & ob

    def s(r):
        r = r[np.isfinite(r)]
        return f"{np.median(r):+.3f} ({1.4826 * np.median(np.abs(r - np.median(r))):.3f}) {len(r)}" if len(r) >= 15 else "-"
    tb = [(10, 12), (12, 15), (15, 18), (18, 22), (22, 26), (26, 30), (30, 35), (35, 50)]
    for lab, v, m in (("catalogue Teff", P["logT"], a), ("colour only", P["logT_col"], a),
                      ("hot pass: catalogue", P["logT"], a & P["hot"]), ("hot pass: label only", P["logT_lab"], a & P["hot"]),
                      ("hot pass: colour only", P["logT_col"], a & P["hot"])):
        if not m.any():
            continue
        for rn in ("Rix", "LAMOST", "IACOB"):
            T = ref[rn]
            with np.errstate(invalid="ignore", divide="ignore"):
                log(f"{lab:22s} {rn:7s} " + " | ".join(f"{x}-{y} {s((v - np.log10(T))[m & (T >= x * 1e3) & (T < y * 1e3)])}" for x, y in tb))
    for rn in ("Rix", "IACOB"):
        T = ref[rn]
        o = a & (T > 3e4)
        if o.sum() >= 5:
            log(f"O stars ({rn} > 30 kK) in the table: {o.sum()}; P_O > 0.5: {(o & (P['P_O'] > 0.5)).sum()}; lower-limit flag: {(o & P['lim']).sum()}; "
                f"stars with P_O > 0.5 and a {rn} Teff: {(a & (P['P_O'] > 0.5) & np.isfinite(T)).sum()}, of which > 25 kK: {(a & (P['P_O'] > 0.5) & (T > 2.5e4)).sum()}")


# ---------------------------------------------------------------------------------------------------------------
# tables
def internal_table(rows, ids, meta, S, P, c0, snr, flags, eL, eRV, mc, p_iacob, p_iacob_sg):
    """The research code's column set for the given rows (unsorted; meta, eL, eRV, mc already at the rows)."""
    from astropy.table import Table
    t = Table()
    t["source_id"] = ids[rows]
    t["ra"] = meta["ra"]
    t["dec"] = meta["dec"]
    t["G"] = meta["phot_g_mean_mag"].astype(np.float32)
    t["Teff"] = P["Teff"][rows].astype(np.float32)
    t["Teff_err"] = P["Teff_err"][rows].astype(np.float32)
    t["A_V"] = (AV_PER_E * S["E_fit"][rows]).astype(np.float32)
    t["d"] = S["d_kpc"][rows].astype(np.float32)
    t["logL"] = P["logL"][rows].astype(np.float32)
    t["logL_err"] = eL.astype(np.float32)
    if eRV is not None:
        t["logL_err_RV"] = eRV.astype(np.float32)
    t["mass"] = P["mass"][rows].astype(np.float32)
    t["logAge"] = P["logAge"][rows].astype(np.float32)
    if mc is not None:
        for c, v in zip(("mass_p16", "mass_p84", "logAge_p16", "logAge_p84"), mc):
            t[c] = v.astype(np.float32)
    t["p_OB"] = P["p_hot"][rows].astype(np.float32)
    t["P_O"] = P["P_O"][rows].astype(np.float32)
    if p_iacob is not None:
        t["p_iacob"] = p_iacob[rows].astype(np.float32)
        t["p_iacob_sg"] = p_iacob_sg[rows].astype(np.float32)
    t["flags"] = flags[rows]
    t["bp_rp0_fit"] = c0[rows].astype(np.float32)
    t["e_bp_rp0_fit"] = P["e_c0"][rows].astype(np.float32)
    t["plx_snr"] = snr[rows].astype(np.float32)
    for c, u in (("ra", "deg"), ("dec", "deg"), ("G", "mag"), ("Teff", "K"), ("Teff_err", "K"), ("A_V", "mag"), ("d", "kpc"),
                 ("mass", "Msun"), ("mass_p16", "Msun"), ("mass_p84", "Msun"), ("bp_rp0_fit", "mag"), ("e_bp_rp0_fit", "mag")):
        if c in t.colnames:
            t[c].unit = u
    return t


def release_table(t, rows, S, F, P, X):
    """Release-schema table from the internal table t (rows of the fit table, same order) and the extra arrays X
    (full length). Columns whose source is absent (e.g. no --rv-table, no hot pass) are left out."""
    from astropy.table import Table
    out = Table()
    f = np.asarray(t["flags"]).astype(np.int64)
    for name, src, unit, desc in RELEASE_COLUMNS:
        kind, key = src.split(":")
        if kind == "t":
            if key not in t.colnames:
                continue
            v = np.asarray(t[key])
        elif kind == "F":
            v = F[key][rows]
        elif kind == "S":
            v = S[key][rows]
        elif name in FLAG_COLUMNS:
            v = (f & FLAG_COLUMNS[name]) > 0
        else:
            if key not in X:
                continue
            v = X[key][rows]
        if v.dtype.kind == "f" and name not in ("RA_ICRS", "DE_ICRS"):
            v = v.astype(np.float32)
        out[name] = v
        out[name].unit = unit or None
        out[name].description = desc
    return out


def write_table(t, path, meta, overwrite):
    """FITS with TCOMMn descriptions."""
    from astropy.io.fits import table_to_hdu
    t.meta.update(meta)
    hdu = table_to_hdu(t)
    for i, c in enumerate(t.colnames, 1):
        d = getattr(t[c], "description", None)
        if d:
            hdu.header[f"TCOMM{i}"] = d                # long values: CONTINUE cards
    hdu.writeto(path, overwrite=overwrite)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, help="release of the input products (xp_metadata, distances, "
                    "extinction_params); a release without registry entry needs --metadata, --distances, --ext-params")
    ap.add_argument("--fit", required=True, help="merged fit table")
    ap.add_argument("--select", required=True, help="selection table of --fit (row-aligned)")
    ap.add_argument("--out", required=True, help="main table (FITS)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--internal-names", action="store_true", help="write the research code's column names "
                    "(acceptance check against xp-ob postfit_r32.py) instead of the release schema")
    ap.add_argument("--full-out", default=None, help="also write the same columns for every row of the fit table")
    ap.add_argument("--metadata", default=None, help="xp_metadata HDF5 (default: the release's)")
    ap.add_argument("--distances", default=None, help="step-5 distances HDF5 for b_dist/B_dist (default: the "
                    "release's; 'none': columns left out)")
    ap.add_argument("--ms-grid", default=None, help="MS template grid of the fit, for flag_template_edge (default: the "
                    "release's ms_grid_cal; 'none': bit 4096 not set)")
    ap.add_argument("--ext-params", default=None, help="extinction_params HDF5 for E_m (default: the release's; "
                    "'none': column left out)")
    ap.add_argument("--xmatch", default=None, help="reference-temperature cross-match (xp-ob analysis/catalog/"
                    "ob_count_xmatch/xmatch.fits) for the purity part of the count file")
    ap.add_argument("--plx-snr", type=float, default=2.0, help="parallax S/N cut of the output table (default 2)")
    ap.add_argument("--snr-error", choices=("fit", "selection"), default="fit", help="parallax error of the S/N: fit "
                    "(default) = the fit table's parallax_error, with MA22's RUWE > 1.4 factor (xp-ob 0a4f3ab); "
                    "selection = without that factor, as the fit sample's cut (the reverted 519055c rule, tests only)")
    ap.add_argument("--keep-sfd", action="store_true", help="also write SFD-only stars (flag bit 1)")
    ap.add_argument("--e-pocket", type=float, default=None, help="drop stars with E_fit / E_map >= this and E_map > 0.2 "
                    "(r3.3 / r3.4: 2)")
    ap.add_argument("--e-pocket-3d", action="store_true", help="with --e-pocket: the rule applies only to stars with a 3D-map "
                    "prior; SFD-only stars (bit 1) are exempt (Paper I Sec. 4.1). OFF by default")
    ap.add_argument("--e-pocket-3d-dmax", type=float, default=None, metavar="D", help="with --e-pocket-3d: SFD-only "
                    "stars are exempt only at d_kpc < D (r3.4: 5). OFF by default")
    ap.add_argument("--e-pocket-3d-nobase", action="store_true", help="with --e-pocket-3d and --base-misfit: rows "
                    "with bit 131072 are not exempt (likely cool giants). Header EPK3DNB. OFF by default")
    ap.add_argument("--extra-ids", default=None, help="npy of source ids added by the looser preselection (r3.4 P1 "
                    "list): flag bit 32768")
    ap.add_argument("--join", choices=("label", "c0"), default="label", help="hot-pass Teff join (see module doc)")
    ap.add_argument("--rv-table", default=None, help="step-15b R_V column table: sigma_logL_RV_nocorr added in "
                    "quadrature to logL_err and written as logL_err_RV; RV, e_RV, flag_RV columns")
    ap.add_argument("--hot-select", default=None, help="hot-pass selection table: its gof_p_emp is used for bit 8192 "
                    "(default: the selection table's HOTPASS header if the merge kept first-pass gof_p_emp)")
    ap.add_argument("--sys-hot", type=float, default=SYS_HOT, help=f"systematic of a pure label in dex (default {SYS_HOT}; D2p0: 0.06)")
    ap.add_argument("--first-select", default=None, help="first-pass selection table (gate variables) for the options below")
    ap.add_argument("--label-all-blue", type=float, default=None, help="hot-pass stars with first-pass c0 below this take the "
                    "label at every Teff (D2p0: -0.36; OFF by default)")
    ap.add_argument("--hot-unval-e", type=float, default=None, help="bit 16384 for hot-pass stars with first-pass E_fit >= this (D2p0: 3)")
    ap.add_argument("--hot-unval-mg0", type=float, default=None, help="bit 16384 for hot-pass labels >= --hot-unval-t at first-pass "
                    "M_G,0 fainter than this (D2p0: -2)")
    ap.add_argument("--hot-unval-t", type=float, default=3e4, help="label Teff for --hot-unval-mg0 (default 30000 K)")
    ap.add_argument("--o-veto-zams", action="store_true", help="hot-pass Teff >= 30 kK below the MIST ZAMS: bit 16384, P_O empty")
    ap.add_argument("--o-veto-mg0", type=float, default=None, help="hot-pass Teff >= 30 kK with first-pass E_fit >= --o-veto-e and "
                    "M_G,0 >= this: bit 16384, P_O empty (D2 test: -3.5)")
    ap.add_argument("--o-veto-e", type=float, default=1.1, help="first-pass E_fit for --o-veto-mg0 (default 1.1)")
    ap.add_argument("--o-keep", type=float, nargs=3, default=None, metavar=("AV1", "AV2", "MG0"),
                    help="O-label purity rule: a hot-pass label >= 30 kK stays an O label only if A_V <= AV1, or A_V <= AV2 and "
                    "M_G,0 <= MG0 (hot-pass fit); others join the O veto (r3.4: 2.5 5.5 -4.25; OFF by default)")
    ap.add_argument("--hot-recolour", default=None, metavar="GRID",
                    help="solve A_G_fit, bp_rp0_fit, mg0_fit of the hot-pass rows again with bands.band_extinctions_sed_solve "
                    "on GRID (the hot select's BANDSED; the solve clamps steep library ends); OFF by default")
    ap.add_argument("--base-misfit", type=float, nargs=2, default=None, metavar=("E", "CHI"),
                    help="flag bit 131072 for rows not in the hot pass with E_fit >= E and first-pass chi2_best/52 >= CHI "
                    "(needs --first-select; r3.4: 2.5 3; flag only; OFF by default)")
    ap.add_argument("--hot-misfit", type=float, nargs=2, default=None, metavar=("E", "CHI"),
                    help="likely cool giants: hot-pass rows with E_fit >= E and hot-pass chi2/dof >= CHI get flag "
                    "bit 65536 and leave the main table (r3.4: 2 3; OFF by default)")
    ap.add_argument("--base-misfit-drop", action="store_true",
                    help="with --base-misfit: the bit-131072 rows also leave the main table (likely cool giants; "
                    "Paper I Sec. 4.1; OFF by default)")
    ap.add_argument("--cool-drop", type=float, default=None, metavar="T",
                    help="rows with final Teff < T get flag bit 262144 and leave the main table (r3.4: 1e4; "
                    "OFF by default)")
    ap.add_argument("--o-sfd", type=float, nargs=2, default=None, metavar=("RATIO", "DMIN"),
                    help="hot-pass O labels on SFD-only stars with E_fit >= RATIO * E_map and d_kpc > DMIN join the O veto "
                    "(r3.4: 2 3; OFF by default)")
    ap.add_argument("--o-demote", action="store_true", help="vetoed O labels take the colour Teff (w = 0; lower limit "
                    "where bluer than the relation), with log L, mass and age from it (OFF by default)")
    ap.add_argument("--mass-mc", type=int, default=200, help="Monte Carlo draws for the mass and log-age 16/84 percentile "
                    "columns (default 200; 0 = no columns)")
    ap.add_argument("--mass-mc-seed", type=int, default=1)
    ap.add_argument("--mist-cache", default=None, help="directory of the tabulated MIST mass/age grid (default runs/cache)")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()

    from xpob import io as xio
    from xpob import mist as MI
    from xpob.tables import lookup_h5
    out = Path(a.out)
    for p in [out] + ([Path(a.full_out)] if a.full_out else []):
        if p.exists() and not a.overwrite:
            sys.exit(f"{p} exists; pass --overwrite to replace it")
        assert p.resolve() not in (Path(a.fit).resolve(), Path(a.select).resolve()), "refusing to overwrite an input"
    if a.mist_cache:
        MI.set_cache_dir(a.mist_cache)

    def product(opt, key):
        if opt is not None:
            return None if opt == "none" else opt
        if a.release not in xio.RELEASES:
            sys.exit(f"release {a.release} is not in xpob.io.RELEASES: pass the {key} path")
        return xio.product(key, a.release)
    meta_path = product(a.metadata, "xp_metadata")
    assert meta_path is not None, "--metadata is required"
    dist_path = None if a.internal_names else product(a.distances, "distances")
    ext_path = None if a.internal_names else product(a.ext_params, "extinction_params")

    S = cols(a.select, ["source_id", "gof_p_emp", "E_from_fit", "E_fit", "A_G_fit", "bp_rp", "bp_rp0", "bp_rp0_fit", "mg0_fit", "d_kpc", "cstar_ok",
                        "sfd_only", "flag_E_unvalidated", "flag_hiE_decaps"],
             optional=["flag_red_edge", "candidate_msms", "detected_msms", "P_msms", "log10_odds_msms"])
    single = "detected_msms" not in S
    if single:                     # single-star run (--models ms): no binary model, bit 16 never set
        print("no detected_msms in the selection table (single-star run): MS+MS bits stay 0")
        S["detected_msms"] = np.zeros(len(S["source_id"]), bool)
    F = cols(a.fit, ["source_id", "parallax", "parallax_error", "s_u", "dust_map", "E_map", "ms_dE_sd", "ms_teff_marg", "ms_teff_sd",
                     "ms_chi2"] + ([] if a.internal_names else ["sigma_E_map", "ms_neff"]),
             optional=["hot_pass", "ms_iacob_marg", "ms_iacob_sg_marg", "ms_idx"])
    assert np.array_equal(S["source_id"], F["source_id"]), "fit and select tables are not row-aligned"
    if a.hot_recolour:                        # hot-pass colour solve with the clamped library (xpob.bands._monotone_range)
        from xpob import bands as xb
        assert "hot_pass" in F, "--hot-recolour needs hot_pass in the fit table"
        hb = str(fits.getheader(a.select, 1).get("HOTPASS", ""))
        if hb and (Path(a.select).parent / hb).exists():
            bs = str(fits.getheader(Path(a.select).parent / hb, 1).get("BANDSED", ""))
            assert bs in ("", Path(a.hot_recolour).name), f"--hot-recolour {Path(a.hot_recolour).name} is not the hot select's BANDSED {bs}"
        k = np.nonzero(F["hot_pass"].astype(bool))[0]
        A = xb.band_extinctions_sed_solve(np.maximum(S["E_fit"][k].astype(float), 0.0), S["bp_rp"][k].astype(float),
                                          str(xio.product("extinction_curve", a.release)), a.hot_recolour)
        c_old, ag_old = S["bp_rp0_fit"][k].astype(float), S["A_G_fit"][k].astype(float)
        for c in ("bp_rp0_fit", "mg0_fit", "A_G_fit"):
            S[c] = S[c].astype(float)
        S["mg0_fit"][k] = S["mg0_fit"][k] + ag_old - A["A_G"]
        S["A_G_fit"][k] = A["A_G"]
        S["bp_rp0_fit"][k] = S["bp_rp"][k].astype(float) - (A["A_BP"] - A["A_RP"])
        dc, dag = S["bp_rp0_fit"][k] - c_old, A["A_G"] - ag_old
        mv = np.abs(dc) > 1e-4
        print(f"--hot-recolour {Path(a.hot_recolour).name}: {len(k):,} hot-pass rows, {mv.sum():,} move (|d bp_rp0_fit| > 1e-4); "
              f"bp_rp0_fit < -0.6 {np.sum(c_old < -0.6):,} -> {np.sum(S['bp_rp0_fit'][k] < -0.6):,}; median d A_G of the moved "
              f"{np.median(dag[mv]) if mv.any() else 0:+.3f} mag; max |d| of the others {np.max(np.abs(dc[~mv])) if (~mv).any() else 0:.1e}", flush=True)
    ids = S["source_id"].astype(np.int64)
    n = len(ids)
    snr = F["parallax"] / F["parallax_error"]
    sfd = (F["dust_map"] == "SFD") | S["sfd_only"].astype(bool)
    c0 = S["bp_rp0_fit"].astype(float)
    usable = S["E_from_fit"].astype(bool) & np.isfinite(c0)
    base = usable & (S["gof_p_emp"] >= GOF_MIN)

    brow = np.arange(n) if a.full_out else np.nonzero(base)[0]      # G for every usable row (the report bins by G)
    print(f"metadata {meta_path}: {len(brow):,} rows", flush=True)
    meta = lookup_h5(meta_path, ids[brow], ["ra", "dec", "phot_g_mean_mag", "ruwe"])
    S["G"] = np.full(n, np.nan)
    S["G"][brow] = meta["phot_g_mean_mag"]
    snr_err = a.snr_error
    if snr_err == "selection":                 # the fit sample's S/N: no RUWE > 1.4 factor in sigma
        from xpob.astrometry import selection_error
        e_sel = selection_error(np.asarray(F["parallax_error"], float)[brow], meta["phot_g_mean_mag"], meta["ruwe"])
        new = F["parallax"][brow] / e_sel
        n_up = int((base[brow] & (snr[brow] <= a.plx_snr) & (new > a.plx_snr)).sum())
        snr = snr.astype(float).copy()
        snr[brow] = new
        print(f"parallax S/N without the RUWE > 1.4 factor (selection_error): {n_up:,} usable rows move above "
              f"S/N = {a.plx_snr:g}", flush=True)
    if a.full_out:                                   # the report uses G of usable rows only (as with brow = base rows)
        S["G"] = np.where(base, S["G"], np.nan)
    ob = base & (c0 < OB_CUT)
    need_p1 = a.label_all_blue is not None or a.hot_unval_e is not None or a.hot_unval_mg0 is not None or a.o_veto_mg0 is not None
    assert not need_p1 or a.first_select, "--label-all-blue / --hot-unval-* / --o-veto-mg0 need --first-select"
    assert a.base_misfit is None or a.first_select, "--base-misfit needs --first-select"
    assert not a.base_misfit_drop or a.base_misfit is not None, "--base-misfit-drop needs --base-misfit"
    w_one = None
    if a.first_select:                        # first-pass gate variables, matched by source_id
        P1 = match(a.first_select, ["bp_rp0_fit", "E_fit", "mg0_fit"] + (["chi2_best"] if a.base_misfit else []), ids,
                   "--first-select")
        c0_p1, E_p1, mg_p1 = (P1[c].astype(float) for c in ("bp_rp0_fit", "E_fit", "mg0_fit"))
        if a.label_all_blue is not None:
            w_one = c0_p1 < a.label_all_blue
    P = parameters(S, F, a.join, a.sys_hot, w_one)
    unval = np.zeros(n, bool)
    if a.hot_unval_e is not None or a.hot_unval_mg0 is not None:
        Th = F["ms_teff_marg"].astype(float)
        with np.errstate(invalid="ignore"):
            if a.hot_unval_e is not None:
                unval |= P["hot"] & (E_p1 >= a.hot_unval_e)
            if a.hot_unval_mg0 is not None:
                unval |= P["hot"] & (Th >= a.hot_unval_t) & (mg_p1 > a.hot_unval_mg0)
        print(f"hot-pass Teff not validated (bit 16384): {unval.sum():,} rows", flush=True)
    oveto = np.zeros(n, bool)
    if a.o_veto_zams or a.o_veto_mg0 is not None:
        hotO = P["hot"] & (P["Teff"] >= 3e4)
        with np.errstate(invalid="ignore"):
            if a.o_veto_zams:
                oveto |= hotO & P["below_zams"]
            if a.o_veto_mg0 is not None:
                oveto |= hotO & (E_p1 >= a.o_veto_e) & (S["mg0_fit"].astype(float) >= a.o_veto_mg0)
    if a.o_keep is not None:                  # purity rule: an O label must also pass A_V / M_G,0 (hot-pass fit)
        av1, av2, mgk = a.o_keep
        av_h, mg_h = AV_PER_E * S["E_fit"].astype(float), S["mg0_fit"].astype(float)
        with np.errstate(invalid="ignore"):
            hotO = P["hot"] & (P["Teff"] >= 3e4) & ~P["lim"]
            okO = (av_h <= av1) | ((av_h <= av2) & (mg_h <= mgk))
        print(f"--o-keep {av1:g} {av2:g} {mgk:g}: {(hotO & ~okO & ~oveto).sum():,} more O labels vetoed", flush=True)
        oveto |= hotO & ~okO
    if a.o_sfd is not None:                   # SFD-only, E_fit far above the SFD column, far away: F/G giants
        rs, ds = a.o_sfd
        with np.errstate(invalid="ignore", divide="ignore"):
            hotO = P["hot"] & (P["Teff"] >= 3e4) & ~P["lim"]
            sO = hotO & sfd & (S["E_fit"].astype(float) >= rs * F["E_map"].astype(float)) & (S["d_kpc"].astype(float) > ds)
        print(f"--o-sfd {rs:g} {ds:g}: {sO.sum():,} SFD-only O labels, {(sO & ~oveto).sum():,} more vetoed", flush=True)
        oveto |= sO
    if a.o_veto_zams or a.o_veto_mg0 is not None or a.o_keep is not None or a.o_sfd is not None:
        P["P_O"] = np.where(oveto, np.nan, P["P_O"])
        print(f"O-label veto (bit 16384, P_O empty): {oveto.sum():,} rows, {(oveto & ~unval).sum():,} not already in bit 16384", flush=True)
        unval = unval | oveto
        if a.o_demote:                        # vetoed O labels take the colour Teff (w = 0), as without a hot pass
            hot0 = P["hot"]
            F2 = dict(F); F2["hot_pass"] = F["hot_pass"].astype(bool) & ~oveto
            P = parameters(S, F2, a.join, a.sys_hot, w_one)
            P["P_O"] = np.where(oveto, np.nan, P["P_O"])
            P["hot"] = hot0                   # bit 64 and p_iacob still say the star had a hot pass
            print(f"--o-demote: {oveto.sum():,} vetoed O labels take the colour Teff; {(oveto & P['lim']).sum():,} are lower limits, "
                  f"{(oveto & (P['Teff'] >= 3e4)).sum()} still >= 30 kK", flush=True)
    if w_one is not None:
        print(f"--label-all-blue {a.label_all_blue:g}: {(P['hot'] & w_one).sum():,} hot-pass rows take the label at every Teff", flush=True)
    rel = json.loads(REL.read_text())
    print(f"relation v1: T({OB_CUT:+.3f}) = {10 ** np.polyval(rel['poly_logT_of_c0'], OB_CUT):,.0f} K; hot-pass rows {P['hot'].sum():,}", flush=True)
    has_iacob = "ms_iacob_marg" in F           # IACOB fit (bit 8192), see module doc
    iacob = np.zeros(n, bool)
    hot_gof_src = ""
    p_iacob = p_iacob_sg = None
    if has_iacob:
        p_iacob = np.where(P["hot"], F["ms_iacob_marg"].astype(float), np.nan)
        p_iacob_sg = np.where(P["hot"], F["ms_iacob_sg_marg"].astype(float), np.nan)
        gof_hot = S["gof_p_emp"].astype(float)
        hs = a.hot_select
        hdr = fits.getheader(a.select, 1)
        if hs is None and str(hdr.get("HOTKEEP", "")).startswith("first-pass model choice"):
            hs = str(hdr.get("HOTPASS", ""))
            assert Path(hs).exists(), f"selection table kept first-pass gof_p_emp; hot-pass table {hs} missing: pass --hot-select"
        if hs:
            Hs = cols(hs, ["source_id", "gof_p_emp"])
            j = np.clip(np.searchsorted(ids, Hs["source_id"]), 0, n - 1)
            assert np.all(ids[j] == Hs["source_id"]), "--hot-select stars not all in the selection table"
            assert np.array_equal(np.sort(j), np.nonzero(F["hot_pass"])[0]), "--hot-select rows are not the hot-pass rows"
            gof_hot[j] = Hs["gof_p_emp"]
            hot_gof_src = Path(hs).name
        with np.errstate(invalid="ignore"):
            iacob = P["hot"] & (p_iacob > 0.5) & (gof_hot >= GOF_MIN)
        print(f"IACOB fit (bit 8192): {iacob.sum():,} rows (hot-pass gof_p_emp from {hot_gof_src or Path(a.select).name})", flush=True)

    keep = ob & (snr > a.plx_snr) & (a.keep_sfd | ~sfd)
    assert not a.e_pocket_3d_nobase or (a.e_pocket_3d and a.base_misfit is not None), \
        "--e-pocket-3d-nobase needs --e-pocket-3d and --base-misfit"
    bmis = np.zeros(n, bool)
    if a.base_misfit is not None:             # bit 131072 rule (flag set below); needed here for --e-pocket-3d-nobase
        hot_f = F["hot_pass"].astype(bool) if "hot_pass" in F else np.zeros(n, bool)
        with np.errstate(invalid="ignore"):
            bmis = (~hot_f & (S["E_fit"].astype(float) >= a.base_misfit[0])
                    & (P1["chi2_best"].astype(float) / XP_DOF >= a.base_misfit[1]))
    if a.e_pocket is not None:                # fitted E far above the map: mostly cool stars reddened too much
        Em = F["E_map"].astype(float)
        pocket = (S["E_fit"].astype(float) >= a.e_pocket * Em) & (Em > 0.2)
        if a.e_pocket_3d:                     # SFD-only stars are exempt (they keep bit 1)
            print(f"--e-pocket-3d: {(keep & pocket & sfd).sum():,} SFD-only rows with E_fit / E_map >= {a.e_pocket:g} stay", flush=True)
            exempt = sfd if a.e_pocket_3d_dmax is None else sfd & (S["d_kpc"].astype(float) < a.e_pocket_3d_dmax)
            if a.e_pocket_3d_dmax is not None:
                print(f"--e-pocket-3d-dmax {a.e_pocket_3d_dmax:g}: {(keep & pocket & sfd & ~exempt).sum():,} of them at d_kpc >= "
                      f"{a.e_pocket_3d_dmax:g} are dropped after all", flush=True)
            if a.e_pocket_3d_nobase:
                print(f"--e-pocket-3d-nobase: {(keep & pocket & exempt & bmis).sum():,} of the exempt rows carry bit 131072 "
                      f"and are dropped after all", flush=True)
                exempt = exempt & ~bmis
            pocket &= ~exempt
        print(f"--e-pocket {a.e_pocket:g}: dropped {(keep & pocket).sum():,} rows ({(keep & pocket & sfd).sum():,} SFD-only)", flush=True)
        keep &= ~pocket
    giant = np.zeros(n, bool)
    if a.hot_misfit is not None:              # likely cool giants in the hot pass (2MASS check): flag, out of the main table
        with np.errstate(invalid="ignore"):
            giant = (P["hot"] & (S["E_fit"].astype(float) >= a.hot_misfit[0])
                     & (F["ms_chi2"].astype(float) / XP_DOF >= a.hot_misfit[1]))
        print(f"--hot-misfit {a.hot_misfit[0]:g} {a.hot_misfit[1]:g}: {giant.sum():,} fitted rows (bit 65536), "
              f"{(keep & giant).sum():,} left out of the main table", flush=True)
    if a.base_misfit is not None:             # high-E base-grid fits, possibly cool giants: flag only (bit 131072)
        assert not np.any(bmis & giant), "--base-misfit rows overlap the --hot-misfit rows"
        print(f"--base-misfit {a.base_misfit[0]:g} {a.base_misfit[1]:g}: {bmis.sum():,} fitted rows (bit 131072), "
              f"{(keep & bmis).sum():,} in the main table (flag only)", flush=True)
    cool = np.zeros(n, bool)
    if a.cool_drop is not None:               # final Teff below the OB limit (r3.4: hot-pass rows, p_OB < 0.5): out of main
        with np.errstate(invalid="ignore"):
            cool = P["Teff"].astype(float) < a.cool_drop
        # xp-ob flags catalogue rows only; in the full table the bit goes on catalogue rows and hot-pass rows, not on the
        # millions of fitted A/F stars whose colour Teff is below 10 kK anyway
        cool &= keep | P["hot"]
        print(f"--cool-drop {a.cool_drop:g}: {cool.sum():,} fitted rows (bit 262144: catalogue or hot pass), {(keep & cool).sum():,} "
              f"in the catalogue ({(keep & cool & ~P['hot']).sum():,} not hot pass), {(keep & cool & ~giant).sum():,} not "
              f"already bit 65536, left out of the main table", flush=True)
    drop = giant | cool                       # bits 65536 / 262144: computed with the table, left out when it is written
    if a.base_misfit_drop:                    # bit 131072 too (likely cool giants)
        drop = drop | bmis
        print(f"--base-misfit-drop: {(keep & bmis & ~cool).sum():,} bit-131072 rows left out of the main table", flush=True)
    rows = np.nonzero(keep)[0]                # rows of the computation (Monte Carlo draws), misfits included
    in_main = keep & ~drop                    # rows written to the main table
    out_rows = ~drop[rows]

    flags = (1 * sfd + 2 * S["flag_E_unvalidated"].astype(bool) + 4 * S["flag_hiE_decaps"].astype(bool)
             + 8 * ~S["cstar_ok"].astype(bool) + 16 * S["detected_msms"].astype(bool) + 32 * P["lim"] + 64 * P["hot"]
             + 128 * P["blend"] + 256 * (snr <= 5)).astype(np.int32)
    if "flag_red_edge" in S:
        flags += (512 * S["flag_red_edge"].astype(bool)).astype(np.int32)
    if "candidate_msms" in S:
        flags += (1024 * S["candidate_msms"].astype(bool)).astype(np.int32)
    flags += (2048 * P["below_zams"]).astype(np.int32)
    flags += (8192 * iacob).astype(np.int32)
    flags += (16384 * unval).astype(np.int32)
    flags += (65536 * giant).astype(np.int32)
    flags += (131072 * bmis).astype(np.int32)
    flags += (262144 * cool).astype(np.int32)
    if not a.internal_names:                  # flag_template_edge (bit 4096): release schema only
        if a.ms_grid is not None:
            grid_path = None if a.ms_grid == "none" else a.ms_grid
        else:
            grid_path = xio.product("ms_grid_cal", a.release) if a.release in xio.RELEASES else None
        if grid_path is None or "ms_idx" not in F:
            print("flag_template_edge: no MS grid or no ms_idx column, bit 4096 not set", flush=True)
        else:
            edge = edge_templates(grid_path)
            idx = F["ms_idx"].astype(np.int64)
            ok = (idx >= 0) & (idx < len(edge))           # rows on IACOB templates (index >= the grid) are not flagged
            tedge = np.zeros(n, bool)
            tedge[ok] = edge[idx[ok]]
            flags += (4096 * tedge).astype(np.int32)
            print(f"flag_template_edge: {edge.sum()} of {len(edge)} templates on the edge; {tedge.sum():,} fitted stars, "
                  f"{(tedge & keep).sum():,} in the main table (bit 4096)", flush=True)
    if a.extra_ids:                           # looser preselection (r3.4 P1 list): flag only, no change of any cut
        extra = np.isin(ids, np.load(a.extra_ids).astype(np.int64))
        flags += (32768 * extra).astype(np.int32)
        print(f"--extra-ids {Path(a.extra_ids).name}: {extra.sum():,} fitted stars in the list, {(extra & keep).sum():,} in the output table (bit 32768)", flush=True)

    # R_V term (full length; NaN where the table has no row)
    eRV_all = None
    if a.rv_table:
        R = cols(a.rv_table, ["source_id", "sigma_logL_RV_nocorr", "R_V", "R_V_err_cal", "flag_rv"])
        o = np.argsort(R["source_id"])
        j = np.clip(np.searchsorted(R["source_id"][o], ids), 0, len(o) - 1)
        hit = R["source_id"][o][j] == ids
        jr = o[j]
        eRV_all = np.where(hit, R["sigma_logL_RV_nocorr"][jr].astype(float), np.nan)
        print(f"--rv-table: {hit[rows].sum():,} of {len(rows):,} catalogue stars have the R_V term (median {np.nanmedian(eRV_all[rows]):.3f} dex); "
              f"the others keep logL_err without it", flush=True)

    def errors(r):
        eL = P["logL_err"][r]
        if eRV_all is None:
            return eL, None
        eRV = eRV_all[r]
        return np.sqrt(eL ** 2 + np.where(np.isfinite(eRV), eRV, 0.0) ** 2), eRV

    eL, eRV = errors(rows)
    mc = None
    if a.mass_mc > 0:
        mc = mass_age_mc(P, rows, eRV if eRV is not None else np.zeros(len(rows)), a.mass_mc, a.mass_mc_seed)
        with np.errstate(invalid="ignore", divide="ignore"):
            hw = 0.5 * (mc[1] - mc[0]) / P["mass"][rows]
        print(f"--mass-mc {a.mass_mc}: mass 16/84 finite {np.isfinite(mc[0]).mean():.3f}, median half-width "
              f"{np.nanmedian(hw):.3f} of the mass; logAge_p16 finite {np.isfinite(mc[2]).mean():.3f}, "
              f"logAge_p84 finite {np.isfinite(mc[3]).mean():.3f}", flush=True)
    meta_rows = {k: v[np.searchsorted(brow, rows)] for k, v in meta.items()}
    t = internal_table(rows, ids, meta_rows, S, P, c0, snr, flags, eL, eRV, mc, p_iacob, p_iacob_sg)

    hdr = {"FITTAB": Path(a.fit).name, "SELTAB": Path(a.select).name, "OBCUT": OB_CUT, "PLXSNR": a.plx_snr,
           "GOFMIN": GOF_MIN, "TEFFREL": rel["version"], "TEFFJOIN": a.join, "LOGLRV": Path(a.rv_table).name if a.rv_table else "",
           "AGEINTP": "tracks", "MASSMC": a.mass_mc, "MSMSCAND": "candidate_msms" in S, "SFDKEPT": bool(a.keep_sfd),
           "EPOCKET": -1.0 if a.e_pocket is None else a.e_pocket,
           "EPOCK3D": bool(a.e_pocket_3d and a.e_pocket is not None), "EXTRAIDS": Path(a.extra_ids).name if a.extra_ids else "",
           "GOFRV": "", "GOFRVMAX": -1, "GOFRVMIN": -1, "HOTGOF": hot_gof_src}
    for b, txt in FLAG_BITS.items():
        hdr[f"FLAG{b}" if b < 10000 else f"FLG{b}"] = txt[:60]     # FITS keywords have 8 characters
    if need_p1 or a.sys_hot != SYS_HOT:       # hot-pass options: header only when used
        hdr.update({"SYSHOT": a.sys_hot, "P1SEL": Path(a.first_select).name if a.first_select else "",
                    "LABBLUE": a.label_all_blue if a.label_all_blue is not None else 99.0,
                    "UNVALE": a.hot_unval_e if a.hot_unval_e is not None else -1.0,
                    "UNVALMG": a.hot_unval_mg0 if a.hot_unval_mg0 is not None else -99.0, "UNVALT": a.hot_unval_t,
                    "FLG16384": "hot-pass Teff not validated (E_fit or faint O label)"})
    if a.o_veto_zams or a.o_veto_mg0 is not None or a.o_keep is not None:
        hdr.update({"OVETOZ": bool(a.o_veto_zams), "OVETOMG": a.o_veto_mg0 if a.o_veto_mg0 is not None else -99.0,
                    "OVETOE": a.o_veto_e, "FLG16384": "hot Teff not validated (E_fit, faint or sub-ZAMS O)"})
    if a.o_keep is not None:
        hdr.update({"OKEEPA1": a.o_keep[0], "OKEEPA2": a.o_keep[1], "OKEEPMG": a.o_keep[2]})
    if a.o_sfd is not None:
        hdr.update({"OSFDRAT": a.o_sfd[0], "OSFDDMIN": a.o_sfd[1]})
    if a.e_pocket_3d_dmax is not None and a.e_pocket_3d and a.e_pocket is not None:
        hdr["EPK3DMAX"] = a.e_pocket_3d_dmax
    if a.e_pocket_3d_nobase:
        hdr["EPK3DNB"] = True
    if a.hot_recolour:
        hdr["HOTRECOL"] = Path(a.hot_recolour).name
    if a.hot_misfit is not None:
        hdr.update({"HMISFE": a.hot_misfit[0], "HMISFCHI": a.hot_misfit[1], "MISFDROP": True,
                    "FLG65536": "high-E hot-pass misfit, likely cool giant; not in --out (--hot-misfit)"[:60]})
    if a.base_misfit is not None:
        hdr.update({"BMISFE": a.base_misfit[0], "BMISFCHI": a.base_misfit[1],
                    "FLGBIT17": "high-E base-grid fit, possibly cool giant (--base-misfit)"})
    if a.base_misfit_drop:
        hdr.update({"BMISDROP": True, "MISFDROP": True})
    if a.cool_drop is not None:
        hdr.update({"COOLDROP": a.cool_drop, "MISFDROP": True,
                    "FLGBIT18": "flag_cool_refit: hot-star refit Teff < 10 kK; not in --out"})
    if a.o_demote:
        hdr.update({"ODEMOTE": True, "FLG16384": "hot Teff not validated; vetoed O label -> colour Teff"})

    from xpob.provenance import run_record, write_sidecar
    X = None
    if not a.internal_names or a.full_out:     # release columns not in the internal table (lookups once)
        X = extra_columns(S, F, P, ids, n, dist_path, ext_path, np.arange(n) if a.full_out else rows,
                          R if a.rv_table else None, jr if a.rv_table else None, hit if a.rv_table else None,
                          single, usable)
        X["OB"] = np.where(usable, (c0 < OB_CUT).astype(np.int16), np.int16(-1)).astype(np.int16)
        X["in_main"] = in_main
    if a.internal_names:
        t = t[out_rows]
        t.meta.update(hdr)
        t.sort("source_id")
        t.write(out, overwrite=a.overwrite)
        res = t
    else:
        res = release_table(t, rows, S, F, P, X)[out_rows]
        res = res[[c for c in MAIN_COLUMNS if c in res.colnames
                   and not (c == "flag_highE_misfit" and a.base_misfit_drop)]]   # core columns; the full table has all
        res.sort("source_id")
        hdr.update({"CATALOG": "XPOB3", "TABLE": "main", "RELEASE": a.release, "NROWS": len(res),
                    "SNRERR": "selection_error" if snr_err == "selection" else "parallax_error"})
        write_table(res, out, hdr, a.overwrite)
    print(f"wrote {out}: {len(res):,} rows; mass finite {np.isfinite(t['mass']).mean():.3f}; G missing {np.isnan(t['G']).sum()}", flush=True)

    if a.full_out:
        rows_all = np.arange(n)
        other = np.setdiff1d(rows_all, rows)
        eL_all, eRV_full = errors(rows_all)
        mc_all = None
        if a.mass_mc > 0:                         # main rows keep their draws; the others draw with seed + 1
            mo = mass_age_mc(P, other, eRV_full[other] if eRV_full is not None else np.zeros(len(other)),
                             a.mass_mc, a.mass_mc_seed + 1)
            mc_all = [np.full(n, np.nan) for _ in range(4)]
            for k in range(4):
                mc_all[k][rows] = mc[k]
                mc_all[k][other] = mo[k]
        tf = internal_table(rows_all, ids, meta, S, P, c0, snr, flags, eL_all, eRV_full, mc_all, p_iacob, p_iacob_sg)
        if a.internal_names:
            tf["OB"] = X["OB"]
            tf["in_main"] = in_main
            tf.meta.update(hdr)
            tf.sort("source_id")
            tf.write(a.full_out, overwrite=a.overwrite)
            resf = tf
        else:
            resf = release_table(tf, rows_all, S, F, P, X)
            resf["OB"] = X["OB"]
            resf["OB"].description = "BPRP0 < +0.007 (Teff > 10 kK on the colour relation): 1 true, 0 false, -1 unclassified (no usable fitted E)"
            resf["in_main"] = in_main
            resf["in_main"].description = "In the main table (OB, plx_snr cut, fit quality, E pocket, SFD rule, cool-giant drops, Teff < 10 kK drop)"
            resf.sort("source_id")
            hdr_f = dict(hdr, TABLE="full", NROWS=len(resf), **({"MISFDROP": False} if a.hot_misfit is not None or a.cool_drop is not None or a.base_misfit_drop else {}))
            write_table(resf, a.full_out, hdr_f, a.overwrite)
        print(f"wrote {a.full_out}: {len(resf):,} rows ({in_main.sum():,} in the main table)", flush=True)

    inputs = {k: v for k, v in (("fit", a.fit), ("select", a.select), ("metadata", meta_path), ("distances", dist_path),
                                ("ext_params", ext_path), ("rv_table", a.rv_table), ("first_select", a.first_select),
                                ("extra_ids", a.extra_ids), ("hot_select", a.hot_select), ("xmatch", a.xmatch)) if v}
    write_sidecar(out, run_record(ROOT, vars(a), {k: str(v) for k, v in inputs.items()},
                                  {"rows_main": int(len(rows)), "rows_fit": int(n)}))
    if a.no_report:
        return
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    log(f"# postfit: {Path(a.fit).name} + {Path(a.select).name} -> {out.name} ({len(rows):,} rows, parallax S/N > {a.plx_snr:g}"
        f"{', SFD kept' if a.keep_sfd else ', not SFD'}, Teff join {a.join})")
    report(S, F, P, base, ob, snr, sfd, a.plx_snr, a.xmatch, log)
    Path(str(out).replace(".fits", "") + ".counts.txt").write_text("\n".join(lines) + "\n")


def edge_templates(grid_path):
    """Edge templates of an MS grid: no template bluer within its M_G band, or none brighter within its colour
    band (bands = the template cell widths). 29 of 2,021 for attr_fix rej3 / rej3d8."""
    from astropy.table import Table
    g = Table.read(grid_path)
    br, mg = np.asarray(g["bp_rp"], float), np.asarray(g["mg"], float)
    bw, mw = np.asarray(g["bp_rp_width"], float), np.asarray(g["mg_width"], float)
    edge = np.zeros(len(g), bool)
    for i in range(len(g)):
        row = np.abs(mg - mg[i]) < 0.5 * (mw + mw[i])
        col = np.abs(br - br[i]) < 0.5 * (bw + bw[i])
        edge[i] = br[i] <= br[row].min() + 1e-9 or mg[i] <= mg[col].min() + 1e-9
    return edge


def extra_columns(S, F, P, ids, n, dist_path, ext_path, need, R, jr, hit, single, usable):
    """Full-length arrays of the release columns that are not in the internal table (filled at rows `need`, the
    looked-up columns; everything else at every row)."""
    from xpob.tables import lookup_h5
    X = {}
    X["e_AV"] = AV_PER_E * F["ms_dE_sd"].astype(float)
    X["BC_G"] = P["BC_G"]
    w = P["w"]
    tm = np.full(n, "colour", "U10")
    tm[P["hot"] & (w >= 1)] = "IACOB"
    tm[P["hot"] & (w > 0) & (w < 1)] = "blend"
    tm[P["lim"]] = "colour_lim"
    tm[~np.isfinite(P["Teff"])] = ""
    X["Teff_method"] = tm
    X["flag_supergiant"] = S["mg0_fit"].astype(float) < SG_MG
    X["Cstar_ok"] = S["cstar_ok"].astype(bool)
    X["flag_noMS"] = ~usable
    with np.errstate(invalid="ignore"):
        X["flag_poorMS"] = usable & ~(S["gof_p_emp"] >= GOF_MIN)
    X["flag_binary"] = np.full(n, -1, np.int16) if single else S["detected_msms"].astype(np.int16)
    X["cand_binary"] = (S["candidate_msms"].astype(np.int16) if "candidate_msms" in S else np.full(n, -1, np.int16))
    if "P_msms" in S:
        X["P_MSMS"] = S["P_msms"].astype(float)
    if "log10_odds_msms" in S:
        X["logZ_ratio"] = S["log10_odds_msms"].astype(float)
    if R is not None:
        flag = hit & R["flag_rv"][jr].astype(bool)
        X["flag_RV"] = flag
        X["RV"] = np.where(flag, R["R_V"][jr].astype(float), np.nan)
        X["e_RV"] = np.where(flag, R["R_V_err_cal"][jr].astype(float), np.nan)
    if dist_path:
        d = lookup_h5(dist_path, ids[need], ["r_lo", "r_hi"])
        print(f"distances {dist_path}: {np.isfinite(d['r_lo']).sum():,} of {len(need):,} rows", flush=True)
        X["b_dist"], X["B_dist"] = np.full(n, np.nan), np.full(n, np.nan)
        X["b_dist"][need], X["B_dist"][need] = d["r_lo"] / 1e3, d["r_hi"] / 1e3
    if ext_path:
        e = lookup_h5(ext_path, ids[need], ["E_param_step6"])
        print(f"extinction_params {ext_path}: {np.isfinite(e['E_param_step6']).sum():,} of {len(need):,} rows", flush=True)
        X["E_m"] = np.full(n, np.nan)
        X["E_m"][need] = e["E_param_step6"]
    return X


if __name__ == "__main__":
    main()
