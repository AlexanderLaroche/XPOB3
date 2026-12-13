# XPOB3 Paper I: what goes into the OB table, and why

Status: 2026-12-08. A summary of the catalogue choices for Paper I.

- **Numbers come from the final Paper I run, r3.4 (run r34d)**, unless a line names an earlier run. Sources: the
  paper's generated macros (`ob-xp-paper/figures/p1_numbers.tex`, run r34, final) and the Paper I text.
- r3.3 changed the template grid, the dust prior and the fit sample; r3.4 added the D8 template covariance, the D2
  hot grid without an E_fit limit in the hot gate, the P1 extra fits and the step-16 rules of Section 2.2. Method
  comparisons keep the numbers of the run they were measured on (r3.1, r3.2, r3.3s, r3.4s), and say so.

The full column list is in the paper appendix. This page covers the main columns and the reasons behind them.

---

## 1. Sample definition

### 1.1 From Gaia to the fit sample

| Step | Rule | Stars |
|---|---|---|
| Gaia DR3 query | Any source that could deredden into (BP−RP)₀ < 1, M_G,0 < 2, with E ≤ E_max from SFD (capped at E = 4). Must have an XP spectrum, ϖ/σ_ϖ > 1.8 and ϖ > 0.15 mas | 94,401,042 (with the re-query below: 151,833,824) |
| Preselection | (BP−RP)₀ < 0.5 and M_G,0 < 1.5 (the Q26 cuts). Dereddened with the prior extinction, at the 84th percentile of the distance posterior. Corrected parallax S/N > 2. Magellanic Clouds removed (8° around the LMC, 3° around the SMC) | 7,059,988 (fit sample of the first query) |
| Fit sample (r3.3, r3.4) | The first query's fit sample plus the 1,488,670 re-query stars at S/N > 2 (below) | 8,548,658 |
| r3.4 refit | The r3.3 margin subset (below) plus the 403,043 P1 extra fits (step 7j) | 6,791,798 (fit table = `xpob3_full.fits`) |
| r3.2 refit subset (history) | Only stars that an earlier fit put at (BP−RP)₀ < +0.01 | 2,953,442 (r3.2 fit table) |

![Fit sample CMD](figures/p1_cmd_templates.png)

Notes:

- **Parallaxes.** The zero point is corrected following Maíz Apellániz (2022), and the errors are inflated by c_G with
  a 10.3 µas floor. "Parallax S/N" means this corrected parallax over its corrected error. The fit-sample cut
  leaves out MA22's RUWE > 1.4 factor (`xpob.astrometry.selection_error`); the main table keeps it (Paper I Sec. 4.1).
  In r3.4 this keeps 45,179 fitted OB stars out of the catalogue; 81% of them fail the C* test (Paper I).
- **Parallax floor.** The first query's floor, ϖ > 0.15 mas, stopped the r3.2 catalogue near 6.7 kpc. It is a
  leftover of an earlier design. The r3.3 re-query (below) has no floor; 167,906 r3.4 catalogue stars lie beyond
  5 kpc.
- **Leakage in r3.2.** Fitting only a subset in r3.2 leaks an estimated ~21,000 OB stars (2.4%). r3.3 fixes this
  with a wide margin, described below.

**Re-query for r3.3.** A new query covers distances to 20 kpc with no S/N floor in the query itself. After a Gaia
astrophysical-parameter pre-filter, it gives 5.78M new XP targets.

- **Fitted in r3.3 and r3.4:** the **1,488,670** new stars with parallax S/N ≥ 2. The total fit sample is 8,548,658.
  - 1,412,046 have S/N 2–5.
  - 76,624 have S/N > 5.
- **Not fitted in r3.3 or r3.4:** the 4.29M new stars with S/N < 2. They would need a new distance and dust prior, and they
  could not enter the main table anyway. They are deferred to a later paper or DR4.
- **What is actually refit:** a margin subset of 6,388,755 stars. It holds the r3.2 subset, every r3.1 star at
  (BP−RP)₀,fit < +0.45 (so all A stars), and all the new stars. The 2,159,903 redder stars keep their r3.1 fits
  and are not in the r3.4 tables.
- **r3.4 adds the P1 extra fits:** 403,043 stars that pass a looser preselection (colour at E + 2σ_E < 0.5,
  M_G,0(r_hi) < 0; step 7j, a frozen list). The r3.4 fit table has 6,791,798 stars. 16,487 P1 stars are in the
  catalogue (flag bit 32768); 70% of those with a Rix spectrum are hot.

### 1.2 The OB cut and the main table

A fitted star is in the **main table** if all of these hold:

| Cut | Value | Why |
|---|---|---|
| Fitted dereddened colour | **(BP−RP)₀,fit < +0.007** | This is 10,000 K on the colour–Teff relation v1, the B/A boundary used by Q25. We cut on the colour because the colour is what we measure. At the boundary, the two spectroscopic scales differ by 0.5–1 kK |
| Fitted extinction | usable: −0.1 < E_fit < 5, from the fit | — |
| Fit quality | empirical p-value `gof_p_emp ≥ 1e-3` | Rejects poor fits. This is 0.5% of the OB candidates |
| Dust prior | any map. **SFD-only rows are kept and flagged** (`sfd_only`, bit 1; r3.3 and r3.4) | 101,091 catalogue stars. Their prior is wide (35% of E_map), so E rests mostly on XP. Up to r3.2 they were excluded |
| E pocket | E_fit < 2 E_map at E_map > 0.2; SFD-only stars exempt within 5 kpc unless flag bit 131072 | Fitted E far above the map: mostly cool stars reddened too much (Section 2.2) |
| High-E misfits, refit Teff < 10 kK | not in the main table (bits 65536, 131072, 262144) | Mostly cool giants by 2MASS; kept in the full table (Section 2.2) |
| Parallax S/N | **> 2** (flag bit for ≤ 5) | Below S/N 5 the distance leans on the prior, but the classification still holds. On Rix purity: 84% at S/N 2–5, 85% at S/N 5–10 |
| Magellanic Clouds | removed at preselection | Most of these stars are Cloud members with spurious parallaxes |

**Flags.** These do not remove stars from the main table:

| Flag | Meaning |
|---|---|
| `flag_E_unvalidated` | DECaPS sightline with E_m > 2. No reference tests our E there (2.8% of the table). `flag_hiE_decaps` is the same flag restricted to the hot-fit subset |
| C* excess (`Cstar_ok` false) | Unreliable BP/RP photometry. Often blends or emission-line stars. This is 7% of the table, and 77% of those with Rix spectra are hot |
| within 5 kpc | 867,583 stars; 167,906 lie beyond 5 kpc |
| plx S/N ≤ 5 | stars at S/N 2–5 (706,321 catalogue stars are at S/N > 5) |
| `flag_supergiant` | M_G,0 < −5. A dwarf template's colour Teff is too hot for these |
| Teff lower limit, hot pass, colour/label blend, below the ZAMS | See section 2 |
| MS+MS strict and candidate tier | See section 2.5 |
| red edge | (BP−RP)₀,fit ≥ 0.5, outside the fit sample's colour range. Relevant only to the full table; never set in the OB table |

### 1.3 Counts (r3.4, run r34d; paper macros)

From the Gaia query to the catalogue (Paper I, Table "From the Gaia query to the catalog"):

| Step | Stars |
|---|---|
| Gaia query (both queries) | 151,833,824 |
| Preselected (fit sample) | 8,548,658 |
| Fitted in r3.4 (the r3.3 margin list, 6,388,755, plus the P1 stars, 403,043) | 6,791,798 |
| Acceptable fit, (BP−RP)₀,fit < +0.007 | 1,159,706 |
| E_fit < 2 E_map (SFD-only: beyond 5 kpc or bit 131072) | 1,149,857 |
| High-E fits: χ²/dof < 3 (bits 65536, 131072) | 1,081,049 |
| Catalogue (parallax S/N > 2; refit Teff ≥ 10 kK) | **1,035,489** |

The catalogue:

| What | Stars |
|---|---|
| Parallax S/N > 5 | 706,321 |
| SFD-only prior (bit 1) | 101,091 |
| Added by the P1 preselection (bit 32768) | 16,487 |
| Σ p_OB | ≈ 865,000 |
| Hot pass | ≈ 134,000 |
| Teff > 15 kK | ≈ 151,000 |
| P_O > 0.5 | 1,528 |
| Σ P_O (expected O stars) | ≈ 5,600 |
| Teff lower limits | 6,833 |
| MS+MS strict | ≈ 7,900 (still marked to be checked in the paper) |
| MS+MS candidate tier | 40,988 |
| Within 1 kpc | 51,507 |
| Within 2 kpc | 202,532 |
| Within 5 kpc | 867,583 |
| Mass > 8 M☉ | 36,995 |
| Age < 30 Myr | 112,234 |
| (BP−RP)₀,fit < −0.09 and S/N > 5 | 386,003 |
| Median G | 15.0 |
| Median distance | 3.3 kpc |
| Median A_V | 2.3 mag |
| Median Teff | 11,500 K |
| Cooler than 12 kK | 59% |

Left out at write time (full table only): 58,279 hot-pass high-E misfits (bit 65536; 62,748 in the full table),
9,619 base-grid high-E misfits (bit 131072; 37,081 flagged in the full table) and 381 refit rows with Teff < 10 kK
that are not already bit 65536 (bit 262144; 527 catalogue rows before the drop, 1,234 in the full table).

![Sky distribution](figures/p1_sky_hwr.png)

### 1.4 Purity and completeness (r3.4, catalogue, S/N > 2)

**Definitions.** "Hot" means T_spec > 10 kK. Purity is the hot fraction of our OB stars that have a spectrum.
Completeness (fit) is the fraction of the hot reference stars in our fit table that we call OB. "Eligible" stars
could enter the catalogue: Gaia DR3, an XP spectrum, parallax S/N > 2, not in the Magellanic Clouds (Paper I
Sec. 9).

| Reference | Purity | Completeness (fit) | Completeness (eligible hot stars) | Completeness (all hot reference stars) |
|---|---|---|---|---|
| Rix+26 (SDSS-V BOSS) | **87%** | **92%** | 89% (10–12 kK: 75%; 12–20 kK: 96%; > 20 kK: 91%) | 77% |
| LAMOST (Xiang+22) | **81%** | 83% | 12–20 kK: 95% | – |

IACOB has no r3.4 number of this kind in the paper; on r3.2 it gave purity 1.000 and completeness (fit) 1.000
(780 stars with a spectrum).

- **Contaminants sit just below the cut.** 96% of the selected Rix stars are hotter than 9 kK, and 2.3% are cooler
  than 8 kK (LAMOST: 96% and 0.7%).
- **Rix and LAMOST purities differ because they hold different stars.** LAMOST observed many A stars near the cut:
  63% of our LAMOST stars are below 12 kK, against 35% for Rix. For the 1,323 stars that have both spectra, the hot
  fraction is 94% (Rix) and 96% (LAMOST).
- **Purity by extinction (Rix):** 94% at E_fit < 0.65, falling to 77% at E_fit > 1.5.
- **Purity by magnitude (Rix):** 90–95% at G < 14, falling to 79% at G 15–16.
- **Purity by prior (Rix):** 88% with a 3D-map prior, 86% for SFD-only stars (LAMOST: 81% and 88%).
- **A stricter cut.** (BP−RP)₀,fit < −0.09 (≈11.3 kK) gives 93% (Rix) and 94% (LAMOST) purity. At S/N > 5 that cut
  keeps 386,003 stars.
- **p_OB is close to calibrated.** At p_OB > 0.99, 97% (Rix) and 96% (LAMOST) are hot. At p_OB 0.80–0.95
  (mean about 0.9), 83% (Rix) and 82% (LAMOST) are hot.
- **Completeness against all Rix hot stars with their own S/N > 5: 89%** (r3.2: 69%). The losses are:
  - not in the fit table: 2% (r3.2: 19%, mostly the query's ϖ > 0.15 mas floor, which the re-query removed).
  - fitted, but redder than the cut: 8%.
  - poor fit or our parallax S/N: 1.3%.
  - E pocket: 0%. SFD-only stars are no longer a loss: they are kept (r3.2: 6%).
- **Completeness against Q25: 91%** (99% of the eligible Q25 OB stars). Of the Q25 stars that we fit, 98.7% are in
  the table. Most of the loss is bright stars with no XP spectrum (1,663 stars, 6.8%; median G 9.1).
- **Caveat.** Rix and LAMOST targeted hot-star candidates, so these purities are upper limits. No reference tests
  contamination by hot subdwarfs.

![Purity](figures/p1_purity.png)
![Completeness](figures/p1_completeness.png)

**Why fit the extinction instead of using the map?** Take hot stars behind E_map = 1.5–2.5.

- A map-dereddened cut keeps 79% of the Rix hot stars there. The fitted cut keeps 94%.
- At equal Rix completeness, the map cut is 72% pure (Rix) and the fitted cut 87%.

---

## 2. Derived parameters

All parameters come from the single-star (MS) fit, also for binary candidates.

### 2.1 Teff

| Regime | Teff from |
|---|---|
| Colour stars | Colour–Teff relation v1 (`calibration/colour_teff_relation_v1.json`): log T = 5th-order polynomial in c0 = (BP−RP)₀,fit, valid from −0.36 to +0.40 (17.8 kK to 7.2 kK). It is fit to the **mean of the LAMOST and Rix binned medians** of log T. The two scales differ from that mean by up to 0.04 dex |
| Hot pass: first pass c0 < −0.30 (r3.4: no E_fit limit; r3.2: and E_fit < 1.1), about 134,000 stars in the catalogue | The spectrum is refit with the empirical templates plus 124 IACOB-labelled templates. Teff is the evidence-weighted IACOB label. In IACOB cross-validation (r3.4 grids, D8 + D2) this cuts the bias at 30–50 kK from −0.10…−0.19 dex to −0.01…−0.05 dex |
| Bluer than −0.36 with the colour Teff (no hot pass, or a vetoed O label demoted to the colour Teff) | Lower limit Teff ≥ 17.8 kK. log L and mass are also lower limits. P_O and logAge are empty. 6,833 stars in r3.4 (r3.2, with the E_fit < 1.1 gate: 22,088) |

**The label join (step 16 `--join label`; xp-ob `postfit_r32.py`, default since 2026-12-02).**

- **The rule.** For hot-pass stars, the colour Teff and the IACOB label are mixed in log T. The weight w runs from 0
  at a label of ≤ 20 kK to 1 at a label of ≥ 22 kK, linear in log T in between. In r3.4, hot-pass stars with a
  first-pass c0 < −0.36 take the label at every Teff (step 16 `--label-all-blue -0.36`).
- **Why.** The IACOB dwarf templates start at 20 kK. A 15–18 kK star in the hot pass therefore gets a label that is
  too hot, while its colour still measures Teff.
- **What it replaced.** The first r3.2 join was w = 0 → 1 over c0 = −0.30 → −0.36. That join is what
  `greengoblin_ob_r32.fits` and its counts file used. The r3.4 catalogue and Paper I (eq. `join`) use the label
  join.

![Temperature sequence](figures/p1_tseq.png)

### 2.2 Uncertainty, p_OB, P_O

**Uncertainty.**
σ(log T)² = [(1−w) · dlogT/dc0 · σ_c0]² + (w · σ_label)² + σ_sys²

- σ_c0 comes from the spread of the fitted E, times the star's E(BP−RP)/E, with 0.01 mag added in quadrature.
- σ_label is the spread of the IACOB labels over the templates that fit.
- **σ_sys = 0.04 dex** for the colour relation (the LAMOST–Rix scale difference). It rises linearly with w to
  **0.06 dex** for a pure label in r3.4 (step 16 `--sys-hot 0.06`, the D2 hot grid; r3.2 and the step-16 default:
  0.10 dex, the label−Rix scatter).

**Probabilities.**

- **p_OB = Φ((log T − 4)/σ)** is the probability that Teff > 10 kK.
- **P_O = Φ((log T − log 30,000)/σ)** is the probability that Teff > 30 kK. It is empty for lower limits and for
  vetoed O labels (below).
- **O-label veto (r3.4; Paper I Sec. 3.3, 5.2).** A hot-pass label ≥ 30 kK keeps its O label only if it is
  above the MIST ZAMS, not faint behind high first-pass extinction (E_fit ≥ 1.1 with M_G,0 ≥ −3.5), and passes the
  purity rule A_V ≤ 2.5, or A_V ≤ 5.5 and M_G,0 ≤ −4.25 (hot-pass fit; step 16 `--o-keep 2.5 5.5 -4.25`). A vetoed
  label is demoted (`--o-demote`): the star takes the colour Teff (a lower limit, bit 32, where it is bluer than
  the relation), with log L, Mass and logAge from that Teff, P_O empty and bit 16384 set. `hot_pass` (bit 64) and
  bit 8192 still describe the hot pass. No star leaves the catalogue. On r3.4 (Paper I): 79% of the remaining O
  labels with a Rix+26 spectrum are hot at IACOB-scale 30 kK (40% before the veto), and 227 of the 231 IACOB O stars
  in the catalogue keep the label; 1,528 stars have P_O > 0.5 (Paper I Sec. 5.2).
- **E pocket and SFD-only stars (r3.4; Paper I Sec. 4.1).** Stars with
  E_fit ≥ 2 E_map at E_map > 0.2 leave the main table (step 16 `--e-pocket 2`). SFD-only stars (bit 1) are exempt
  within 5 kpc (`--e-pocket-3d --e-pocket-3d-dmax 5`): SFD's column is not a measurement at the star's distance.
  Stars with flag bit 131072 (below) are never exempt (`--e-pocket-3d-nobase`; ~92% late type
  by 2MASS): on r3.4s this removes 6,307 SFD-only entrants. In r3.4 (r34d) the exemption admits 1,965 SFD-only
  stars, 49% of them late type by 2MASS.
  A hot-pass O label on an SFD-only star with E_fit ≥ 2 E_map beyond 3 kpc joins the O veto (`--o-sfd 2 3`; on
  r3.4s the distant ones are F/G bright giants on Rix+26).
- **Hot-pass colour solve (r3.4).** For the hot-pass rows, A_G_fit, (BP−RP)₀,fit and
  M_G,0 are solved again with the clamped colour solve (`xpob.bands._monotone_range`; step 16 `--hot-recolour`).
  The hot IACOB library's three bluest colour bins have k = (A_BP − A_RP)/E falling too steeply, so above E_fit ≈ 1.5
  the old solve landed on an outer root near (BP−RP)₀,fit ≈ −0.8 (A_G 0.1–0.3 mag too large, log L 0.08–0.12 dex too
  high). The base grid's library is monotonic and its rows do not change. r3.4s: 77,248 of 215,082 hot-pass rows
  move; rows below −0.6 drop from 76,934 to 9,634; median ΔA_G of the moved rows −0.12 mag.
- **Cool-giant drop (r3.4; Paper I Sec. 4.1).** Hot-pass rows with E_fit ≥ 2 and hot-pass
  χ²/dof ≥ 3 (ms_chi2 / 52) are mostly G/K giants posing as reddened hot stars: by the reddening-free 2MASS index
  Q = (J−H) − 2.00 (H−Ks), on r3.4s 92% of them are late type and the cut catches 87% of the late-type hot-pass rows
  and 2,280 early-type ones (Paper I Sec. 4.1). They get flag bit 65536 (`flag_hot_misfit`)
  and leave the main table; the full table keeps them (step 16 `--hot-misfit 2 3`; dropped when the table is written, so the Monte Carlo draws of the other rows do not
  change). r3.4s: 30,384 rows that would otherwise be in the main table. r3.4 (r34d): 58,279 such rows (62,748 in
  the full table); by 2MASS 96% are G/K stars and about 2,300 are early type (Paper I).
- **High-E base-grid drop (r3.4; Paper I Sec. 4.1; a flag only in earlier test runs).** Rows not in the hot pass with E_fit ≥ 2.5 and
  first-pass χ²/dof ≥ 3 (chi2_best of the first-pass selection / 52) are about two thirds cool giants by the same
  2MASS index (9,607 rows on r3.4s, 68% late type). They get flag bit 131072 (`flag_highE_misfit`) and leave the
  main table at write time, like bits 65536 / 262144; the full table keeps them (step 16 `--base-misfit 2.5 3
  --base-misfit-drop`, xp-ob b24cd3e; header key BMISDROP; r3.4: 9,619 rows, 69% late type by 2MASS; 37,081 rows
  flagged in the full table). With the drop, `flag_highE_misfit` is a
  full-table column only (it would be False on every main row). Without `--base-misfit-drop` the rows stay, flagged. SFD-only stars with this flag do not get the
  E-pocket exemption above.
- **Teff below 10 kK (r3.4; Paper I Sec. 4.1).** Rows whose final Teff is below 10 kK get flag bit
  262144 (`flag_cool_refit`) and leave the main table; the full table keeps them (step 16 `--cool-drop 1e4`; dropped
  when the table is written, like bit 65536; header keys COOLDROP and FLGBIT18). On r3.4s these are 381 hot-pass rows
  at 6–10 kK, all with p_OB < 0.5 (xp-ob 9d14881). In r3.4 (r34d) the bit is set on 527 catalogue rows before the
  drop, 381 of them not already bit 65536, and on 1,234 rows of the full table. In the full table the bit is set on catalogue and hot-pass rows
  only, not on the fitted A/F stars below 10 kK.
- Because σ includes the scale systematic, p_OB stays well below 1 just above the cut.

### 2.3 Extinction, luminosity

- **A_V = 2.779 · E_fit.** The extinction curve is fixed at the mean curve (R_V = 3.1).
- **R_V is released only as a diagnostic column.** It comes from a one-template refit, is used for nothing else, and
  is not used in the search.
- **log L = (4.74 − M_G,0,fit − BC_G)/2.5**, with the MIST BC_G at Teff and log g = 4. An extinction-curve term,
  σ_logL,RV, is added to the uncertainty.

### 2.4 Mass and age

- **What they are.** Initial mass and log age from solar-metallicity MIST v1.2 tracks at (Teff, L). These are
  single-star values for every star, also for binary candidates (Paper I Sec. 3.3).
- **Interpolation: `--age-interp tracks`** (default since 2026-12-02; step 16 uses it). It is linear over the track
  points, only inside the area the tracks cover.
- **Why it changed.** The old interpolation (Delaunay hull) also covered a wedge **below** the ZAMS. It gave those
  stars log age 6.9–7.4, the spurious bump at log age ≈ 7.0 in the r3.2 distributions figure. The figure below is
  the Paper I version (r34d), with the track interpolation.
- **No age below the ZAMS.** Such stars get logAge = NaN, mass = the ZAMS mass at their Teff, and flag bit 2048.
  That is 261,308 stars of the r3.4 catalogue (r3.2: 26% of the main table). On r3.2 their masses dropped by 1.4%
  in the median.
- **No age for Teff lower limits.** Their mass is kept as a lower limit.

![HRD](figures/p1_hrd.png)
![Distributions](figures/p1_distributions.png)

### 2.5 Binary flags

| Flag | Definition | r3.4 |
|---|---|---|
| `detected_msms` (strict) | MS+MS log odds above the threshold that 1% of held-out template members pass | ≈ 7,900 (0.8%; still marked to be checked in the paper) |
| `candidate_msms` (tier) | Threshold that 10% of held-out members pass. Only at (BP−RP)₀ ≥ −0.1 (late B / A). Independent of the strict flag | 40,988 |

- **Hot+hot pairs cannot be detected in XP.** With perfect templates and a perfect parallax, no pair with a primary
  hotter than 14 kK reaches Δχ² = 10 (at most 6 above 15 kK). So the tier is not extended to hot stars.
- **Late-B/A pairs are limited by the template floor.** Single held-out members reach Δχ² ≈ 59 at their 99th
  percentile, while injected pairs have a median of 4–7.
- **Hot-pass stars keep their first-pass binary result.** This applies to stars on IACOB templates. On those
  templates P_msms is not calibrated, and the second pass would double the flag rate.
- **No binary fraction is quoted.** The calibration members include binaries.
- **Thresholds.** r3.3 recalibrated them on the rej3 grid. r3.4 uses thresholds from its own held-out run
  (`holdout_r34rej3d8_s0`, D8 grid), binned on the fitted colour. The Paper I binary section is written from this
  run: for q ≥ 0.5 the strict flag recovers 3–4% of injected pairs and the tier 47% of the late-B/A pairs.

---

## 3. Teff validation (done 2026-12-02, r3.2, label join)

The table and points below are the r3.2 study. On r3.4, Paper I finds the same picture: at 10–20 kK our median Teff
matches Rix and LAMOST to 0.02 dex (0.50 kK), our offsets against IACOB are −1.2 to −4.0 kK at 12–20 kK, and IACOB
non-supergiants above 22 kK agree to −1%.

**Method.** Residuals are binned by **our** Teff, because that is how a user reads the catalogue. Values below are the
median log T_ref − log T_ours in dex, so a positive value means the reference is hotter. Sources:
`xpob-release-port/teff_anchor/anchor.txt` and `joins.txt`.

| Our Teff | Rix | LAMOST | IACOB V–IV |
|---|---|---|---|
| 10–12 kK | +0.011 | −0.013 | – |
| 12–14 kK | +0.009 | −0.011 | +0.053 |
| 14–16 kK | −0.014 | −0.002 | +0.092 |
| 16–18 kK | −0.022 | +0.008 | +0.077 |
| 18–20 kK | −0.013 | +0.020 | – |
| 22–24 kK | −0.050 | −0.022 | +0.005 |
| 24–27 kK | −0.056 | −0.025 | +0.010 |
| 27–30 kK | −0.092 | −0.090 | +0.020 |
| 30–35 kK | −0.037 | −0.075 | +0.011 |
| 35–45 kK | −0.101 | −0.106 | −0.002 |

1. **10–20 kK.** We agree with Rix and LAMOST to within about ±0.02 dex.
2. **Above 22 kK.** We agree with IACOB dwarfs and subgiants (V–IV) to ≤ 0.02 dex. Rix and LAMOST read cooler than
   us there. They cannot anchor this range for our sample.
3. **The old "+0.07–0.11 dex hot at 12–18 kK" was a selection artefact.** It came from binning hot-pass stars by the
   *reference* Teff. The sample is cut on our colour, so binning by the reference shifts the medians.
4. **The label join beats the old c0 join** by 0.01–0.035 dex at 15–22 kK. Over 4 kK bins, |median| went:
   - Rix, 15–18 kK: 0.032 → 0.021
   - Rix, 18–22 kK: 0.062 → 0.027
   - LAMOST, 18–22 kK: 0.034 → 0.006
   - LAMOST, 15–18 kK: unchanged (0.003 → 0.005)
5. **IACOB reads 0.05–0.09 dex hotter than Rix/LAMOST at 12–20 kK.** The spectroscopic scales themselves disagree at
   this level.
6. **No correction is applied.** A cross-validated spline correction (fit on one half, tested on the other) removed
   the small Rix offsets at 10–20 kK. But it moved LAMOST by about −0.01 dex at 10–14 kK and did not reduce the IACOB
   offset.
7. **An IACOB-like hotter scale does not fit our luminosities.** Shifting log Teff by +0.07 dex at 12–20 kK would put
   about half of those stars below the ZAMS (12–15 kK: 20% → 54%; 15–20 kK: 13% → 49%).

![Validation](figures/p1_validation.png)

---

## 4. Released columns

Two tables, keyed on Gaia DR3 `source_id` (step 16 writes both; step 17 packages them for Zenodo):

- **`xpob3_main.fits`:** the main OB table, 1,035,489 rows in r34d (OB, parallax S/N > 2, usable fit, E pocket rule (SFD-only stars exempt within 5 kpc unless flag bit 131072); SFD-only rows kept and
  flagged in r3.3/r3.4; rows with bits 65536, 131072 and 262144 left out) with **39 core columns** (Paper I App. C; `flag_hot_unvalidated` as in the paper's column table; `flag_highE_misfit` is in the main table only when the bit-131072 rows stay there (no `--base-misfit-drop`); `MAIN_COLUMNS` in
  `pipeline/16_postfit.py`). The binary columns are absent from single-star runs.
- **`xpob3_full.fits`:** every column below for every fitted star (6,791,798 rows, 68 columns in r34d), plus `OB`
  (1/0/-1) and `in_main`, so users can set their own colour or parallax cut.

Column names are provisional until VizieR.

| Group | Main table (core) | Full table only |
|---|---|---|
| Identification, astrometry | `source_id`, `RA_ICRS`, `DE_ICRS`, `Gmag`, `plx`, `e_plx` (zero-point-corrected, inflated), `plx_snr`, `dist`, `b_dist`, `B_dist` (16th/84th) | – |
| Extinction | `E_m`, `E_fit`, `e_E_fit`, `AV`, `BPRP0`, `e_BPRP0` | `dust_map`, `E_map`, `e_E_map`, `e_AV`, `RV`, `e_RV`, `flag_RV` (diagnostic), `e_logL_RV`, `MG0` |
| Stellar | `Teff`, `e_Teff` (with systematic), `logL`, `e_logL`, `Mass`, `b_Mass`, `B_Mass`, `logAge`, `b_logAge`, `B_logAge` | `Teff_method`, `BC_G`, `flag_supergiant`, `flag_template_edge`, `p_iacob`, `p_iacob_sg`, `flag_iacob_fit`, `below_ZAMS` |
| Classification | `p_OB`, `P_O` | `Cstar_ok`, `flag_noMS`, `flag_poorMS`, `gof_p`, `n_eff`, `plx_snr_le5` |
| Binary | `P_MSMS`, `logZ_ratio`, `flag_binary` (strict 1%), `cand_binary` (10% tier, c0 ≥ −0.1); int16, -1 = not computed | – |
| Flags | `flags` (bit mask), `Teff_lowerlimit`, `hot_pass`, `sfd_only`, `flag_E_unvalidated`, `flag_presel` (r3.4 P1), `flag_hot_unvalidated` (r3.4) | `flag_hiE_decaps`, `flag_hot_misfit`, `flag_highE_misfit`, `flag_cool_refit` (r3.4) |

Definitions (Paper I App. C): `e_AV` = 2.779 `e_E_fit`; `E_m` = the step-6 map extinction
(`E_param_step6`, before gluing); `b_dist`/`B_dist` = the step-5 16th/84th percentiles; `flag_noMS` = no usable
fitted E; `flag_poorMS` = empirical p < 1e-3; `flag_supergiant` = `MG0` < −5; `OB`, `flag_binary`, `cand_binary`
int16 with −1 = not computed.

`flag_template_edge` (Paper I App. C; full table only, flag bit 4096): the best single-star template
is one of the 29 edge templates of the empirical grid (10 bluest at their M_G, 20 brightest at their colour);
hot-pass rows on IACOB templates are not flagged. r3.3s main table: 2.6% (2.1% not already flagged by `hot_pass` or
`Teff_lowerlimit`); these stars fit worse (median `gof_p` 0.33 vs 0.52, 5 effective templates vs 13). Data licence of the Zenodo record: CC BY 4.0; code: MIT.

The catalogue also carries one bit mask (`flags`):

| Bit | Meaning |
|---|---|
| 1 | SFD-only |
| 2 | E unvalidated |
| 4 | high-E DECaPS |
| 8 | C* excess |
| 16 | MS+MS strict |
| 32 | Teff lower limit |
| 64 | hot pass |
| 128 | blend |
| 256 | S/N ≤ 5 |
| 512 | red edge |
| 1024 | MS+MS candidate tier |
| 2048 | below the ZAMS |
| 4096 | best template on the empirical grid's edge (`flag_template_edge`) |
| 8192 | well fit by an IACOB template |
| 16384 | hot-pass Teff not validated, or a vetoed O label (demoted to the colour Teff, P_O empty) |
| 32768 | added by the looser preselection (r3.4 P1) |
| 65536 | likely cool giant (hot pass, E_fit ≥ 2, χ²/dof ≥ 3): not in the main table, kept in the full table (`flag_hot_misfit`, r3.4) |
| 131072 | possibly cool giant: base-grid fit at E_fit ≥ 2.5 with first-pass χ²/dof ≥ 3; not in the main table with `--base-misfit-drop` (r3.4 release), kept in the full table (`flag_highE_misfit`, r3.4; header key FLGBIT17) |
| 262144 | final Teff < 10 kK after the hot-star refit: not in the main table, kept in the full table (`flag_cool_refit`, r3.4; header key FLGBIT18) |

The main bits are also separate boolean columns (table above).

---

## 5. Open choices a reviewer may question

1. **Cut at 10 kK (+0.007) rather than a purer cut.** The 10 kK cut is 87% pure (Rix) and 81% (LAMOST). We keep the
   physical B/A boundary and give `p_OB` and the colour, so users can cut harder (−0.09 → 93% on Rix, 94% on LAMOST).
2. **Parallax S/N > 2, not > 5.** Purity barely changes (84% at S/N 2–5 vs 85% at 5–10, Rix). Distances at S/N 2–5 lean on the r²e^(−r/L)
   prior, with L = 1.35 kpc.
3. **SFD-only stars are kept and flagged (r3.3, r3.4).** Up to r3.2 they were excluded, which cost 6% of the Rix hot
   stars, mostly toward the inner Galaxy (l ≈ 5–60°, 2–4 kpc), and left a hole in the map. In r3.4, 101,091
   catalogue stars rely on SFD. Their prior is wide, so their E rests mostly on XP. We recover 87% of the eligible
   Rix hot stars with an SFD-only prior, against 90% with a 3D map. Within 5 kpc they are exempt from the E-pocket
   rule; the 1,965 stars that enter that way are 49% late type by 2MASS.
4. **The Teff scale is the mean of LAMOST and Rix,** with no IACOB-based correction at 12–20 kK. Against IACOB our
   median offsets there are −0.038 to −0.098 dex (−1.2 to −4.0 kK). Paper I keeps σ_sys = 0.04 dex for the colour
   relation and adds no IACOB term.
5. **Teff lower limits.** r3.2's hot-pass gate (E_fit < 1.1) left 22,088 lower limits, and 36% of Rix stars ≥ 25 kK
   were lower limits. r3.4 has no E_fit limit in the gate: 6,833 lower limits, 15% of Rix stars ≥ 25 kK (2% of the
   IACOB non-supergiants ≥ 30 kK).
6. **R_V is fixed at 3.1 in the fit.** Hot stars on low-R_V sightlines at E > 1.5 are under-selected: 86% recovered
   at R_V 2.3–2.5 vs 93–97% at R_V 2.9–4.5. The fit-quality cut also removes 13% of OB-colour stars at E_fit ≥ 2
   with R_V < 2.7. A per-star R_V rescue exists but is off (+388 stars).
7. **Single-star, solar-metallicity MIST masses and ages for every star.** Binaries bias L by up to 0.12 dex (equal
   mass). 261,308 stars lie below the ZAMS and get no age (27% at 10–15 kK, against 16% expected from the random
   errors alone), which points to L being biased low (distance prior, Bayestar E) or to the template floor.
8. **The binary candidate tier has a 10% false-positive rate** and about 47% completeness at q ≥ 0.5 (late B/A). Its
   candidates are for follow-up, not a binary fraction.
9. **4.29M re-query stars with parallax S/N < 2 are not fitted.** The catalogue stops at the S/N 2 horizon.
10. **No [M/H] dimension; no giant, subdwarf or supergiant templates beyond IACOB.** Hot-subdwarf contamination is
    untested.
11. **Spectroscopic purity is an upper limit.** Both references are targeted samples.
