# XPOB3

Code for **XPOB3**, the Paper I catalogue of hot (OB) stars from Gaia DR3 XP spectra. A star is in the
catalogue if its fitted, dereddened colour is (BP−RP)₀ < +0.007 (Teff ≈ 10,000 K) and its parallax S/N is above 2.
There is no distance cut.

Paper I uses release **r3.4** (`--release r34`, final run r34d): **1,035,489 OB stars**, 1,528 of them labelled O.
This repository reproduces the catalogue from the Gaia archive query onward. The catalogue tables, the 2,145 templates
(2,021 empirical + 124 IACOB O/B) with their covariances and the global XP covariance are deposited on Zenodo
([doi:10.5281/zenodo.25023736](https://doi.org/10.5281/zenodo.25023736)); this code is archived separately
([doi:10.5281/zenodo.25164040](https://doi.org/10.5281/zenodo.25164040), tag v1.0-paper1); `xpob.templates.template_at` returns the template and its covariance at any point of the
dereddened CMD. The Python package is `xpob` (`python -m xpob.fit`, ...): `pip install .` installs it with numpy,
scipy, astropy and h5py, enough for `template_at` on the Zenodo files; `pip install .[pipeline]` adds the rest.

License: code MIT (`LICENSE`); the deposited catalogue and templates (Zenodo) CC BY 4.0, except the columns copied
from Gaia DR3 (`source_id`, positions, `Gmag`, parallax and its error), which are © ESA/Gaia/DPAC under ESA's Gaia
licence (CC BY-NC 3.0 IGO); please also acknowledge Gaia (Zenodo README.txt).

> **Status (2026-12-08): the Paper I version.** The r3.4 fit, hot pass and selection ran on this code (fitter
> 1.3.1, fused CUDA paths). Step 16 reproduces the research catalogue of run r34d row for row and column for
> column, and steps 17 and 18 build the Zenodo record from it ([how](#the-paper-i-catalogue-r34)). Releases
> r31–r33 stay for the acceptance checks; r3.1 and r3.2 were checked product by product (fits, selection,
> thresholds, dust prior, template grid). Paper I: [arXiv:2612.24882](https://arxiv.org/abs/2612.24882). The figures
> are those of Paper I (r34d).

### Paper I → files and functions

| Paper I | What | Zenodo file ([10.5281/zenodo.25023736](https://doi.org/10.5281/zenodo.25023736)) | Repository |
|---|---|---|---|
| §4.2, App. C | the catalog: 1,035,489 OB stars | `xpob3_main.fits` (`README.txt`, `columns.txt`) | `pipeline/16_postfit.py`, `17_zenodo_package.py` |
| §4.2, App. C | the full table: all 6,791,798 fitted stars, with `OB` and `in_main` | `xpob3_full.fits` | same |
| §3.1, §4.2, App. B | the 2,145 templates (2,021 empirical + 124 IACOB O/B) and their covariances | `xpob3_templates.h5` | `pipeline/09*` (grid), `09h_hot_grid.py` (IACOB rows) |
| §3.1 | template spectrum and covariance anywhere in the dereddened CMD | `xpob3_templates.h5` | `xpob.templates.template_at(c0, mg0, grid="xpob3_templates.h5")`; `pip install .`; `tests/test_release_files.py` |
| App. B (global covariance figure) | the global XP covariance (diagnostic, not used in the fit) | `xpob3_global_cov.fits` | `pipeline/18_global_cov.py` |
| §2.4, Eq. (6), Table 5, App. A | glue coefficients of Bayestar19 and DECaPS and the c_m(E) knots | `dust_glue_coefficients.csv` | `calibration/glue_coeff_g2.json`, `pipeline/06d_blend_prior.py` |
| §2.2, §2.4, App. A | the extinction prior `E_map` (and its width `e_E_map`, full table) | `README.txt`, "Reproducing E_map" | `pipeline/05_edsd_distance.py`, `06_query_extinction.py`, `06c_extinction_prior.py`, `06d_blend_prior.py` |
| §3, App. B | the fit, its evidences and the binary thresholds (§3.4) | — | `python -m xpob.fit` (`xpob/fit.py`, [notes](docs/likelihood.md)), `pipeline/11_holdout_null.py`, `12_inject_real.py`, `13_thresholds.py` |
| whole paper | the pipeline, Gaia query to Zenodo files | — | `pipeline/`, [stages](#the-pipeline-in-five-stages), [Paper I run](#the-paper-i-catalogue-r34) |

**Citing:** Paper I (Laroche, Speagle & Drout 2026, [arXiv:2612.24882](https://arxiv.org/abs/2612.24882)), the catalogue record doi:[10.5281/zenodo.25023736](https://doi.org/10.5281/zenodo.25023736)
and, for the code, doi:[10.5281/zenodo.25164040](https://doi.org/10.5281/zenodo.25164040) (see `CITATION.cff`).

**Notes for readers** (some numbers in them are from earlier runs; the paper has the final ones):
[the likelihood and evidence](docs/likelihood.md) ·
[the extinction prior, incl. the r3.3 blend](docs/dust_prior.md) ·
[the catalogue choices](docs/catalogue.md) ·
[how to rerun](docs/rerun.md)

![The sky distribution of the 1,035,489 OB stars of Paper I (a), compared with the 66,445 hot stars of HWR26 (b), and their latitude distributions (c)](docs/figures/p1_sky_hwr.png)

## How it works

Each star's XP spectrum (60 pixels, 392–982 nm, with its full covariance) is fitted with **empirical templates**:
mean XP spectra of real main-sequence stars, dereddened and scaled to 10 pc. No model atmospheres are used.
Every star is fitted twice: as one main-sequence star (MS) and as an unresolved pair of main-sequence stars (MS+MS).

![The method](docs/figures/p1_method.png)

The model is m = e^(−u) α t_j 10^(−0.4 a ΔE): template t_j, scaled by the distance correction u = ln k (prior
from the parallax), the flux scale α (prior width 3%) and the extinction correction ΔE about the 3D dust map value
(prior width σ_E of the map), along the extinction curve a (Zhang, Green & Rix 2023). The tags in the figure name the
Paper I sections. The steps:

- **Templates (§3.1).** 2,021 empirical templates, each the mean spectrum of the single-star main-sequence members in
  one cell of the dereddened colour–magnitude diagram.
- **Errors (App. B).** The covariance C is the Gaia XP covariance, plus calibration floors (global, per band, per pixel;
  `xpob/xpsampler.py`), plus the template's member scatter scaled by κ.
- **Extinction search (§3.2).** Every template (and every template pair) is screened at extinctions from 0.2 to 1.25
  E_map; the fit then starts from the best one, with the Gaussian priors. A fast closed-form screen keeps the best
  candidates, which are refined exactly.
- **Likelihood (§3.2).** χ² of the XP data against m, plus the priors. The templates are weighted by their marginal
  likelihood, which gives the evidence of each model and E_fit = E_map + ΔE.
- **Catalogue (§3.3, §3.4, §4.1).** E_fit gives (BP−RP)₀,fit and M_G,0; OB means bluer than Teff = 10 kK. Teff follows from the
  colour relation, log L from M_G,0 and BC_G(Teff), mass and age from MIST tracks, and the MS+MS-versus-MS
  evidence ratio, calibrated on held-out template members, gives the binary flag.

Example fits across the dereddened colour–magnitude diagram, from an O9 IV star to the 10 kK boundary (left: their
place in the CMD; black: XP spectrum; line: best single-star model; lower panels: residuals in σ):

![Example fits](docs/figures/p1_example_fits.png)

## The pipeline in five stages

```mermaid
flowchart LR
  A["<b>A. Sample and inputs</b><br/>Gaia query, distances,<br/>3D dust prior, cuts,<br/>XP spectra<br/><i>steps 1–7d, 2b, 4</i>"]
  B["<b>B. Template grid</b><br/>single-star members,<br/>mean spectra,<br/>covariance scale κ<br/><i>steps 7g, 8–9c</i>"]
  C["<b>C. Binary calibration</b><br/>held-out null,<br/>injected companions,<br/>thresholds<br/><i>steps 11–14</i>"]
  D["<b>D. Fit</b><br/>MS and MS+MS<br/>for every star (GPU),<br/>hot pass<br/><i>xpob.fit, xpob.hotpass</i>"]
  E["<b>E. Selection and catalogue</b><br/>model probabilities,<br/>binary flag, OB cut,<br/>Teff, L, mass, age<br/><i>xpob.select, 15a–16</i>"]
  A --> B --> C --> E
  A --> D --> E
  B --> D
```

Every script takes `--release` (below), states its inputs, method and outputs in its docstring and refuses to overwrite an output unless given `--overwrite`. Run everything from the repository root.

### A. Sample and inputs

Which stars could be hot, where they are, how much dust lies in front of them, and their XP spectra.

| step | script | what it does | product (registry key) |
|---|---|---|---|
| 1 | `01_query_gaia.py` | Gaia DR3 query of every star that could be hot for some extinction up to the sightline's SFD ceiling; corrected parallaxes | `emax_map`, `query` |
| 5 | `05_edsd_distance.py` | distance posterior (EDSD prior, L = 1.35 kpc): 16/50/84% | `distances` |
| 6 | `06_query_extinction.py` | map extinction E and σ per star: Edenhofer23, Bayestar19, DECaPS (median and std of the map samples), SFD | `extinction_step6` |
| 6c | `06c_extinction_prior.py` | per-map scale (or the glued form, r32) and fractional floor: the extinction prior of the cuts and the fit | `extinction_params` |
| 6d | `06d_blend_prior.py` | r33: the blended prior g2b: g1 times an E-dependent seam factor (1.25 → 2.0 kpc) and a per-star blend of Edenhofer23 and the glued deep map over 1.0–1.4 kpc (stages query, fitc, build) | `extinction_params` |
| 7 | `07_band_extinction.py` | A_G, A_BP, A_RP from E (20 kK blackbody source) | `A_X` |
| 7b | `07b_candidates.py` | dereddened colour, M_G and parallax S/N cuts; full Gaia columns of the candidates | `candidates`, `xp_metadata_candidates` |
| 7c | `07c_fit_sample.py` | the stars that are fitted; Magellanic Clouds removed | `fit_sample` |
| 7d | `07d_xp_targets.py` | stars that get XP spectra: fit sample plus capped template members (after step 8) | `xp_targets` |
| 2b, 4 | `02b_extract_sample.py`, `04_merge_xp.py` | XP coefficients from the local DR3 mirror, sampled to 60 pixels with full covariance, merged (`02_query_xp.py`, `03_process_xp.py`: the two-pass route and the readers 2b uses; `04b_merge_addon.py`: merge an add-on) | `xp_processed` |
| 1b / 1c | `01b_query_gaia_ext.py` (archive) / `01c_scan_gaia_local.py` (local DR3 mirror) | r33: the re-query without a parallax floor or S/N cut, to 20 kpc (stars at the far end of their parallax that could be hot), minus the step-1 stars | `requery`, `requery_parts` |
| 1d | `01d_ap_prefilter.py` | Gaia DR3 GSP-Phot / ESP-HS pre-filter of the re-query (Teff > 6000 K, no GSP-Phot Teff, or an ESP-HS solution) | `requery_ap` |
| 7h | `07h_requery_select.py` | re-query chain: AP-kept subset, far distance, cuts, XP targets and metadata (releases `r33ext`, `r33extfar`) | `query`, `candidates`, `xp_targets`, `xp_metadata` |
| 7i | `07i_merge_inputs.py` | r33 inputs: r31's tables plus the re-query rows (query, distances, metadata, extinction prior, a virtual HDF5 of the spectra, fit sample) | r33 `query`, `distances`, `xp_metadata`, `extinction_params`, `xp_processed`, `fit_sample` |
| 7j | `07j_extra_fits.py` | r34: the P1 extra fits (colour at E + 2σ_E < 0.5, M_G,0(r_hi) < 0, S/N > 2, not MC, not in the fit sample, with a spectrum; `select` copies the frozen list `calibration/p1/ids_p1_extra_r34.npy`, `--check` compares it with the rule) and the release metadata = r33's plus an add-on of the rows they lack (`meta`, virtual HDF5) | `extra_fits_frozen` → `extra_fits`, r34 `xp_metadata` |

### B. Template grid

The empirical templates: single-star main-sequence members, their mean spectra and scatter.
`pipeline/run_grid.sh RELEASE PREFIX [SEED_GRID]` runs steps 8 to 9c. From r33 the final grid is step 9r's
(`pipeline/run_grid_reject.sh RELEASE`, on the step-8 members of the reference grid's run).

| step | script | what it does | product (registry key) |
|---|---|---|---|
| 7g | `07g_member_targets.py` | member-only stars that extend the template grid to M_G,0 = 3 | `member_targets`, `xp_metadata` |
| 8 | `08_ms_mask.py` | single-star main-sequence members of the template grid | `ms_mask` |
| 8, 8b, 8c, 9 | `run_grid.sh` | iterate members ↔ grid until the template labels settle; list members without spectra; build the grid | `ms_mask`, `ms_grid` |
| 9b | `09b_kappa_calibration.py` | per-colour scale κ of the template covariance, from the grid's own members | `ms_grid_cal` |
| 9c | `09c_template_labels.py` | MIST mass, fractional MS age and Teff of every template label | `<ms_grid_cal>.template_mass.npz` |
| 9p | `09p_member_cache.py` | r33: every template member's spectrum and covariance in one file (one pass over the XP file), with its step-11 half | `ms_member_cache` |
| 9q | `09q_member_chi2_ref.py` | r33: each member's χ² against its own template of the reference grid (r3.1): the κ target of 9r | `ms_reject_chi2_ref` |
| 9r | `09r_reject_grid.py` | r33: the grid with iterated own-template member rejection (χ² against the local scatter pool, R = 3) and per-band κ (median member χ² = the reference's); `--build A`: step 11's half-A grid; `--tcov d8` (r34): template covariance κ S + M instead of κ (S + M), κ recalibrated in that form | `ms_grid`, `ms_grid_cal`, `runs/<release>/holdout_s0/ms_grid_holdA_cal.h5` |
| 9p–9c | `run_grid_reject.sh` | r33: runs 9p, 9q, 9r (all and half A) and 9c | as above |
| 9h | `09h_hot_grid.py` | the hot pass's grid: the IACOB star table (`stars`: calibration/iacob + r31's tables), 124 IACOB O/B templates (`templates`), and the release grid plus these rows (`grid`), in the D8 form if the grid has it, with the D2 regulariser (r34) | `hot_stars`, `hot_templates`, `hot_grid` |

### C. Binary calibration

How often a true single star looks like a pair (the null), and how often a real pair is found (injections).
`pipeline/run_catalogue.sh RELEASE` runs stages C and E (steps 11 to 15) and skips finished steps.

| step | script | what it does | product (registry key) |
|---|---|---|---|
| 11 | `11_holdout_null.py` | held-out members (half B) fitted with a grid built from half A: the false-positive null | `runs/<release>/holdout_s0/null.fits` |
| 14 | `14_gof_reference.py` | empirical goodness-of-fit reference from the null | `…/gof_ref.npz` |
| 12 | `12_inject_real.py` | main-sequence companions injected into real held-out spectra | `…/inject.fits` |
| 13 | `13_thresholds.py` | evidence-ratio thresholds of the MS+MS detection per colour bin | `…/thresholds.json` (`thresholds`) |

### D. Fit

| step | script | what it does | product (registry key) |
|---|---|---|---|
| fit | `python -m xpob.fit` | MS and MS+MS fits of the fit sample on the GPU, in chunks; `xpob.stack`, `xpob.diagnostics` | `runs/<release>/fit.fits` |
| hot pass | `python -m xpob.hotpass` | releases with a `hot_grid`: refit the hottest, least reddened stars with a grid that adds IACOB O and early-B templates; merge row by row (`hot_pass`); stars on IACOB templates keep the first-pass binary result (`binary_p1`; fit quality from the hot pass) | `runs/<release>/fit_merged.fits`, `select.fits` |

### E. Selection and catalogue

| step | script | what it does | product (registry key) |
|---|---|---|---|
| select | `python -m xpob.select` | model probabilities, GOF, calibrated detections, fitted-E colours, flags | `runs/<release>/select.fits` |
| 15a | `15a_teff_calibration.py` | colour–Teff relation and per-map σ_E from IACOB and Quintana+25 temperatures (`calibration/teff_ref_*.fits`) on this selection | `runs/<release>/teff_relation.json` (released copy: `calibration/teff_colour_relation.json`) |
| 15 | `15_parameters.py` | colour Teff and log L with intervals, quality flags | `runs/<release>/catalogue.fits` |
| 15b | `15b_rv_column.py` | R_V diagnostic: one-template refit of every catalogue star with a free extinction-curve shape (G23 direction, CPU, ~1.3 ms per star); the R_V term of the log L error | `runs/<release>/rv_column.fits` |
| 16 | `16_postfit.py` | the Paper I catalogue: (BP−RP)₀,fit < +0.007 (10 kK, colour–Teff relation v1), parallax S/N > 2 (with MA22's RUWE > 1.4 factor), fit quality, SFD and E-pocket rules; high-E misfits (hot pass, bit 65536; base grid, bit 131072) and final Teff < 10 kK (bit 262144) go to the full table only; Teff (colour, IACOB hot-pass label or blend), `p_OB`, `P_O`, log L, MIST mass and age with Monte Carlo 16/84% (`xpob.mist`), binary columns, flag bits; release column names (`--internal-names`: the research names); `--full-out`: every fitted star. Replaces 15a/15 | `runs/<release>/xpob3_main.fits`, `xpob3_full.fits` |
| 17 | `17_zenodo_package.py` | the Zenodo record: `xpob3_main.fits`, `xpob3_full.fits`, `xpob3_templates.h5` (empirical + IACOB templates with labels, readable by `xpob.templates.template_at`), `README.txt`, `columns.txt`, `MANIFEST.txt`; with `--global-cov`, `xpob3_global_cov.fits`; with `--glue-coeff`, `dust_glue_coefficients.csv` (glued dust-prior coefficients and c_m(E) knots, Paper I Table 5) | `runs/<release>/zenodo/` |
| 18 | `18_global_cov.py` | the global XP covariance (Paper I appendix): excess residual covariance of held-out members over the XP + template term, per colour band and pooled; diagnostic only, not used in the fit (CPU) | `runs/<release>/global_cov/global_cov.fits`, `results.npz` |

### Inputs and units

External inputs: the Gaia archive (step 1 and the metadata fetch of 7b and 7g; credentials from
`../.gaia_credentials` (user, password; chmod 600), `GAIA_CREDENTIALS` or `GAIA_USER` and `GAIA_PASSWORD`), a local
copy of the DR3 bulk files below `$XPOB_GAIA_MIRROR/gdr3` (the ESA CDN layout; steps 1c, 1d and 2b), the dust maps
of the `dustmaps` package (step 6), and MIST v1.2 tracks (`data/mist_data/MIST_eep_FEH0`, steps 7g, 8 and 9c). The
Gaia EDR3 passbands and the extinction curve are in `calibration/` (sources in `calibration/README.txt`). `data/`
and `grids/` are not in the repository.

Units: XP fluxes and templates are in 1e-18 W m⁻² nm⁻¹; templates are dereddened and scaled to 10 pc. Extinction
E is in the units of Zhang, Green & Rix (2023); the curve file is in magnitudes per unit E and models apply
flux × exp(−E A_λ ln10/2.5).

## Releases

A release is one entry of `RELEASES` in `xpob/io.py`: the paths of all data products, the parallax columns, the
dust-prior rules, the template-grid recipe and any fit options that differ from the `FitConfig` defaults.
Products of different releases never overwrite each other.

- `r31`: the r3.1 run (the reference of the acceptance checks).
- `r32`: the r3.2 run. r31's inputs, fit sample and template grid, with the glued extinction prior for
  Bayestar19 and DECaPS (step 6c `glue` rule, `calibration/glue_coeff_g1.json`), the tempered template pick
  (`pick_temper`, T ≤ 3), `flag_red_edge` in the selection, and the hot second pass with the IACOB grid.
- `r33`: the r3.3 run: the re-query (1b–1d, 7h), the blended prior (6d), the input merge (7i) and the
  rejection grid (9p–9r).
- `r34` (**Paper I**): r33's inputs and members with the D8 template covariance (9r `--tcov d8`), the D2 IACOB
  hot grid in D8 form, no E_fit limit in the hot gate, the P1 extra fits with their metadata (7j), and the
  fitter's fused screen and refinement (fitter ≥ 1.3.1).

## The Paper I catalogue (r34)

Grids and calibration: `pipeline/run_grid_reject.sh r34` (9p–9r with `--tcov d8`, then 9c),
`python pipeline/09h_hot_grid.py grid --release r34`, and `pipeline/07j_extra_fits.py select|meta --release r34`
for the P1 stars. Fit, hot pass, selection and the binary calibration (stages C–E): `pipeline/run_catalogue.sh r34`
(the research run drove the same steps from xp-ob `analysis/runs/r34/run_r34.sh`). The catalogue, as run for r34d:

```bash
python pipeline/16_postfit.py --release r33 --metadata data/xp_metadata/xp_metadata_r34.h5 \
    --fit runs/r34/xpob_r34.fits --select runs/r34/select_r34.fits --first-select runs/r34/select_r34_p1.fits \
    --rv-table runs/r34/rv_column.fits --extra-ids calibration/p1/ids_p1_extra_r34.npy \
    --ms-grid grids/main_sequence_stars/attr_fix/ms_af_rej3d8_cal.h5 \
    --keep-sfd --e-pocket 2 --e-pocket-3d --e-pocket-3d-dmax 5 --e-pocket-3d-nobase --sys-hot 0.06 \
    --label-all-blue -0.36 --hot-unval-e 3 --hot-unval-mg0 -2 --o-veto-zams --o-veto-mg0 -3.5 \
    --hot-recolour grids/main_sequence_stars/hot_iacob/ms_af_rej3d8_iacobV3sg_v2_D2p0_cal.h5 \
    --o-keep 2.5 5.5 -4.25 --o-demote --o-sfd 2 3 --hot-misfit 2 3 --base-misfit 2.5 3 --cool-drop 1e4 \
    --base-misfit-drop --out runs/r34/xpob3_main.fits --full-out runs/r34/xpob3_full.fits
python pipeline/18_global_cov.py --release r34 --holdout runs/r34/holdout_s0 --out runs/r34/global_cov --n 150000 --seed 1
python pipeline/17_zenodo_package.py --release r33 --version r3.4 --run r34d --catalogue runs/r34/xpob3_main.fits \
    --full runs/r34/xpob3_full.fits --select runs/r34/select_r34.fits \
    --ms-grid grids/main_sequence_stars/attr_fix/ms_af_rej3d8_cal.h5 \
    --hot-grid grids/main_sequence_stars/hot_iacob/ms_af_rej3d8_iacobV3sg_v2_D2p0_cal.h5 \
    --global-cov runs/r34/global_cov/global_cov.fits --glue-coeff calibration/glue_coeff_g2.json --check-emap \
    --doi 10.5281/zenodo.25023736 --code-tag v1.0-paper1 --code-commit 0222872dba1c3276541dc7899c45f4606309244e \
    --code-doi 10.5281/zenodo.25164040 --out runs/r34/zenodo
```

`--release r33` with the r34 metadata, MS grid and hot grid given explicitly is how the r34d catalogue was made
(the header card RELEASE says r33; VERSION says r3.4). The result: `xpob3_main.fits` 1,035,489 rows × 39 columns,
`xpob3_full.fits` 6,791,798 fitted stars. The rules and columns are in [docs/catalogue.md](docs/catalogue.md).

## Layout

```
pipeline/     numbered steps (tables above) and the two run scripts
xpob/         the fitter and selection package (python -m xpob.<module>)
calibration/  calibration files and reference temperatures of the parameter steps (15a, 15, 16; MIST tracks and BC_G)
tests/        unit tests and the acceptance checks
docs/         figures of this README (from the Paper I draft)
data/, grids/, runs/   inputs, template grids and run outputs (not tracked)
```

Python environment: numpy, scipy, astropy, h5py, torch (CUDA), pandas, polars, gaiaxpy, dustmaps, healpy, tqdm.
The fits need a GPU and `nvcc` (the pair screen compiles a small CUDA kernel on first use).

## The fit

```bash
python -m xpob.fit --release r31 --source-ids data/candidates/fit_sample_r31.npy --out runs/r31/fit.fits
python -m xpob.diagnostics runs/r31/fit.fits
```

`--limit N` fits the first N selected stars, `--every K` every K-th. Every `FitConfig`
field is also an option (`python -m xpob.fit -h`).

Model, per star and per model (details in `xpob/fit.py`, `screen.py`, `refine.py`):

- **Distance.** The spectrum is scaled to 10 pc with the observed parallax. The
  remaining factor k = (ϖ_obs r)² is fitted as u = ln k with a Gaussian prior from the
  parallax–distance posterior. Both stars of a pair share it.
- **Amplitudes.** Prior α ~ N(1, 0.03²), the grid-spacing freedom of the templates.
- **Extinction.** A fitted correction dE ~ N(0, σ_E²) about the map prior, with the
  exact exp(−A_λ dE) model.
- **Covariance.** The XP covariance plus, per candidate, the template's own fractional
  covariance: the intrinsic shape scatter scaled by κ, plus the uncertainty of its mean
  at full weight (r3.4, D8: κ_t S_t + M_t; up to r3.3 both terms were scaled by κ).
  No term depends on the data.
- **Search.** All templates, and all pairs including twins, are screened in closed form
  in float32 (the pair screen in a fused CUDA kernel). The best candidates are refined
  in float64 by Gauss–Newton. Each model searches extinction in two stages from its own
  candidates only: screens at several fractions of the map E, then one fit at that
  model's best E with its best first-stage candidates as seeds. Neither model seeds or
  constrains the other.
- **Template choice.** The best candidate minimises χ² + prior. With `pick_temper` (r32) the χ² is
  divided by T = min χ²/dof of the model's refined candidates, clipped to [1, 3], so a 2–3σ parallax pull
  is not outweighed by template-to-template χ² differences of a poorly fitted star; the marginal labels use
  the same tempering. The candidates and the evidence are unchanged. Column `<model>_T`.
- **Evidence.** `<model>_lnZ_model` is ln p(data | model), marginalised over templates
  with a uniform prior: the refined candidates (the screen's best and the first-stage
  seeds) exactly, every other template or pair from the screen, each counted once. `<model>_lnZ` is the best candidate alone.

Main columns: `ms_idx`, `ms_bp_rp`, `ms_mg` (best template and its labels), `ms_a`,
`ms_dE`, `ms_lnk`, `ms_chi2`, `ms_lnZ_model`; evidence-weighted labels `ms_bp_rp_marg`,
`ms_mg_marg`, `ms_dE_marg`, `ms_mass_marg`, `ms_teff_marg`, `ms_frac_age_marg` with
`_sd`; `msms_idx1`, `msms_idx2`, `msms_a1`, `msms_a2`, `msms_dE`, `msms_secfrac` (light
fraction of the fainter star), `msms_chi2`, `msms_lnZ_model`.

## Selection

```bash
python -m xpob.select runs/r31/fit.fits --out runs/r31/select.fits \
    --gof-ref runs/r31/holdout_s0/gof_ref.npz --thresholds runs/r31/holdout_s0/thresholds.json
```

`P_ms`, `P_msms` and `best_model` come from the evidences. `detected_msms` is the
calibrated binary detection: MS+MS preferred, log10 Z_MSMS/Z_MS above the step-13
threshold of the star's colour bin, an acceptable empirical goodness of fit and a
secondary light fraction of at least 0.1. `flag_red_edge` (r32) marks stars whose fitted (BP−RP)₀ is at or
beyond the fit sample's colour limit of 0.5. The thresholds hold the false-positive rate
on held-out single-star members below 1% per colour bin; that null still contains
real unresolved binaries, so the rate is an upper bound. `E_fit`, `bp_rp0_fit` and
`mg0_fit` use the fitted extinction and SED-weighted band extinctions; `ob_colour_fit`
is the older OB flag, (BP−RP)₀,fit < −0.09; the Paper I cut at +0.007 comes with step 16. The module docstring lists every column.

## Tests

```bash
python tests/test_smoke.py              # imports, --help of every script, registry (CPU)
python tests/test_math.py               # closed forms and refinement against brute force (CPU)
python tests/test_kernels.py            # CUDA kernels against their PyTorch references (GPU)
python tests/check_kernels_build.py     # the CUDA kernels compile for sm_61 / sm_80 / sm_90 (NVRTC, no GPU)
python tests/test_ms_grid.py            # grid merging, covariances, kappa calibration (CPU)
python tests/test_postfit.py            # steps 16 and 17 on a synthetic table: cuts, flags, Teff join, ages (CPU)
python tests/test_extinction_units.py   # extinction-curve units
python tests/test_templates.py         # template_at on a synthetic grid (CPU)
python tests/test_release_files.py ZENODO_DIR      # the deposited templates (template_at, no torch) and global covariance
python tests/check_emap_dustmaps.py ZENODO_DIR     # the README E_map recipe with dustmaps (maps on disk, ~15 GB RAM)
python tests/fit_regression.py --check tests/reference/fit_regression_cpu.npz   # end-to-end fit of synthetic stars vs the CPU reference
python tests/bench_fit.py               # stars/s and per-stage times, production-size synthetic grid (GPU)
python tests/acceptance.py -h           # reproduce the products of a reference run
python tests/test_archive_fetch.py --release r31   # Gaia archive path of steps 1, 7b, 7g (network)
```

`tests/acceptance.py` refits a sample of stars of a reference fit table, reruns the
selection on it and reruns the threshold and GOF-reference steps on a reference
held-out run, and compares every shared column and number (exact equality by default; speed changes that
are not bit-for-bit are checked with `--rtol`, `--atol` and `--max-frac`). `python -m xpob.fit ... --profile`
prints the time per fitter stage on real stars (`xpob/profiling.py`). The CUDA kernels, the opt-in fused
pair screen and refinement (`--fused-screen 1`, `--fused-refine 1`) and the notes for A100 / H100 GPUs are in
[docs/gpu_kernels.md](docs/gpu_kernels.md).
