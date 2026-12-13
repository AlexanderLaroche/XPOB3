# How to rerun XPOB3 (Paper I, catalogue version r3.4)

This note explains how to rerun the Paper I catalogue from this repository, either from the Gaia query or from an
intermediate entry point. The Zenodo record (doi:10.5281/zenodo.25023736) holds the catalogue tables, the templates,
the global XP covariance and the dust-map glue coefficients. Its README.txt describes every file. This code, at tag
v1.0-paper1, is archived as doi:10.5281/zenodo.25164040. Fit tables, selection tables, held-out runs, injections,
thresholds, the dust prior and the member spectra are not deposited. They can be rebuilt with the stages below.

## 1. Prerequisites

- **Python:** `pip install .[pipeline]` (numpy, scipy, astropy, h5py, torch with CUDA, pandas, polars, gaiaxpy,
  dustmaps, healpy, tqdm). Bit-for-bit results need the same numpy/torch/CUDA versions as the reference run.
- **GPU and `nvcc`** for the fits and steps 9b, 11 and 12 (the pair screen compiles a CUDA kernel on first use).
  Reference: one NVIDIA TITAN Xp. Steps 9p–9r run on the CPU.
- **Gaia archive account** for step 1 and the metadata fetch of 7b/7g (anonymous results stop at 3M rows).
  Credentials: `GAIA_CREDENTIALS` (a file with user and password; chmod 600), or `GAIA_USER` and `GAIA_PASSWORD`.
- **Gaia DR3 bulk files** for step 2/2b (XP coefficients) and, on the local route, steps 1c and 1d. Use the ESA CDN
  files (`cdn.gea.esac.esa.int/Gaia/gdr3/`), downloaded below `$XPOB_GAIA_MIRROR/gdr3/` in the same layout
  (default `data/gaia_mirror`; `xpob.io.gaia_mirror`). Sizes: XP continuous 3.3 TB, gaia_source 702 GB,
  astrophysical_parameters 239 GB.
- **Dust maps** via `dustmaps`: `fetch()` for sfd, bayestar (2019), decaps, and edenhofer2023 with samples. Never
  load the Edenhofer23 samples whole (~60 GB): step 6d streams them.
- **MIST v1.2** EEP tracks, [Fe/H] = 0, in `data/mist_data/MIST_eep_FEH0`; the Gaia EDR3 passbands are in the repository (`calibration/gaia_passbands`);
  the extinction curve is in the repository (`calibration/extinction_curve_r2.txt`).
- **Disk:** the XP spectra alone take 221 GB as stored.

## 2. Entry points

| entry point | what you need | what you run | GPU time |
|---|---|---|---|
| **1. From the Gaia query** | all of §1 | stages A → E (§3) | ≈ 36 h of fits, plus steps 9b/11/12 |
| **2. From the deposited templates** | the Zenodo record | your own stars fitted with the published grid, or `template_at` (§4) | your stars only |
| **3. From your own fit tables** | fit tables from entry point 1 and the stage-A products | `xpob.hotpass merge`, `xpob.select`, step 16 (§5) | none (CPU) |

## 3. Stage by stage (releases r33 and r34)

Every script takes `--release`, refuses to overwrite without `--overwrite`, and can be resumed. Run from the
repository root. The Paper I commands of steps 16–18 are in the README ("The Paper I catalogue (r34)").

**A. Sample and inputs.** r33 = r31's step-1 stars plus a re-query with no parallax floor, out to 20 kpc.

*A1. The base sample (r31).*

```bash
python pipeline/01_query_gaia.py --release r31 --build-emax        # once: the E_max map
python pipeline/01_query_gaia.py --release r31 --jobs 4            # Gaia archive (login), ~94M rows
python pipeline/05_edsd_distance.py --release r31 --workers 24
python pipeline/06_query_extinction.py --release r31               # dust maps
python pipeline/06c_extinction_prior.py --release r31
python pipeline/07_band_extinction.py --release r31
python pipeline/07b_candidates.py --release r31                    # cuts + metadata (archive)
python pipeline/07c_fit_sample.py --release r31
python pipeline/07g_member_targets.py --release r31 --members MASK.h5   # after a step-8 mask
python pipeline/07d_xp_targets.py --release r31
python pipeline/02b_extract_sample.py --release r31 --workers 8    # XP coefficients from the CDN files
python pipeline/04_merge_xp.py --release r31                       # (04b_merge_addon.py for add-ons)
```

*A2. The re-query (r33ext).* Use the archive route 1b, or the local route 1c on the CDN files (used for r3.3).

```bash
python pipeline/01b_query_gaia_ext.py --release r33ext --jobs 8    # archive route
#   or: python pipeline/01c_scan_gaia_local.py --release r33ext --workers 12 && ... --assemble   (local route)
python pipeline/01d_ap_prefilter.py --release r33ext --workers 12  # Gaia AP pre-filter (local route only)
python pipeline/01d_ap_prefilter.py --release r33ext --assemble
python pipeline/07h_requery_select.py --release r33ext subset
python pipeline/05_edsd_distance.py --release r33ext
python pipeline/07h_requery_select.py --release r33ext far
python pipeline/06_query_extinction.py --release r33ext            # and --release r33extfar
python pipeline/06c_extinction_prior.py --release r33ext           # and r33extfar
python pipeline/07_band_extinction.py --release r33ext             # and r33extfar
python pipeline/07h_requery_select.py --release r33ext select      # XP targets (5,782,849) + metadata
python pipeline/02b_extract_sample.py --release r33ext
python pipeline/04_merge_xp.py --release r33ext
```

*A3. The blended prior g2b and the r33 merge.*

```bash
python pipeline/06d_blend_prior.py query --release r33              # map values in the 1.0-1.4 kpc band
python pipeline/06d_blend_prior.py fitc  --release r31              # only to re-derive calibration/glue_coeff_g2.json
python pipeline/06d_blend_prior.py build --release ... --coeff calibration/glue_coeff_g2.json --out ...
#   two builds: the r31 rows (--release r32, whose scale rule is 'glue') and the re-query rows (--release r33extb);
#   the build calls are inferred from the products; the rebuilt tables equal the ones used for Paper I
python pipeline/07i_merge_inputs.py --release r33 fit_sample        # 8,548,658
python pipeline/07i_merge_inputs.py --release r33 query
python pipeline/07i_merge_inputs.py --release r33 distances
python pipeline/07i_merge_inputs.py --release r33 metadata
python pipeline/07i_merge_inputs.py --release r33 ext
python pipeline/07i_merge_inputs.py --release r33 xp               # a virtual HDF5 with absolute source paths (local)
python pipeline/07_band_extinction.py --release r33                # A_X on g2b
```

*A4. r34: the extra fits of the looser preselection (Paper I Sec. 2.5) and their metadata.* r34 reads r33's
tables (query, distances, A_X, prior g2b, fit sample, spectra).

```bash
python pipeline/07j_extra_fits.py select --release r34   # copies the frozen list: 403,043 ids
#   --check also evaluates the rule (2,049,607 stars; with a spectrum: the same 403,043); --from-rule derives it
python pipeline/07j_extra_fits.py meta   --release r34   # xp_metadata_r34 = r33's + 122,280 add-on rows (virtual)
```

The id list is a **frozen input**: `calibration/p1/ids_p1_extra_r34.npy` (403,043 sorted int64 source_ids,
md5 bad271f18a91b600ac1d4af50db72296; registry key `extra_fits_frozen`). The rule (colour at E + 2σ_E < 0.5,
M_G,0(r_hi) < 0, parallax S/N > 2, not in the Magellanic Clouds, not already in the fit sample) was applied to r33's
tables, keeping the stars with an XP spectrum on disk. Those spectra are leftovers of earlier, wider selections, so a
fresh query cannot re-derive the list. A rerun from the query therefore takes the frozen ids, extracts their spectra
(step 2b) and fetches the metadata of the 122,280 without metadata rows (7b's archive fetch). Dropping the spectrum
condition instead (2,049,607 stars) would change the sample.

**B. Template grid.** r3.3's members are r3.1's, so the step-8 chain runs once for r31. r3.3 and r3.4 then rebuild
the grid by member rejection.

```bash
bash pipeline/run_grid.sh r31 grids/main_sequence_stars/r3p1/ms_r3p1   # steps 8, 8b, 8c, 9, 9b, 9c
bash pipeline/run_grid_reject.sh r33                                    # 9p, 9q, 9r (all and half A), 9c
#   9p ~1 pass over the XP file; 9q ~20 min; 9r ~50 min + 25 min for half A; ~2 h CPU in all
bash pipeline/run_grid_reject.sh r34                                    # 9r --tcov d8 on r33's member cache
python pipeline/09h_hot_grid.py stars --release r33       # IACOB star table (calibration/iacob)
python pipeline/09h_hot_grid.py templates --release r33   # 124 IACOB templates
python pipeline/09h_hot_grid.py grid --release r34        # r34 hot grid: rej3d8 + IACOB rows (D8 form + D2)
```

`MEMBER_DIR=DIR` makes `run_grid_reject.sh` reuse a member cache built once (`DIR/members.h5`,
`DIR/chi2_ref.npz`) and skip 9p/9q.

**C. Binary calibration, D. Fit and E. Selection:** `run_catalogue.sh` runs them in order.

```bash
NCHUNK=24 GPU_LOCK=/path/gpu.lock bash pipeline/run_catalogue.sh r34
#   C: 11 (null, half-A grid of 9r) -> 14 (GOF reference) -> 12 (injections) -> 13 (thresholds)
#   D: xpob.fit on the fit sample in NCHUNK chunks -> xpob.stack; hot pass: xpob.hotpass gate / fit / merge
#   E: xpob.select (the 10% candidate tier)
```

Then steps 15b, 16, 18 and 17 run with the options in the README ("The Paper I catalogue (r34)"). Step 16
reproduces the Paper I catalogue (run r34d) row for row and column for column.

The Paper I run differs from `run_catalogue.sh`'s defaults in these ways:
- it fitted the 6,388,755 stars of r3.3's margin list plus the 403,043 extra ids (6,791,798, the full table), not
  the release's whole `fit_sample` (8,548,658);
- it fitted with `--ss-grid z0p006` (the stripped-star grid loaded, not fitted);
- its binary thresholds are binned on the fitted colour.

Measured run times (one NVIDIA TITAN Xp):

| job | stars | time | rate |
|---|---|---|---|
| r3.4 single-star pass (hot pass included) | 6,791,798 | ≈ 7 GPU h | 272–284 stars/s |
| r3.4 MS + MS+MS (Paper I, 20 chunks) | 6,791,798 | 19.0 GPU h | 100 stars/s |
| r3.4 hot pass (D2 hot grid) | 215,082 | 0.6 GPU h | |
| 9p / 9q / 9r (CPU) | 1.6M members | 1 pass / 20 min / 50 + 25 min | |
| 06d Edenhofer edge table | | ~2 min, ~12 GB RAM | |

## 4. Entry point 2: from the deposited templates

With only the Zenodo files, you can fit your own stars with the published grid. Pass the deposited file as the MS
grid: `python -m xpob.fit --release r34 --ms-grid PATH/xpob3_templates.h5 ...`, using the empirical rows
(`iacob == 0`). Or use `xpob.templates.template_at(c0, mg0, grid="xpob3_templates.h5")` for single CMD points
(`pip install .` is enough for that). The fit inputs (metadata, distances, dust prior, spectra) come from stage A.
`tests/test_release_files.py ZENODO_DIR` checks the deposited templates against the fit's grid.

## 5. Entry point 3: from your own fit tables

```bash
python -m xpob.hotpass merge runs/r34/fit_p1.fits runs/r34/fit_hot.fits --out runs/r34/fit_merged.fits
python -m xpob.select runs/r34/fit_p1.fits --out runs/r34/select_p1.fits \
    --gof-ref runs/r34/holdout_s0/gof_ref.npz --thresholds runs/r34/holdout_s0/thresholds.json
python -m xpob.select runs/r34/fit_hot.fits --out runs/r34/select_hot.fits --gof-ref ... --thresholds ...
python -m xpob.hotpass merge runs/r34/select_p1.fits runs/r34/select_hot.fits --hot-fit runs/r34/fit_hot.fits \
    --out runs/r34/select.fits
python pipeline/16_postfit.py ...      # with the full option list of the README ("The Paper I catalogue (r34)")
```

The selection reads `xp_metadata`, `A_X` and `distances` for the fit stars (stage-A products, not deposited).

## 6. Gaia archive or local files

| step | archive route | local route (CDN files below `$XPOB_GAIA_MIRROR`) |
|---|---|---|
| 1 (r31 query) | yes (ADQL, login) | — |
| 1b / 1c (re-query) | 1b (ADQL; not run at full scale) | 1c (used for r3.3) |
| 1d (AP pre-filter) | — | 1d |
| 2 / 2b (XP coefficients) | — | 2 / 2b |
| 7b, 7g (metadata) | yes (tested by `tests/test_archive_fetch.py`) | — |

Steps 1d and 2/2b need the CDN files (about 4.2 TB for the three tables).

## 7. Acceptance tests

`tests/acceptance.py` reruns a stage and compares it with reference products column by column (exact by default;
`--rtol`, `--atol`, `--max-frac`, `--ignore`):
- `fit --ref-fit FIT.fits [--n N | --ids IDS.npy] [--ms-grid GRID]` (GPU);
- `select --ref-fit --ref-select --gof-ref --thresholds`;
- `holdout --release --null --inject --ref-thresholds --ref-gof` (steps 13 and 14).

On another GPU or torch/CUDA version, the float32 screen can pick a different template for a few stars, so
compare with a tolerance (`--max-frac`).
