Calibration inputs of the XPOB3 pipeline (Paper I). Small tables that the pipeline reads but does not build.
Tables taken or derived from published work: cite the sources below when you use them.

extinction_curve_r2.txt    extinction curve A(lambda) per unit E (mag), 392 nm to 4.6 micron: the mean curve of Zhang, Green
                           & Rix (2023, MNRAS 524, 1855) with a small shape correction, A(551 nm) held fixed. The fitter
                           converts it to ln units (xpob.io.load_extinction_curve).
g23_ab.txt                 a and b of A(lambda)/A(V) = a + b (1/R_V - 1/3.1) of Gordon et al. (2023, ApJ 950, 86),
                           tabulated with the dust_extinction package (BSD-3). Same as xpob/rv_data/g23_ab.txt.
mist_bc_gaia.npz           MIST v1 bolometric corrections for Gaia EDR3 G, BP, RP ([Fe/H] = 0, A_V = 0).
mist_ext_eep480.npz        MIST v1.2 tracks ([Fe/H] = 0, v/vcrit = 0.4, >= 1 Msun, EEP 202-480) for mass and age.
                           MIST: Dotter (2016, ApJS 222, 8), Choi et al. (2016, ApJ 823, 102).
teff_ref_q25.fits          Gaia DR3 id and SED log Teff of Quintana et al. (2025), from VizieR.
teff_ref_iacob.fits        IACOB spectroscopic Teff (column subset of iacob/iacob_merged_h25.fits).
iacob/                     IACOB tables and their citations: see iacob/README.txt.
colour_teff_relation_v1.json, teff_colour_relation.json
                           our colour-Teff relations (Paper I Sec. 3.3), calibrated on LAMOST (Xiang et al. 2022),
                           Rix et al. (2026), IACOB and Quintana et al. (2025) temperatures.
glue_coeff_g1.json, glue_coeff_g2.json
                           our dust-map glue coefficients (Paper I App. A; g2 = Paper I Table "glue coefficients").
gaia_passbands/            Gaia EDR3 passbands G, BP, RP: passband.dat and ReadMe of VizieR J/A+A/649/A3 (Riello et al.
                           2021, A&A 649, A3). (c) ESA/Gaia/DPAC, under ESA's Gaia data licence (CC BY-NC 3.0 IGO,
                           https://www.cosmos.esa.int/web/gaia-users/license); acknowledge Gaia/DPAC when you use them.
p1/ids_p1_extra_r34.npy    the frozen Gaia DR3 source_ids of the extra fits (docs/rerun.md, stage A4).

VizieR tables: VizieR catalogue access tool, CDS, Strasbourg (Ochsenbein et al. 2000, A&AS 143, 23). Gaia DR3 ids
and Gaia-derived values: ESA/Gaia/DPAC (Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1).
