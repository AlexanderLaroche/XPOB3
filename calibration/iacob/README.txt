IACOB inputs of step 9h (the hot grid's IACOB templates). Copied 2026-12-03 from xp-ob analysis/catalog/external/iacob/.

iacob_merged_h25.fits  1,010 IACOB stars with a spectroscopic Teff: Holgado+25 > Holgado+20 > de Burgos+24 >
                       Simon-Diaz+17 (one row per star), with the Holgado+25 A_V, distance, log g, log L and SB status
                       where given. Gaia DR3 ids: SIMBAD's DR3 identifier (gaia_src = simbad_dr3), else SIMBAD's DR2 id
                       via gaiadr3.dr2_neighbourhood, else the brightest G < 13 DR3 source within 2 arcsec. Built by
                       xp-ob analysis/catalog/fetch_iacob.py (VizieR, no login), xmatch_iacob.py and merge_h25
                       (2026-10-12/15). calibration/teff_ref_iacob.fits is a column subset of this table.
deburgos23.fits        de Burgos+23, J/A+A/674/A212/tableh1 (733 rows): SB2/SB3 flags (column SB2+).
holgado18.fits         Holgado+18, J/A+A/613/A65/tabled2 (131 rows): SB2 notes (Notes, OWNNote).
stars_r3.txt           the 847 stars of the star table: the IACOB stars of the r2 fit sample (fit_sample_r2_a540), as
                       drawn into the r3 test batch (stratum iacob).

Citations (cite these when using the IACOB templates or calibration/teff_ref_iacob.fits):
  Simon-Diaz, S., et al. 2017, A&A 597, A22 (IACOB III)           VizieR J/A+A/597/A22
  Holgado, G., et al. 2018, A&A 613, A65 (IACOB V)                VizieR J/A+A/613/A65   (holgado18.fits)
  Holgado, G., et al. 2020, A&A 638, A157 (IACOB VI)              VizieR J/A+A/638/A157
  de Burgos, A., et al. 2023, A&A 674, A212 (IACOB IX)            VizieR J/A+A/674/A212  (deburgos23.fits)
  de Burgos, A., et al. 2024, A&A 687, A228                       VizieR J/A+A/687/A228
  Holgado, G., et al. 2025, A&A 703, A175                         VizieR J/A+A/703/A175
The tables were fetched from VizieR (CDS, Strasbourg); iacob_merged_h25.fits combines the Teff tables of
Holgado+25, Holgado+20, de Burgos+24 and Simon-Diaz+17. Gaia DR3 identifiers via SIMBAD (Wenger et al. 2000,
A&AS 143, 9) and the Gaia archive (Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1).
