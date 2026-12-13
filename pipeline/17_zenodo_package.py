"""
Step 17: the Zenodo deposit (one record: catalogue tables, template grid, coefficients, README and, with
--code-archive, a snapshot of this code; docs/rerun.md).

    python pipeline/17_zenodo_package.py --release r33 --catalogue runs/r33/xpob3_main.fits \
        --full runs/r33/xpob3_full.fits --select runs/r33/select.fits --out runs/r33/zenodo

Inputs: the step-16 main table (--catalogue, release column names) and, if given, its full table (--full, step 16
--full-out); the selection table the catalogue was made from (--select: every catalogue star must be in it; its
header gives the GOF reference and thresholds named in the README); the release's calibrated MS grid (ms_grid_cal)
and hot grid (hot_grid) with their .template_mass.npz label files (step 9c and the hot-grid builder), or --ms-grid
/ --hot-grid.
--version names the catalogue (e.g. r3.4) and --run the run tag (e.g. r34d) in the README; --release only picks the
pipeline settings (header RELEASE). --readme-only rewrites README.txt, columns.txt and MANIFEST.txt of an existing
package in --out without touching its data files (the README then cites the commit in their CODEGIT header).
Method: the tables are copied with their column units and descriptions (no value is recomputed); the full table
must hold every main-table row as an in_main row with identical values (checked). The template file is the hot grid: its first rows must equal the MS grid of the fit exactly (checked; the
empirical templates), the rest are the IACOB O/B templates of the hot pass (label file iacob = 1).
Outputs in --out (refuses existing files without --overwrite):
  xpob3_main.fits       the main OB table (step 16 --out), header CATALOG, VERSION, code commit
  xpob3_full.fits       the same columns for every fitted star, plus OB and in_main (only with --full)
  xpob3_templates.h5    one astropy HDF5 table (path __astropy_table__; readable by xpob.templates.template_at(
                        grid=...)): per template bp_rp, mg (labels (BP-RP)_0, M_G,0), bp_rp_bin, mg_bin, bp_rp_width,
                        mg_width (CMD cell centre and widths), count (members), mean_flux (60 pixels, 392-982 nm,
                        1e-18 W m^-2 nm^-1 at 10 pc, dereddened), scatter_frac and mean_cov_frac (60 x 60 fractional
                        covariances: member scatter, uncertainty of the mean; kappa / kappa_0 applied per colour
                        band), kappa, iacob, iacob_sg, mass, frac_age, mist_inside, teff, logl, logg (label file)
  README.txt            columns with units and descriptions, flag bits, covariance convention, template use, cuts and
                        options of the catalogue, code version (git commit), external data; placeholders where the
                        deposit metadata are not decided yet (paper reference); --doi (default the placeholder
                        XPOB_DOI) names the record; licence CC BY 4.0 (data; Gaia DR3 columns under ESA's licence), MIT (code)
  columns.txt           one line per column (name, unit, description): main table, then the full table's extra
                        columns, then the flag bits
  MANIFEST.txt          file sizes and md5 sums
  dust_glue_coefficients.csv  (only with --glue-coeff, e.g. calibration/glue_coeff_g2.json, the coefficient file of
                        step 6d's prior) the glued-prior coefficients of Bayestar19 and DECaPS (the glue table of Paper I) and
                        the c_m(E) knots; also written with --readme-only. The README then also has a "Reproducing
                        E_map" section; --check-emap checks its recipe against the full table's E_map column
"""

import argparse
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KAPPA0 = 0.02
LABEL_COLS = {"iacob": ("bool", "IACOB O/B template (hot pass only); 0: empirical template of the fit grid"),
              "iacob_sg": ("bool", "IACOB supergiant (luminosity class I-II) template"),
              "mass": ("Msun", "MIST initial mass at the label (step 9c); IACOB rows: the nearest empirical "
                               "template's value (placeholder)"),
              "frac_age": ("", "fractional main-sequence age at the label, 0 ZAMS to 1 TAMS (step 9c); IACOB rows: "
                               "placeholder as mass"),
              "inside": ("bool", "label inside the MIST main-sequence band (outside: values at the band edge)"),
              "teff": ("K", "Teff label: MIST at the label (empirical), IACOB spectroscopic Teff (IACOB rows)"),
              "logl": ("[Lsun]", "log L: from M_G,0 and MIST BC_G (empirical), IACOB (IACOB rows)"),
              "logg": ("[cgs]", "log g: MIST mass, Teff and L (empirical), IACOB spectroscopic (IACOB rows)")}
GRID_COLS = {"bp_rp": ("mag", "label (BP-RP)_0: member mean"), "mg": ("mag", "label M_G,0: member mean"),
             "bp_rp_bin": ("mag", "CMD cell centre in (BP-RP)_0"), "mg_bin": ("mag", "CMD cell centre in M_G,0"),
             "bp_rp_width": ("mag", "CMD cell width in (BP-RP)_0"), "mg_width": ("mag", "CMD cell width in M_G,0"),
             "mean_flux": ("1e-18 W m-2 nm-1", "mean dereddened XP spectrum at 10 pc, 60 pixels 392-982 nm (10 nm)"),
             "count": ("", "number of member stars"),
             "scatter_frac": ("", "member-scatter term of the fractional covariance, calibration applied (TCOVFORM)"),
             "mean_cov_frac": ("", "uncertainty-of-the-mean term of the fractional covariance, calibration applied"),
             "kappa": ("", "calibrated covariance scale of the template's colour band")}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


GLUE_CSV = "dust_glue_coefficients.csv"
GLUE_CONV = {"Bayestar19": "0.986", "DECaPS": "1.195"}       # E_m / E_native (step 6: A_V = 2.74 E_B19, 3.32 E_DC)


def glue_csv(coeff_path, out):
    """Write the glued-prior coefficients (step 6d's g2 file) as CSV; same layout as Paper I's fig04 table output."""
    c = json.loads(Path(coeff_path).read_text())
    assert c.get("knots_d_kpc") == [1.25, 2.0, 4.5], f"{coeff_path}: distance knots {c.get('knots_d_kpc')}"
    assert all("cE" in c["maps"][m] for m in GLUE_CONV), f"{coeff_path}: no c_m(E) knots (a g1 file?)"
    rows = ["map,unit_conversion,s_1p25kpc,s_1p25kpc_err,s_2p0kpc,s_2p0kpc_err,s_4p5kpc,s_4p5kpc_err,E_c,E_c_err,n,"
            "beta_per_deg,beta_err,b_pivot_deg,b_max_deg,frac_width"]
    for m, conv in GLUE_CONV.items():
        X = c["maps"][m]
        rows.append(",".join(str(v) for v in (m, conv, X["s"][0], X["s_err"][0], X["s"][1], X["s_err"][1], X["s"][2],
                                              X["s_err"][2], X["Ec"], X["Ec_err"], X["n"], X.get("beta", 0.0),
                                              X.get("beta_err", 0.0), c["b_piv"], c["b_max"], X["frac"])))
    rows += ["", "map,cE_knot_E,cE"] + [f"{m},{e},{v}" for m in GLUE_CONV
                                        for e, v in zip(c["maps"][m]["cE_knots"], c["maps"][m]["cE"])]
    (out / GLUE_CSV).write_text("\n".join(rows) + "\n")
    return c


EMAP_BAND = (1000.0, 1244.0, 1400.0)       # D0, D_S, D1 [pc] of step 6d's blend


def emap_recipe(glue, sfd_ec, dmap, E_m, d_pc, b_deg):
    """E_map from the README recipe for rows outside the blend band (written from the README text, not 6c/6d)."""
    lg = lambda x: np.log10(np.asarray(x, float))
    dk = np.asarray(d_pc, float) / 1e3
    Em = np.clip(np.asarray(E_m, float), 0, None)
    E = np.full(len(Em), np.nan)
    E[dmap == "ZeroNearby"] = 0.0
    E[dmap == "Edenhofer23"] = Em[dmap == "Edenhofer23"]
    k = dmap == "SFD"
    Ec = np.interp(lg(dk[k]), lg(sfd_ec[0]), sfd_ec[1])
    E[k] = Ec * -np.expm1(-Em[k] / Ec)
    for m in GLUE_CONV:
        k, c = dmap == m, glue["maps"][m]
        s = np.interp(lg(dk[k]), lg(glue["knots_d_kpc"]), c["s"])
        lat = 1 + c.get("beta", 0.0) * (np.minimum(np.abs(b_deg[k]), glue["b_max"]) - glue["b_piv"])
        g1 = s * lat * Em[k] / (1 + (Em[k] / c["Ec"]) ** c["n"]) ** (1 / c["n"])
        cE = np.interp(lg(np.clip(g1, 1e-4, None)), lg(c["cE_knots"]), c["cE"])
        f = np.interp(lg(dk[k]), lg(glue["cE_fade_d_kpc"]), (1.0, 0.0))
        E[k] = g1 * (1 + (cE - 1) * f)
    return E


def emap_check(glue, sfd_ec, tf, n=20000, seed=1):
    """Check the README recipe against E_map on n random full-table rows outside the blend band."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    d = 1e3 * np.asarray(tf["dist"], float)
    dmap = np.char.strip(np.asarray(tf["dust_map"]).astype("U12"))
    ok = (np.isfinite(np.asarray(tf["E_m"], float)) & np.isfinite(np.asarray(tf["E_map"], float))
          & ((d < EMAP_BAND[0]) | (d >= EMAP_BAND[2]) | ((d < EMAP_BAND[1]) & (dmap != "Edenhofer23"))))
    ix = np.random.default_rng(seed).choice(np.flatnonzero(ok), min(n, ok.sum()), replace=False)
    b = SkyCoord(ra=np.asarray(tf["RA_ICRS"])[ix] * u.deg, dec=np.asarray(tf["DE_ICRS"])[ix] * u.deg).galactic.b.deg
    E = emap_recipe(glue, sfd_ec, dmap[ix], np.asarray(tf["E_m"])[ix], d[ix], b)
    ref = np.asarray(tf["E_map"], float)[ix]
    rel = np.abs(E - ref) / np.maximum(ref, 1e-3)
    assert np.all(np.isfinite(E)) and rel.max() < 1e-5, f"README E_map recipe: max relative difference {rel.max():.2e}"
    print(f"E_map recipe: {len(ix):,} rows outside the blend band, max relative difference {rel.max():.1e}", flush=True)
    return len(ix), float(rel.max())


def step16():
    import importlib.util
    spec = importlib.util.spec_from_file_location("postfit16", ROOT / "pipeline/16_postfit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def step16_descriptions():
    """Full column descriptions of step 16 (its FITS headers may hold them truncated)."""
    d = {name: desc for name, _, _, desc in step16().RELEASE_COLUMNS}
    d.update({"OB": "BPRP0 < +0.007 (Teff > 10 kK on the colour relation): 1 true, 0 false, -1 unclassified (no "
                    "usable fitted E)",
              "in_main": "In the main table (OB, plx_snr cut, fit quality, E pocket, SFD rule)"})
    return d


def table_doc(path):
    """[(name, unit, description, fits format)] and the header of a FITS table."""
    h = fits.getheader(path, 1)
    full = step16_descriptions()
    out = []
    for i in range(1, h["TFIELDS"] + 1):
        name, d = h[f"TTYPE{i}"], h.get(f"TCOMM{i}", "")
        if name in full and full[name].startswith(d):
            d = full[name]
        out.append((name, h.get(f"TUNIT{i}", ""), d, h[f"TFORM{i}"]))
    return out, h


def templates(ms_grid, hot_grid, out):
    """The deposit's template table: the hot grid, checked against the MS grid, plus the label columns."""
    from astropy.table import Table
    ms, hot = Table.read(ms_grid), Table.read(hot_grid)
    n0 = len(ms)
    for c in ms.colnames:
        assert np.array_equal(np.asarray(ms[c]), np.asarray(hot[c][:n0]), equal_nan=True), \
            f"hot grid row {c} differs from the MS grid: the empirical rows must be the fit grid"
    z = np.load(Path(hot_grid).with_suffix(".template_mass.npz"), allow_pickle=True)
    assert np.array_equal(z["bp_rp"], np.asarray(hot["bp_rp"])) and np.array_equal(z["mg"], np.asarray(hot["mg"])), \
        "label file is not row-matched to the hot grid"
    iac = np.asarray(z["iacob"]).astype(bool)
    assert not iac[:n0].any() and iac[n0:].all(), "IACOB rows must follow the empirical rows"
    t = Table()
    for c, (u, d) in GRID_COLS.items():
        t[c] = hot[c]
        t[c].unit, t[c].description = (u or None), d
    for c, (u, d) in LABEL_COLS.items():
        name = "mist_inside" if c == "inside" else c
        v = np.asarray(z[c])
        t[name] = v.astype(bool) if u == "bool" else v.astype(np.float64)
        t[name].unit, t[name].description = (None if u in ("", "bool") else u), d
    t.meta.update({"KAPPA0": KAPPA0, "NEMP": n0, "NIACOB": int(iac.sum()), "MSGRID": Path(ms_grid).name,
                   "HOTGRID": Path(hot_grid).name, "WAVE": "392-982 nm, 10 nm steps (60 XP pixels)",
                   "COVCONV": "cov = KAPPA0 diag(f) (scatter_frac + mean_cov_frac) diag(f), f = mean_flux",
                   "UNITS": "mean_flux in 1e-18 W m-2 nm-1, dereddened, at 10 pc"})
    for k in ("KAPBANDS", "KAPEDGES", "TCOVFORM", "IACOBREG", "HOTIACOB"):
        if k in hot.meta:
            t.meta[k] = plain(hot.meta[k])
    t.write(out, path="__astropy_table__", serialize_meta=True, compression="lzf", overwrite=True)
    return t


# Release wording for grid metadata that names internal build steps (the r3.4 grids); other values pass through.
PLAIN_META = {
    "kappa_t S_t + M_t (D8; IACOB rows: kappa_t of the D8 bands at their colour)":
        "kappa_t S_t + M_t (IACOB rows: kappa_t of the colour band at their colour)",
    "kappa_t S_t + M_t (D8)": "kappa_t S_t + M_t",
    "D2p0: IACOB rows + (0.02^2/0.02) x unit-diagonal pooled shape scatter of the set "
    "(analysis/josh_review/iacob_reg/write_grid.py); added unscaled to the D8 IACOB rows "
    "(analysis/physpar/hot_iacob/add_d2_on_d8.py)":
        "a 2% shape regulariser, (0.02^2/0.02) x the unit-diagonal pooled shape scatter of the IACOB set, "
        "added without kappa scaling",
}


def plain(v):
    return PLAIN_META.get(str(v), v)


def flag_bits(hdr):
    """(bit, text) for every FLAGn / FLGn header card, sorted by bit: step 16's full FLAG_BITS text where the card is
    its prefix (cards hold 60 characters), the card text otherwise; bit 65536 spelled out from HMISFE/HMISFCHI."""
    def bit(k):                                        # FLAGn, FLGnnnnn, FLGBITn (= 2**n; bits >= 100000)
        if k.startswith("FLGBIT"):
            return 2 ** int(k[6:]) if k[6:].isdigit() else None
        v = k[4:] if k.startswith("FLAG") else k[3:]
        return int(v) if v.isdigit() else None
    full = step16().FLAG_BITS
    out = []
    for k in sorted((k for k in hdr if k.startswith(("FLAG", "FLG")) and bit(k)), key=bit):
        b = bit(k)
        txt = full[b] if b in full and full[b].startswith(str(hdr[k])) else str(hdr[k])
        if b == 65536 and "HMISFE" in hdr:
            txt = (f"likely cool giant: hot pass with E_fit >= {hdr['HMISFE']} and hot-pass chi2/dof >= {hdr['HMISFCHI']} "
                   "(2MASS check); not in the main table, kept in the full table")
        if b == 131072 and "BMISFE" in hdr:
            txt = (f"possibly cool giant: base-grid fit (no hot pass) with E_fit >= {hdr['BMISFE']} and first-pass "
                   f"chi2/dof >= {hdr['BMISFCHI']} (2MASS check, ~2/3 late type); "
                   + ("not in the main table, kept in the full table" if hdr.get("BMISDROP") else "kept in the main table"))
        if b == 262144 and "COOLDROP" in hdr:
            txt = (f"flag_cool_refit: final Teff < {float(hdr['COOLDROP']):g} K after the hot-star refit (p_OB < 0.5); "
                   "not in the main table, kept in the full table")
        out.append((b, txt))
    return out


def columns_txt(main_doc, full_doc, hdr):
    """columns.txt: name, unit, description per column (main table, then the full table's extra columns), flag bits."""
    L = [f"{n:22s} {u or '':10s} {d}" for n, u, d, _ in main_doc]
    if full_doc is not None:
        have = {d[0] for d in main_doc}
        L += ["", "# xpob3_full.fits only"] + [f"{n:22s} {u or '':10s} {d}" for n, u, d, _ in full_doc if n not in have]
    L += ["", "# flag bits (column flags)"] + [f"{b:<22d} {'':10s} {t}" for b, t in flag_bits(hdr)]
    return "\n".join(L) + "\n"


# Columns of the release tables taken from Gaia DR3: copied as published, or with the parallax zero point / error
# inflation of Maiz Apellaniz (2022) applied. They stay under ESA's Gaia licence (README "Licence").
GAIA_COPIED = ("source_id", "RA_ICRS", "DE_ICRS", "Gmag")
GAIA_CORRECTED = ("plx", "e_plx")
GAIA_LICENCE = "https://www.cosmos.esa.int/web/gaia-users/license"


def licence_note(names, snapshot=True):
    """README licence paragraph: our quantities CC BY 4.0; the Gaia DR3 columns (of those in `names`) stay under
    ESA's Gaia licence; Gaia acknowledgement and citations."""
    cop = [c for c in GAIA_COPIED if c in names]
    cor = [c for c in GAIA_CORRECTED if c in names]
    gaia = ", ".join(cop) + (f" (copied from Gaia DR3) and {', '.join(cor)} (the Gaia DR3 parallax and its error, with "
                             "the zero-point correction and error inflation of Maiz Apellaniz 2022)" if cor else "")
    paras = [
        "Licence: data Creative Commons Attribution 4.0 International (CC BY 4.0), "
        "https://creativecommons.org/licenses/by/4.0/, for the quantities derived in this work; code MIT (LICENSE in "
        + ("the repository and the snapshot)." if snapshot else "the repository)."),
        f"Gaia DR3 content: the columns {gaia} are (c) ESA/Gaia/DPAC and remain under ESA's Gaia data licence "
        f"(CC BY-NC 3.0 IGO, {GAIA_LICENCE}).",
        "If you use these files, please also acknowledge Gaia: \"This work has made use of data from the European "
        "Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and "
        "Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has "
        "been provided by national institutions, in particular the institutions participating in the Gaia "
        "Multilateral Agreement.\" and cite Gaia Collaboration, Prusti et al. 2016 (A&A 595, A1) and Gaia "
        "Collaboration, Vallenari et al. 2023 (A&A 674, A1).",
    ]
    return [ln for k, t in enumerate(paras)
            for ln in textwrap.wrap(t, 116, initial_indent="" if k == 0 else "  ", subsequent_indent="  ",
                                    break_on_hyphens=False, break_long_words=False)]


def readme(a, main_doc, main_hdr, n_main, n_full, sel_hdr, tmpl, git, full_doc=None, gcov=None, glue=None):
    L = []
    w = L.append
    title = a.title or "XPOB3: hot (OB) stars from Gaia DR3 XP spectra (Paper I catalogue), Zenodo record"
    w(title)
    w("=" * len(title))
    w("")
    version = a.version or a.release
    w(f"Catalogue version {version}" + (f" (run {a.run})" if a.run else "") + "; built by pipeline/16_postfit.py"
      + (f" with the pipeline settings of release {a.release} (header RELEASE)" if version != a.release else "")
      + ", packaged by pipeline/17_zenodo_package.py")
    w(f"DOI: {a.doi}" + (f" (https://doi.org/{a.doi})" if a.doi != "XPOB_DOI" else "")
      + ": this record (catalogue tables, templates, covariances, coefficients"
      + (", code snapshot)." if a.code_archive else ")."))
    w(f"Code: {a.code_url}" + (f", tag {a.code_tag}" if a.code_tag else "")
      + (f"; snapshot in this record: {Path(a.code_archive).name} (commit {a._snap_commit})" if a.code_archive else
         f" (commit {a._snap_commit})" if a._snap_commit else "")
      + (f"; archived on Zenodo as doi:{a.code_doi} (https://doi.org/{a.code_doi})" if a.code_doi else "")
      + (f". The tables' header CODEGIT names this commit; its step 16 rebuilds them column for column"
         if a._snap_commit and a._snap_commit == git["commit"] else
         f". The tables were written by commit {git['commit']}{' (dirty working tree)' if git['dirty'] else ''}"
         " (header CODEGIT)") + ".")
    L += licence_note({d[0] for d in main_doc} | {d[0] for d in (full_doc or [])}, snapshot=bool(a.code_archive))
    w(f"Paper: {a.paper or '[Paper I reference]'}.")
    w("")
    w("Files")
    w("-----")
    w(f"  xpob3_main.fits      main OB table, {n_main:,} rows (one FITS binary table, keyed on Gaia DR3 source_id)")
    if n_full is not None:
        w(f"  xpob3_full.fits      every column for every fitted star, {n_full:,} rows (the main table's core columns,"
          " the extra columns listed below, OB and in_main)")
    if gcov is not None:
        w("  xpob3_global_cov.fits  global XP excess covariance of held-out members (diagnostic; not used in the fit)")
    if tmpl is not None:
        w(f"  xpob3_templates.h5   template grid, {len(tmpl):,} templates ({tmpl.meta['NEMP']:,} empirical + "
          f"{tmpl.meta['NIACOB']} IACOB O/B)")
    if glue is not None:
        w(f"  {GLUE_CSV}  coefficients of the glued extinction prior (Bayestar19, DECaPS) and the c_m(E) knots")
    if a.code_archive:
        w(f"  {Path(a.code_archive).name}  the XPOB3 code at {a.code_tag or 'the release'} (git archive; MIT): pipeline/, xpob/,"
          " tests/, calibration/, docs/")
    w("  README.txt           this file;  MANIFEST.txt  sizes and md5 sums")
    w("")
    w("Paper I -> files and code (by section name)")
    w("-------------------------------------------")
    rows = [("section Data products; appendix Catalog columns", "the catalog", "xpob3_main.fits (columns: columns.txt)")]
    if n_full is not None:
        rows.append(("section Data products; appendix Catalog columns", "all fitted stars", "xpob3_full.fits"))
    if tmpl is not None:
        rows += [("section Data-driven templates; appendix The covariance of the likelihood", "templates and covariances",
                  "xpob3_templates.h5"),
                 ("section Data-driven templates", "template at any CMD point",
                  "xpob.templates.template_at(c0, mg0, grid='xpob3_templates.h5')")]
    if gcov is not None:
        rows.append(("appendix The covariance of the likelihood", "global XP covariance", "xpob3_global_cov.fits"))
    if glue is not None:
        rows += [("section Extinction prior from 3D dust maps; appendix Dust map correction",
                  "glue coefficients, c_m(E) knots", GLUE_CSV),
                 ("sections Parallaxes and distances, Extinction prior from 3D dust maps",
                  "extinction prior E_map, e_E_map", "'Reproducing E_map' below")]
    rows.append(("whole paper", "code (pipeline, fitter)", (Path(a.code_archive).name + "; " if a.code_archive else "")
                 + a.code_url + (f"; doi:{a.code_doi}" if a.code_doi else "")))
    for a_, b_, c_ in rows:
        w(f"  {b_:33s} {c_}")
        w(f"  {'':33s} Paper I: {a_}")
    w("")
    w("Main table: selection")
    w("---------------------")
    w(f"  (BP-RP)_0,fit < {main_hdr.get('OBCUT')} (Teff > 10,000 K on the colour-Teff relation {main_hdr.get('TEFFREL')}),")
    w(f"  parallax S/N > {main_hdr.get('PLXSNR')}, usable fitted extinction, empirical goodness of fit p >= "
      f"{main_hdr.get('GOFMIN')}.")
    if str(main_hdr.get("SNRERR", "")).strip() == "selection_error":
        w("  The parallax S/N uses the corrected parallax error without the RUWE > 1.4 inflation, as the fit sample's cut.")
    elif str(main_hdr.get("SNRERR", "")).strip() == "parallax_error":
        w("  The parallax S/N uses the corrected parallax error including MA22's RUWE > 1.4 inflation.")
    if main_hdr.get("SFDKEPT"):
        w("  Stars with an SFD-only extinction prior are INCLUDED and flagged (sfd_only, flag bit 1).")
    else:
        w("  Stars with an SFD-only extinction prior are excluded (they are in the full table).")
    if float(main_hdr.get("EPOCKET", -1)) > 0:
        w(f"  Stars with E_fit >= {main_hdr['EPOCKET']} E_map at E_map > 0.2 are excluded (fitted E far above the map)"
          + (("; this applies to 3D-map priors only, SFD-only stars are exempt"
              + (f" at d < {main_hdr['EPK3DMAX']} kpc" if "EPK3DMAX" in main_hdr else "")
              + (", except those with flag bit 131072 (below)." if main_hdr.get("EPK3DNB") else ".")) if main_hdr.get("EPOCK3D") else "."))
    if "BMISFE" in main_hdr:
        w(f"  Base-grid stars with E_fit >= {main_hdr['BMISFE']} and chi2/dof >= {main_hdr['BMISFCHI']} "
          + ("are excluded; they are in the full table with flag bit 131072 (flag_highE_misfit)"
             if main_hdr.get("BMISDROP") else "are KEPT and flagged (flag bit 131072, flag_highE_misfit)")
          + ": about two thirds are cool giants by 2MASS."
          + (" SFD-only stars with this flag are not exempt from the E_map rule above." if main_hdr.get("EPK3DNB") else ""))
    if "HMISFE" in main_hdr:
        w(f"  Likely cool giants are excluded: hot-pass stars with E_fit >= {main_hdr['HMISFE']} and chi2/dof >= "
          f"{main_hdr['HMISFCHI']} in the hot-pass fit")
        w("  (2MASS colours: mostly G/K giants posing as reddened hot stars). They are in the full table with flag bit 65536.")
    if "COOLDROP" in main_hdr:
        w(f"  Stars whose final Teff is below {float(main_hdr['COOLDROP']):g} K (refitted stars, p_OB < 0.5) are excluded; "
          "they are in the full table with flag bit 262144 (flag_cool_refit).")
    w(f"  Teff join of the hot pass: {main_hdr.get('TEFFJOIN')}; mass/age Monte Carlo draws: {main_hdr.get('MASSMC')};")
    w(f"  R_V term in e_logL: {'yes (' + main_hdr['LOGLRV'] + ')' if main_hdr.get('LOGLRV') else 'no'}; "
      f"MS+MS candidate tier: {'yes' if main_hdr.get('MSMSCAND') else 'not available in this run'}.")
    opts = {k: main_hdr[k] for k in ("SYSHOT", "LABBLUE", "UNVALE", "UNVALMG", "UNVALT", "OVETOZ", "OVETOMG", "OVETOE", "OKEEPA1", "OKEEPA2", "OKEEPMG", "OSFDRAT", "OSFDDMIN", "HOTRECOL",
                                     "EXTRAIDS") if k in main_hdr and main_hdr[k] not in ("", None)}
    if opts:
        w("  Hot-pass and preselection options: " + ", ".join(f"{k}={v}" for k, v in opts.items()))
    w("")
    w("Columns of xpob3_main.fits (core columns; also in xpob3_full.fits)")
    w("------------------------------------------------------------------")
    w(f"  {'name':22s} {'unit':10s} description")
    for name, unit, desc, _ in main_doc:
        w(f"  {name:22s} {unit or '':10s} {desc}")
    if full_doc is not None:
        have = {d[0] for d in main_doc}
        w("")
        w("Additional columns of xpob3_full.fits")
        w("-------------------------------------")
        for name, unit, desc, _ in full_doc:
            if name not in have:
                w(f"  {name:22s} {unit or '':10s} {desc}")
    w("  Empty values are NaN (floats) or -1 (flag_binary, cand_binary: not computed for this run).")
    w("  Column names are provisional until the VizieR submission.")
    w("")
    w("Flag bits (column flags, int32; the main ones are also separate boolean columns)")
    w("-------------------------------------------------------------------------------")
    for b, txt in flag_bits(main_hdr):
        w(f"  {b:6d}  {txt}")
    w("")
    w("Derived parameters (all from the single-star fit, also for binary candidates)")
    w("------------------------------------------------------------------------------")
    w("  Teff: colour-Teff relation v1, log T = poly(BPRP0), valid -0.36..+0.40; hot-pass stars: IACOB template label,")
    w("  joined to the colour Teff in log T (weight 0 at a label <= 20 kK, 1 at >= 22 kK). Bluer than -0.36 without a")
    w("  usable hot-pass label (no hot pass, a label below 20 kK, or a vetoed O label, which takes the colour Teff):")
    w("  lower limit 17.8 kK (Teff_lowerlimit). P_O is empty for lower limits and vetoed O labels (flag_hot_unvalidated).")
    w(f"  e_Teff includes a scale systematic (0.04 dex colour; pure label {main_hdr.get('SYSHOT', 0.10)} dex).")
    w(f"  p_OB = P(Teff > 10 kK), P_O = P(Teff > 30 kK), one Gaussian in log T.")
    w("  logL = (4.74 - MG0 - BC_G)/2.5, MIST BC_G at log g = 4. Mass, logAge: MIST v1.2 [Fe/H] = 0 tracks, single")
    w("  star; below the ZAMS logAge is empty and Mass is the ZAMS mass at Teff. b_/B_ are Monte Carlo 16th/84th")
    w("  percentiles; b_logAge is empty when >= 16% of the draws fall below the ZAMS (B_logAge is then an upper")
    w("  limit); both are empty when >= 84% do. AV = 2.779 E_fit (mean extinction curve, R_V = 3.1).")
    w("")
    w("Binary columns")
    w("--------------")
    w(f"  Selection table: {Path(a.select).name}; GOF reference {Path(str(sel_hdr.get('GOFREF', ''))).name or '-'}; "
      f"thresholds {sel_hdr.get('THRESH', '-') or '-'}; models {sel_hdr.get('MODELS', '-')}.")
    w("  flag_binary: MS+MS detection passed by 1% of held-out single template members; cand_binary: 10% (BPRP0 >= -0.1).")
    w("  Held-out members include real binaries, so these rates are upper limits on the false-positive rate.")
    w("")
    if gcov is not None:
        w("Global XP covariance (xpob3_global_cov.fits; pipeline/18_global_cov.py)")
        w("------------------------------------------------------------------------")
        w("  The covariance of the fractional residuals u = f/t - 1 of held-out template members (dereddened, at 10 pc,")
        w("  scaled to the best template t of the other half of the grid) in excess of the model without the adopted")
        w("  floors (each star's XP covariance plus the template term), projected off the fitted amplitude and")
        w("  extinction directions (P = I - B (B^T B)^-1 B^T, B = [1, A_lambda]). Fractional flux^2 on the 60-pixel")
        w("  XP sampling (WAVE table, nm). Primary HDU: pooled over the colour bands, weighted by their effective")
        w("  number of stars; BANDk HDUs: per (BP-RP)_0 band (header C0LO, C0HI). DIAGNOSTIC ONLY: the fit does not")
        w("  use it. Paper I, appendix The covariance of the likelihood.")
        w(f"  Holdout {gcov.get('HOLDOUT')}; {gcov.get('NSTARS'):,} members; template term {plain(gcov.get('TCOVFORM'))};")
        w(f"  split-half noise of the largest eigenvalue {100 * float(gcov.get('SPLITNS', float('nan'))):.2f}% rms.")
        w("")
    if tmpl is not None:
        w("Templates (xpob3_templates.h5)")
        w("------------------------------")
        w("  One astropy HDF5 table (h5py: dataset '__astropy_table__'; astropy: Table.read(path)). Columns:")
        for c in tmpl.colnames:
            u = tmpl[c].unit
            w(f"    {c:14s} {str(u) if u is not None else '':16s} {tmpl[c].description or ''}")
        w(f"  Rows 0..{tmpl.meta['NEMP'] - 1}: the empirical templates of the fit grid ({tmpl.meta['MSGRID']}), exactly;")
        w(f"  rows {tmpl.meta['NEMP']}..{len(tmpl) - 1}: the IACOB templates added in the hot pass ({tmpl.meta['HOTGRID']}).")
        w("  Each empirical template is the mean dereddened XP spectrum, scaled to 10 pc, of the single main-sequence")
        w("  members of one cell of the dereddened colour-magnitude diagram.")
        w("  Covariance convention (as in the fit): cov = kappa_0 diag(f) F diag(f), kappa_0 = 0.02, f = mean_flux,")
        w("  F = scatter_frac + mean_cov_frac as stored: the per-colour-band calibration (kappa) is already applied")
        w("  (TCOVFORM below), so this is exactly the template covariance of the fit. Project F onto the positive")
        w("  semi-definite cone, as the fitter does (float32 storage adds tiny negative eigenvalues).")
        w("  To compare a template with an observed spectrum, add the spectrum's own XP covariance (both dereddened, at 10 pc).")
        if "TCOVFORM" in tmpl.meta:
            w(f"  TCOVFORM (calibration of the stored terms): {plain(tmpl.meta['TCOVFORM'])}.")
            if str(plain(tmpl.meta["TCOVFORM"])).startswith("kappa_t S_t + M_t"):
                w("  That is, scatter_frac = kappa_t S_t / kappa_0 and mean_cov_frac = M_t / kappa_0, so the template covariance")
                w("  is kappa_t S_t + M_t: kappa scales only the intrinsic shape scatter S_t; the uncertainty of the mean M_t")
                w("  enters at full weight.")
        else:
            w("  TCOVFORM (calibration of the stored terms): kappa (S + M), both terms scaled by kappa/kappa_0.")
        if "IACOBREG" in tmpl.meta:
            w(f"  IACOB rows: {plain(tmpl.meta['IACOBREG'])}.")
        w("  Python: from xpob.templates import template_at")
        w("          t = template_at(-0.25, -1.0, grid='xpob3_templates.h5')       # (BP-RP)_0, M_G,0")
        w("          t['flux'], t['cov'], t['wavelength']                          # (60,), (60, 60), nm")
        w("  method='cell' (default) returns the template whose CMD cell contains the point; method='linear'")
        w("  interpolates between the three templates around it (smooth, but not a template the fit uses).")
        w("  For the fit's own grid use the empirical rows only (iacob == False).")
        w("")
    if glue is not None:
        w(f"Extinction prior coefficients ({GLUE_CSV})")
        w("-" * (32 + len(GLUE_CSV)))
        w("  The glue that puts Bayestar19 and DECaPS on the Edenhofer et al. 2024 scale (Paper I, section Extinction")
        w("  prior from 3D dust maps and appendix Dust map correction; "
          f"{Path(a.glue_coeff).name}, pipeline/06d_blend_prior.py).")
        w("  E in Zhang, Green & Rix 2023 units (A_V = 2.779 E):")
        w("    E_map = s(d) [1 + beta (min(|b|, b_max) - b_pivot)] [1 + (c(E) - 1) f(d)] E_m / [1 + (E_m/E_c)^n]^(1/n),")
        w("  E_m = unit_conversion x the native map value; s(d) linear in log d between 1.25, 2.0 and 4.5 kpc, flat")
        w(f"  outside; f(d) = 1 within {glue['cE_fade_d_kpc'][0]} kpc, falling linearly in log d to 0 at "
          f"{glue['cE_fade_d_kpc'][1]} kpc. Prior width:")
        w("  sigma_E^2 = (E_map/E_m sigma_map)^2 + (frac_width E_map)^2. Over 1.0-1.4 kpc each star's prior is blended")
        w("  linearly in distance with Edenhofer et al. 2024 (step 6d). Two comma-separated blocks, split by a blank line:")
        w("  Block 1, one row per map:")
        w("    map                 Bayestar19 or DECaPS")
        w("    unit_conversion     E_m / E_native")
        w("    s_1p25kpc, s_2p0kpc, s_4p5kpc   distance scale s at 1.25, 2.0 and 4.5 kpc; *_err bootstrap errors")
        w("    E_c, E_c_err        saturation level (E units)")
        w("    n                   saturation sharpness")
        w("    beta_per_deg, beta_err   latitude slope (deg^-1)")
        w("    b_pivot_deg, b_max_deg   b_pivot and b_max of the latitude term (deg)")
        w("    frac_width          fractional prior width")
        w("  Block 2, the seam factor c(E), one row per knot:")
        w("    map, cE_knot_E, cE  c is linear in log E between the knots and flat outside; E is the glued extinction")
        w("                        without c (E units)")
        w("")
        ec = glue["_sfd_ec"]
        w("Reproducing E_map")
        w("-----------------")
        w("  E_map (xpob3_full.fits) is the extinction prior of the fit (pipeline steps 5, 6, 6c, 6d). To recompute it:")
        w("  1. Distance: d = dist (kpc), the median of the EDSD distance posterior (L = 1.35 kpc) from the")
        w("     MA22-corrected parallax and its external error. Every map is read at d.")
        w("  2. Map (column dust_map), the first that applies, queried with the dustmaps package:")
        w("       d < 69 pc                ZeroNearby: E_map = 0")
        w("       69 pc <= d <= 1.25 kpc   Edenhofer23: Edenhofer2023Query(integrated=True, load_samples=True),")
        w("                                mean of the posterior samples")
        w("       otherwise                Bayestar19 (BayestarQuery(version='bayestar2019', max_samples=100)) where")
        w("                                reliable_dist and converged; else DECaPS (DECaPSQueryLite) in its footprint")
        w("                                where reliable_dist, converged and not infilled; else SFD (SFDQuery)")
        w("     Bayestar19 and DECaPS: the median of the posterior samples.")
        w("  3. Units (column E_m): E_m = 0.986 E_Bayestar19, 1.195 E_DECaPS, 0.986 E(B-V)_SFD; Edenhofer23 is already in")
        w("     these units (A_V = 2.779 E).")
        w("  4. Glued value E_g(d) of each map:")
        w(f"       Bayestar19, DECaPS  the formula above with the coefficients in {GLUE_CSV}")
        w("       SFD                 E_g = E_c(d) [1 - exp(-E_m / E_c(d))], E_c = "
          + ", ".join(f"{v:.2f}" for v in ec[1]) + " at")
        w("                           " + ", ".join(f"{v:.2f}" for v in ec[0])
          + " kpc, linear in log d between them, flat outside")
        w("       Edenhofer23         E_g = E_m")
        D0, DS, D1 = (x / 1e3 for x in EMAP_BAND)
        w(f"  5. Outside {D0:.1f} <= d < {D1:.1f} kpc: E_map = E_g(d) of the star's dust_map. So are stars at "
          f"{D0:.1f}-{DS:.3f} kpc whose")
        w("     dust_map is not Edenhofer23.")
        w(f"  6. Blend band {D0:.1f} <= d < {D1:.1f} kpc (D_S = {DS:.3f} kpc, Edenhofer23's last radial centre):")
        w("       M    = the deep map: dust_map if it is not Edenhofer23; for Edenhofer23 stars, the chain of 2")
        w("              (Bayestar19, DECaPS, SFD) evaluated at D_S")
        w("       E_A  = E_Eden(d) for Edenhofer23 stars; else E_Eden(D_S) + max(0, E_g,M(d) - E_g,M(D_S))")
        w("       E_B  = E_g,M(d)")
        w(f"       w    = (d - {D0:.1f} kpc) / {D1 - D0:.1f} kpc;   E_map = (1 - w) E_A + w E_B")
        w("     M is read at d and at D_S whatever its flags (finite and >= 0 only); E_g,M(D_S) uses s, f and E_c at")
        w("     D_S. Missing values: no M value at D_S -> no increment; none at d -> the D_S value; no Edenhofer23")
        w("     value -> w = 1; no M value at all -> w = 0.")
        w("  7. Prior width (column e_E_map of xpob3_full.fits):")
        w("       sigma_E^2 = (E_g / E_m sigma_m)^2 + (f E_g)^2, at least 0.001")
        w("     sigma_m is the spread of the map posterior: the std of the samples (Edenhofer23; Bayestar19 and DECaPS")
        w("     for most stars; the band queries of step 6 use half the 16-84% range); SFD and ZeroNearby: 0.01.")
        w("     f = frac_width of the CSV for Bayestar19 and DECaPS; 0.35 for SFD; for Edenhofer23, 0.02 at E <= 0.65")
        w("     rising linearly to 0.10 at E >= 2. In the band, sigma = (1 - w) sigma_A + w sigma_B, with sigma_A from")
        w("     the Edenhofer23 rule on E_A.")
        if "_check" in glue:
            n, mx = glue["_check"]
            w(f"  Check: steps 1-5 reproduce E_map on {n:,} random rows outside the band (maximum relative difference "
              f"{mx:.0e}).")
        w("")
    w("External data")
    w("-------------")
    w("  Gaia DR3 (ESA/Gaia/DPAC): astrometry, photometry, XP spectra. Dust maps: Edenhofer et al. 2024, Green et al.")
    w("  2019 (Bayestar19), Zucker et al. 2025 (DECaPS), Schlegel, Finkbeiner & Davis 1998 (SFD). MIST v1.2 tracks and")
    w("  bolometric corrections (Choi et al. 2016, Dotter 2016). Reference temperatures: IACOB, LAMOST (Xiang et al.")
    w("  2022), Rix et al. 2026 (SDSS-V). Extinction curve: Zhang, Green & Rix 2023.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True)
    ap.add_argument("--catalogue", required=True, help="step-16 main table (release column names)")
    ap.add_argument("--full", default=None, help="step-16 full table (--full-out)")
    ap.add_argument("--select", required=True, help="selection table the catalogue was made from")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--ms-grid", default=None, help="MS grid of the fit (default: the release's ms_grid_cal)")
    ap.add_argument("--hot-grid", default=None, help="hot grid of the hot pass (default: the release's hot_grid)")
    ap.add_argument("--no-templates", action="store_true", help="skip the template file (tests)")
    ap.add_argument("--global-cov", default=None, help="step 18's global_cov.fits: deposited as xpob3_global_cov.fits")
    ap.add_argument("--version", default="", help="catalogue version string for the headers (default: the release)")
    ap.add_argument("--run", default="", help="run tag named in the README (e.g. r34d)")
    ap.add_argument("--readme-only", action="store_true",
                    help="rewrite README.txt, columns.txt and MANIFEST.txt of an existing package in --out; the data "
                         "files stay byte for byte, and the README cites the commit in their CODEGIT header")
    ap.add_argument("--doi", default="XPOB_DOI", help="DOI of the Zenodo record (README, MANIFEST; header DOI when "
                    "the tables are written)")
    ap.add_argument("--code-archive", default=None, help="code snapshot (git archive .tar.gz): copied into --out and "
                    "listed in the README and MANIFEST, with the commit stored in the archive")
    ap.add_argument("--code-url", default="https://github.com/AlexanderLaroche/XPOB3")
    ap.add_argument("--code-tag", default="", help="git tag of the snapshot (e.g. v1.0-paper1)")
    ap.add_argument("--code-doi", default="", help="DOI of the separate Zenodo software record of --code-tag (README; "
                    "use instead of --code-archive when the code is archived on its own)")
    ap.add_argument("--title", default="", help="README title line (the Zenodo record title)")
    ap.add_argument("--paper", default="", help="README 'Paper:' line (reference of Paper I)")
    ap.add_argument("--code-commit", default="", help="commit of --code-tag when there is no --code-archive (README)")
    ap.add_argument("--glue-coeff", default=None,
                    help=f"glued-prior coefficient file (calibration/glue_coeff_g2.json): writes {GLUE_CSV}")
    ap.add_argument("--check-emap", action="store_true",
                    help="with --glue-coeff and --full: check the README's E_map recipe on 20,000 full-table rows outside "
                         "the blend band (asserts < 1e-5 relative) and state the check in the README")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    from astropy.table import Table
    from xpob import io as xio
    from xpob.provenance import git_info, run_record
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = ["xpob3_main.fits", "README.txt", "columns.txt", "MANIFEST.txt"] + (["xpob3_full.fits"] if a.full else []) + \
            ([] if a.no_templates else ["xpob3_templates.h5"]) + (["xpob3_global_cov.fits"] if a.global_cov else []) + \
            ([GLUE_CSV] if a.glue_coeff else []) + ([Path(a.code_archive).name] if a.code_archive else [])
    a._snap_commit = None
    if a.code_archive:
        import tarfile
        with tarfile.open(a.code_archive, "r:gz") as tf_:
            tf_.next()
            a._snap_commit = tf_.pax_headers.get("comment")       # git archive stores the commit here
        assert a._snap_commit and len(a._snap_commit) == 40, f"{a.code_archive}: no git commit in the archive"
    elif a.code_commit:
        assert len(a.code_commit) == 40, "--code-commit: give the full 40-character hash"
        a._snap_commit = a.code_commit
    for nm in names:
        if a.readme_only and nm not in ("README.txt", "columns.txt", "MANIFEST.txt", GLUE_CSV,
                                        Path(a.code_archive or "-").name):
            assert (out / nm).exists(), f"--readme-only: {out / nm} missing"
            continue
        if (out / nm).exists() and not a.overwrite:
            sys.exit(f"{out / nm} exists; pass --overwrite to replace it")
    git = git_info(ROOT)
    if a.readme_only:                                         # the commit that wrote the deposited tables
        ph = fits.getheader(out / "xpob3_main.fits", 1)
        assert ph.get("VERSION") == (a.version or a.release), \
            f"--readme-only: packaged VERSION {ph.get('VERSION')} != {a.version or a.release}"
        git = {"commit": ph["CODEGIT"], "dirty": bool(ph["CODEDRTY"])}
    version = a.version or a.release
    main_doc, main_hdr = table_doc(a.catalogue)
    assert main_hdr.get("CATALOG") == "XPOB3" and main_hdr.get("TABLE") == "main", \
        f"{a.catalogue} is not a step-16 main table in release names (CATALOG/TABLE header)"
    t = Table.read(a.catalogue)
    with fits.open(a.select, memmap=True) as h:
        sel_ids = np.asarray(h[1].data["source_id"], np.int64)
        sel_hdr = h[1].header
    assert np.all(np.isin(np.asarray(t["source_id"], np.int64), sel_ids)), "catalogue stars missing from --select"
    if main_hdr.get("SELTAB") and main_hdr["SELTAB"] != Path(a.select).name:
        print(f"warning: catalogue header SELTAB {main_hdr['SELTAB']} != {Path(a.select).name}")
    extra = {"VERSION": version, "CODEGIT": (git["commit"] or "")[:40], "CODEDRTY": bool(git["dirty"]),
             "DOI": a.doi if a.doi != "XPOB_DOI" else "TBD"}

    def write(tab, path, hdr_src, doc):
        tab.meta.clear()
        tab.meta.update({k: hdr_src[k] for k in hdr_src if k not in ("COMMENT", "HISTORY") and not k.startswith(
            ("TTYPE", "TFORM", "TUNIT", "TCOMM", "TNULL", "TDIM", "NAXIS", "XTENSION", "BITPIX", "PCOUNT", "GCOUNT",
             "TFIELDS"))})
        tab.meta.update(extra)
        hdu = fits.table_to_hdu(tab)
        for i, c in enumerate(tab.colnames, 1):
            d = dict((n, ds) for n, _, ds, _ in doc).get(c, "")
            if d:
                hdu.header[f"TCOMM{i}"] = d
        hdu.writeto(path, overwrite=a.overwrite)
    if a.readme_only:
        assert fits.getheader(out / "xpob3_main.fits", 1)["NAXIS2"] == len(t), "--readme-only: --catalogue != package"
    else:
        write(t, out / "xpob3_main.fits", main_hdr, main_doc)
    print(f"xpob3_main.fits: {len(t):,} rows, {len(t.colnames)} columns", flush=True)
    n_full = None
    if a.full:
        full_doc, full_hdr = table_doc(a.full)
        tf = Table.read(a.full)
        miss = [c for c in t.colnames if c not in tf.colnames]
        assert not miss, f"main-table columns missing from the full table: {miss}"
        m = np.asarray(tf["in_main"], bool)
        assert np.array_equal(np.asarray(tf["source_id"])[m], np.asarray(t["source_id"])), "in_main rows != main table"
        for c in t.colnames:                           # main rows carry identical values in both tables
            x, y = np.asarray(tf[c])[m], np.asarray(t[c])
            same = (x == y) | ((x != x) & (y != y)) if x.dtype.kind == "f" else (x == y)
            assert np.all(same), f"full table column {c} differs from the main table on main rows"
        if a.readme_only:
            assert fits.getheader(out / "xpob3_full.fits", 1)["NAXIS2"] == len(tf), "--readme-only: --full != package"
        else:
            write(tf, out / "xpob3_full.fits", full_hdr, full_doc)
        n_full = len(tf)
        print(f"xpob3_full.fits: {n_full:,} rows ({m.sum():,} in_main)", flush=True)
    tmpl = None
    if not a.no_templates:
        def grid(opt, key):
            if opt:
                return opt
            if a.release not in xio.RELEASES:
                sys.exit(f"release {a.release} is not in xpob.io.RELEASES: pass --{key.replace('_', '-')}")
            return str(xio.product(key, a.release))
        msg, hg = grid(a.ms_grid, "ms_grid_cal"), grid(a.hot_grid, "hot_grid")
        tmpl = (Table.read(out / "xpob3_templates.h5", path="__astropy_table__") if a.readme_only
                else templates(msg, hg, out / "xpob3_templates.h5"))
        from xpob.templates import template_at               # the deposited file works with template_at
        for j in (0, tmpl.meta["NEMP"] // 2, len(tmpl) - 1):
            r = template_at(tmpl["bp_rp"][j], tmpl["mg"][j], grid=str(out / "xpob3_templates.h5"))
            if j < tmpl.meta["NEMP"]:
                assert r["index"] == j and np.array_equal(r["flux"], np.asarray(tmpl["mean_flux"][j])), j
        print(f"xpob3_templates.h5: {len(tmpl):,} templates ({tmpl.meta['NIACOB']} IACOB)", flush=True)
    gcov = None
    if a.global_cov:                                         # copied byte for byte; header for the README
        import filecmp
        import shutil
        if a.readme_only:
            assert filecmp.cmp(a.global_cov, out / "xpob3_global_cov.fits", shallow=False), "--readme-only: --global-cov != package"
        else:
            shutil.copyfile(a.global_cov, out / "xpob3_global_cov.fits")
        gcov = dict(fits.getheader(out / "xpob3_global_cov.fits", 0))
        assert "global XP excess covariance" in str(gcov.get("CONTENT", "")), f"{a.global_cov} is not step 18's global_cov.fits"
        print(f"xpob3_global_cov.fits: holdout {gcov.get('HOLDOUT')}, {gcov.get('NSTARS'):,} stars", flush=True)
    if a.code_archive:                                       # copied byte for byte
        import filecmp
        import shutil
        dst = out / Path(a.code_archive).name
        if not (dst.exists() and filecmp.cmp(a.code_archive, dst, shallow=False)):
            shutil.copyfile(a.code_archive, dst)
    glue = glue_csv(a.glue_coeff, out) if a.glue_coeff else None
    if glue is not None:
        glue["_sfd_ec"] = xio.RELEASES[a.release]["ext_prior_sfd_ec"] if a.release in xio.RELEASES else \
            ((1.45, 1.90, 2.60, 3.50, 4.70), (0.75, 1.20, 1.35, 1.50, 1.80))
        if a.check_emap:
            assert a.full, "--check-emap needs --full (the E_map column)"
            glue["_check"] = emap_check(glue, glue["_sfd_ec"], tf)
    (out / "README.txt").write_text(readme(a, main_doc, main_hdr, len(t), n_full, sel_hdr, tmpl, git,
                                           full_doc if a.full else None, gcov, glue))
    (out / "columns.txt").write_text(columns_txt(main_doc, full_doc if a.full else None, main_hdr))
    wn = max(22, *(len(nm) for nm in names))
    man = [f"{nm:{wn}s} {(out / nm).stat().st_size:>14,d}  {md5(out / nm)}" for nm in names if nm != "MANIFEST.txt"]
    head = f"# XPOB3 catalogue version {a.version or a.release}" + (f" (run {a.run})" if a.run else "") + f"; DOI {a.doi}"
    (out / "MANIFEST.txt").write_text(head + "\n" + "\n".join(man) + "\n")
    (out.parent / f"{out.name}_{'readme' if a.readme_only else 'package'}.json").write_text(json.dumps(
        run_record(ROOT, vars(a), {"catalogue": a.catalogue, "full": a.full, "select": a.select}), indent=2, default=str))
    print("\n".join(man))


if __name__ == "__main__":
    main()
