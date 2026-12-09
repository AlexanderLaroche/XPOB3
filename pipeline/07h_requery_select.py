"""
Step 7h: the pre-selection of the re-query stars (steps 1b-1d; release r33ext): steps 5-7 on them at two distances,
then dereddened cuts without any parallax S/N limit (the re-query keeps stars with weak parallaxes out to 20 kpc,
as Rix et al.), and the XP targets. The fit sample is NOT made here: step 7i adds the targets with parallax S/N > 2
to the base release's fit sample.

    python pipeline/07h_requery_select.py --release r33ext subset    # AP-kept rows not in the base query -> query
    python pipeline/05_edsd_distance.py --release r33ext
    python pipeline/07h_requery_select.py --release r33ext far       # distances of requery_far: r_med = d_far
    python pipeline/06_query_extinction.py --release r33ext          (and r33extfar)
    python pipeline/06c_extinction_prior.py --release r33ext         (and r33extfar): g1 prior, as r32
    python pipeline/07_band_extinction.py --release r33ext           (and r33extfar)
    python pipeline/07h_requery_select.py --release r33ext select    # cuts, XP targets, all 1c columns of the targets

subset: the rows of product("requery") with ap_keep (step 1d) and not in the base release's step-1 query (the base
        query's cut-boundary rounding: 2 stars in r3.3).
far:    d_far = 1 / (plx - 2 sigma) if plx - 2 sigma > 0.05 mas, else 20 kpc (plx, sigma: the release's plx_col and
        plx_err_col); written as the requery_far release's distances, with r_med = d_far (step 6 queries the maps at
        r_med; r_lo and r_hi stay EDSD's).
select: per star, with the release's E and band extinctions (step 7, 20 kK blackbody) at r_med and those of the far
        release at d_far:
    edsd : (BP-RP)_0 < 1.0, M_G,0(r_hi) < 1.5, and (BP-RP)_0 < 0.5 or the colour at E + 2 sigma_E < 0.5
           (E(BP-RP) scaled linearly to E + 2 sigma_E; 1.41 E where E <= 1e-4)
    far7 : "could be hot within 20 kpc": (BP-RP)_0 < 0.7 and M_G,0 < 1.5 at d_far (far5: colour < 0.5, kept as a column)
    mc   : toward the Magellanic Clouds (xpob.sky; removed, as step 7c)
    XP targets = (edsd | far7) & ~mc. The candidates table keeps every subset row with the cut columns, flags, the
    raw step-6 E at both distances and the Gaia AP columns. A release without xp_metadata (r33extb: the g2b prior)
    writes no metadata and counts the targets without a spectrum in its xp_processed.
    Metadata: every step-1c column of the targets from the requery parts (no gaiaedr3_spurious columns), corrected
    parallaxes and emax_sfd (checked against the query table).

Outputs: product("query") (subset), product("distances", requery_far) (far), product("candidates"),
product("xp_targets"), product("xp_metadata") (select; a rerun with the first two present writes only the
metadata). Every stage refuses to overwrite without --overwrite.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio            # noqa: E402
from xpob.sky import magellanic       # noqa: E402

K_SIGMA, PLX_FAR, D_CAP = 2.0, 0.05, 20000.0     # -, mas, pc
FAR_COLOUR, FAR5_COLOUR, MG_MAX, COLOUR_MAX, FIT_COLOUR = 0.7, 0.5, 1.5, 1.0, 0.5
SEAM_PC, SEAM_E = 1240.0, 0.8        # seam report: beyond the Edenhofer23 -> deep-map switch, high E


def _read(path, cols=None):
    import h5py
    with h5py.File(path, "r") as f:
        d = f["__astropy_table__"]
        return d.fields(cols)[:] if cols else d[:]


def _check(out, overwrite):
    if out is not None and Path(out).exists() and not overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")


def subset(release, overwrite=False):
    from astropy.table import Table
    rel = xio.RELEASES[release]
    out = xio.product("query", release)
    _check(out, overwrite)
    full = xio.product("requery", release)
    q = Table.read(full)
    a = _read(xio.product("requery_ap", release), ["source_id", "ap_keep"])
    sid = np.asarray(q["source_id"], np.int64)
    assert np.array_equal(sid, a["source_id"].astype(np.int64)), "requery_ap not row-aligned with requery"
    base = _read(xio.product("query", rel["requery_base"]), ["source_id"])["source_id"].astype(np.int64)
    in_base = np.isin(sid, base)
    keep = a["ap_keep"] & ~in_base
    print(f"{full.name} {len(sid):,}; AP-kept {a['ap_keep'].sum():,}; also in the {rel['requery_base']} query "
          f"(cut-boundary rounding, dropped) {in_base.sum():,}; kept {keep.sum():,}", flush=True)
    t = q[keep]
    t.meta.update({"SUBSET": "1d ap_keep & not in the base query", "PARENT": full.name})
    t.write(out, serialize_meta=True, compression="lzf", chunks=True, overwrite=overwrite)
    print(f"wrote {out}: {len(t):,}", flush=True)


def d_far_pc(plx, sig):
    lo = plx - K_SIGMA * sig
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(lo > PLX_FAR, 1000.0 / lo, D_CAP)


def far(release, overwrite=False):
    from astropy.table import Table
    rel = xio.RELEASES[release]
    out = xio.product("distances", rel["requery_far"])
    _check(out, overwrite)
    q = _read(xio.product("query", release), ["source_id", rel["plx_col"], rel["plx_err_col"]])
    t = Table.read(xio.product("distances", release))
    assert np.array_equal(np.asarray(t["source_id"], np.int64), q["source_id"].astype(np.int64))
    d = d_far_pc(q[rel["plx_col"]].astype(float), q[rel["plx_err_col"]].astype(float))
    t["r_med"] = d                   # step 6 queries the maps at r_med
    t.meta.update({"DFAR": f"1/(plx - {K_SIGMA} sigma) if > {PLX_FAR} mas else {D_CAP:.0f} pc; r_lo/r_hi are EDSD's"})
    t.write(out, serialize_meta=True, overwrite=overwrite)
    print(f"wrote {out}: d_far median {np.median(d):.0f} pc, at the 20 kpc cap {np.mean(d >= D_CAP):.3f}", flush=True)


def select(release, overwrite=False):
    from astropy.table import Table
    from xpob.astrometry import selection_error
    rel = xio.RELEASES[release]
    far_rel = rel["requery_far"]
    out_c, out_t, out_m = (xio.product(k, release) for k in ("candidates", "xp_targets", "xp_metadata"))
    _check(out_m, overwrite)
    if out_m is not None and out_c.exists() and out_t.exists() and not overwrite:    # resumed: cuts done
        return metadata(release, np.load(out_t), out_m)
    for o in (out_c, out_t):
        _check(o, overwrite)
    q = _read(xio.product("query", release))
    sid = q["source_id"].astype(np.int64)
    tabs = {}
    for r in (release, far_rel):
        for k, cols in (("distances", ["source_id", "r_med", "r_hi"]),
                        ("extinction_params", ["source_id", "E_param", "E_param_error", "dust_map", "E_param_step6",
                                               "E_param_error_step6"]),
                        ("A_X", ["source_id", "A_G", "A_BP", "A_RP"])):
            x = _read(xio.product(k, r), cols)
            assert np.array_equal(x["source_id"].astype(np.int64), sid), (r, k)
            tabs[r, k] = x
    G = q["phot_g_mean_mag"].astype(float)
    c = q["phot_bp_mean_mag"].astype(float) - q["phot_rp_mean_mag"].astype(float)
    plx, err = q[rel["plx_col"]].astype(float), q[rel["plx_err_col"]].astype(float)
    snr = plx / selection_error(err, G, q["ruwe"].astype(float))
    dist, ext, ax = (tabs[release, k] for k in ("distances", "extinction_params", "A_X"))
    E, sE = ext["E_param"].astype(float), ext["E_param_error"].astype(float)
    ebr = ax["A_BP"].astype(float) - ax["A_RP"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        bp_rp0 = c - ebr
        k_c = np.where(E > 1e-4, ebr / E, 1.41)                # (A_BP - A_RP) / E; 1.41 = r31 median
        c_e2s = c - k_c * (E + 2 * sE)
        mg0_med = G - 5 * np.log10(dist["r_med"].astype(float) / 10) - ax["A_G"].astype(float)
        mg0_bright = G - 5 * np.log10(dist["r_hi"].astype(float) / 10) - ax["A_G"].astype(float)
        dfar = tabs[far_rel, "distances"]["r_med"].astype(float)
        axf, extf = tabs[far_rel, "A_X"], tabs[far_rel, "extinction_params"]
        bp_rp0_far = c - (axf["A_BP"].astype(float) - axf["A_RP"].astype(float))
        mg0_far = G - 5 * np.log10(dfar / 10) - axf["A_G"].astype(float)
        edsd = (bp_rp0 < COLOUR_MAX) & (mg0_bright < MG_MAX) & ((bp_rp0 < FIT_COLOUR) | (c_e2s < FIT_COLOUR))
        far7 = (bp_rp0_far < FAR_COLOUR) & (mg0_far < MG_MAX)
        far5 = (bp_rp0_far < FAR5_COLOUR) & (mg0_far < MG_MAX)
    mc = magellanic(q["l"].astype(float), q["b"].astype(float))
    target = (edsd | far7) & ~mc
    print(f"AP-kept rows ({xio.product('query', release).name}): {len(sid):,}", flush=True)
    for lab, m in (("edsd rule", edsd), ("far rule, colour < 0.7", far7), ("far rule, colour < 0.5", far5),
                   ("edsd | far7", edsd | far7), ("edsd | far5", edsd | far5), ("Magellanic Clouds", mc),
                   ("XP targets = (edsd | far7) & ~MC", target), ("  of which plx S/N < 2", target & (snr < 2)),
                   ("  of which plx S/N 2-5", target & (snr >= 2) & (snr < 5)),
                   ("  of which plx S/N > 5", target & (snr >= 5))):
        print(f"  {lab:36s} {m.sum():>12,}", flush=True)
    ap = _read(xio.product("requery_ap", release))
    k = np.searchsorted(ap["source_id"].astype(np.int64), sid)
    assert np.array_equal(ap["source_id"][k].astype(np.int64), sid)
    t = Table({"source_id": sid, "bp_rp0": bp_rp0, "bp_rp0_e2s": c_e2s, "mg0_med": mg0_med, "mg0_bright": mg0_bright,
               "plx_snr": snr, "E": E, "E_err": sE, "dust_map": ext["dust_map"], "d_far": dfar,
               "E_step6": ext["E_param_step6"], "E_err_step6": ext["E_param_error_step6"],
               "E_far": extf["E_param"].astype(float), "E_far_err": extf["E_param_error"].astype(float),
               "dust_map_far": extf["dust_map"], "E_far_step6": extf["E_param_step6"],
               "E_far_err_step6": extf["E_param_error_step6"], "r_med": dist["r_med"].astype(float),
               "bp_rp0_far": bp_rp0_far, "mg0_far": mg0_far, "rule_edsd": edsd, "rule_far7": far7, "rule_far5": far5,
               "magellanic": mc, "xp_target": target,
               **{c_: ap[c_][k] for c_ in ("teff_gspphot", "teff_esphs", "spectraltype_esphs", "ebpminrp_gspphot",
                                            "classprob_dsc_combmod_star")}})
    t.meta.update({"FARCOL": FAR_COLOUR, "MGMAX": MG_MAX, "COLMAX": COLOUR_MAX, "FITCOL": FIT_COLOUR,
                   "SNRCUT": "none", "DFAR": f"1/(plx - {K_SIGMA} sigma) > {PLX_FAR} mas, else {D_CAP:.0f} pc",
                   "EXTFILE": xio.product("extinction_params", release).name,
                   "EXTFAR": xio.product("extinction_params", far_rel).name,
                   "AXFILE": xio.product("A_X", release).name, "AXFAR": xio.product("A_X", far_rel).name})
    out_c.parent.mkdir(parents=True, exist_ok=True)
    t.write(out_c, serialize_meta=True, compression="lzf", overwrite=overwrite)
    tid = np.sort(sid[target])
    np.save(out_t, tid)
    print(f"wrote {out_c} and {out_t}: {len(tid):,} XP targets", flush=True)
    seam_report(t)
    if out_m is None:
        xp = xio.product("xp_processed", release)
        if xp is not None and xp.exists():
            import h5py
            with h5py.File(xp, "r") as f:
                have = f["source_id"][:]
            print(f"targets without a spectrum in {xp.name} (would need a step-2b add-on): "
                  f"{(~np.isin(tid, have)).sum():,}")
        return
    metadata(release, tid, out_m)


def seam_report(t):
    """Targets beyond the 1.24 kpc Edenhofer23 -> Bayestar19/DECaPS switch on high-E sightlines (r_med > 1.24 kpc,
    E > 0.8), and how many of them fail looser 'could be hot' tests (report only)."""
    x = t[np.asarray(t["xp_target"])]
    dm = np.char.strip(np.asarray(x["dust_map"]).astype(str))
    E, sE = np.asarray(x["E"], float), np.asarray(x["E_err"], float)
    hi = (np.asarray(x["r_med"], float) > SEAM_PC) & (E > SEAM_E)
    tg, te = np.asarray(x["teff_gspphot"], float), np.asarray(x["teff_esphs"], float)
    with np.errstate(invalid="ignore"):
        gaia_cool = (tg <= 7500) & ~np.isfinite(te)            # Gaia's own SED fit says cool, no ESP-HS
        k_c = np.where(E > 1e-4, (np.asarray(x["bp_rp0_e2s"], float) - np.asarray(x["bp_rp0"], float)) / (-2 * sE),
                       1.41)
        hot_only_at_map_E = np.asarray(x["bp_rp0"], float) + k_c * 2 * sE >= 0.5   # colour at E - 2 sigma >= 0.5
    print(f"seam check (r_med > {SEAM_PC / 1e3:.2f} kpc and E_map > {SEAM_E}): {hi.sum():,} of {len(x):,} targets")
    for m in np.unique(dm[hi]):
        q = hi & (dm == m)
        print(f"  {m:12s} {q.sum():>10,}: GSP-Phot Teff <= 7500 K and no ESP-HS {(q & gaia_cool).sum():>9,}; "
              f"not hot at E - 2 sigma_E {(q & hot_only_at_map_E).sum():>9,}; "
              f"both {(q & gaia_cool & hot_only_at_map_E).sum():>9,}", flush=True)


def metadata(release, tid, out):
    """Every step-1c column of the targets, from the requery parts, with corrected parallaxes and emax_sfd."""
    from astropy.table import Table, vstack
    from xpob.astrometry import add_parallax_columns
    q = _read(xio.product("query", release), ["source_id", "parallax_ma22", "parallax_error_ext"])
    sid = q["source_id"].astype(np.int64)
    em = _read(xio.product("requery", release), ["source_id", "emax_sfd"])
    rows = []
    for p in sorted(xio.product("requery_parts", release).glob("*.fits")):
        x = Table.read(p)
        if len(x):
            x = x[np.isin(np.asarray(x["source_id"], np.int64), tid)]
            if len(x):
                x.rename_columns(x.colnames, [c_.lower() for c_ in x.colnames])
                add_parallax_columns(x)
                rows.append(x)
    m = vstack(rows, metadata_conflicts="silent")
    del rows
    m.sort("source_id")
    assert np.array_equal(np.asarray(m["source_id"], np.int64), tid), "metadata rows != targets"
    j = np.searchsorted(em["source_id"].astype(np.int64), tid)
    m["emax_sfd"] = em["emax_sfd"][j]
    for c_ in ("parallax_ma22", "parallax_error_ext"):
        qq = q[c_][np.searchsorted(sid, tid)]
        assert np.allclose(np.asarray(m[c_], float), qq.astype(float), rtol=1e-6, atol=1e-9, equal_nan=True), c_
    m.meta.update({"METASRC": f"{xio.product('requery_parts', release).name} (step 1b/1c parts)"})
    tmp = out.with_suffix(".part.h5")
    m.write(tmp, serialize_meta=True, compression="lzf", chunks=True, overwrite=True)
    tmp.rename(out)
    print(f"wrote {out}: {len(m):,} rows, {len(m.colnames)} columns", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("subset", "far", "select"))
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    if rel["requery"] is None or rel["requery_far"] is None:
        raise SystemExit(f"release {a.release} is not a re-query pre-selection release (requery, requery_far)")
    {"subset": subset, "far": far, "select": select}[a.stage](a.release, a.overwrite)


if __name__ == "__main__":
    main()
