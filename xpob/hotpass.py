"""
Hot second pass (releases with a "hot_grid"): stars that the first pass puts among the hottest are refitted with a
grid that adds templates of IACOB O and early-B stars with spectroscopic labels, and their rows are replaced.

The production grid has few templates hotter than ~25 kK, so the hottest stars sit on its bluest templates and
their labels saturate. Fitted on every star, the IACOB templates also attract reddened B stars (they take a hot,
luminous template with more dust), at a rate that rises with extinction. The gate keeps the second pass to the stars
where it was validated: ob_classifiable, (BP-RP)_0,fit < c and E_fit < E_max in the first pass (release key
hot_gate = (c, E_max) = (-0.30, 1.1) for r32).

    python -m xpob.hotpass gate SELECT_P1.fits --release r32 --out ids_hot.npy
    python -m xpob.fit --release r32 --ms-grid <release hot_grid> --source-ids ids_hot.npy --out FIT_HOT.fits
    python -m xpob.select FIT_HOT.fits --out SELECT_HOT.fits ...
    python -m xpob.hotpass merge FIT_P1.fits FIT_HOT.fits --out FIT.fits
    python -m xpob.hotpass merge SELECT_P1.fits SELECT_HOT.fits --hot-fit FIT_HOT.fits --out SELECT.fits

merge: every row of the second table replaces the first table's row of the same star (all columns); columns that
only the second table has (the hot grid's extra labels: ms_iacob_marg, ms_logteff_marg, ...) are NaN / 0 in the
other rows. Adds hot_pass (bool) and the headers HOTPASS (second table) and HOTGRID (its MS grid).

Binary result from the first pass (Paper I Sec. 3.4): with the IACOB
templates MS+MS is preferred for 21-28% of the stars on them (15% with the production grid) and P_msms is not
calibrated there. For the selection merge, --hot-fit names the second-pass fit table; for its stars on IACOB
templates (ms_iacob_marg > IACOB_MIN) the binary-result columns KEEP_P1 keep their first-pass values: the model
posteriors and choice (P_ms, P_msms, best_model, P_best, log10_odds, secure_*) and the calibrated flags
(log10_odds_msms, T_msms, detected_msms and, where the selection has them, the candidate tier's T_msms_cand,
candidate_msms). Everything else comes from the second pass, including the fit quality (chi2_best, dof_best, gof_p,
gof_p_emp), so a gof_p_emp cut judges the fit whose parameters are released (keeping the first pass's quality
removed 42 hot stars from the r3.2 main table). So on binary_p1 rows chi2_best and the GOF belong to the second pass's own best model, which can differ from the restored best_model. binary_p1 (bool)
marks those rows; header HOTKEEP. On r3.2 that is 4,284 of 47,159 hot-pass stars, where the second pass would have
doubled detected_msms (0.75% -> 1.45%) and changed best_model for 20%. Same rule as xp-ob
analysis/runs/r33/merge_hot_r33.py with HOT_FIT.
"""

import argparse
from pathlib import Path

import numpy as np

IACOB_MIN = 0.5                      # ms_iacob_marg above which a star is on IACOB templates
KEEP_P1 = ("P_ms", "P_msms", "best_model", "P_best", "log10_odds", "secure_ms", "secure_msms",
           "log10_odds_msms", "T_msms", "detected_msms", "T_msms_cand", "candidate_msms")   # fit quality: hot pass


def gate(sel, c_max, e_max):
    """Boolean mask of the first-pass selection rows that get the second pass."""
    with np.errstate(invalid="ignore"):
        return (np.asarray(sel["ob_classifiable"], bool) & (np.asarray(sel["bp_rp0_fit"], float) < c_max)
                & (np.asarray(sel["E_fit"], float) < e_max))


def merge(a, b, keep=None, keep_cols=()):
    """Table a with the rows of b (same stars, a superset of b's columns) put in place; adds hot_pass. keep: bool
    over b's rows; there the columns keep_cols keep a's values (binary_p1 marks them)."""
    missing = [c for c in a.colnames if c not in b.colnames]
    assert not missing, f"columns missing from the second pass: {missing}"
    sa, sb = np.asarray(a["source_id"], np.int64), np.asarray(b["source_id"], np.int64)
    assert np.all(np.diff(sa) > 0), "first table not sorted by unique source_id"
    rows = np.clip(np.searchsorted(sa, sb), 0, len(sa) - 1)
    assert np.array_equal(sa[rows], sb), "second-pass stars not all in the first table"
    for c in b.colnames:
        if c not in a.colnames:
            fill = np.nan if b[c].dtype.kind == "f" else 0
            a[c] = np.full((len(a),) + b[c].shape[1:], fill, dtype=b[c].dtype)
    keep_cols = [c for c in keep_cols if c in a.colnames]
    if keep is not None:
        keep = np.asarray(keep, bool)
        assert keep.shape == (len(b),)
        saved = {c: np.array(a[c][rows[keep]]) for c in keep_cols}
    for c in a.colnames:
        a[c][rows] = b[c]
    if keep is not None:
        for c in keep_cols:
            a[c][rows[keep]] = saved[c]
        a["binary_p1"] = np.zeros(len(a), bool)
        a["binary_p1"][rows[keep]] = True
    a["hot_pass"] = np.zeros(len(a), bool)
    a["hot_pass"][rows] = True
    return a, rows


def main(argv=None):
    from astropy.table import Table
    from . import io as xio
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="ids of the stars that get the second pass")
    g.add_argument("select", help="first-pass xpob.select table")
    g.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    g.add_argument("--out", required=True)
    m = sub.add_parser("merge", help="put the second-pass rows into the first-pass table")
    m.add_argument("first")
    m.add_argument("second")
    m.add_argument("--out", required=True)
    m.add_argument("--hot-fit", default=None,
                   help="selection merge: the second-pass fit table; its stars with ms_iacob_marg > IACOB_MIN keep "
                        "the first-pass binary result (KEEP_P1); fit quality stays from the second pass")
    for p in (g, m):
        p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    if a.cmd == "gate":
        c_max, e_max = xio.RELEASES[a.release]["hot_gate"]
        s = Table.read(a.select)
        ok = gate(s, c_max, e_max)
        np.save(out, np.asarray(s["source_id"], np.int64)[ok])
        print(f"gate (BP-RP)_0,fit < {c_max}, E_fit < {e_max}, ob_classifiable: {ok.sum():,} of {len(ok):,} -> {out}")
        return

    b = Table.read(a.second)
    keep = None
    if a.hot_fit:
        hf = Table.read(a.hot_fit)
        assert np.array_equal(np.asarray(hf["source_id"], np.int64), np.asarray(b["source_id"], np.int64)), \
            "--hot-fit is not the fit table of the second selection"
        with np.errstate(invalid="ignore"):
            keep = np.asarray(hf["ms_iacob_marg"], float) > IACOB_MIN
    t, rows = merge(Table.read(a.first), b, keep, KEEP_P1)
    t.meta["HOTPASS"] = Path(a.second).name
    t.meta["HOTGRID"] = b.meta.get("MSGRID", "")
    if keep is not None:
        t.meta["HOTKEEP"] = f"first-pass binary result, ms_iacob_marg > {IACOB_MIN}; fit quality from the hot pass"
    t.write(out, overwrite=a.overwrite)
    print(f"{out}: {len(rows):,} of {len(t):,} rows from {a.second}"
          + ("" if keep is None else f"; {keep.sum():,} on IACOB templates keep the first-pass binary result"))


if __name__ == "__main__":
    main()
