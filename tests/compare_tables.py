"""
Column-by-column comparison of two tables that share source_id (FITS or the pipeline's HDF5 tables).

    python tests/compare_tables.py NEW REF [--prefix ms_ msms_] [--rtol 1e-9] [--atol 1e-9]

Rows are matched on source_id (the rows of NEW must all be in REF). For every common column (optionally
only those starting with one of --prefix) it prints the number of rows that differ at all, the number that
differ beyond the tolerance (|a - b| > atol + rtol |b|; NaN equals NaN; integer, bool and string columns
must be identical), and the largest absolute difference. Exit status 1 if any column has rows beyond the
tolerance, unless --max-frac allows a fraction of rows to differ (discrete changes of the chosen template
from float32 rounding in the screens, which depends on which stars share a GPU batch).
"""

import argparse
import sys

import numpy as np


def _arr(c):
    c = c.filled(np.nan) if hasattr(c, "filled") and c.dtype.kind == "f" else c
    return np.asarray(c)


def compare(new, ref, prefixes=(), rtol=1e-9, atol=1e-9, key="source_id"):
    """Returns [(column, n_differ, n_beyond_tol, max_abs_diff)] over the common columns."""
    a, b = np.asarray(new[key], np.int64), np.asarray(ref[key], np.int64)
    o = np.argsort(b, kind="stable")
    j = o[np.clip(np.searchsorted(b[o], a), 0, len(b) - 1)]
    if not np.array_equal(b[j], a):
        raise SystemExit(f"{np.sum(b[j] != a):,} rows of the new table are not in the reference")
    rows = []
    for c in new.colnames:
        if c == key or c not in ref.colnames or (prefixes and not c.startswith(tuple(prefixes))):
            continue
        x, y = _arr(new[c]), _arr(ref[c])[j]
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            x, y = x.astype(float), y.astype(float)
            both_nan = np.isnan(x) & np.isnan(y)
            with np.errstate(invalid="ignore"):
                d = np.where(both_nan | (x == y), 0.0, np.abs(x - y))
                d = np.where(np.isnan(d), np.inf, d)                     # NaN on one side only
                bad = d > atol + rtol * np.abs(np.where(np.isfinite(y), y, 0.0))
            differ = d > 0
            mx = float(d.max()) if d.size else 0.0
        else:
            differ = bad = np.char.strip(x.astype(str)) != np.char.strip(y.astype(str)) if x.dtype.kind in "SU" else x != y
            mx = float("nan")
        red = tuple(range(1, differ.ndim))
        rows.append((c, int(differ.any(red).sum() if red else differ.sum()),
                     int(bad.any(red).sum() if red else bad.sum()), mx))
    return rows


def report(rows, n, max_frac=0.0):
    """Print the comparison; True if every column has at most max_frac of its rows beyond the tolerance."""
    ok = True
    print(f"  {'column':24s} {'differ':>9s} {'beyond tol':>10s} {'max |diff|':>11s}   ({n:,} rows)")
    for c, nd, nb, mx in rows:
        if nd:
            print(f"  {c:24s} {nd:9,d} {nb:10,d} {mx:11.3g}")
        ok &= nb <= max_frac * n
    same = sum(1 for r in rows if r[1] == 0)
    print(f"  {same} of {len(rows)} columns identical in every row")
    return ok


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--prefix", nargs="*", default=[])
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--max-frac", type=float, default=0.0)
    a = ap.parse_args()
    new, ref = Table.read(a.new), Table.read(a.ref)
    ok = report(compare(new, ref, a.prefix, a.rtol, a.atol), len(new), a.max_frac)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
