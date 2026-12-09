"""
Step 8b: convergence of the step 8 <-> 9 iteration (SED-weighted member band extinctions).

Compares two step-8 masks built with successive grids' SEDs: membership changes, and the shift of
the members' dereddened (BP-RP)_0 and M_G,0 (members of both, E below the grid's cut). It also
shifts each template label of GRID by the mean member shift of its members (members assigned to
the nearest label). Criterion: median template label moves <= 0.002 mag.

    python pipeline/08b_mask_convergence.py OLD_MASK NEW_MASK GRID --release r31 [--tol 0.002]

Exit status 1 if the median |label shift| exceeds --tol in colour or M_G.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.holdout import C_STEP, M_STEP  # noqa: E402
from xpob.tables import lookup, read_columns  # noqa: E402


def main():
    from astropy.table import Table
    from scipy.spatial import cKDTree
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("grid")
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--tol", type=float, default=0.002)
    a = ap.parse_args()
    o, n = Table.read(a.old), Table.read(a.new)
    assert np.array_equal(np.asarray(o["source_id"]), np.asarray(n["source_id"]))
    g = Table.read(a.grid)
    sid = np.asarray(o["source_id"], np.int64)
    emax = g.meta["EMAX"]
    ext = read_columns(xio.product("extinction_params", a.release), ["source_id", "E_param"])
    low = lookup(ext, sid, "E_param", fill=np.inf) < float(emax)
    mo, mn = np.asarray(o["SINGLE_MS"]) & low, np.asarray(n["SINGLE_MS"]) & low
    both = mo & mn
    dc = np.asarray(n["BP_RP_0"], float) - np.asarray(o["BP_RP_0"], float)
    dm = np.asarray(n["M_G_0"], float) - np.asarray(o["M_G_0"], float)
    print(f"members (E < {emax}): old {mo.sum():,}, new {mn.sum():,}, both {both.sum():,}; "
          f"left {np.sum(mo & ~mn):,}, joined {np.sum(mn & ~mo):,}")
    print(f"member shifts: median |d(BP-RP)_0| {np.median(np.abs(dc[both])):.4f}, |dM_G,0| {np.median(np.abs(dm[both])):.4f}")
    # template label shifts: members assigned to the nearest template label (old coordinates)
    cs, ms = C_STEP, M_STEP                       # in units of the fine cell
    lab = np.stack([np.asarray(g["bp_rp"], float) / cs, np.asarray(g["mg"], float) / ms], 1)
    xy = np.stack([np.asarray(o["BP_RP_0"], float)[both] / cs, np.asarray(o["M_G_0"], float)[both] / ms], 1)
    t = cKDTree(lab).query(xy)[1]
    cnt = np.bincount(t, minlength=len(g))
    sc = np.bincount(t, weights=dc[both], minlength=len(g)) / np.maximum(cnt, 1)
    sm = np.bincount(t, weights=dm[both], minlength=len(g)) / np.maximum(cnt, 1)
    has = cnt > 0
    ob = has & (np.asarray(g["bp_rp"]) < -0.09)
    mc, mm = np.median(np.abs(sc[has])), np.median(np.abs(sm[has]))
    print(f"template label shifts: median |colour| {mc:.4f}, |M_G| {mm:.4f} (OB-colour {np.median(np.abs(sc[ob])):.4f}, "
          f"{np.median(np.abs(sm[ob])):.4f}); max {np.max(np.abs(sc[has])):.3f}, {np.max(np.abs(sm[has])):.3f}")
    conv = mc <= a.tol and mm <= a.tol
    print("CONVERGED" if conv else f"NOT converged (tol {a.tol})")
    sys.exit(0 if conv else 1)


if __name__ == "__main__":
    main()
