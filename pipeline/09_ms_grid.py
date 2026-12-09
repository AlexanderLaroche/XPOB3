"""
Step 9: empirical main-sequence template grid from the step-8 stars.

Each template is the mean dereddened 10 pc XP spectrum of the member stars
(step 8 SINGLE_MS, E_map below the release's ms_grid_emax, with a spectrum)
in a group of CMD cells. Fine cells are 0.012 mag in (BP-RP)_0 by 0.1 mag in
M_G,0 over the release's ms_grid_box. Cells are merged in the CMD: every group
below n_min members is merged into its nearest group (labels in units of
0.012 mag colour and 0.1 mag M_G), smallest first, until all groups have
>= n_min members (ms_grid_nmin; ms_grid_nmin_hot bluer than
ms_grid_hot_colour, to keep more hot templates). No member is dropped. Sparse
templates attract many high-E stars and stripe the fitted CMD, hence n_min.
Labels are the member means of (BP-RP)_0 and M_G,0, not the cell centres.

Per template the intrinsic shape scatter is also stored: the member covariance
about the mean minus the mean measurement covariance, in fractional units,
with the grey (amplitude) and extinction (A_lam) directions projected out --
the fitter models those with the amplitude prior and the dE term -- clipped to
be positive semi-definite and shrunk towards the pooled value with weight
(n-1)/(n-1+nu0). A template whose shape-scatter trace exceeds
ms_grid_scatter_cap times the median of its CMD neighbours gets their pooled
scatter (cap_scatter). Also stored: the uncertainty of the template mean
itself, the full fractional member covariance / n (matters for sparse
templates).

    python pipeline/09_ms_grid.py --release r31 [--mask ...] [--members ids.npy] [--out ...]

Besides the grid, <out stem>.members.npy lists the source_ids of the members in the grid's
templates (the E cut applied): step 9b calibrates kappa on them.

Output columns: bp_rp, mg, bp_rp_bin, mg_bin, bp_rp_width, mg_width, mean_flux (M, 60),
count, scatter_frac (M, 60, 60), mean_cov_frac (M, 60, 60).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.io import load_extinction_curve  # noqa: E402

from xpob.holdout import grid_edges  # noqa: E402

NU0 = 20.0          # shrinkage prior weight, in effective members
C_EDGES = M_EDGES = None      # fine-cell edges of the release's CMD box, set in main


def accumulate(xp, rows, mask_tab, A, block=16_384):
    """
    Per fine-cell sums of n, f, f f^T, C (dereddened, 10 pc), M_G, BP-RP.

    The file is scanned sequentially in row blocks and member rows are picked
    out in memory: members are ~15-30% of all rows, and scattered h5py reads
    (one seek per row) are orders of magnitude slower than a sequential scan.
    Sums use a sparse star->cell matrix (np.add.at is very slow).
    """
    import h5py
    from scipy import sparse
    nc, nm = len(C_EDGES) - 1, len(M_EDGES) - 1
    bp_rp, mg = mask_tab["bp_rp"], mask_tab["mg"]
    ic = np.digitize(bp_rp, C_EDGES) - 1
    im = np.digitize(mg, M_EDGES) - 1
    ok = (ic >= 0) & (ic < nc) & (im >= 0) & (im < nm)
    rows, ic, im = rows[ok], ic[ok], im[ok]
    cell = ic * nm + im
    plx, E = mask_tab["plx"][ok], mask_tab["E"][ok]
    bp_rp, mg = bp_rp[ok], mg[ok]

    used = np.unique(cell)
    slot = np.searchsorted(used, cell)
    K, L = len(used), len(A)
    S = {"n": np.zeros(K), "f": np.zeros((K, L)), "ff": np.zeros((K, L, L)),
         "C": np.zeros((K, L, L)), "mg": np.zeros(K), "bp_rp": np.zeros(K)}
    o = np.argsort(rows)
    rows, slot, plx, E, bp_rp, mg = (x[o] for x in (rows, slot, plx, E, bp_rp, mg))
    with h5py.File(xp, "r") as f:
        n_rows = f["flux"].shape[0]
        for b0 in range(0, n_rows, block):
            lo, hi = np.searchsorted(rows, [b0, b0 + block])
            if hi == lo:
                continue
            r = rows[lo:hi] - b0
            fl = f["flux"][b0:b0 + block][r].astype(float)
            cv = f["flux_covariance"][b0:b0 + block][r].astype(float)
            g = (100.0 / plx[lo:hi]) ** 2                     # (d / 10 pc)^2
            e = np.exp(A[None, :] * E[lo:hi, None])           # dereddening
            fl = fl * g[:, None] * e
            cv = cv * (g ** 2)[:, None, None] * e[:, :, None] * e[:, None, :]
            M = sparse.csr_matrix((np.ones(hi - lo), (slot[lo:hi], np.arange(hi - lo))),
                                  shape=(K, hi - lo))
            S["n"] += M @ np.ones(hi - lo)
            S["f"] += M @ fl
            S["ff"] += (M @ (fl[:, :, None] * fl[:, None, :]).reshape(hi - lo, -1)).reshape(K, L, L)
            S["C"] += (M @ cv.reshape(hi - lo, -1)).reshape(K, L, L)
            S["mg"] += M @ mg[lo:hi]
            S["bp_rp"] += M @ bp_rp[lo:hi]
            if (b0 // block) % 20 == 0:
                print(f"  rows {b0:,}/{n_rows:,}", flush=True)
    return used, S


def merge_cells_2d(used, S, n_min, n_min_hot=None, hot_colour=None):
    """Group fine cells in the CMD: repeatedly merge every group below n_min stars, smallest
    first, into the nearest other group (count-weighted label centroids, distance in units of
    0.012 mag colour and 0.1 mag M_G). Nothing is dropped. Deterministic for given sums.
    Groups whose centroid colour is bluer than hot_colour need only n_min_hot members (more hot templates)."""
    from scipy.spatial import cKDTree
    n = S["n"].astype(float)
    cw, mw = C_EDGES[1] - C_EDGES[0], M_EDGES[1] - M_EDGES[0]
    xy = np.stack([S["bp_rp"] / n / cw, S["mg"] / n / mw], 1)

    def need(g):
        return n_min_hot if (n_min_hot is not None and gx[g][0] * cw < hot_colour) else n_min
    groups = {i: [i] for i in range(len(used))}
    gn = {i: n[i] for i in groups}
    gx = {i: xy[i] for i in groups}
    while True:
        small = sorted((g for g in groups if gn[g] < need(g)), key=lambda g: (gn[g], g))
        if not small or len(groups) == 1:
            break
        keys = np.array(sorted(groups))
        tree = cKDTree(np.array([gx[g] for g in keys]))
        touched, merged = set(), 0
        for g in small:                      # one sweep per tree rebuild
            if g in touched or gn[g] >= need(g):
                continue
            _, nb = tree.query(gx[g], k=min(16, len(keys)))
            tgt = next((int(keys[j]) for j in np.atleast_1d(nb)
                        if keys[j] != g and keys[j] in groups and keys[j] not in touched), None)
            if tgt is None:
                continue
            tot = gn[g] + gn[tgt]
            gx[tgt] = (gx[g] * gn[g] + gx[tgt] * gn[tgt]) / tot
            gn[tgt] = tot
            groups[tgt] += groups.pop(g)
            touched.update((g, tgt))
            merged += 1
        if merged == 0:                      # nothing left to merge into
            break
    return sorted((sorted(g) for g in groups.values()), key=lambda g: used[g[0]])


def cap_scatter(shape, col, mg, n, ratio):
    """Scatter cap: a template whose shape-scatter trace exceeds ratio x the median of its CMD
    neighbours (+-0.03 mag colour, +-0.3 mag M_G; >= 3 of them) gets their count-weighted pooled scatter
    (weights n - 1). Such outliers attract a large share of the high-E OB stars.
    Returns (shape, indices of capped templates)."""
    tr = np.trace(shape, axis1=1, axis2=2)
    out, capped = shape.copy(), []
    for i in range(len(col)):
        k = (np.abs(col - col[i]) <= 0.03) & (np.abs(mg - mg[i]) <= 0.3)
        k[i] = False
        if k.sum() >= 3 and tr[i] > ratio * np.median(tr[k]):
            w = np.maximum(n[k] - 1, 1.0)
            out[i] = np.tensordot(w, shape[k], 1) / w.sum()
            capped.append(i)
    return out, capped


def template_covariances(S, groups, A):
    """
    Per template, fractional (divided by m m^T):
      shape: intrinsic shape scatter (see module docstring), shrunk to the pool;
      mean:  member covariance / n, the uncertainty of the template mean.
    """
    L = len(A)
    Q, _ = np.linalg.qr(np.stack([np.ones(L), A], 1))
    P = np.eye(L) - Q @ Q.T                            # removes grey + extinction directions
    shape, mean, w = [], [], []
    for g in groups:
        n = S["n"][g].sum()
        m = S["f"][g].sum(0) / n
        mm = np.outer(m, m)
        cov = (S["ff"][g].sum(0) - n * mm) / max(n - 1, 1)
        mean.append(cov / n / mm)
        frac = P @ ((cov - S["C"][g].sum(0) / n) / mm) @ P   # minus measurement noise
        ev, U = np.linalg.eigh(0.5 * (frac + frac.T))
        shape.append((U * np.clip(ev, 0, None)) @ U.T)
        w.append(n - 1)
    shape, w = np.array(shape), np.array(w)
    pool = np.tensordot(w, shape, 1) / w.sum()
    a = w / (w + NU0)
    shape = a[:, None, None] * shape + (1 - a)[:, None, None] * pool
    return shape, np.array(mean)


def main():
    import h5py
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--mask", default=None, help="default: the release's ms_mask")
    ap.add_argument("--members", default=None,
                    help=".npy of source_ids: build from these members only (step 11's held-out half)")
    ap.add_argument("--out", default=None, help="default: the release's ms_grid")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    rel = xio.RELEASES[args.release]
    n_min, hot_n, hot_c = rel["ms_grid_nmin"], rel["ms_grid_nmin_hot"], rel["ms_grid_hot_colour"]
    box, cap, e_max = rel["ms_grid_box"], rel["ms_grid_scatter_cap"], rel["ms_grid_emax"]
    global C_EDGES, M_EDGES
    C_EDGES, M_EDGES = grid_edges(args.release)
    args.mask = args.mask or str(xio.product("ms_mask", args.release))
    xp = str(xio.product("xp_processed", args.release))
    out = Path(args.out) if args.out else xio.product("ms_grid", args.release)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    mask = Table.read(args.mask)
    sel = np.asarray(mask["SINGLE_MS"])
    if args.members:
        sel = sel & np.isin(np.asarray(mask["source_id"], np.int64), np.load(args.members))
    meta = Table.read(xio.product("xp_metadata", args.release))
    meta.sort("source_id")
    ext = Table.read(xio.product("extinction_params", args.release))
    ext.sort("source_id")
    ext = xio.subset_rows(ext, np.asarray(meta["source_id"]))   # ext covers all query stars
    assert np.array_equal(np.asarray(mask["source_id"]), np.asarray(meta["source_id"]))
    with h5py.File(xp, "r") as f:
        xp_ids = f["source_id"][:]
    sid = np.asarray(mask["source_id"])[sel]
    _, i_tab, rows = np.intersect1d(sid, xp_ids, return_indices=True)
    i_all = np.nonzero(sel)[0][i_tab]
    tab = {"bp_rp": np.asarray(mask["BP_RP_0"])[i_all], "mg": np.asarray(mask["M_G_0"])[i_all],
           "plx": np.asarray(meta[rel["plx_col"]], float)[i_all],
           "E": np.asarray(ext["E_param"], float)[i_all]}
    keep = tab["E"] < e_max
    tab = {k: v[keep] for k, v in tab.items()}
    rows = rows[keep]
    print(f"E_map < {e_max}: {keep.sum():,} of {len(keep):,} members kept")
    print(f"{len(rows):,} members with XP spectra")
    member_sid = xp_ids[rows]

    A = load_extinction_curve(xio.product("extinction_curve", args.release))
    used, S = accumulate(xp, rows, tab, A)
    groups = merge_cells_2d(used, S, n_min, hot_n, hot_c)
    nm = len(M_EDGES) - 1
    c_cent, m_cent = 0.5 * (C_EDGES[:-1] + C_EDGES[1:]), 0.5 * (M_EDGES[:-1] + M_EDGES[1:])

    n = np.array([S["n"][g].sum() for g in groups])
    t = Table()
    t["bp_rp"] = np.array([S["bp_rp"][g].sum() for g in groups]) / n
    t["mg"] = np.array([S["mg"][g].sum() for g in groups]) / n
    t["bp_rp_bin"] = np.round([c_cent[used[g] // nm].mean() for g in groups], 3)
    t["mg_bin"] = np.round([m_cent[used[g] % nm].mean() for g in groups], 3)
    t["bp_rp_width"] = np.array([len(np.unique(used[g] // nm)) for g in groups]) * (C_EDGES[1] - C_EDGES[0])
    t["mg_width"] = np.array([len(np.unique(used[g] % nm)) for g in groups]) * (M_EDGES[1] - M_EDGES[0])
    t["mean_flux"] = np.array([S["f"][g].sum(0) for g in groups]) / n[:, None]
    t["count"] = n.astype(int)
    shape, mean = template_covariances(S, groups, A)
    shape, capped = cap_scatter(shape, np.asarray(t["bp_rp"]), np.asarray(t["mg"]), n, cap)
    t["scatter_frac"] = shape.astype(np.float32)
    t["mean_cov_frac"] = mean.astype(np.float32)
    t.meta.update({"BOX": ",".join(f"{x:g}" for x in box), "HOTNMIN": hot_n, "HOTCOL": hot_c,
                   "SCATCAP": cap, "NCAPPED": len(capped), "MERGE": "2d", "N_MIN": n_min,
                   "NU0": NU0, "XPFILE": Path(xp).name, "MASK": Path(args.mask).name,
                   "MEMBERS": Path(args.members).name if args.members else "all", "EMAX": e_max})
    t.write(out, serialize_meta=True, compression="lzf", chunks=True, overwrite=args.overwrite)
    # members of the templates: those inside the CMD box
    ic, im = np.digitize(tab["bp_rp"], C_EDGES) - 1, np.digitize(tab["mg"], M_EDGES) - 1
    in_grid = (ic >= 0) & (ic < len(C_EDGES) - 1) & (im >= 0) & (im < nm)
    np.save(out.with_suffix(".members.npy"), np.sort(member_sid[in_grid]).astype(np.int64))
    print(f"wrote {out}: {len(t)} templates (n_min {n_min}, hot {hot_n}, cap {cap}: "
          f"{len(capped)} capped), "
          f"M_G {t['mg'].min():.2f} to {t['mg'].max():.2f}, {np.sum(t['bp_rp_width'] > 0.013)} wider than one cell; "
          f"{in_grid.sum():,} members in the grid ({out.with_suffix('.members.npy').name})")


if __name__ == "__main__":
    main()
