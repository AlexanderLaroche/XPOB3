"""
Member-level template-grid library for the rejection grid (r3.3; pipeline/09p, 09q, 09r).

Step 9 sums the member spectra per fine CMD cell in one pass over the XP file and keeps only the sums. To
reject members and rebuild templates without reading the XP file again, step 9p keeps every member's spectrum
in a member cache (one HDF5 file, rows in XP-file order):

    source_id, cell (= ic * nm + im, step 9's fine cells), half_step11 (0 = step 11's half A),
    bp_rp0, mg0, plx, E, flux (N, 60), cov_tri (N, 1830; upper triangle in np.triu_indices(60) order)
    as observed (float32, the XP file's values), the curve A (60,) and the cell edges C_EDGES, M_EDGES.

Members are dereddened with exp(+A E) and scaled to 10 pc with (100 / plx)^2 when read (iter_members), in
float64, as step 9 does. This module holds:

  - cell_sums / fold_halves: step-9 fine-cell sums of any subset of members, per step-11 half;
  - groups_of / raw_templates: step 9's 2D cell merge (n_min, hot n_min bluer than hot_colour) and the
    member-mean templates with step 9's shape scatter (grey + extinction directions projected out, PSD,
    shrunk to the global pool with nu0) and template-mean covariance;
  - local_scatter_pool: per template, the kernel-weighted, trace-median-scaled pool of its CMD neighbours'
    raw shape scatter (the template itself left out): the scatter of the rejection test, which a cell cannot
    inflate with its own outliers;
  - member_chi2: every member's chi2 against its own template with the fitter's covariance form
    C_i + kappa a^2 D F D (free amplitude and dE, Gauss-Newton; torch on the CPU, float64), leave-one-out
    corrected;
  - BANDS, band_of, kappa_of: the colour bands of the per-band kappa and its log interpolation at a
    template colour.

Sums run over member blocks in cache order, so the operations (and the rounding) do not depend on which
step calls them.
"""

from pathlib import Path

import h5py
import numpy as np

KAPPA0 = 0.02                       # the fitter's tcov_scale; calibrated grids store kappa_t and terms x kappa_t / KAPPA0
IU = np.triu_indices(60)
CW, MW = 0.012, 0.1                 # fine-cell size in (BP-RP)_0 and M_G,0 (merge distances in these units)
BANDS = np.array([-0.6, -0.35, -0.25, -0.09, 0.1, 0.3, 0.5, 1.01])    # colour bands of the rejection kappa


def band_of(c):
    """Colour band (index into BANDS) of (BP-RP)_0 values; outside values go to the end bands."""
    return np.clip(np.digitize(c, BANDS) - 1, 0, len(BANDS) - 2)


def kappa_of(col, kband):
    """kappa at template colours: log-linear interpolation of the per-band values at the band centres."""
    cen = 0.5 * (BANDS[1:] + BANDS[:-1])
    return np.exp(np.interp(col, cen, np.log(kband)))


# ---------------------------------------------------------------------------------------------------------------
# member cache
# ---------------------------------------------------------------------------------------------------------------
def member_table(cache):
    """Scalar member columns of the cache (dict of arrays) plus A, C_EDGES, M_EDGES, nm."""
    with h5py.File(cache, "r") as f:
        T = {k: f[k][:] for k in ("source_id", "cell", "half_step11", "bp_rp0", "mg0", "plx", "E")}
        T["A"], T["C_EDGES"], T["M_EDGES"] = f["A"][:], f["C_EDGES"][:], f["M_EDGES"][:]
        T["nm"] = int(f.attrs["nm"])
    T["cache"] = str(cache)
    return T


def iter_members(cache, sel=None, block=8192, cov=True):
    """Yield (rows, flux, C) of the cache in file order: dereddened, 10 pc, float64; rows = member indices.
    sel: boolean mask of members to return (blocks without any are skipped). C is None with cov=False."""
    with h5py.File(cache, "r") as f:
        N = f["flux"].shape[0]
        A, plx, E = f["A"][:], f["plx"][:], f["E"][:]
        for b0 in range(0, N, block):
            b1 = min(b0 + block, N)
            k = np.arange(b0, b1) if sel is None else b0 + np.nonzero(sel[b0:b1])[0]
            if len(k) == 0:
                continue
            sparse_read = len(k) < 0.15 * (b1 - b0)          # few rows: point selection instead of the whole slab
            fl = (f["flux"][k] if sparse_read else f["flux"][b0:b1][k - b0]).astype(float)
            g = (100.0 / plx[k]) ** 2
            e = np.exp(A[None, :] * E[k, None])
            fl = fl * g[:, None] * e
            C = None
            if cov:
                tri = (f["cov_tri"][k] if sparse_read else f["cov_tri"][b0:b1][k - b0]).astype(float)
                C = np.empty((len(k), 60, 60))
                C[:, IU[0], IU[1]] = tri
                C[:, IU[1], IU[0]] = tri
                C *= (g ** 2)[:, None, None] * e[:, :, None] * e[:, None, :]
            yield k, fl, C


# ---------------------------------------------------------------------------------------------------------------
# cell sums and templates
# ---------------------------------------------------------------------------------------------------------------
def cell_sums(T, keep, block=8192, log=None):
    """Step-9 fine-cell sums of the members `keep` per step-11 half: slot_id = cell * 2 + half (0 = A),
    n, f, ff, C, mg, bp_rp, E (only the slots that have members)."""
    from scipy import sparse
    slot_id = T["cell"].astype(np.int64) * 2 + T["half_step11"]
    used = np.unique(slot_id[keep])
    slot = np.searchsorted(used, slot_id)
    K, L = len(used), 60
    S = {"n": np.zeros(K), "f": np.zeros((K, L)), "ff": np.zeros((K, L, L)), "C": np.zeros((K, L, L)),
         "mg": np.zeros(K), "bp_rp": np.zeros(K), "E": np.zeros(K)}
    for i, (k, fl, C) in enumerate(iter_members(T["cache"], keep, block)):
        M = sparse.csr_matrix((np.ones(len(k)), (slot[k], np.arange(len(k)))), shape=(K, len(k)))
        S["n"] += M @ np.ones(len(k))
        S["f"] += M @ fl
        S["ff"] += (M @ (fl[:, :, None] * fl[:, None, :]).reshape(len(k), -1)).reshape(K, L, L)
        S["C"] += (M @ C.reshape(len(k), -1)).reshape(K, L, L)
        S["mg"] += M @ T["mg0"][k]
        S["bp_rp"] += M @ T["bp_rp0"][k]
        S["E"] += M @ T["E"][k]
        if log and i % 40 == 0:
            log(f"    sums: {k[-1]:,}/{len(keep):,}")
    S["slot_id"] = used
    return S


def subtract_sums(S_all, R):
    """Sums of all members minus the sums R of a subset (same layout); slots left empty are dropped."""
    out = {k: v.copy() for k, v in S_all.items()}
    j = np.searchsorted(S_all["slot_id"], R["slot_id"])
    assert np.array_equal(S_all["slot_id"][j], R["slot_id"])
    for k in ("n", "f", "ff", "C", "mg", "bp_rp", "E"):
        out[k][j] -= R[k]
    ok = out["n"] > 0.5
    return {k: v[ok] for k, v in out.items()}


def fold_halves(S, halves=(0, 1), nm=110):
    """Sums per fine cell over the chosen step-11 halves. Returns (used cells, sums dict)."""
    sid = S["slot_id"]
    cell = sid // 2
    keep = np.ones(len(sid), bool)
    keep &= np.isin(sid % 2, halves)
    used, inv = np.unique(cell[keep], return_inverse=True)
    out = {}
    for k in ("n", "f", "ff", "C", "mg", "bp_rp", "E"):
        v = S[k][keep]
        o = np.zeros((len(used),) + v.shape[1:])
        np.add.at(o, inv, v)
        out[k] = o
    return used, out


def groups_of(S, nmin=25, hot_nmin=10, hot_colour=-0.25):
    """Step 9's 2D merge of fine cells: every group with fewer members than its n_min (hot_nmin bluer than
    hot_colour at the group's centroid colour) is merged, smallest first, into its nearest group (count-weighted
    label centroids in cell units CW, MW; 16 nearest candidates, one sweep per tree rebuild). Nothing is
    dropped. Returns lists of indices into the sums, sorted by first index."""
    from scipy.spatial import cKDTree

    def need(g):
        return hot_nmin if gx[g][0] * CW < hot_colour else nmin
    n = S["n"].astype(float)
    xy = np.stack([S["bp_rp"] / n / CW, S["mg"] / n / MW], 1)
    groups = {i: [i] for i in range(len(n))}
    gn = {i: n[i] for i in groups}
    gx = {i: xy[i] for i in groups}
    while True:
        small = sorted((g for g in groups if gn[g] < need(g)), key=lambda g: (gn[g], g))
        if not small or len(groups) == 1:
            break
        keys = np.array(sorted(groups))
        tree = cKDTree(np.array([gx[g] for g in keys]))
        touched, merged = set(), 0
        for g in small:
            if g in touched or gn[g] >= need(g):
                continue
            _, nb = tree.query(gx[g], k=min(16, len(keys)))
            tgt = next((int(keys[j]) for j in np.atleast_1d(nb) if keys[j] != g and keys[j] in groups
                        and keys[j] not in touched), None)
            if tgt is None:
                continue
            tot = gn[g] + gn[tgt]
            gx[tgt] = (gx[g] * gn[g] + gx[tgt] * gn[tgt]) / tot
            gn[tgt] = tot
            groups[tgt] += groups.pop(g)
            touched.update((g, tgt))
            merged += 1
        if merged == 0:
            break
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def raw_templates(used, S, groups, A, nu0, nm=110, C_EDGES=None, M_EDGES=None):
    """Member-mean templates of the groups, as step 9 (dict of arrays): n, bp_rp, mg, mean_flux, bp_rp_bin,
    mg_bin, bp_rp_width, mg_width; scatter = step 9's shape scatter (grey + extinction projected out, PSD, shrunk
    to the GLOBAL pool with weight (n-1)/(n-1+nu0)); scatter_raw = the same before the pool shrinkage;
    mean_cov = member covariance / n (fractional). The scatter cap of step 9 is not applied here."""
    n = np.array([S["n"][g].sum() for g in groups])
    G = {"n": n, "bp_rp": np.array([S["bp_rp"][g].sum() for g in groups]) / n,
         "mg": np.array([S["mg"][g].sum() for g in groups]) / n,
         "mean_flux": np.array([S["f"][g].sum(0) for g in groups]) / n[:, None]}
    if C_EDGES is not None:
        cc, mc = 0.5 * (C_EDGES[:-1] + C_EDGES[1:]), 0.5 * (M_EDGES[:-1] + M_EDGES[1:])
        G["bp_rp_bin"] = np.round([cc[used[g] // nm].mean() for g in groups], 3)
        G["mg_bin"] = np.round([mc[used[g] % nm].mean() for g in groups], 3)
    G["bp_rp_width"] = np.array([len(np.unique(used[g] // nm)) for g in groups]) * CW
    G["mg_width"] = np.array([len(np.unique(used[g] % nm)) for g in groups]) * MW
    L = len(A)
    Q, _ = np.linalg.qr(np.stack([np.ones(L), A], 1))
    P = np.eye(L) - Q @ Q.T
    shape, mean = [], []
    for g in groups:
        ng = S["n"][g].sum()
        m = S["f"][g].sum(0) / ng
        mm = np.outer(m, m)
        cov = (S["ff"][g].sum(0) - ng * mm) / max(ng - 1, 1)
        mean.append(cov / ng / mm)
        frac = P @ ((cov - S["C"][g].sum(0) / ng) / mm) @ P
        ev, U = np.linalg.eigh(0.5 * (frac + frac.T))
        shape.append((U * np.clip(ev, 0, None)) @ U.T)
    shape, mean = np.array(shape), np.array(mean)
    w = n - 1
    pool = np.tensordot(w, shape, 1) / w.sum()
    a = w / (w + nu0)
    G["scatter_raw"] = shape
    G["scatter"] = a[:, None, None] * shape + (1 - a)[:, None, None] * pool
    G["mean_cov"] = mean
    return G


def template_index(used, groups, cells):
    """Template (group) index of members given their fine cell; -1 if the cell is in no group."""
    m = np.full(int(used.max()) + 2, -1)
    for t, g in enumerate(groups):
        m[used[g]] = t
    c = np.clip(cells, 0, len(m) - 1)
    return np.where(cells <= used.max(), m[c], -1)


def local_scatter_pool(G, hm=0.4, n_ref=10, min_nb=3):
    """Leave-self-out LOCAL scatter of every template from its CMD neighbours: kernel weights (Gaussian, sd hm in
    M_G and hc(colour) = 0.06 / 0.03 / 0.015 mag bluer than -0.30 / -0.15 / redder; cut at 3 sd) times
    min(n, 4 n_ref), the template itself and templates with a non-positive pixel excluded; the pool is the
    weighted mean of the neighbours' raw scatter matrices each normalised to its trace, times the weighted median
    trace (one outlier neighbour cannot inflate it). Returns (scatter_pool (M, L, L), ok (M,)); ok = False where
    fewer than min_nb neighbours or a total weight below n_ref (the pool there is the template's own raw scatter)."""
    col, mg, n = G["bp_rp"], G["mg"], G["n"]
    Sc = G["scatter_raw"]
    tr = np.trace(Sc, axis1=1, axis2=2)
    M = len(col)

    def hc_fn(c):
        return np.where(c < -0.30, 0.06, np.where(c < -0.15, 0.03, 0.015))
    sc_p, ok = Sc.copy(), np.zeros(M, bool)
    good = (G["mean_flux"] > 0).all(1)
    for t in range(M):
        if not good[t]:
            continue
        hc = float(hc_fn(col[t]))
        dm, dc = mg - mg[t], col - col[t]
        k = np.exp(-0.5 * ((dm / hm) ** 2 + (dc / hc) ** 2))
        k[t] = 0.0
        k[~good] = 0.0
        k[(np.abs(dm) > 3 * hm) | (np.abs(dc) > 3 * hc)] = 0.0
        w = k * np.minimum(n, 4 * n_ref)
        j = np.nonzero(w > 0)[0]
        if len(j) < min_nb or w[j].sum() < n_ref:
            continue
        wj = w[j]
        tj = tr[j]
        o = np.argsort(tj)
        cw = np.cumsum(wj[o]) / wj.sum()
        med = tj[o][np.searchsorted(cw, 0.5)]
        shp = np.tensordot(wj / np.maximum(tj, 1e-30), Sc[j], 1) / wj.sum()
        sc_p[t] = shp * med
        ok[t] = True
    return sc_p, ok


# ---------------------------------------------------------------------------------------------------------------
# member chi2 against a template set
# ---------------------------------------------------------------------------------------------------------------
def member_chi2(T, tmpl_of_member, mean_flux, F, sel=None, kappa=KAPPA0, leverage=None, n_gn=2, block=8192, log=None,
                threads=12, logdet=True):
    """chi2 (dof 58) of each selected member against ITS template: free amplitude and dE (exact exp(-A dE), n_gn
    Gauss-Newton steps), covariance C_i + kappa a^2 D F D with D = diag(model / a), F the template's fractional
    covariance (scatter + mean_cov; used in float32, as stored in a grid), as the fitter's refinement (torch on
    the CPU, float64). kappa: scalar or (M,) per template. leverage (N,): the member's weight in its own template
    mean (1 / n); chi2 is divided by (1 - leverage)^2 (leave-one-out). Returns (chi2 (N,) NaN where not selected
    or failed, a (N,), dE (N,), ldiff (N,) = ln det C_k - ln det C, so that ln L = -(chi2 + ldiff) / 2 up to a
    per-member constant; NaN with logdet=False)."""
    import torch
    torch.set_num_threads(threads)
    A = torch.as_tensor(T["A"])
    N = len(T["cell"])
    chi2, amp, dEo, ldf = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    mf = torch.as_tensor(np.asarray(mean_flux, float))
    Ft = torch.as_tensor(np.asarray(F, np.float32))
    kap = torch.as_tensor(np.broadcast_to(np.asarray(kappa, float), (len(mean_flux),)).copy())
    for i, (k, f, C) in enumerate(iter_members(T["cache"], sel, block)):
        t = torch.as_tensor(tmpl_of_member[k])
        f, C = torch.as_tensor(f), torch.as_tensor(C)
        m0, Fk = mf[t], Ft[t].double() * kap[t][:, None, None]
        a, dE = torch.ones(len(k), dtype=torch.float64), torch.zeros(len(k), dtype=torch.float64)
        bad = torch.zeros(len(k), dtype=torch.bool)
        for it in range(n_gn + 1):
            m = m0 * torch.exp(-A[None, :] * dE[:, None])
            Ck = C + (a * a)[:, None, None] * m[:, :, None] * Fk * m[:, None, :]
            Lk, info = torch.linalg.cholesky_ex(Ck)
            bad |= info != 0
            Lk = torch.where((info != 0)[:, None, None], torch.eye(60, dtype=torch.float64)[None] * 1e30, Lk)
            J = torch.stack([m, -A[None, :] * a[:, None] * m], -1)
            r = f - a[:, None] * m
            y = torch.linalg.solve_triangular(Lk, torch.cat([r[..., None], J], -1), upper=False)
            rw, Jw = y[..., 0], y[..., 1:]
            if it == n_gn:
                break
            H = Jw.transpose(-1, -2) @ Jw
            g = (Jw.transpose(-1, -2) @ rw[..., None])[..., 0]
            st = torch.linalg.solve(H + 1e-12 * torch.eye(2, dtype=torch.float64)[None]
                                    * torch.diagonal(H, dim1=-2, dim2=-1).sum(-1)[:, None, None], g[..., None])[..., 0]
            st = torch.nan_to_num(st, nan=0.0)
            a = (a + st[:, 0]).clamp(0.05, 20.0)
            dE = (dE + st[:, 1]).clamp(-3.0, 3.0)
        if logdet:
            L0, info0 = torch.linalg.cholesky_ex(C)
            ld = 2.0 * (torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(-1)
                        - torch.log(torch.diagonal(L0, dim1=-2, dim2=-1)).sum(-1)).masked_fill(bad | (info0 != 0), float("nan"))
            ldf[k] = ld.numpy()
        c2 = (rw * rw).sum(1).masked_fill(bad, float("nan")).numpy()
        if leverage is not None:
            c2 = c2 / (1.0 - np.clip(leverage[k], 0.0, 0.9)) ** 2
        chi2[k], amp[k], dEo[k] = c2, a.numpy(), dE.numpy()
        if log and i % 20 == 0:
            log(f"    chi2: {k[-1]:,}/{N:,}")
    return chi2, amp, dEo, ldf


def cache_path(path):
    """The member cache as a Path, with a clear error when step 9p has not been run."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"member cache {p} not found: run pipeline/09p_member_cache.py first")
    return p
