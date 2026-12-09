"""
Empirical goodness of fit: the chi2 of a fit ranked against the single-MS chi2
of held-out template members (step 11's half B, fitted with the half-A grid) in
the same (BP-RP)_0 x G cell.

chi2_MS of single stars is not chi2_58: it is too large at G < 10, too narrow
at the low end at G 10-12 with a heavy tail, and close to chi2_58 only at
G > 14. A theoretical p-value therefore rejects a large share of clean
single-star fits at p < 1e-3.

  p_emp = (#{ref chi2 >= chi2'} + 1) / (n_ref + 1),  chi2' = chi2 + (n_par - 2)

The n_par shift puts 3-parameter (pair) fits on the 2-parameter (single-MS)
reference at equal expected chi2. Cells are widened in G (both sides), then
in colour, until they hold >= n_min reference stars, so p_emp resolves 1e-3. Colours and G
outside the edges fall in the open outer bins.

The members include unresolved binaries, so the reference tail is heavier than
for true singles: p_emp is conservative (fewer rejections), which is the
intended behaviour for a vetting criterion ("as good a fit as a typical
template member of this colour and brightness").
"""

from pathlib import Path

import numpy as np

C_EDGES = np.array([-0.35, -0.2, -0.1, 0.0, 0.15, 0.3, 0.6])     # interior; outer bins open
G_EDGES = np.array([8.0, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])
N_MIN = 2000
NPAR_MS = 2


def _cells(bp_rp0, g, c_edges, g_edges):
    return np.digitize(bp_rp0, c_edges), np.digitize(g, g_edges)


def build_reference(chi2_ms, bp_rp0, g, c_edges=C_EDGES, g_edges=G_EDGES, n_min=N_MIN):
    """Sorted reference chi2 per cell (widened in G, then colour, to >= n_min). Returns a dict for save/empirical_p."""
    ok = np.isfinite(chi2_ms) & np.isfinite(bp_rp0) & np.isfinite(g)
    x, ic, ig = chi2_ms[ok], *_cells(bp_rp0[ok], g[ok], c_edges, g_edges)
    nc, ng = len(c_edges) + 1, len(g_edges) + 1
    z = lambda: np.zeros((nc, ng), np.int64)
    vals, off, n, glo, ghi, clo, chi = [], np.zeros(nc * ng + 1, np.int64), z(), z(), z(), z(), z()
    for i in range(nc):
        for j in range(ng):
            # widen in G first (same colour), then in colour as well, until >= n_min
            a, b, lo, hi = i, i + 1, j, j + 1
            sel = lambda: (ic >= a) & (ic < b) & (ig >= lo) & (ig < hi)
            while sel().sum() < n_min and (lo > 0 or hi < ng):
                lo, hi = max(lo - 1, 0), min(hi + 1, ng)
            while sel().sum() < n_min and (a > 0 or b < nc):
                a, b = max(a - 1, 0), min(b + 1, nc)
            r = np.sort(x[sel()])
            vals.append(r)
            n[i, j], glo[i, j], ghi[i, j], clo[i, j], chi[i, j] = len(r), lo, hi, a, b
            off[i * ng + j + 1] = off[i * ng + j] + len(r)
    return {"c_edges": np.asarray(c_edges, float), "g_edges": np.asarray(g_edges, float),
            "values": np.concatenate(vals) if vals else np.zeros(0), "offsets": off,
            "n": n, "g_lo": glo, "g_hi": ghi, "c_lo": clo, "c_hi": chi, "n_min": np.int64(n_min)}


def empirical_p(chi2, n_par, bp_rp0, g, ref):
    """Upper-tail empirical p of chi2 (+ n_par - 2) in the star's cell; NaN where undefined."""
    chi2 = np.asarray(chi2, float) + (np.asarray(n_par, float) - NPAR_MS)
    ic, ig = _cells(np.asarray(bp_rp0, float), np.asarray(g, float), ref["c_edges"], ref["g_edges"])
    ng = len(ref["g_edges"]) + 1
    cell = ic * ng + ig
    p = np.full(len(chi2), np.nan)
    ok = np.isfinite(chi2) & np.isfinite(bp_rp0) & np.isfinite(g)
    for c in np.unique(cell[ok]):
        r = ref["values"][ref["offsets"][c]:ref["offsets"][c + 1]]
        if len(r) == 0:
            continue
        m = ok & (cell == c)
        p[m] = (len(r) - np.searchsorted(r, chi2[m], side="left") + 1) / (len(r) + 1)
    return p


def save_reference(ref, path, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **ref, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})


def load_reference(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
