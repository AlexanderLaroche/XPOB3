"""
Held-out members and detection criteria, for the empirical false-positive
null (pipeline/11_holdout_null.py), real-spectrum injections
(pipeline/12_inject_real.py) and thresholds (pipeline/13_thresholds.py).

Why held-out members: injections built from the grid's own templates with the
fitter's own noise model only test the fitter, while real spectra deviate from
the templates in ways no synthetic spectrum does. Single-MS members that the
grid never saw carry every real deviation (extinction-curve shape, XP
calibration, intrinsic SED diversity, template-mean errors), so their
detection rate is the real false-positive rate -- an upper bound, since
members still contain unresolved binaries (RUWE and non_single_star cuts
remove only some).
"""

from pathlib import Path

import numpy as np

GOF_MIN = 1e-3          # chi2 survival probability of the best model
SECFRAC_MIN = 0.10      # fainter component's flux share (fitter screen floor)
NDOF = {"ms": 58, "msms": 57}    # = fit header NDOF_*
MODELS = ("ms", "msms")


def hash_u64(source_id, seed=0):
    """splitmix64 of (source_id + seed): a reproducible, well-mixed per-star key."""
    x = (np.asarray(source_id, np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15))
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def run_paths(release, seed, run_dir=None):
    """Files of a holdout run (steps 11-14): runs/<release>/holdout_s<seed>/ unless run_dir is given."""
    from .io import ROOT
    run = Path(run_dir) if run_dir else ROOT / f"runs/{release}/holdout_s{seed}"
    return {"run": run, "A": run / "members_A.npy", "B": run / "members_B.npy",
            "grid": run / "ms_grid_holdA.h5", "grid_cal": run / "ms_grid_holdA_cal.h5",
            "null": run / "null.fits", "inject": run / "inject.fits",
            "thresholds": run / "thresholds.json", "gof_ref": run / "gof_ref.npz"}


# Step 9's fine CMD cells (also used by 7d, 7g, 8b, 8c and 11): 0.012 x 0.1 mag
C_STEP, M_STEP = 0.012, 0.1


def box_edges(box):
    """Fine-cell edges for a CMD box (c0, c1, m0, m1) in the C_STEP x M_STEP cells (release key ms_grid_box)."""
    c0, c1, m0, m1 = (float(x) for x in box)
    nc, nm = int(round((c1 - c0) / C_STEP)), int(round((m1 - m0) / M_STEP))
    return np.round(c0 + C_STEP * np.arange(nc + 1), 6), np.round(m0 + M_STEP * np.arange(nm + 1), 6)


def grid_edges(release):
    """The release's fine-cell edges (steps 9 and 11 must stratify / bin identically)."""
    from .io import RELEASES
    return box_edges(RELEASES[release]["ms_grid_box"])


def fine_cell(c, mg, c_edges, m_edges):
    """Step-9 fine-cell index ic * nm + im of each star; -1 outside the c_edges x m_edges box."""
    nm = len(m_edges) - 1
    ic, im = np.digitize(c, c_edges) - 1, np.digitize(mg, m_edges) - 1
    inside = (ic >= 0) & (ic < len(c_edges) - 1) & (im >= 0) & (im < nm)
    return np.where(inside, ic.astype(np.int64) * nm + im, -1)


def cap_per_cell(source_id, cell, cap, seed):
    """
    Boolean "kept" per star: in each cell (>= 0; -1 = outside, never kept) the `cap` stars with the
    smallest hash_u64(source_id, seed), so the choice does not depend on row order (steps 7d, 7g, 8c).
    """
    idx = np.flatnonzero(np.asarray(cell) >= 0)
    order = idx[np.lexsort((hash_u64(np.asarray(source_id)[idx], seed), np.asarray(cell)[idx]))]
    cs = np.asarray(cell)[order]
    start = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
    rank = np.arange(len(cs)) - np.repeat(start, np.diff(np.r_[start, len(cs)]))
    keep = np.zeros(len(cell), bool)
    keep[order[rank < cap]] = True
    return keep


def split_halves(source_id, bp_rp0, mg0, c_edges, m_edges, seed=0):
    """
    Boolean "in half A" per member, stratified by the grid's fine CMD cells
    (step 09's C_EDGES x M_EDGES): within a cell, members are ordered by
    hash_u64 and alternate A, B, A, ... (A gets the odd one out), so every cell
    keeps members in A and the split does not depend on row order.
    """
    nm = len(m_edges) - 1
    ic = np.clip(np.digitize(bp_rp0, c_edges) - 1, -1, len(c_edges) - 1)
    im = np.clip(np.digitize(mg0, m_edges) - 1, -1, nm)
    cell = ic.astype(np.int64) * (nm + 2) + im          # out-of-grid stars get their own cells
    h = hash_u64(source_id, seed)
    order = np.lexsort((h, cell))
    c_sorted = cell[order]
    start = np.r_[0, np.flatnonzero(np.diff(c_sorted)) + 1]
    rank = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    in_a = np.empty(len(order), bool)
    in_a[order] = rank % 2 == 0
    return in_a


def apply_kappa(grid, cal_meta, kappa0=None):
    """
    The per-colour kappa calibration of step 09b (stored in a calibrated grid's
    metadata as KAPBANDS / KAPEDGES / KAPPA0) applied to another grid built the
    same way (e.g. from half the members): both covariance terms times
    kappa_t / kappa0, kappa_t interpolated in log at the template's colour
    label (step 09b writes its grid with this function). KAPBANDS / KAPEDGES: comma-separated strings (header
    cards) or arrays. Returns a new Table.
    """
    from astropy.table import Table

    def arr(v):
        return np.array([float(x) for x in v.split(",")]) if isinstance(v, str) else np.asarray(v, float)
    kband, edges = arr(cal_meta["KAPBANDS"]), arr(cal_meta["KAPEDGES"])
    kappa0 = float(cal_meta["KAPPA0"]) if kappa0 is None else kappa0
    lab = np.asarray(grid["bp_rp"], float)
    centres = 0.5 * (edges[1:] + edges[:-1])
    kt = np.exp(np.interp(lab, centres, np.log(kband)))
    # contiguous native-endian columns (torch.as_tensor rejects astropy's strided views)
    t = Table({c: np.ascontiguousarray(np.asarray(grid[c]).astype(np.asarray(grid[c]).dtype.newbyteorder("=")))
               for c in grid.colnames})
    t.meta.update(grid.meta)
    s = (kt / kappa0).astype(np.float32)[:, None, None]
    t["scatter_frac"] = np.ascontiguousarray(np.asarray(grid["scatter_frac"], np.float32) * s)
    t["mean_cov_frac"] = np.ascontiguousarray(np.asarray(grid["mean_cov_frac"], np.float32) * s)
    t["kappa"] = kt.astype(np.float64)
    t.meta.update({k: cal_meta[k] for k in ("KAPPA0", "KAPBANDS", "KAPEDGES") if k in cal_meta})
    t.meta["KAPCAL"] = "per-colour, applied from the full grid's 09b calibration"
    return t


def classify(t, gof_p=None):
    """
    From a fit table: best model by evidence, GOF p of the best model, the log10
    evidence ratio of MS+MS vs single MS, and the secondary flux fraction.
    gof_p: replaces the chi2 p-value (e.g. cross_half_gof's empirical p),
    so detection uses the same GOF as xpob.select --gof-ref.
    Returns (best (N,) str, gof_p, odds, secfrac).
    """
    from scipy.stats import chi2 as chi2d

    def col(name):
        c = t[name]
        return np.asarray(c.filled(np.nan) if hasattr(c, "filled") else c, float)
    Z = np.vstack([col(f"{m}_lnZ_model") for m in MODELS])
    Z = np.where(np.isfinite(Z), Z, -np.inf)
    k = np.argmax(Z, 0)
    best = np.array(MODELS)[k]
    best[~np.isfinite(Z.max(0))] = "none"
    x2 = np.vstack([col(f"{m}_chi2") for m in MODELS])[k, np.arange(len(k))]
    dof = np.array([NDOF[m] for m in MODELS])[k]
    gof = chi2d.sf(x2, dof) if gof_p is None else np.asarray(gof_p, float)
    odds = (col("msms_lnZ_model") - col("ms_lnZ_model")) / np.log(10)
    return best, gof, odds, col("msms_secfrac")


def best_chi2_npar(t):
    """chi2 and parameter count (60 - NDOF) of each star's best model (by evidence)."""
    def col(name):
        c = t[name]
        return np.asarray(c.filled(np.nan) if hasattr(c, "filled") else c, float)
    Z = np.vstack([col(f"{m}_lnZ_model") for m in MODELS])
    k = np.argmax(np.where(np.isfinite(Z), Z, -np.inf), 0)
    x2 = np.vstack([col(f"{m}_chi2") for m in MODELS])[k, np.arange(len(k))]
    return x2, 60 - np.array([NDOF[m] for m in MODELS])[k]


def map_colour_g(sid, release):
    """Step-7 (map E, 20 kK blackbody A_X) (BP-RP)_0, observed BP-RP and G for sorted source ids: the colour
    xpob.select's bp_rp0 and the empirical GOF reference (step 14) use."""
    from astropy.table import Table
    from . import io as xio
    meta = xio.subset_rows(xio.read_table(xio.product("xp_metadata", release),
                                          ["phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]), sid)
    A = xio.subset_rows(Table.read(xio.product("A_X", release)), sid)
    g = np.asarray(meta["phot_g_mean_mag"], float)
    bp_rp = np.asarray(meta["phot_bp_mean_mag"], float) - np.asarray(meta["phot_rp_mean_mag"], float)
    return bp_rp - (np.asarray(A["A_BP"], float) - np.asarray(A["A_RP"], float)), bp_rp, g


def cross_half_gof(null, null_colour, null_g, eval_tab, eval_key, eval_colour, eval_g, seed=0):
    """
    Empirical GOF p (xpob.gof) of eval_tab's best-model chi2, out of sample:
    the null (held-out B members' single-MS chi2) is split in two by
    hash_u64(source_id, seed + 1) parity, a reference is built from each half,
    and each evaluated star is ranked against the half NOT containing its key
    (its own source_id for the null; the base star for injections). Ranking
    B against a reference that contains the star itself would be near-identity.
    """
    from .gof import build_reference, empirical_p

    def col(t, name):
        c = t[name]
        return np.asarray(c.filled(np.nan) if hasattr(c, "filled") else c, float)
    nsid = np.asarray(null["source_id"], np.int64)
    half = (hash_u64(nsid, seed + 1) & np.uint64(1)).astype(bool)
    x2_ms = col(null, "ms_chi2")
    refs = [build_reference(x2_ms[half == h], null_colour[half == h], null_g[half == h])
            for h in (False, True)]
    key_half = (hash_u64(np.asarray(eval_key, np.int64), seed + 1) & np.uint64(1)).astype(bool)
    x2, npar = best_chi2_npar(eval_tab)
    p = np.full(len(x2), np.nan)
    for h in (False, True):
        m = key_half == h                       # rank against the other half
        p[m] = empirical_p(x2[m], npar[m], eval_colour[m], eval_g[m], refs[int(not h)])
    return p


def detected(T, best, gof, odds, secfrac):
    """Detected as MS+MS at threshold T: best == msms, log10 Z_MSMS/Z_MS > T, GOF ok,
    secondary flux share >= SECFRAC_MIN."""
    with np.errstate(invalid="ignore"):
        return (best == "msms") & (odds > T) & (gof >= GOF_MIN) & (secfrac >= SECFRAC_MIN)
