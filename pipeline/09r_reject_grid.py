"""
Step 9r: the MS template grid with iterated own-template member rejection and per-band kappa (r3.3).

Step 9 averages every member of a group of CMD cells. A few members that are not single main-sequence stars
like their neighbours (unresolved binaries, Be stars, bad spectra or extinction) inflate their template's
scatter, and a template with a large scatter fits everything: it attracts stars it should not. This step
removes such members, from the member cache of step 9p:

  1. Templates as step 9: fine-cell sums of the kept members, the 2D merge (the release's ms_grid_nmin,
     ms_grid_nmin_hot bluer than ms_grid_hot_colour), member means, step 9's shape scatter shrunk to the
     global pool (nu0 of step 9) and the template-mean covariance. --build A uses only step 11's half A.
  2. Rejection test. Every build member's chi2 against its own template (free amplitude and dE, as the
     fitter; xpob.gridlib.member_chi2) with the covariance C_i + KAPPA0 a^2 D F D, where F is NOT the template's
     own scatter but the LOCAL pool of its CMD neighbours' scatter (xpob.gridlib.local_scatter_pool, kernel sd
     0.4 mag in M_G) plus the template-mean term, and chi2 is divided by (1 - 1/n)^2 for kept members (leave one
     out): a cell cannot hide its outliers behind the scatter they inflate. A member is rejected when
     chi2 / median > R (--reject; 3 for r3.3), the median taken over the build members of its colour band
     (xpob.gridlib.BANDS) and E bin (EBINS; the band's median where a colour-E group has fewer than 20), since
     the typical chi2 grows with E (extinction-curve mismatch).
  3. Templates are rebuilt from the kept members and the test is repeated on ALL build members (rejected ones
     can come back) until fewer than --tol of them change state (at most --max-iter rounds).
  4. The final grid: templates of the kept members, step 9's scatter cap (ms_grid_scatter_cap), and kappa per
     colour band (log-interpolated at the template colour, xpob.gridlib.kappa_of) set by damped multiplicative
     updates so that the median chi2 of up to 6000 kept build members per band (random, seed 11) equals the
     median the SAME members have against the reference grid (step 9q). The typical template covariance keeps
     the reference's size; only its distribution over templates changes. No floor on kappa.
  5. --tcov d8 (r3.4; D8; Paper I Sec. 3.2, App. B): the fitter's template covariance becomes kappa_t S_t + M_t instead of
     kappa_t (S_t + M_t): kappa scales the member scatter S only, the template-mean uncertainty M (member
     covariance / n) enters with weight 1. Steps 1-3 (rejection) do not involve kappa and are unchanged; step 4
     first calibrates kappa in the old form (as above), then recalibrates it in the D8 form on the same members
     and targets, starting from the old-form kappa (up to 8 damped updates, stop within 0.5%, kappa >= 1e-5; as
     the research build analysis/catalog/attr_fix/build_d8.py). The fitter multiplies the grid's
     scatter_frac + mean_cov_frac by KAPPA0, so the D8 CAL file stores scatter_frac = S kappa_t / KAPPA0 and
     mean_cov_frac = M / KAPPA0 (both from the RAW file's float32 values): no fitter change. Default: the
     release's ms_grid_tcov (None = the old form, r33).

    python pipeline/09r_reject_grid.py --release r33 --reject 3 [--build all|A] [--tcov old|d8] [--cache ...]
        [--chi2-ref ...] [--out RAW.h5] [--out-cal CAL.h5] [--threads 16] [--overwrite]

Outputs (defaults: --build all -> the release's ms_grid and ms_grid_cal; --build A -> step 11's
runs/<release>/holdout_s0/ms_grid_holdA.h5 and ms_grid_holdA_cal.h5, which step 11 then uses as they are):
    RAW.h5                 step 9's columns (bp_rp, mg, bp_rp_bin, mg_bin, bp_rp_width, mg_width, mean_flux,
                           count, scatter_frac, mean_cov_frac)
    CAL.h5                 the same with both covariance terms x kappa_t / KAPPA0 and a float64 kappa column
                           (meta KAPPA0, KAPBANDS, KAPEDGES, as step 9b's grids); --tcov d8: scatter x kappa_t / KAPPA0,
                           mean_cov / KAPPA0, meta TCOVFORM and KAPBOLD (the old-form kappa bands)
    <RAW stem>.members.npy, .rejected.npy   sorted source_ids of the kept and the rejected build members
    <RAW stem>.reject.npz  per cache row: rejected, chi2 and ldiff under the final grid, template, kappa_bands
    <RAW stem>.reject.json the rejection history and per-band table (with --build A also the held-out half B)
Then step 9c (09c_template_labels.py CAL.h5) for the template masses. CPU only; about 50 min for 1.6M members
(25 min for half A), each round one pass over the cache.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import gridlib as gl  # noqa: E402
from xpob import io as xio  # noqa: E402
from xpob.holdout import run_paths  # noqa: E402

EBINS = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.66])    # E bins of the rejection medians
POOL_HM = 0.4             # sd in M_G of the local scatter pool's kernel
POOL_NREF = 10            # minimum kernel-weighted neighbour members of a local pool
GROUP_NMIN = 20           # members of a colour-E group for its own median
KAPPA_SUB = 6000          # kept build members per band in the kappa calibration
KAPPA_SEED = 11
KAPPA_ITER = 4            # damped updates of the kappa calibration (as the r3.3 build; stops early within 1%)
D8_ITER, D8_TOL, D8_KMIN = 8, 0.005, 1e-5     # the D8 recalibration (as build_d8.py)
TCOV_FORMS = {"old": "kappa_t (S_t + M_t)", "d8": "kappa_t S_t + M_t (D8)"}
STEP9 = None              # pipeline/09_ms_grid.py (NU0, cap_scatter), loaded in main


def _load(name, file):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def templates(T, S, halves, recipe, need_pool=False):
    """Templates of the members in the sums S (halves of step 11 folded), step 9's cap applied to `scatter`, and
    each member's template (members of cells without a template: the nearest template label). With need_pool,
    also F_test = local scatter pool (where defined, else the template's own scatter, before the cap) + mean_cov."""
    from scipy.spatial import cKDTree
    used, S2 = gl.fold_halves(S, halves, nm=T["nm"])
    groups = gl.groups_of(S2, recipe["nmin"], recipe["hot_nmin"], recipe["hot_colour"])
    G = gl.raw_templates(used, S2, groups, T["A"], STEP9.NU0, T["nm"], T["C_EDGES"], T["M_EDGES"])
    F_test = None
    if need_pool:
        sc_p, ok = gl.local_scatter_pool(G, POOL_HM, n_ref=POOL_NREF)
        F_test = np.where(ok[:, None, None], sc_p, G["scatter"]) + G["mean_cov"]
    G["scatter"], capped = STEP9.cap_scatter(G["scatter"], G["bp_rp"], G["mg"], G["n"], recipe["cap"])
    tm = gl.template_index(used, groups, T["cell"])
    miss = tm < 0
    if miss.any():
        tree = cKDTree(np.stack([G["bp_rp"] / gl.CW, G["mg"] / gl.MW], 1))
        tm[miss] = tree.query(np.stack([T["bp_rp0"][miss] / gl.CW, T["mg0"][miss] / gl.MW], 1))[1]
    return G, tm, miss, len(capped), F_test


def kept_sums(T, keep, S_all):
    """Cell sums of the kept members = all-member sums minus the sums of the others (only they are read)."""
    if keep.all():
        return S_all
    return gl.subtract_sums(S_all, gl.cell_sums(T, ~keep))


def calibrate_kappa(T, G, tm, lev, sub, kband, target, threads, n_it=KAPPA_ITER):
    """Per-band kappa so that the median chi2 of the members `sub` matches target per band."""
    b = gl.band_of(T["bp_rp0"])
    F = G["scatter"] + G["mean_cov"]
    kb = kband.copy()
    for _ in range(n_it):
        c2 = gl.member_chi2(T, tm, G["mean_flux"], F, sel=sub, kappa=gl.kappa_of(G["bp_rp"], kb), leverage=lev,
                            threads=threads, logdet=False)[0]
        med = np.array([np.nanmedian(c2[sub & (b == i)]) if (sub & (b == i)).sum() > 20 else np.nan
                        for i in range(len(kb))])
        # chi2 falls roughly like (1 + kappa s)^-1 in the template-dominated regime: damped multiplicative update
        f = np.where(np.isfinite(med), (med / target) ** 1.5, 1.0)
        kb = np.clip(kb * np.clip(f, 0.4, 2.5), 1e-4, 2.0)
        if np.nanmax(np.abs(med / target - 1)) < 0.01:
            break
    return kb, med


def tcov_F(G, kt, tcov):
    """F_t such that kappa_t F_t is the template's fractional covariance: S + M (old) or S + M / kappa_t (D8)."""
    if tcov == "d8":
        return G["scatter"] + G["mean_cov"] / kt[:, None, None]
    return G["scatter"] + G["mean_cov"]


def calibrate_kappa_d8(T, G, tm, lev, sub, kband, target, threads, log):
    """Per-band kappa in the D8 form kappa_t S_t + M_t (median chi2 of `sub` = target per band), from kband: as
    build_d8.calibrate (the tolerance is tested before each update, so the last update follows the last medians)."""
    b = gl.band_of(T["bp_rp0"])
    kb, hist = kband.copy(), []
    for it in range(D8_ITER):
        kt = gl.kappa_of(G["bp_rp"], kb)
        c2 = gl.member_chi2(T, tm, G["mean_flux"], tcov_F(G, kt, "d8"), sel=sub, kappa=kt, leverage=lev,
                            threads=threads, logdet=False)[0]
        med = np.array([np.nanmedian(c2[sub & (b == i)]) if (sub & (b == i)).sum() > 20 else np.nan
                        for i in range(len(kb))])
        hist.append({"it": it, "kappa": kb.tolist(), "med": med.tolist()})
        log(f"  D8 it {it}: kappa {np.round(kb, 5)} med/target {np.round(med / target, 4)}")
        if np.nanmax(np.abs(med / target - 1)) < D8_TOL:
            break
        f = np.where(np.isfinite(med), (med / target) ** 1.5, 1.0)
        kb = np.clip(kb * np.clip(f, 0.4, 2.5), D8_KMIN, 2.0)
    return kb, med, hist


def write_grids(G, kt, kband, raw, cal, meta, overwrite, tcov="old", kband_old=None):
    """RAW (step 9's columns) and CAL (covariance terms x kt / KAPPA0, kappa column; D8: scatter x kt / KAPPA0 and
    mean_cov / KAPPA0, from RAW's float32 values as the research build)."""
    from astropy.table import Table
    t = Table()
    for c in ("bp_rp", "mg", "bp_rp_bin", "mg_bin", "bp_rp_width", "mg_width", "mean_flux"):
        t[c] = G[c]
    t["count"] = np.round(G["n"]).astype(int)
    t["scatter_frac"] = G["scatter"].astype(np.float32)
    t["mean_cov_frac"] = G["mean_cov"].astype(np.float32)
    t.meta.update(meta)
    raw.parent.mkdir(parents=True, exist_ok=True)
    cal.parent.mkdir(parents=True, exist_ok=True)
    t.write(raw, serialize_meta=True, compression="lzf", chunks=True, overwrite=overwrite)
    s = (kt / gl.KAPPA0)[:, None, None]
    if tcov == "d8":
        t["scatter_frac"] = (G["scatter"].astype(np.float32).astype(np.float64) * s).astype(np.float32)
        t["mean_cov_frac"] = (G["mean_cov"].astype(np.float32).astype(np.float64) / gl.KAPPA0).astype(np.float32)
    else:
        t["scatter_frac"] = (G["scatter"] * s).astype(np.float32)
        t["mean_cov_frac"] = (G["mean_cov"] * s).astype(np.float32)
    t["kappa"] = kt
    t.meta.update({"KAPPA0": gl.KAPPA0, "KAPCAL": "per band: median member chi2 = the reference grid's (step 9r)",
                   "RAWGRID": raw.name, "KAPBANDS": ",".join(f"{x:.6g}" for x in kband),
                   "KAPEDGES": ",".join(f"{x:g}" for x in gl.BANDS)})
    if tcov == "d8":
        t.meta.update({"TCOVFORM": TCOV_FORMS["d8"], "KAPBOLD": ",".join(f"{x:.6g}" for x in kband_old),
                       "KAPCAL": "per band: median member chi2 = the reference grid's, covariance kappa S + M (D8, step 9r)"})
    t.write(cal, serialize_meta=True, compression="lzf", chunks=True, overwrite=overwrite)


def main():
    global STEP9
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--reject", type=float, default=None,
                    help="rejection ratio R (default: the release's ms_grid_reject)")
    ap.add_argument("--build", choices=("all", "A"), default="all",
                    help="all members, or step 11's half A only (the held-out null's grid)")
    ap.add_argument("--tcov", choices=tuple(TCOV_FORMS), default=None,
                    help="template covariance form: old = kappa (S + M), d8 = kappa S + M (default: the release's "
                         "ms_grid_tcov, else old)")
    ap.add_argument("--max-iter", type=int, default=8)
    ap.add_argument("--tol", type=float, default=2e-4, help="stop when fewer than tol x build members change state")
    ap.add_argument("--cache", default=None, help="member cache of step 9p (default: the release's ms_member_cache)")
    ap.add_argument("--chi2-ref", default=None, help="step 9q output (default: the release's ms_reject_chi2_ref)")
    ap.add_argument("--out", default=None, help="raw grid (default: see Outputs)")
    ap.add_argument("--out-cal", default=None, help="calibrated grid (default: see Outputs)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads (results do not depend on it)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]

    def need(key, opt, what):
        if opt:
            return Path(opt)
        if rel.get(key):
            return ROOT / rel[key]
        raise SystemExit(f"no {what}: pass it, or give release {a.release} a {key}")
    R = a.reject if a.reject is not None else rel.get("ms_grid_reject")
    tcov = a.tcov or rel.get("ms_grid_tcov") or "old"
    if not R or R <= 0:
        raise SystemExit("no rejection ratio: pass --reject (3 for r3.3)")
    cache = gl.cache_path(need("ms_member_cache", a.cache, "--cache"))
    chi2_ref = need("ms_reject_chi2_ref", a.chi2_ref, "--chi2-ref")
    if a.build == "all":
        raw = Path(a.out) if a.out else xio.product("ms_grid", a.release)
        cal = Path(a.out_cal) if a.out_cal else xio.product("ms_grid_cal", a.release)
    else:
        P = run_paths(a.release, 0)
        raw = Path(a.out) if a.out else P["grid"]
        cal = Path(a.out_cal) if a.out_cal else P["grid_cal"]
    side = {k: raw.with_suffix(f".{k}") for k in ("members.npy", "rejected.npy", "reject.npz", "reject.json")}
    for p in (raw, cal, *side.values()):
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists; pass --overwrite to replace it")
    STEP9 = _load("step9", "09_ms_grid.py")
    recipe = {"nmin": rel["ms_grid_nmin"], "hot_nmin": rel["ms_grid_nmin_hot"],
              "hot_colour": rel["ms_grid_hot_colour"], "cap": rel["ms_grid_scatter_cap"]}
    t0 = time.time()

    def log(s):
        print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)

    T = gl.member_table(cache)
    N = len(T["cell"])
    half = T["half_step11"]
    halves = (0,) if a.build == "A" else (0, 1)
    inb = np.isin(half, halves)                                   # members the grid may use
    log(f"{N:,} members, build set {inb.sum():,}; R = {R:g}; template covariance {TCOV_FORMS[tcov]}")
    S_all = gl.cell_sums(T, np.ones(N, bool))
    prod = np.load(chi2_ref)
    if len(prod["chi2"]) != N:
        raise SystemExit(f"{chi2_ref} has {len(prod['chi2']):,} rows, the cache {N:,}: not this cache's step 9q")
    b = gl.band_of(T["bp_rp0"])
    nb, ne = len(gl.BANDS) - 1, len(EBINS) - 1
    rng = np.random.default_rng(KAPPA_SEED)
    keep = np.ones(N, bool)
    kband = np.full(nb, gl.KAPPA0)
    hist = []
    eb = np.clip(np.digitize(T["E"], EBINS) - 1, 0, ne - 1)
    grp = b * ne + eb                                             # colour band x E bin
    for it in range(a.max_iter):
        S = kept_sums(T, keep | ~inb, S_all)
        G, tm, miss, _, F_test = templates(T, S, halves, recipe, need_pool=True)
        lev = np.where(keep & inb & ~miss, 1.0 / G["n"][tm], 0.0)
        c2 = gl.member_chi2(T, tm, G["mean_flux"], F_test, sel=inb, kappa=gl.KAPPA0, leverage=lev, threads=a.threads,
                            logdet=False)[0]
        med = np.full(grp.max() + 1, np.nan)
        for q in np.unique(grp[inb]):
            k = inb & (grp == q) & np.isfinite(c2)
            med[q] = np.median(c2[k]) if k.sum() >= GROUP_NMIN else np.nan
        for i in range(nb):                                       # sparse colour-E groups: the band's median
            k = inb & (b == i) & np.isfinite(c2)
            bm = np.median(c2[k])
            sl = slice(i * ne, (i + 1) * ne)
            med[sl] = np.where(np.isfinite(med[sl]), med[sl], bm)
        new_keep = ~(c2 / med[grp] > R) | ~np.isfinite(c2) | ~inb
        changed = int((new_keep != keep)[inb].sum())
        hist.append({"round": it, "templates": len(G["n"]), "rejected": int((~new_keep & inb).sum()), "changed": changed,
                     "by_band": [int((~new_keep & inb & (b == i)).sum()) for i in range(nb)],
                     "by_E": [int((~new_keep & inb & (eb == i)).sum()) for i in range(ne)]})
        log(f"round {it}: {len(G['n'])} templates; rejected {hist[-1]['rejected']:,} of {inb.sum():,} "
            f"({hist[-1]['rejected'] / inb.sum():.4f}), changed {changed:,}; by band {hist[-1]['by_band']}; "
            f"by E bin {hist[-1]['by_E']}")
        keep = new_keep
        if changed < a.tol * inb.sum():
            log(f"converged after round {it}: {changed} changes < {a.tol:g} x {inb.sum():,}")
            break
    else:
        log(f"NOT converged after {a.max_iter} rounds (last change {hist[-1]['changed']:,})")

    # final grid from the kept members, kappa per band, and every member's chi2 / ln L under it
    S = kept_sums(T, keep | ~inb, S_all)
    G, tm, miss, n_capped, _ = templates(T, S, halves, recipe)
    lev = np.where(keep & inb & ~miss, 1.0 / G["n"][tm], 0.0)
    kb_keep = keep & inb
    target = np.array([np.nanmedian(prod["chi2"][kb_keep & (b == i)]) for i in range(nb)])
    sub = np.zeros(N, bool)
    for i in range(nb):
        k = np.nonzero(kb_keep & (b == i))[0]
        sub[rng.choice(k, min(len(k), KAPPA_SUB), replace=False)] = True
    kband, med_k = calibrate_kappa(T, G, tm, lev, sub, kband, target, a.threads)
    log(f"final: {len(G['n'])} templates ({n_capped} scatter-capped); kappa per band {kband.round(4)} "
        f"(subsample medians {med_k.round(1)}, targets {target.round(1)})")
    kband_old, hist_d8 = kband.copy(), None
    if tcov == "d8":
        kband, med_k, hist_d8 = calibrate_kappa_d8(T, G, tm, lev, sub, kband_old, target, a.threads, log)
        log(f"D8 kappa per band {np.round(kband, 5)} (old form {np.round(kband_old, 5)}); "
            f"subsample medians / target {np.round(med_k / target, 4)}")
    kt = gl.kappa_of(G["bp_rp"], kband)
    chi2, amp, dE, ldiff = gl.member_chi2(T, tm, G["mean_flux"], tcov_F(G, kt, tcov), kappa=kt,
                                          leverage=lev, threads=a.threads)

    # report
    rej = ~keep & inb
    lnl = -0.5 * (chi2 + ldiff)
    res = {"release": a.release, "args": vars(a), "reject": R, "tcov": TCOV_FORMS[tcov], "kappa_bands": kband.tolist(),
           "kappa_bands_old_form": kband_old.tolist(), "history_d8": hist_d8, "history": hist,
           "n_templates": len(G["n"]), "n_capped": n_capped, "n_rejected": int(rej.sum()), "bands": gl.BANDS.tolist(),
           "ebins": EBINS.tolist(), "target": target.tolist(), "rows": []}
    print(f"\n{raw.name}: {len(G['n'])} templates, rejected {rej.sum():,} of {inb.sum():,} build members")
    print(f"{'band':>15s} {'build n':>8s} {'rej':>6s} | {'kept: med chi2':>14s} {'>120':>6s} | "
          + ("held-out B: n  med chi2   >120    >98  mean lnL  med lnL" if a.build == "A" else ""))
    held = (half == 1) if a.build == "A" else np.zeros(N, bool)
    for i in range(nb):
        kb, kh = keep & inb & (b == i), held & (b == i)
        row = {"band": [float(gl.BANDS[i]), float(gl.BANDS[i + 1])], "n_build": int((inb & (b == i)).sum()),
               "n_rej": int((rej & (b == i)).sum()), "kept_med": float(np.nanmedian(chi2[kb])),
               "kept_gt120": float(np.nanmean(chi2[kb] > 120))}
        line = (f"[{gl.BANDS[i]:5.2f},{gl.BANDS[i + 1]:5.2f}) {row['n_build']:8,} {row['n_rej']:6,} | "
                f"{row['kept_med']:14.1f} {row['kept_gt120']:6.3f} | ")
        if kh.any():
            row.update({"n_held": int(kh.sum()), "held_med": float(np.nanmedian(chi2[kh])),
                        "held_gt120": float(np.nanmean(chi2[kh] > 120)), "held_gt98": float(np.nanmean(chi2[kh] > 98.3)),
                        "held_lnl_mean": float(np.nanmean(lnl[kh])), "held_lnl_med": float(np.nanmedian(lnl[kh]))})
            line += (f"{row['n_held']:12,} {row['held_med']:9.1f} {row['held_gt120']:6.3f} {row['held_gt98']:6.3f} "
                     f"{row['held_lnl_mean']:9.2f} {row['held_lnl_med']:8.2f}")
        res["rows"].append(row)
        print(line)

    with __import__("h5py").File(cache, "r") as f:
        cmeta = dict(f.attrs)
    meta = {"BUILD": a.build, "REJECT": R, "NREJ": int(rej.sum()), "N_MIN": recipe["nmin"],
            "HOTNMIN": recipe["hot_nmin"], "SCATCAP": recipe["cap"], "NCAPPED": n_capped, "MERGE": "2d",
            "EMAX": float(cmeta["EMAX"]), "MASK": str(cmeta["MASK"]), "CACHE": cache.name, "CHI2REF": chi2_ref.name,
            "BUILDER": "pipeline/09r_reject_grid.py"}
    write_grids(G, kt, kband, raw, cal, meta, a.overwrite, tcov, kband_old)
    sid = T["source_id"]
    np.save(side["members.npy"], np.sort(sid[keep & inb]).astype(np.int64))
    np.save(side["rejected.npy"], np.sort(sid[rej]).astype(np.int64))
    np.savez(side["reject.npz"], rejected=rej, chi2=chi2.astype(np.float32), ldiff=ldiff.astype(np.float32),
             tmpl=tm.astype(np.int32), kappa_bands=kband)
    side["reject.json"].write_text(json.dumps(res, indent=1, default=str))
    log(f"wrote {raw}, {cal} and the member lists; next: pipeline/09c_template_labels.py {cal}")


if __name__ == "__main__":
    main()
