"""
Step 13: binary detection thresholds from the held-out null (step 11) and the
real-spectrum injections (step 12).

Statistic: T = log10 Z_MSMS / Z_MS (evidence ratio vs single MS). Detected as
MS+MS at T: xpob.holdout.detected (best == msms, ratio > T, GOF p >= 1e-3,
secondary flux share >= 0.1).
GOF p is, by default, the selection's empirical p (xpob.gof, step 14) so the
thresholds are calibrated on the same population that xpob.select --gof-ref
flags; it is computed out of sample (xpob.holdout.cross_half_gof: each star
ranked against the half of B that excludes it, or its base star).

Colours. Stars are binned by bp_rp0_fit, the colour xpob.select bins detected_msms
by (xpob.select.fitted_colour: observed BP-RP dereddened with the single-MS fitted E):
the null with its Gaia BP-RP, the injections with the composite's BP-RP (step 12,
bp_rp_obs). The end bins are open, so every star with a finite colour has a T*.
The empirical GOF ranks by the step-7 map-E colour and G, as xpob.select and step 14
(injections: the composite's bp_rp0_map and G_obs).

Per bp_rp0_fit bin (CB):
    FP(T)   = fraction of held-out B members detected as MS+MS     (step 11)
    C(T)    = fraction of injected binaries detected as MS+MS      (step 12)
    T*      = smallest T on TGRID whose 95% binomial upper limit on FP
              is <= the target (--fp); the script fails if a bin has none
FP at T* is also tabulated by (colour, G) bins. Injection base stars are
reused in sparse colour bins (step 12): each bin records the number of
distinct base stars and injections per base (effective N).

    python pipeline/13_thresholds.py --release r31 [--seed 0] [--fp 1e-2] [--fp-msms-cand 0.1] [--out PATH]

--fp-msms-cand (off by default; r3.3): also a looser "candidate" threshold T_cand per bin, the smallest T on
TGRID whose 95% upper limit on the member false-positive rate is <= this target (0.1), with the same detection
criteria, only in bins whose lower edge is >= --cand-colour-min (default -0.1: a pair of two hot stars leaves no
signal in XP bluer than that). Stored per bin as T_cand / fp_cand / fp_cand_ub95 / completeness_cand and in
models.msms.candidate; xpob.select --msms-candidate turns it into candidate_msms. The null holds real binaries,
so the candidate tier's purity is not its false-positive rate.

Output: runs/<release>/holdout_s<seed>/thresholds.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                       # noqa: E402
from xpob.holdout import (GOF_MIN, MODELS, SECFRAC_MIN, classify, cross_half_gof, detected,  # noqa: E402
                           map_colour_g, run_paths)
from xpob.select import fitted_colour  # noqa: E402

CB = np.array([-0.6, -0.35, -0.25, -0.15, -0.1, -0.058, 0.0, 0.1, 0.3, 0.6, 1.0])
GB = np.array([0, 9, 11, 13, 15, 17, 21])
TGRID = np.concatenate([np.arange(-1, 3, 0.25), np.arange(3, 20, 0.5), np.arange(20, 60.01, 1.0)])


def colour_bin(c):
    """Bin of CB with open end bins (NaN -> len(CB) - 1: outside); as xpob.select.add_detections."""
    return np.digitize(np.clip(c, CB[0], np.nextafter(CB[-1], -np.inf)), CB) - 1


def upper95(k, n):
    """One-sided 95% upper limit on a binomial rate (Clopper-Pearson)."""
    from scipy.stats import beta
    k, n = np.asarray(k), np.asarray(n)
    return np.where(n > 0, beta.ppf(0.95, k + 1, np.maximum(n - k, 1)), 1.0)


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="step 11's directory, if overridden")
    ap.add_argument("--fp", type=float, default=1e-2, help="target false-positive rate per colour bin")
    ap.add_argument("--gof", choices=("empirical", "chi2"), default="empirical",
                    help="GOF for detection: empirical (same as xpob.select --gof-ref; "
                         "cross-half, out of sample) or chi2_58")
    ap.add_argument("--fp-msms-cand", type=float, default=None,
                    help="MS+MS candidate tier: member false-positive target of T_cand (off by default; 0.1)")
    ap.add_argument("--cand-colour-min", type=float, default=-0.1,
                    help="candidate tier only in bins whose lower (BP-RP)_0 edge is >= this")
    ap.add_argument("--out", default=None, help="output JSON (default: the run directory's thresholds.json)")
    a = ap.parse_args()
    H = run_paths(a.release, a.seed, a.run_dir)

    null = Table.read(H["null"])
    sid = np.asarray(null["source_id"], np.int64)
    if np.any(np.diff(sid) <= 0):
        raise SystemExit(f"{H['null']}: source_id not sorted")
    curve = xio.input_paths(a.release)["extinction_curve"]
    grid = H["grid_cal"]                                      # the A grid step 11 fitted the null with
    if Path(str(null.meta.get("MSGRID", grid.name))).name != grid.name:
        raise SystemExit(f"null fitted with {null.meta.get('MSGRID')}, not {grid.name}")
    n_map, n_obs, n_G = map_colour_g(sid, a.release)
    n_colour = fitted_colour(null, n_obs, curve, grid)
    n_c = colour_bin(n_colour)
    nb, ng = len(CB) - 1, len(GB) - 1
    n_g = np.digitize(n_G, GB) - 1

    inj = Table.read(H["inject"])
    need = [c for c in ("bp_rp_obs", "bp_rp0_map", "G_obs") if c not in inj.colnames]
    if need:
        raise SystemExit(f"{H['inject']} has no {need}: rerun step 12 (pipeline/12_inject_real.py)")
    if Path(str(inj.meta.get("MSGRID", grid.name))).name != grid.name:
        raise SystemExit(f"injections fitted with {inj.meta.get('MSGRID')}, null with {grid.name}")
    i_colour = fitted_colour(inj, np.asarray(inj["bp_rp_obs"], float), curve, grid)
    i_c = colour_bin(i_colour)
    base_sid = np.asarray(inj["base_source_id"], np.int64)
    if a.gof == "empirical":
        # the selection's GOF (xpob.select --gof-ref, step 14): step-7 colour and G, out of sample
        n_p = cross_half_gof(null, n_map, n_G, null, sid, n_map, n_G, a.seed)
        i_p = cross_half_gof(null, n_map, n_G, inj, base_sid, np.asarray(inj["bp_rp0_map"], float),
                             np.asarray(inj["G_obs"], float), a.seed)
    else:
        n_p = i_p = None
    n_best, n_gof, n_odds, n_sf = classify(null, n_p)
    i_best, i_gof, i_odds, i_sf = classify(inj, i_p)

    res = {"release": a.release, "holdout_seed": a.seed,
           "null": str(H["null"]), "injections": str(H["inject"]),
           "colour_bins": CB.tolist(), "colour": "bp_rp0_fit", "open_end_bins": True,
           "gof_colour": "step-7 map-E (BP-RP)_0 and G (as xpob.select bp_rp0)",
           "G_bins": GB.tolist(), "T_grid": TGRID.tolist(),
           "criteria": {"statistic": "log10 Z_MSMS/Z_MS", "gof_min": GOF_MIN, "gof": a.gof,
                        "secfrac_min": SECFRAC_MIN, "best_model": "msms", "models": list(MODELS)},
           "caveat": "null = held-out single-MS members, which include unresolved binaries: "
                     "FP is an upper bound; base stars of injections may be binaries: "
                     "completeness is a lower bound.",
           "models": {}}
    print(f"null: {len(null):,} held-out members; injections: {len(inj):,}")
    print("null best-model fractions:", {m: round(float(np.mean(n_best == m)), 4) for m in MODELS})
    det_n = np.array([detected(T, n_best, n_gof, n_odds, n_sf) for T in TGRID])   # (T, N)
    det_i = np.array([detected(T, i_best, i_gof, i_odds, i_sf) for T in TGRID])
    rows = []
    for k in range(nb):
        sn, si = n_c == k, i_c == k
        nn, ni = int(sn.sum()), int(si.sum())
        kfp = det_n[:, sn].sum(1)
        ub = upper95(kfp, nn)
        ok = np.nonzero(ub <= a.fp)[0]
        j = int(ok[0]) if len(ok) else None
        # base stars are reused in sparse bins: effective N for completeness
        n_base = int(len(np.unique(base_sid[si])))
        row = {"bin": [float(CB[k]), float(CB[k + 1])], "n_null": nn, "n_inj": ni,
               "n_inj_unique_base": n_base,
               "inj_per_base": float(ni / n_base) if n_base else None,
               "T_star": None if j is None else float(TGRID[j])}
        if j is not None:
            row.update({"fp": float(kfp[j] / nn), "fp_ub95": float(ub[j]),
                        "completeness": float(det_i[j, si].mean()) if ni else None,
                        "fp_by_G": [{"G": [float(GB[g]), float(GB[g + 1])],
                                     "n": int((sn & (n_g == g)).sum()),
                                     "fp": float(det_n[j, sn & (n_g == g)].mean())
                                     if (sn & (n_g == g)).any() else None} for g in range(ng)]})
        if a.fp_msms_cand is not None:
            okc = np.nonzero(ub <= a.fp_msms_cand)[0]
            jc = int(okc[0]) if len(okc) and CB[k] >= a.cand_colour_min - 1e-9 else None
            row["T_cand"] = None if jc is None else float(TGRID[jc])
            if jc is not None:
                row.update({"fp_cand": float(kfp[jc] / nn), "fp_cand_ub95": float(ub[jc]),
                            "completeness_cand": float(det_i[jc, si].mean()) if ni else None})
        # the whole curve, for figures
        row["fp_curve"] = (kfp / max(nn, 1)).tolist()
        row["completeness_curve"] = (det_i[:, si].mean(1).tolist() if ni else None)
        rows.append(row)
    res["models"]["msms"] = {"target_fp": a.fp, "per_bin": rows}
    if a.fp_msms_cand is not None:
        res["models"]["msms"]["candidate"] = {"target_fp": a.fp_msms_cand, "colour_min": a.cand_colour_min,
                                              "statistic": "T_cand per bin, same criteria as T_star"}
        for row in rows:
            if row.get("T_cand") is not None:
                lo, hi = row["bin"]
                print(f"  candidate [{lo:+.3f},{hi:+.3f}) T_cand {row['T_cand']:5.2f} FP {row['fp_cand']:.4f} "
                      f"(ub {row['fp_cand_ub95']:.4f}) compl {row['completeness_cand']}")
    print(f"\nT* for 95% upper limit on FP <= {a.fp:g}")
    print(f"  {'bin':>17s} {'n_null':>7s} {'n_inj':>6s} {'bases':>6s} {'T*':>5s} {'FP':>8s} {'FP_ub':>8s} {'compl':>6s}")
    for row in rows:
        lo, hi = row["bin"]
        if row["T_star"] is None:
            print(f"  [{lo:+.3f},{hi:+.3f}) {row['n_null']:7d} {row['n_inj']:6d} {row['n_inj_unique_base']:6d}  none")
            continue
        cmp = row["completeness"]
        print(f"  [{lo:+.3f},{hi:+.3f}) {row['n_null']:7d} {row['n_inj']:6d} {row['n_inj_unique_base']:6d} {row['T_star']:5.2f} "
              f"{row['fp']:8.5f} {row['fp_ub95']:8.5f} {cmp if cmp is None else round(cmp, 3)!s:>6s}")
    missing = [row["bin"] for row in rows if row["T_star"] is None]
    if missing:
        bad = H["thresholds"].with_suffix(".failed.json")
        bad.write_text(json.dumps(res, indent=1))
        raise SystemExit(f"no T* meets FP <= {a.fp:g} in colour bins {missing}; stars there could never be "
                         f"detected. Curves written to {bad}; enlarge the null (step 11) or merge bins.")
    out = Path(a.out) if a.out else H["thresholds"]
    out.write_text(json.dumps(res, indent=1))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
