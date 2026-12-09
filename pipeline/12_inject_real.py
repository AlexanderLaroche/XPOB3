"""
Step 12: completeness from companions injected into REAL spectra.

Base stars are the held-out MS members (half B) of step 11, with their step-11
fits (A grid) as the no-injection reference. For base star i, in the
fitter's frame (dereddened with the map E, scaled to 10 pc with the observed
parallax; xpob.fit.prepare) the base fit says

    f_i ~ alpha_i t_i exp(-A dE_i) / k_i,   k_i = exp(ms_lnk),  dE_i = ms_dE.

A main-sequence companion sharing the star's distance and reddening is added:

    c_i = a2 t2 exp(-A dE_i) / k_i
    t2 = an A-grid MS template DM_G ~ U(0, 4) fainter than the base fit's
         template (any colour within 0.05 mag of the target M_G), times
         (1 + eps), eps ~ N(0, tcov_scale F_t2) (its template scatter);
    a2 = 1 + sint_ms eps

and mapped back to the observed frame (c_obs = c_i exp(-A E_map) plx^2/100^2).
Noise: the companion's photon noise is approximated by scaling the base star's
diagonal variance by the flux ratio (Poisson: var ∝ flux),
    v = diag(C_obs) * clip(c_obs / |f_obs|, 0, 10),
drawn once (y = f_obs + c_obs + N(0, v)) and added to the covariance
(C_new = C_obs + diag v). Small: the companion is the fainter star.
Then y is fitted exactly like a real star (xpob.fit.fit_arrays, A grid, the release's fit defaults).

Base stars are drawn with weights flattening (BP-RP)_0 in 0.05-mag bins over
[-0.5, 1.0] (with replacement where bins are sparse; each draw has its own
companion), so blue bins get enough injections.

Caveat: a base star that is itself an unresolved binary gets a second
companion; restricting to template members limits this. It biases
completeness low (and the null's FP high): both conservative.

    python pipeline/12_inject_real.py --release r31 [--seed 0] [--n 100000] [--chunk 8192]

Output: runs/<release>/holdout_s<seed>/inject.fits
    base_source_id, injected parameters (true_*), base observables
    (base_bp_rp0, base_mg0, base_G, base_bp_rp, E_map), the composite's photometry
    (dmag_G/BP/RP: the companion's brightening from XP band counts; G_obs,
    bp_rp_obs; bp_rp0_map with the base star's step-7 A_X), the base fit's classification
    (base_best, base_odds_msms), and every fit column.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                       # noqa: E402

COLOUR_EDGES = np.arange(-0.5, 1.0001, 0.05)     # flattening bins


def draw_bases(n, rng, colour, ok):
    """n indices (with replacement) flattening the colour distribution."""
    b = np.digitize(colour, COLOUR_EDGES)
    ok = ok & (b > 0) & (b < len(COLOUR_EDGES))
    cnt = np.bincount(b[ok], minlength=len(COLOUR_EDGES) + 1).astype(float)
    w = np.where(ok, 1.0 / np.maximum(cnt[b], 1), 0.0)
    return np.sort(rng.choice(len(colour), n, replace=True, p=w / w.sum()))


def main():
    import h5py
    import torch
    from astropy.table import Table
    from xpob.bands import xp_band_weights
    from xpob.fit import fit_arrays, load_grids
    from xpob.fitargs import config_from_args
    from xpob.holdout import MODELS, classify, run_paths

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--seed", type=int, default=0, help="holdout split seed (step 11)")
    ap.add_argument("--run-dir", default=None, help="step 11's directory, if overridden")
    ap.add_argument("--inj-seed", type=int, default=1, help="injection random seed")
    ap.add_argument("--n", type=int, default=100_000, help="number of injections")
    ap.add_argument("--chunk", type=int, default=8192, help="stars per read/build/fit chunk (RAM)")
    ap.add_argument("--batch", type=int, default=128, help="GPU batch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--fit-args", default="",
                    help="overrides of the release's fit defaults (xpob.fit FitConfig options), quoted")
    ap.add_argument("--allow-torch-screen", action="store_true",
                    help="run without the fused CUDA pair kernel (see xpob.fit)")
    a = ap.parse_args()
    from xpob import kernels
    pair_screen = kernels.pair_screen_path(a.allow_torch_screen)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(a.inj_seed)
    cfg = config_from_args(a.fit_args, a.release)
    H = run_paths(a.release, a.seed, a.run_dir)
    out = H["inject"]
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    # the A grid (with kappa)
    paths = xio.input_paths(a.release, ms_grid=str(H["grid_cal"]))
    A = xio.load_extinction_curve(paths["extinction_curve"])
    ms, ms_par, ms_cov = xio.load_ms_grid(paths["ms_grid"])
    G, _, _ = load_grids(paths["ms_grid"], A, a.device, cfg)
    ev, U = np.linalg.eigh(cfg.tcov_scale * ms_cov)
    Lf = U * np.sqrt(np.clip(ev, 0, None))[:, None, :]          # (M, L, L): eps = Lf @ N(0, 1)

    # base stars: B members with a valid single-MS base fit
    base = Table.read(H["null"])
    bsid = np.asarray(base["source_id"], np.int64)
    mask = xio.subset_rows(Table.read(xio.product("ms_mask", a.release)), bsid)
    meta = xio.subset_rows(xio.read_table(xio.product("xp_metadata", a.release),
                                          ["phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]), bsid)
    A_X = xio.subset_rows(Table.read(xio.product("A_X", a.release)), bsid)
    colour = np.asarray(mask["BP_RP_0"], float)
    wband = xp_band_weights()

    def col(name):
        c = base[name]
        return np.asarray(c.filled(np.nan) if hasattr(c, "filled") else c)
    ok = (col("ms_idx") >= 0) & np.isfinite(col("ms_lnk").astype(float)) & np.isfinite(col("ms_dE").astype(float))
    b_best, _, b_odds, _ = classify(base)

    N = a.n
    r = draw_bases(N, rng, colour, ok)                 # sorted base rows
    lnk = col("ms_lnk").astype(float)[r]
    dE = col("ms_dE").astype(float)[r]
    E = col("E_map").astype(float)[r]
    plx = col("parallax").astype(float)[r]
    eplx = col("parallax_error").astype(float)[r]
    sigE_map = col("sigma_E_map").astype(float)[r]
    i_base = col("ms_idx").astype(int)[r]

    # companions
    i2 = np.empty(N, int)
    dmg = np.empty(N)
    mg = ms_par["mg"]
    for n_ in range(N):
        d = rng.uniform(0, 4)
        cand = np.nonzero(np.abs(mg - (mg[i_base[n_]] + d)) < 0.05)[0]
        if len(cand) == 0:                              # past the faint end of the grid
            cand = np.nonzero(mg >= mg[i_base[n_]] + d - 0.05)[0]
            if len(cand) == 0:
                cand = np.array([np.argmax(mg)])
        i2[n_] = rng.choice(cand)
        dmg[n_] = d
    a2 = 1 + cfg.sint_ms * rng.normal(size=N)

    with h5py.File(paths["xp_processed"], "r") as xp:
        xp_ids = xp["source_id"][:]
        xo = np.argsort(xp_ids, kind="stable")          # xp_processed_r33 = two sorted blocks (r3b + re-query)
        xrow = xo[np.clip(np.searchsorted(xp_ids, bsid[r], sorter=xo), 0, len(xo) - 1)]
        assert np.array_equal(xp_ids[xrow], bsid[r])
        share = np.empty(N)
        snr = np.empty(N)
        dmag = {b: np.empty(N) for b in wband}
        res = {}
        for c0 in range(0, N, a.chunk):
            c = slice(c0, min(c0 + a.chunk, N))
            rows, inv = np.unique(xrow[c], return_inverse=True)       # sorted, for fast reads
            flux = xio._read_rows(xp["flux"], rows).astype(np.float64)[inv]
            cov = xio._read_rows(xp["flux_covariance"], rows).astype(np.float64)[inv]
            j = i2[c]
            t2 = ms[j] * (1 + np.einsum("nij,nj->ni", Lf[j], rng.normal(size=(len(j), A.size))))
            comp = (np.exp(-lnk[c]) * a2[c])[:, None] * t2 * np.exp(-A[None, :] * dE[c, None])
            comp_obs = comp * np.exp(-A[None, :] * E[c, None]) * (plx[c] / 100.0)[:, None] ** 2
            dvar = np.diagonal(cov, axis1=1, axis2=2) * np.clip(
                comp_obs / np.maximum(np.abs(flux), 1e-30), 0, 10)
            y = flux + comp_obs + np.sqrt(dvar) * rng.normal(size=flux.shape)
            cov[:, np.arange(A.size), np.arange(A.size)] += dvar
            share[c] = comp_obs.sum(1) / (flux + comp_obs).sum(1)
            for b, w in wband.items():                  # the companion's brightening in each Gaia band
                dmag[b][c] = -2.5 * np.log10(1.0 + (comp_obs @ w) / (flux @ w))
            snr[c] = y.sum(1) / np.sqrt(cov.sum((1, 2)))
            o = fit_arrays(y, cov, plx[c], eplx[c], E[c], sigE_map[c], G, cfg, a.device, a.batch)
            for key, v in o.items():
                res.setdefault(key, []).append(v)
            print(f"  {c.stop:,}/{N:,}", flush=True)
    res = {key: np.concatenate(v) for key, v in res.items()}

    t = Table()
    t["base_source_id"] = bsid[r]
    t["base_row"] = r
    t["true_i2"], t["true_a2"], t["true_k"], t["true_dE"] = i2, a2, np.exp(lnk), dE
    t["true_flux_share"] = share
    t["true_dmg_target"] = dmg
    t["true_ms2_mg"] = mg[i2]
    t["true_ms2_bp_rp"] = ms_par["bp_rp"][i2]
    t["true_dmg"] = mg[i2] - mg[i_base]
    t["base_bp_rp0"], t["base_mg0"] = colour[r], np.asarray(mask["M_G_0"], float)[r]
    t["base_G"] = np.asarray(meta["phot_g_mean_mag"], float)[r]
    # the composite's photometry, as the selection would see it: the base star's Gaia magnitudes plus the
    # companion's brightening (XP band counts, xpob.bands.xp_band_weights); step 13 bins by these colours
    base_bp_rp = (np.asarray(meta["phot_bp_mean_mag"], float) - np.asarray(meta["phot_rp_mean_mag"], float))[r]
    t["base_bp_rp"] = base_bp_rp
    t["dmag_G"], t["dmag_BP"], t["dmag_RP"] = dmag["G"], dmag["BP"], dmag["RP"]
    t["G_obs"] = t["base_G"] + dmag["G"]
    t["bp_rp_obs"] = base_bp_rp + dmag["BP"] - dmag["RP"]
    t["bp_rp0_map"] = t["bp_rp_obs"] - (np.asarray(A_X["A_BP"], float) - np.asarray(A_X["A_RP"], float))[r]
    t["E_map"], t["parallax"] = E, plx
    t["base_ms_idx"], t["base_ms_mg"] = i_base, mg[i_base]
    t["base_best"] = b_best[r]
    t["base_odds_msms"] = b_odds[r]
    t["snr_flux"] = snr
    for key, v in res.items():
        t[key] = v
    t.meta.update({"RELEASE": a.release, "HOLDSEED": a.seed, "INJSEED": a.inj_seed,
                   "MSGRID": H["grid_cal"].name, "NINJ": a.n, "TCOVSCL": cfg.tcov_scale, "PAIRSCR": pair_screen,
                   "NOISE": "diag(C) * clip(c/|f|, 0, 10), drawn and added to C"})
    t.write(out, overwrite=a.overwrite)
    best, *_ = classify(t)
    print("best model of the injected binaries:", {m: int(np.sum(best == m)) for m in MODELS})
    print("wrote", out)


if __name__ == "__main__":
    main()
