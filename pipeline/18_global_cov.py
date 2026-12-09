"""
Step 18: the global XP covariance (Paper I appendix, Fig. global-cov): the empirical residual covariance of held-out
template members, no refit. DIAGNOSTIC ONLY: the fit does not use it (Paper I App. B: published, not used; using it
would mean recalibrating kappa and the binary thresholds, left for DR4).

    python pipeline/18_global_cov.py --holdout runs/r34/holdout --out runs/r34/global_cov [--n 150000] [--seed 1]

Ported from the research code's global_cov/measure.py (same math, seed and sampling): r3.3 used
holdout_r31rej3t3_s0/null_z0p006.fits, r3.4 holdout_r34rej3d8_s0/null.fits, both --n 150000. Inputs: the step-11
holdout folder (--holdout): the null fits (half-B members fitted with the half-A grid) and ms_grid_holdA_cal.h5 (the
half-A grid); the stored XP spectra of the release (xp_processed, floors included; --xp). r3.4 uses the D8 grid
(ms_af_rej3Ad8_cal.h5), whose template term is kappa_t S_t + M_t: the D8 file stores scatter_frac = kappa_t S_t /
kappa0 and mean_cov_frac = M_t / kappa0, so kappa0 * F_t below is that term with no change here. For each star, in the 10-pc frame dereddened at E_map + ms_dE:

    u = f10 / t  (fractional; t = best half-A template),   P = I - B (B^T B)^-1 B^T,  B = [1, A_lam]

P removes the amplitude (and distance) and extinction directions, the fitted ones; the fully correlated floor is in
the amplitude direction and cannot be measured. Model covariance of u:

    C_u = C10 / (s t t^T) + kappa0 * F_t        (F_t = scatter_frac + mean_cov_frac, as the fitter; kappa0 = 0.02;
                                                 D8 grids: kappa0 F_t = kappa_t S_t + M_t)

with s the least-squares scale. Per colour band we compute
    emp  = mean P u u^T P^T                  (measured)
    mod  = mean P C_u P^T                     (model, floors included)
    mod0 = mean P (C_u - C_floor/f f^T) P^T   (model without the adopted floors)
    exc0 = emp - mod0                         (excess beyond XP + template term: what a learned covariance would be)
    flo  = P C_floor_frac P^T                 (the adopted floors, projected)
and the whitened check: eigenvalues of mean w w^T, w = L^-1 P r with C = P C_full P^T + eps I (rank-deficient P).
Outputs in --out: results.npz (every per-band matrix above, for the figure) and global_cov.fits (the release
product: primary HDU = the pooled excess beyond the XP + template term, 60 x 60, fractional flux^2 on the XP sampling;
one image HDU per colour band; a WAVE table), plus a summary on stdout. CPU only.
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402

BANDS = [(-0.6, -0.09, "OB (BP-RP)0 < -0.09"), (-0.09, 0.3, "late B/A"), (0.3, 0.8, "F/G"), (0.8, 3.0, "K/M")]
KAPPA0 = 0.02
S0 = 0.005           # weight scale: expected excess per pixel
TRIM = 0.95          # keep stars below this quantile of the projected chi2 per band (outliers: emission, binaries)


def merge_weights():
    from xpob.xpsampler import XPSampler
    s = XPSampler(xio.SAMPLING, flux_scale=xio.FLUX_SCALE)
    return s._merge["bp"], s._merge["rp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True, help="step-11 holdout folder (null fits, ms_grid_holdA_cal.h5)")
    ap.add_argument("--null", default="null.fits", help="null-fit file in --holdout (r3.3: null_z0p006.fits)")
    ap.add_argument("--release", default="r33", help="registry release for xp_processed and the extinction curve")
    ap.add_argument("--xp", default=None, help="xp_processed file (default: the release's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    HO, OUT = Path(a.holdout), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    nf = Table.read(HO / a.null, memmap=True)
    cols = ["source_id", "parallax", "E_map", "ms_dE", "ms_idx", "ms_chi2", "ms_bp_rp", "ms_mg"]
    T = {c: np.asarray(nf[c]) for c in cols}
    ok = np.isfinite(T["ms_dE"]) & (T["ms_idx"] >= 0) & np.isfinite(T["ms_chi2"]) & (T["parallax"] > 0)
    rng = np.random.default_rng(a.seed)
    sel = np.sort(rng.choice(np.flatnonzero(ok), size=min(a.n, ok.sum()), replace=False))
    T = {c: v[sel] for c, v in T.items()}
    # spectra
    xp_path = a.xp or xio.product("xp_processed", a.release)
    with h5py.File(xp_path, "r") as f:
        sid_all = f["source_id"][:]
        # the release file need not be sorted as a whole (r33 = r3b's sorted rows + a sorted add-on): look up through
        # a sort; for a sorted file this gives the same rows as searchsorted on the file itself
        srt = None if np.all(sid_all[1:] > sid_all[:-1]) else np.argsort(sid_all, kind="stable")
        ss = sid_all if srt is None else sid_all[srt]
        jx = np.clip(np.searchsorted(ss, T["source_id"]), 0, len(ss) - 1)
        good = ss[jx] == T["source_id"]
        ix = jx if srt is None else srt[jx]
        T = {c: v[good] for c, v in T.items()}
        ix = ix[good]
        o = np.argsort(ix); ix = ix[o]; T = {c: v[o] for c, v in T.items()}
        flux = np.concatenate([f["flux"][ix[i:i + 5000]] for i in range(0, len(ix), 5000)]).astype(np.float64)
        cov = np.concatenate([f["flux_covariance"][ix[i:i + 5000]] for i in range(0, len(ix), 5000)]).astype(np.float64)
    N, L = flux.shape
    print(f"{N:,} held-out members with spectra", flush=True)
    A = xio.load_extinction_curve(xio.product("extinction_curve", a.release))
    tf, tpar, F = xio.load_ms_grid(HO / "ms_grid_holdA_cal.h5")
    E = T["E_map"] + T["ms_dE"]
    g = (100.0 / T["parallax"]) ** 2
    e = np.exp(A[None, :] * E[:, None])
    f10 = flux * g[:, None] * e
    t = tf[T["ms_idx"]]
    # floors (fractional, as xpsampler adds them): 0.5% global, 0.5% diagonal, 0.1% per band (f_bp ~ f_rp ~ f)
    wb, wr = merge_weights()
    Cfl = 0.005 ** 2 * np.ones((L, L)) + 0.005 ** 2 * np.eye(L) + 0.001 ** 2 * (np.outer(wb, wb) + np.outer(wr, wr))
    B = np.stack([np.ones(L), A], 1)
    P = np.eye(L) - B @ np.linalg.solve(B.T @ B, B.T)
    res = {"N": N, "A": A, "P": P, "Cfl": Cfl, "bands": np.array([b[:2] for b in BANDS])}
    G = -2.5 * np.log10(np.clip(flux.sum(1), 1e-30, None))  # relative brightness proxy (sum of pixels)
    col = T["ms_bp_rp"]
    for k, (lo, hi, name) in enumerate(BANDS):
        m = (col >= lo) & (col < hi)
        if m.sum() < 500:
            continue
        idx_b = np.flatnonzero(m)
        # per-star pieces (projected residual, model covariances, projected chi2)
        PU, PCf, PC0, CHI = [], [], [], []
        for i0 in range(0, len(idx_b), 4000):
            ii = idx_b[i0:i0 + 4000]
            ratio = f10[ii] / t[ii]
            s = ratio.mean(1)
            u = ratio / s[:, None]
            pu = u @ P.T
            Cu = cov[ii] * (g[ii] ** 2)[:, None, None] * e[ii][:, :, None] * e[ii][:, None, :]
            Cu = Cu / (s[:, None, None] * t[ii][:, :, None] * t[ii][:, None, :])
            Cu_full = Cu + KAPPA0 * F[T["ms_idx"][ii]]
            Cu_nofl = Cu_full - Cfl[None] * u[:, :, None] * u[:, None, :]
            PC = P[None] @ Cu_full @ P.T[None]
            ev, U = np.linalg.eigh(PC)
            keep = ev > ev[:, -1:] * 1e-8
            z = np.einsum("nji,nj->ni", U, pu) / np.sqrt(np.where(keep, ev, np.inf))
            PU.append(pu); PCf.append(PC); PC0.append(P[None] @ Cu_nofl @ P.T[None]); CHI.append((z ** 2).sum(1))
        PU = np.concatenate(PU); PCf = np.concatenate(PCf); PC0 = np.concatenate(PC0); CHI = np.concatenate(CHI)
        cut = np.quantile(CHI, TRIM)
        kk = CHI <= cut
        # weights: optimal for a common excess of size S0 on top of each star's own noise level v_i
        v = np.einsum("nii->n", PC0) / L
        W = 1.0 / (v + S0 ** 2) ** 2
        def moments(sel):
            w = W[sel] / W[sel].sum()
            return (np.einsum("n,ni,nj->ij", w, PU[sel], PU[sel]), np.einsum("n,nij->ij", w, PCf[sel]),
                    np.einsum("n,nij->ij", w, PC0[sel]))
        emp, mod, mod0 = moments(kk)
        half = kk & (rng.random(len(kk)) < 0.5)
        e1, _, m01 = moments(half); e2, _, m02 = moments(kk & ~half)
        noise_ev = np.linalg.eigvalsh(0.5 * ((e1 - m01) - (e2 - m02)))   # split-half noise of exc0
        n = kk.sum()
        wwt = np.eye(L) * CHI[kk].sum() / L   # only the trace is used
        exc0 = emp - mod0; exc = emp - mod
        flo = P @ Cfl @ P.T
        rd = lambda M: np.sqrt(np.clip(np.diag(M), 0, None))
        ev_exc0, V = np.linalg.eigh(exc0)
        res[f"b{k}"] = dict(name=name, n=n, emp=emp, mod=mod, mod0=mod0, exc0=exc0, exc=exc, flo=flo,
                           chi2_per_dof=np.trace(wwt) / n / (L - 2), ev_exc0=ev_exc0, V=V, noise_ev=noise_ev, h1=e1 - m01, h2=e2 - m02, chi2_med=np.median(CHI) / (L - 2), n_all=len(CHI),
                           medG=np.median(G[m]), neff=W[kk].sum() ** 2 / (W[kk] ** 2).sum())
        print(f"\n[{name}] n={n:,} of {len(CHI):,} (trim {TRIM})  chi2/dof(projected): kept mean {np.trace(wwt) / n / (L - 2):.3f}, all median {np.median(CHI) / (L - 2):.3f}")
        print(f"  rms per pixel (median over pixels): emp {np.median(rd(emp)) * 100:.2f}%  model {np.median(rd(mod)) * 100:.2f}%  "
              f"model w/o floors {np.median(rd(mod0)) * 100:.2f}%")
        print(f"  excess beyond XP+template: median {np.median(np.sign(np.diag(exc0)) * np.sqrt(np.abs(np.diag(exc0)))) * 100:+.2f}%, "
              f"adopted floors (projected) {np.median(rd(flo)) * 100:.2f}%")
        print(f"  excess beyond full model:  median {np.median(np.sign(np.diag(exc)) * np.sqrt(np.abs(np.diag(exc)))) * 100:+.2f}%")
        top = ev_exc0[::-1][:5]; tot = np.clip(ev_exc0, 0, None).sum()
        print(f"  excess eigenvalues (rms %): " + ", ".join(f"{np.sqrt(max(x, 0)) * 100:.2f}" for x in top)
              + f"; top-3 share of positive variance {top[:3].clip(0).sum() / tot:.2f}")
        nz = np.abs(noise_ev).max()
        print(f"  effective number of stars {W[kk].sum() ** 2 / (W[kk] ** 2).sum():,.0f}; median own noise {np.sqrt(np.median(v)) * 100:.2f}% per pixel")
        print(f"  split-half noise: largest |eigenvalue| {np.sqrt(nz) * 100:.2f}% rms")
        fl_ev = np.linalg.eigvalsh(flo)[::-1][:5]
        print(f"  floor eigenvalues (rms %):  " + ", ".join(f"{np.sqrt(max(x, 0)) * 100:.2f}" for x in fl_ev))
    # pooled ("global") matrix: bands weighted by their effective number of stars
    ks = [k for k in range(len(BANDS)) if f"b{k}" in res]
    w = np.array([res[f"b{k}"]["neff"] for k in ks]); w = w / w.sum()
    pool = lambda key: sum(wi * res[f"b{k}"][key] for wi, k in zip(w, ks))
    res["global_exc0"] = pool("exc0"); res["global_exc"] = pool("exc")
    res["global_noise_ev"] = np.linalg.eigvalsh(0.5 * (pool("h1") - pool("h2")))
    ev = np.linalg.eigvalsh(res["global_exc0"])[::-1]
    print(f"\n[global] eigenvalues (rms %): " + ", ".join(f"{np.sqrt(max(x, 0)) * 100:.2f}" for x in ev[:8])
          + f"; split-half noise {np.sqrt(np.abs(res['global_noise_ev']).max()) * 100:.2f}%")
    res["holdout"] = HO.name
    np.savez(OUT / "results.npz", **{k: (v if not isinstance(v, dict) else np.array(v, dtype=object)) for k, v in res.items()})
    from astropy.io import fits
    tmeta = Table.read(HO / "ms_grid_holdA_cal.h5").meta
    h0 = fits.PrimaryHDU(res["global_exc0"].astype(np.float64))
    h0.header.update({"CONTENT": "global XP excess covariance (fractional), diagnostic only", "HOLDOUT": HO.name,
                      "NULLFIT": a.null, "TCOVFORM": str(tmeta.get("TCOVFORM", "kappa0 (S + M)"))[:60],
                      "NSTARS": int(N), "SEED": a.seed, "TRIM": TRIM, "KAPPA0": KAPPA0,
                      "SPLITNS": float(np.sqrt(np.abs(res["global_noise_ev"]).max()))})
    h0.header["COMMENT"] = "emp - model without floors, projected off amplitude and extinction (P = I - B(B^T B)^-1 B^T)"
    hl = [h0]
    for k in ks:
        b = res[f"b{k}"]
        h = fits.ImageHDU(b["exc0"].astype(np.float64), name=f"BAND{k}")
        h.header.update({"BAND": b["name"], "C0LO": float(BANDS[k][0]), "C0HI": float(BANDS[k][1]),
                         "NSTARS": int(b["n"]), "NEFF": float(b["neff"]), "WEIGHT": float(w[ks.index(k)])})
        hl.append(h)
    hl.append(fits.BinTableHDU(Table({"wavelength": np.asarray(xio.SAMPLING, float)}), name="WAVE"))
    hl[-1].columns["wavelength"].unit = "nm"
    fits.HDUList(hl).writeto(OUT / "global_cov.fits", overwrite=True)
    print(f"\nwrote {OUT / 'results.npz'} and {OUT / 'global_cov.fits'}")


if __name__ == "__main__":
    main()
