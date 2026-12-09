"""
End-to-end regression of the fitter on a synthetic problem (no data files; CPU or GPU).

    python tests/fit_regression.py --save REF.npz            # on the reference code (e.g. main)
    python tests/fit_regression.py --check REF.npz           # on the changed code
    python tests/fit_regression.py --check tests/reference/fit_regression_cpu.npz   # the committed CPU reference

The scripts also run on the code before the speed-ups (main at fitter 1.2.0), which does not have them:

    git worktree add ../xpob-main main && cp tests/fit_regression.py tests/bench_fit.py ../xpob-main/tests/
    (cd ../xpob-main && python tests/fit_regression.py --device cuda --save ~/ref_gpu.npz)

A small MS grid (smooth positive templates with their own fractional covariance and labels) and stars made
from single templates and pairs, reddened, scaled by a parallax and given a correlated XP-like covariance,
are fitted with xpob.fit.fit_observed (both models, the default FitConfig, and the tempered pick). Every
output column is compared with the reference within tolerances, since speed changes are not bit-for-bit:

  discrete columns (template indices, ranks)   identical in >= 1 - --max-frac of the stars (default 0.1:
                                               the synthetic grid has near-degenerate templates and few stars)
  float columns                                |a - b| <= atol + rtol |b| (default 1e-4, 1e-4) in the same
                                               fraction of stars; NaN equals NaN
  screen offsets (ATOL)                        |a - b| <= the column's own atol: <model>_lnZ_offset is a
                                               refined lnZ minus a float32 screen lnz_rel ~ y2 / 2, so it
                                               moves by 0.02-0.4 when the input flux moves by 1e-7 (checked
                                               on this problem with the pre-plan code); lnZ_model, which
                                               carries it with the tail weight only, moves by 1e-4
  tie labels (TIES)                            printed, not checked: which of two candidates with the same
                                               solution is reported (the E start of the best stage-1 seed,
                                               s_scan, when several starts converge to one solution; the
                                               rank of a seed that duplicates a screen candidate) flips with
                                               rounding, while E_scan, the template and every fitted number
                                               agree

The committed reference (tests/reference/fit_regression_cpu.npz) was made on CPU with the PyTorch pair screen;
on a GPU the CUDA kernel's float32 screen differs at the 1e-3 level, so compare GPU runs against a
reference saved on the same GPU with the old code.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xpob.fit                                                  # noqa: E402
from xpob.fit import FitConfig, Grids                           # noqa: E402

# Also runs on the code before the speed-ups (main at 1.2.0: no e_fold, no to_host), to save a reference
# on the same GPU: python tests/fit_regression.py --save REF.npz with this file over a main checkout.
E_FOLD = getattr(xpob.fit, "E_FOLD", None)


def fit_observed(*args, e_fold=None):
    kw = {} if e_fold is None else {"e_fold": e_fold}
    return xpob.fit.fit_observed(*args, **kw)


def to_host(o):
    if hasattr(xpob.fit, "to_host"):
        return xpob.fit.to_host(o)
    return {k: v.cpu().numpy() for k, v in o.items()}

L = 60
REF = Path(__file__).resolve().parent / "reference" / "fit_regression_cpu.npz"
TIES = ("s_scan", "ms_rank", "msms_rank")
ATOL = {"ms_lnZ_offset": 0.5, "msms_lnZ_offset": 0.5}


def problem(M=48, N=24, seed=3):
    """(grid arrays, star arrays) as numpy float64."""
    rng = np.random.default_rng(seed)
    lam = np.linspace(392.0, 982.0, L)
    x = (lam - 392.0) / 590.0
    A = 1.6 * (550.0 / lam) ** 1.4                                  # extinction curve, per unit E (tau)
    temp = np.linspace(-1.0, 1.0, M)                                # hot (-1) to cool (+1)
    lum = 10 ** (-0.4 * np.linspace(-4.0, 3.0, M))                  # bright to faint
    shape = np.exp(-temp[:, None] * 2.5 * (x[None, :] - 0.4)) * (1 + 0.05 * np.sin(6 * x + temp[:, None]))
    flux = lum[:, None] * shape / shape.mean(1, keepdims=True) * 50.0
    # fractional template covariance: smooth, low rank plus a floor, different per template
    B = np.stack([np.ones(L), x - 0.5, (x - 0.5) ** 2, np.sin(4 * x)], 1)
    F = np.empty((M, L, L))
    for m in range(M):
        w = rng.uniform(0.2, 1.0, 4) * 1e-3
        F[m] = (B * w) @ B.T + np.eye(L) * rng.uniform(1e-6, 1e-5)
    counts = rng.integers(5, 200, M).astype(float)
    labels = {"bp_rp": np.linspace(-0.3, 1.2, M), "mg": np.linspace(-4.0, 3.0, M)}

    plx = rng.uniform(0.3, 3.0, N)                                  # mas
    eplx = plx / rng.uniform(3.0, 30.0, N)
    E_map = rng.uniform(0.05, 1.5, N)
    sigE = E_map * 0.15 + 0.02
    E_true = np.clip(E_map + rng.normal(0, 1, N) * sigE, 0.0, None)
    fl, cov = np.empty((N, L)), np.empty((N, L, L))
    for n in range(N):
        i = rng.integers(0, M)
        s = flux[i] * rng.normal(1.0, 0.03)
        if n % 2:                                                  # every other star a pair
            j = min(M - 1, i + rng.integers(0, 12))
            s = s + flux[j] * rng.normal(1.0, 0.03)
        s = s * (plx[n] / 100.0) ** 2 * np.exp(-A * E_true[n])     # observed frame
        X = rng.normal(size=(L, 6)) * (0.02 * s.mean())
        Cn = X @ X.T + np.diag((0.01 * s + 0.002 * s.mean()) ** 2)
        fl[n] = s + np.linalg.cholesky(Cn) @ rng.normal(size=L)
        cov[n] = Cn
    return (flux, A, F, counts, labels), (fl, cov, plx, eplx, E_map, sigE)


def apply_fit_args(cfg, fit_args=""):
    """cfg with xpob.fit-style overrides of FitConfig fields, e.g. "--fused-screen 1" (xpob.fitargs)."""
    if not fit_args:
        return cfg
    from xpob.fitargs import config_from_args
    return config_from_args(fit_args, base=cfg)


def test_config(fit_args=""):
    """The test's FitConfig, with fit_args applied (apply_fit_args)."""
    return apply_fit_args(replace(FitConfig(), pick_temper=True, k_ms=24, k_msms=64, ret_top=4), fit_args)


def run(device="cpu", batch=8, cfg=None, e_fold=E_FOLD):
    """Fit the synthetic stars; returns {column: numpy array}."""
    from xpob.distance import lnk_moments
    (flux, A, F, counts, labels), (fl, cov, plx, eplx, E_map, sigE) = problem()
    G = Grids(flux, A, device, F, counts)
    G.ms_lab = tuple(torch.as_tensor(labels[k], device=device, dtype=torch.float64) for k in ("bp_rp", "mg"))
    cfg = cfg or test_config()
    m_u, s_u = lnk_moments(plx, eplx, cfg.distance_L_kpc)
    dev = dict(device=device, dtype=torch.float64)
    res = {}
    with torch.no_grad():
        for b0 in range(0, len(plx), batch):
            b = slice(b0, b0 + batch)
            o = fit_observed(*(torch.as_tensor(v[b], **dev) for v in (fl, cov, plx, E_map, m_u, s_u, sigE)),
                             G, cfg, e_fold=e_fold)
            for k, v in to_host(o).items():
                res.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in res.items()}


def compare(new, ref, rtol=1e-4, atol=1e-4, max_frac=0.1):
    """Print per-column agreement; True if at most max_frac of the rows of every shared column (but the
    tie labels) differ beyond the tolerance."""
    ok, n = True, None
    missing = sorted(set(ref) - set(new))
    for k in sorted(ref):
        if k not in new:
            continue
        a, b = np.asarray(new[k]), np.asarray(ref[k])
        n = len(b)
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            a, b = a.astype(float), b.astype(float)
            with np.errstate(invalid="ignore"):
                good = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= ATOL.get(k, atol) + rtol * np.abs(b))
        else:
            good = a == b
        good = good.reshape(n, -1).all(1)
        frac = good.mean()
        if frac < 1.0:
            print(f"  {k:22s} agree in {frac:6.1%} of {n} stars" + ("   (tie label, not checked)" if k in TIES else ""))
        ok &= 1.0 - frac <= max_frac or k in TIES
    if missing:
        print("  missing columns:", missing)
    print(f"  {len(ref)} reference columns compared")
    return ok and not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--save", default=None, help="write the outputs to this .npz")
    g.add_argument("--check", default=str(REF), help="compare with this .npz (default: the committed CPU one)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--max-frac", type=float, default=0.1,
                    help="fraction of stars allowed to differ beyond the tolerance (as in compare_tables)")
    ap.add_argument("--e-fold", type=int, default=E_FOLD, help="extinction starts per batched call (0 = all)")
    ap.add_argument("--fit-args", default="", help="FitConfig overrides on top of the test's, e.g. "
                    "'--fused-screen 1' (xpob.fit options; FitConfig fields only)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = run(a.device, cfg=test_config(a.fit_args), e_fold=a.e_fold)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.save, **out)
        print(f"wrote {a.save} ({len(out)} columns)")
        return
    ok = compare(out, dict(np.load(a.check)), a.rtol, a.atol, a.max_frac)
    print("PASS fit regression" if ok else "FAIL fit regression")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
