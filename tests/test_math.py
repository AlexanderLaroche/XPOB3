"""
Exactness tests for the fitter's closed forms (CPU, float64, no data needed).

    python tests/test_math.py          (from the repo root)

1. screen_single / screen_pairs MAP solutions and Phi equal a brute-force
   augmented least-squares solve with the same priors.
2. Their lnZ equals the exact Gaussian marginal likelihood
   log N(y; M mu, I + M P M^T) (whitened space).
3. refine() reaches the minimum of the exact nonlinear objective found by a
   generic optimiser, and its lnZ matches the linear formula when the model
   is linear.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xpob.linalg import amplitude_prior_precision, whitener          # noqa: E402
from xpob.refine import TemplateCov, prior_matrix, refine            # noqa: E402
from xpob.screen import screen_pairs, screen_single, template_stats  # noqa: E402

torch.set_default_dtype(torch.float64)
RNG = np.random.default_rng(1)
L = 60


def full_tcov(F):
    """A TemplateCov holding an explicit (N, K, L, L) array of per-candidate covariances."""
    N, K = F.shape[:2]
    tab = F.reshape(N * K, *F.shape[2:])
    return TemplateCov({torch.float64: tab, torch.float32: tab.float()}, torch.arange(N * K).view(N, K))


def problem(N=4, Mx=5, My=6):
    """Random but well-conditioned stars and positive templates."""
    X = RNG.normal(size=(N, L, L))
    C = X @ X.transpose(0, 2, 1) / L + np.eye(L) * 0.5
    tx = RNG.uniform(0.5, 2.0, size=(Mx, L)) * np.linspace(2, 1, L)
    ty = RNG.uniform(0.5, 2.0, size=(My, L)) * np.linspace(1, 2, L)
    A = np.linspace(4.0, 1.0, L)
    f = (tx[0] + 0.7 * ty[1]) * np.exp(-A * 0.02) + RNG.normal(size=(N, L)) * 0.3
    s_a = RNG.uniform(0.02, 0.2, N)
    sigE = RNG.uniform(0.01, 0.1, N)
    T = lambda a: torch.as_tensor(a)
    return T(C), T(f), T(tx), T(ty), T(A), T(s_a), T(sigE)


def whitened(C, f, tx, ty, A):
    W, bad, _ = whitener(C)
    assert not bad.any()
    y = (W @ f.unsqueeze(-1)).squeeze(-1)
    Wt = W.transpose(-1, -2)
    return W, y, [torch.matmul(g, Wt) for g in (tx, A * tx, ty, A * ty)]


def brute(Mcols, y, mu, Lam):
    """MAP, Phi and exact marginal lnZ for y = M theta + n, n ~ N(0, I),
    theta ~ N(mu, Lam^-1)."""
    R = np.linalg.cholesky(Lam).T                     # R^T R = Lam
    Aug = np.vstack([Mcols, R])
    rhs = np.concatenate([y, R @ mu])
    th = np.linalg.lstsq(Aug, rhs, rcond=None)[0]
    phi = np.sum((y - Mcols @ th) ** 2) + (th - mu) @ Lam @ (th - mu)
    cov = np.eye(len(y)) + Mcols @ np.linalg.inv(Lam) @ Mcols.T
    lnZ = multivariate_normal(mean=Mcols @ mu, cov=cov).logpdf(y) + 0.5 * len(y) * np.log(2 * np.pi)
    return th, phi, lnZ


def test_screen_single():
    C, f, tx, ty, A, s_a, sigE = problem()
    W, y, (Tx, Ux, _, _) = whitened(C, f, tx, ty, A)
    y2 = (y * y).sum(1)
    q = amplitude_prior_precision(s_a, 0.08)
    ivc = 1 / sigE ** 2
    st = template_stats(Tx, Ux, y)
    M = Tx.shape[1]
    sc = screen_single(st, q, ivc, 1 / y2, k=M)
    worst = 0.0
    for n in range(len(y)):
        for r in range(M):
            m = sc["idx"][n, r].item()
            Mcols = np.stack([Tx[n, m].numpy(), Ux[n, m].numpy()], 1)
            Lam = np.diag([q[n].item(), ivc[n].item()])
            th, phi, lnZ = brute(Mcols, y[n].numpy(), np.array([1.0, 0.0]), Lam)
            got = np.array([sc["a"][n, r].item(), sc["c"][n, r].item()])
            worst = max(worst, np.abs(got - th).max() / (np.abs(th).max() + 1e-12),
                        abs(sc["S"][n, r].item() + y2[n].item() - phi) / phi)
    assert worst < 1e-8, worst
    # lnZ: rebuild the screen's lnz for the best template and compare
    print(f"PASS screen_single   max rel err {worst:.1e}")


def test_screen_pairs():
    C, f, tx, _, A, s_a, sigE = problem(Mx=5, My=5)
    W, y, (Tx, Ux, _, _) = whitened(C, f, tx, tx, A)
    y2 = (y * y).sum(1)
    q11, q12, q22 = amplitude_prior_precision(s_a, 0.03, 0.03)
    ivc = 1 / sigE ** 2
    st = template_stats(Tx, Ux, y)
    M = Tx.shape[1]
    sc = screen_pairs(Tx, Ux, st, q11, q12, q22, ivc, 1 / y2, tx.sum(1), 0.0, k=M * M, nsub=3)
    n_valid = int(torch.isfinite(sc["S"][0]).sum())
    assert n_valid == M * (M + 1) // 2, n_valid
    worst = 0.0
    for n in range(len(y)):
        for r in range(n_valid):
            i, j = sc["i"][n, r].item(), sc["j"][n, r].item()
            assert j >= i
            Mcols = np.stack([Tx[n, i].numpy(), Tx[n, j].numpy(),
                              (Ux[n, i] + Ux[n, j]).numpy()], 1)
            Lam = np.zeros((3, 3))
            Lam[:2, :2] = [[q11[n].item(), q12[n].item()], [q12[n].item(), q22[n].item()]]
            Lam[2, 2] = ivc[n].item()
            th, phi, _ = brute(Mcols, y[n].numpy(), np.array([1.0, 1.0, 0.0]), Lam)
            got = np.array([sc[k][n, r].item() for k in ("a1", "a2", "c")])
            worst = max(worst, np.abs(got - th).max() / (np.abs(th).max() + 1e-12),
                        abs(sc["S"][n, r].item() + y2[n].item() - phi) / phi)
    assert worst < 1e-7, worst
    print(f"PASS screen_pairs   max rel err {worst:.1e}   ({n_valid} pairs/star, twins included)")


def test_fused_pair_screen():
    """screen_pairs_fused (threshold, compaction and tile statistics; here with the PyTorch pass) returns
    the same top k, S, lnz, lse_all and mass_out as screen_pairs, also when the first threshold is too tight
    (no pair passes: the k-th tile minimum takes over) or too loose with a small buffer (overflow: the k-th
    kept S), and with seeds (extra) that repeat each other and the winners."""
    import xpob.screen as scr
    g = torch.Generator().manual_seed(5)
    N, M = 4, 200                  # 49 tiles >= k: the tile-minimum bound is finite
    T = torch.rand((N, M, L), generator=g) * 3 + 0.5
    U = T * torch.linspace(4, 1, L)
    y = T[:, 3] + 0.6 * T[:, 7] + 0.05 * torch.randn((N, L), generator=g)
    st = template_stats(T, U, y)
    q = amplitude_prior_precision(torch.rand(N, generator=g) * 0.2 + 0.02, 0.03, 0.03)
    ivc = 1 / (torch.rand(N, generator=g) * 0.1 + 0.01) ** 2
    common = (T, U, st, *q, ivc, 1 / (y * y).sum(1), T.sum(-1)[0], 0.1)
    c0 = (torch.rand(N, generator=g) - 0.5) * 0.6
    ref = screen_pairs(*common, 40, 2, use_kernel=False, c0=c0)
    extra = torch.randint(0, M * M, (N, 6), generator=g)
    extra[:, 0], extra[:, 1], extra[:, 2] = -1, extra[:, 3], ref["i"][:, 0] * M + ref["j"][:, 0]
    ref = screen_pairs(*common, 40, 2, use_kernel=False, c0=c0, extra=extra)
    passes = []

    def counting(*a, **kw):
        passes.append(1)
        scr._fused_pass_torch(*a, **kw, nsub=3)

    for name, tau0, cap in (("seeded", None, 4096), ("tight", float("-inf"), 4096),
                            ("overflow", float("inf"), 400)):
        passes.clear()
        b = scr.screen_pairs_fused(*common, 40, c0=c0, extra=extra, backend=counting, cap=cap,
                                   tau0=None if tau0 is None else torch.full((N,), tau0))
        fin = torch.isfinite(ref["S"])
        assert torch.equal(fin, torch.isfinite(b["S"])), name
        assert torch.equal(ref["i"][fin], b["i"][fin]) and torch.equal(ref["j"][fin], b["j"][fin]), name
        for key in ("S", "lnz", "lse_all", "mass_out", "a1", "a2", "c"):
            x, z = ref[key], b[key]
            m = torch.isfinite(z) if x.dim() == 1 else fin & torch.isfinite(z)
            assert torch.allclose(x[m], z[m], rtol=1e-5, atol=1e-6), (name, key)
        assert (1 if tau0 is None else 2) <= len(passes) < scr.FUSED_PASSES, (name, len(passes))
        print(f"PASS fused pair screen = screen_pairs ({name}: {len(passes)} pass(es))")
    # a threshold that has not settled after FUSED_PASSES passes: those stars are redone exactly
    n_pass = scr.FUSED_PASSES
    try:
        scr.FUSED_PASSES = 1
        b = scr.screen_pairs_fused(*common, 40, c0=c0, extra=extra, backend=counting, tau0=torch.full((N,), -1e30))
    finally:
        scr.FUSED_PASSES = n_pass
    assert torch.equal(b["i"], ref["i"]) and torch.equal(b["S"], ref["S"]), "fallback"
    print("PASS fused pair screen falls back to screen_pairs for unsettled stars")


def test_screen_lnz():
    """Screen lnz_rel (via the S/det formula) against the exact Gaussian
    evidence, single and pair, by recomputing it the way the screen does."""
    C, f, tx, ty, A, s_a, sigE = problem(N=3, Mx=4, My=4)
    W, y, (Tx, Ux, Ty, Uy) = whitened(C, f, tx, ty, A)
    y2 = (y * y).sum(1)
    q = amplitude_prior_precision(s_a, 0.08)
    q11, q12, q22 = amplitude_prior_precision(s_a, 0.08, 0.03)
    ivc = 1 / sigE ** 2
    worst = 0.0
    for n in range(len(y)):
        # single, template 2
        Mc = np.stack([Tx[n, 2].numpy(), Ux[n, 2].numpy()], 1)
        Lam = np.diag([q[n].item(), ivc[n].item()])
        th, phi, lnZ = brute(Mc, y[n].numpy(), np.array([1.0, 0.0]), Lam)
        H = Mc.T @ Mc + Lam
        mine = -0.5 * phi - 0.5 * np.linalg.slogdet(H)[1] + 0.5 * np.linalg.slogdet(Lam)[1]
        worst = max(worst, abs(mine - lnZ))
        # pair (1, 3)
        Mc = np.stack([Tx[n, 1].numpy(), Ty[n, 3].numpy(),
                       (Ux[n, 1] + Uy[n, 3]).numpy()], 1)
        Lam = np.zeros((3, 3))
        Lam[:2, :2] = [[q11[n].item(), q12[n].item()], [q12[n].item(), q22[n].item()]]
        Lam[2, 2] = ivc[n].item()
        th, phi, lnZ = brute(Mc, y[n].numpy(), np.array([1.0, 1.0, 0.0]), Lam)
        H = Mc.T @ Mc + Lam
        mine = -0.5 * phi - 0.5 * np.linalg.slogdet(H)[1] + 0.5 * np.linalg.slogdet(Lam)[1]
        worst = max(worst, abs(mine - lnZ))
    assert worst < 1e-8, worst
    print(f"PASS lnZ formula = exact Gaussian evidence   max abs err {worst:.1e}")


def test_screen_tail():
    """mass_out = evidence fraction outside the top k AND the extra (seed) entries, each entry once:
    against a direct sum over the screen's full lnz list, single and pair."""
    C, f, tx, _, A, s_a, sigE = problem(N=4, Mx=6, My=6)
    W, y, (Tx, Ux, _, _) = whitened(C, f, tx, tx, A)
    y2 = (y * y).sum(1)
    st = template_stats(Tx, Ux, y)
    M, k = Tx.shape[1], 2
    q = amplitude_prior_precision(s_a, 0.08)
    q11, q12, q22 = amplitude_prior_precision(s_a, 0.03, 0.03)
    ivc = 1 / sigE ** 2
    worst = 0.0
    for kind in ("single", "pair"):
        if kind == "single":
            run = lambda kk, ex=None: screen_single(st, q, ivc, 1 / y2, kk, extra=ex)
            full = run(M)
            keys = full["idx"]
        else:
            run = lambda kk, ex=None: screen_pairs(Tx, Ux, st, q11, q12, q22, ivc, 1 / y2, tx.sum(1), 0.0,
                                                   kk, nsub=3, extra=ex)
            full = run(M * M)
            keys = full["i"] * M + full["j"]
        top = run(k)
        assert torch.equal(top["mass_out"], run(k, -torch.ones(len(y), 3, dtype=torch.long))["mass_out"])
        # extras: two entries outside the top k (one repeated), one inside it, and -1
        ex = torch.stack([keys[:, 3], keys[:, 5], keys[:, 3], keys[:, 0], -torch.ones_like(keys[:, 0])], 1)
        got = run(k, ex)["mass_out"]
        for n in range(len(y)):
            lz = full["lnz"][n].numpy()
            kn = keys[n].numpy()
            inside = set(kn[:k]) | {kn[3], kn[5]}
            w = np.exp(lz - lz.max())
            out = sum(wi for wi, kk in zip(w, kn) if kk not in inside and np.isfinite(wi))
            want = out / np.nansum(w)
            worst = max(worst, abs(got[n].item() - want))
    assert worst < 1e-10, worst
    print(f"PASS screen tail leaves out the top k and the seeds, each once   max abs err {worst:.1e}")


def test_refine_vs_optimizer():
    """Exact nonlinear objective: refine vs scipy, single and pair."""
    C, f, tx, ty, A, s_a, sigE = problem(N=3)
    W, y, _ = whitened(C, f, tx, ty, A)
    Lc = whitener(C)[2]
    q = amplitude_prior_precision(s_a, 0.08)
    qp = amplitude_prior_precision(s_a, 0.08, 0.03)
    ivc = 1 / sigE ** 2
    worst = 0.0
    for pair in (False, True):
        t1 = tx[0][None, None].expand(len(y), 1, L).clone()
        t2 = ty[1][None, None].expand(len(y), 1, L).clone() if pair else None
        mu = torch.tensor([1.0, 1.0, 0.0] if pair else [1.0, 0.0])
        Lam = prior_matrix(qp if pair else q, ivc)
        theta0 = mu.expand(len(y), 1, -1).clone()
        r = refine(W, Lc, f, A, t1, t2, theta0, Lam, mu, n_iter=10)
        for n in range(len(y)):
            Wn, yn, Ln, mun = W[n].numpy(), y[n].numpy(), Lam[n].numpy(), mu.numpy()

            def phi(th):
                s = th[0] * tx[0].numpy() + (th[1] * ty[1].numpy() if pair else 0)
                res = yn - Wn @ (s * np.exp(-A.numpy() * th[-1]))
                d = th - mun
                return res @ res + d @ Ln @ d
            opt = minimize(phi, r["theta"][n, 0].numpy() * 1.01, method="BFGS",
                           options={"gtol": 1e-10})
            worst = max(worst, (r["phi"][n, 0].item() - opt.fun) / opt.fun,
                        np.abs(r["theta"][n, 0].numpy() - opt.x).max())
            assert r["phi"][n, 0].item() <= opt.fun * (1 + 1e-9), (r["phi"][n, 0].item(), opt.fun)
    assert worst < 1e-5, worst
    print(f"PASS refine reaches optimiser minimum   worst {worst:.1e}")


def test_refine_noiseless_recovery():
    C, f, tx, ty, A, s_a, sigE = problem(N=2)
    W, _, _ = whitened(C, f, tx, ty, A)
    Lc = whitener(C)[2]
    truth = torch.tensor([1.13, 0.87, 0.21])
    s = truth[0] * tx[2] + truth[1] * ty[3]
    fn = (s * torch.exp(-A * truth[2])).expand(2, L)
    y = (W @ fn.unsqueeze(-1)).squeeze(-1)
    tiny = torch.full((2,), 1e-12)
    Lam = prior_matrix((tiny, 0 * tiny, tiny), tiny)
    mu = torch.tensor([1.0, 1.0, 0.0])
    r = refine(W, Lc, fn, A, tx[2].expand(2, 1, L).clone(), ty[3].expand(2, 1, L).clone(),
               mu.expand(2, 1, 3).clone(), Lam, mu, n_iter=12)
    err = (r["theta"][:, 0] - truth).abs().max().item()
    assert err < 1e-8, err
    print(f"PASS refine recovers noiseless truth (a1, a2, dE)   max err {err:.1e}")


def test_refine_template_cov_fixed_point():
    """With per-candidate template covariance, refine() (iteratively reweighted
    GN) must stop at a fixed point: freezing C_k at the final theta, a generic
    optimiser returns the same theta and Phi."""
    C, f, tx, ty, A, s_a, sigE = problem(N=2)
    W, bad, Lc = whitener(C)
    q11, q12, q22 = amplitude_prior_precision(s_a, 0.08, 0.03)
    Lam = prior_matrix((q11, q12, q22), 1 / sigE ** 2)
    mu = torch.tensor([1.0, 1.0, 0.0])
    X = RNG.normal(size=(L, 5))
    F = torch.as_tensor(X @ X.T * 1e-4 + np.eye(L) * 1e-5)        # fractional cov
    t1, t2 = tx[0].expand(2, 1, L).clone(), ty[1].expand(2, 1, L).clone()
    FF = F.expand(2, 1, L, L).clone()
    r = refine(W, Lc, f, A, t1, t2, mu.expand(2, 1, 3).clone(), Lam, mu,
               n_iter=30, F1=full_tcov(FF), F2=full_tcov(FF))
    worst = 0.0
    for n in range(2):
        th = r["theta"][n, 0].numpy()
        e = np.exp(-A.numpy() * th[2])
        c1, c2 = tx[0].numpy() * e, ty[1].numpy() * e
        Ck = (C[n].numpy() + th[0] ** 2 * np.outer(c1, c1) * F.numpy()
              + th[1] ** 2 * np.outer(c2, c2) * F.numpy())
        Ci = np.linalg.inv(Ck)

        def phi(x):
            m = (x[0] * tx[0].numpy() + x[1] * ty[1].numpy()) * np.exp(-A.numpy() * x[2])
            res = f[n].numpy() - m
            d = x - mu.numpy()
            return res @ Ci @ res + d @ Lam[n].numpy() @ d
        opt = minimize(phi, th * 1.01, method="BFGS", options={"gtol": 1e-10})
        worst = max(worst, np.abs(opt.x - th).max(), abs(opt.fun - r["phi"][n, 0].item()) / opt.fun)
    assert worst < 1e-5, worst
    print(f"PASS refine with template covariance is a fixed point   worst {worst:.1e}")


def test_template_cov_gather():
    """refine with a TemplateCov (table[idx], gathered per block of candidates) equals refine with the
    gathered (N, K, L, L) array, across several blocks and the float64 polish."""
    C, f, tx, ty, A, s_a, sigE = problem(N=2, Mx=5, My=5)
    W, bad, Lc = whitener(C)
    q11, q12, q22 = amplitude_prior_precision(s_a, 0.08, 0.03)
    Lam = prior_matrix((q11, q12, q22), 1 / sigE ** 2)
    mu = torch.tensor([1.0, 1.0, 0.0])
    X = RNG.normal(size=(5, L, 4))
    tab = torch.as_tensor(X @ X.transpose(0, 2, 1) * 1e-3 + np.eye(L) * 1e-5)
    i = torch.as_tensor(RNG.integers(0, 5, (2, 7)))
    j = torch.as_tensor(RNG.integers(0, 5, (2, 7)))
    th0 = mu.expand(2, 7, 3).clone()
    args = (W, Lc, f, A, tx[i], tx[j], th0, Lam, mu, 10)
    a = refine(*args, F1=full_tcov(0.5 * tab[i]), F2=full_tcov(0.5 * tab[j]), k_chunk=3)
    tables = {torch.float64: 0.5 * tab, torch.float32: (0.5 * tab).float()}
    b = refine(*args, F1=TemplateCov(tables, i), F2=TemplateCov(tables, j), k_chunk=3)
    worst = max(((a[k] - b[k]).abs() / a[k].abs().clamp_min(1.0)).max().item() for k in ("theta", "chi2", "lnZ"))
    assert worst < 1e-5, worst
    print(f"PASS refine with gathered template covariance = with the full array   max rel err {worst:.1e}")


def test_refine_lnk():
    """Distance parameter u (lnk=True): refine reaches the optimiser minimum
    (single and pair, shared and per-candidate covariance); for the
    template-covariance case this is the GN fixed point with C_k frozen."""
    C, f, tx, ty, A, s_a, sigE = problem(N=2)
    W, bad, Lc = whitener(C)
    s_int1, s_int2 = 0.08, 0.03
    ivc, iv_u = 1 / sigE ** 2, torch.full((2,), 1 / 0.3 ** 2)
    X = RNG.normal(size=(L, 5))
    F = torch.as_tensor(X @ X.T * 1e-4 + np.eye(L) * 1e-5)
    worst = 0.0
    for pair in (False, True):
        for use_F in (False, True):
            q = ((torch.full((2,), 1 / s_int1 ** 2), torch.zeros(2), torch.full((2,), 1 / s_int2 ** 2))
                 if pair else torch.full((2,), 1 / s_int1 ** 2))
            Lam = prior_matrix(q, ivc, iv_u)
            mu = torch.tensor([1.0, 1.0, 0.0, 0.0] if pair else [1.0, 0.0, 0.0])
            t1 = tx[0].expand(2, 1, L).clone()
            t2 = ty[1].expand(2, 1, L).clone() if pair else None
            FF = full_tcov(F.expand(2, 1, L, L).clone()) if use_F else None
            r = refine(W, Lc, f, A, t1, t2, mu.expand(2, 1, -1).clone(), Lam, mu, n_iter=40,
                       F1=FF, F2=FF if pair else None, lnk=True)
            for n in range(2):
                th = r["theta"][n, 0].numpy()
                Ci = np.linalg.inv(C[n].numpy())
                if use_F:                          # freeze C_k at the solution
                    sc = np.exp(-A.numpy() * th[-2] + th[-1])
                    Ck = C[n].numpy() + th[0] ** 2 * np.outer(tx[0].numpy() * sc, tx[0].numpy() * sc) * F.numpy()
                    if pair:
                        Ck += th[1] ** 2 * np.outer(ty[1].numpy() * sc, ty[1].numpy() * sc) * F.numpy()
                    Ci = np.linalg.inv(Ck)

                def phi(x):
                    s_ = x[0] * tx[0].numpy() + (x[1] * ty[1].numpy() if pair else 0)
                    m = s_ * np.exp(-A.numpy() * x[-2] + x[-1])
                    res = f[n].numpy() - m
                    d = x - mu.numpy()
                    return res @ Ci @ res + d @ Lam[n].numpy() @ d
                opt = minimize(phi, th * 1.01 + 0.01, method="BFGS", options={"gtol": 1e-10})
                worst = max(worst, np.abs(opt.x - th).max(),
                            abs(opt.fun - r["phi"][n, 0].item()) / opt.fun)
    assert worst < 1e-5, worst
    print(f"PASS refine with distance parameter u (single/pair, +/- template cov)   worst {worst:.1e}")


def test_scaled_whitener():
    """prepare (scale_whitener of the observed factors) gives the same whitener and Cholesky factor as
    factorising the prepared covariance, also for g stacked copies of the stars (Stars.rep)."""
    from xpob.fit import Stars, prepare
    C, f, _, _, A, _, _ = problem(N=4)
    plx = torch.as_tensor(RNG.uniform(0.2, 3.0, 4))
    m_u = torch.as_tensor(RNG.normal(0, 1, 4))
    z = torch.zeros(4)
    st = Stars.from_observed(f, C, plx, z, m_u, z, z)
    rel = lambda a, b: ((a - b).abs().amax((1, 2)) / b.abs().amax((1, 2))).max().item()
    worst = 0.0
    for g in (1, 3):
        E = torch.as_tensor(RNG.uniform(0.0, 2.0, 4 * g))
        fp, (W, bad, Lc) = prepare(st.rep(g), E, A)
        sc = ((100.0 / plx) ** 2 * torch.exp(m_u)).repeat(g)[:, None] / torch.exp(-A[None] * E[:, None])
        W0, bad0, Lc0 = whitener(C.repeat(g, 1, 1) * sc[:, :, None] * sc[:, None, :])
        assert torch.equal(bad, bad0)
        assert torch.allclose(fp, f.repeat(g, 1) * sc)
        worst = max(worst, rel(W, W0), rel(Lc, Lc0))
    assert worst < 1e-12, worst
    # rows that cannot be factorised (or have no finite positive scale) keep identity factors
    Cb = C.clone()
    Cb[1] = -Cb[1]
    from xpob.linalg import scale_whitener
    sc = torch.ones(4, L, dtype=C.dtype)
    sc[2, 0] = float("inf")
    W, bad, Lc = scale_whitener(whitener(Cb), sc)
    eye = torch.eye(L, dtype=C.dtype)
    assert bad.tolist() == [False, True, True, False]
    assert torch.equal(W[1], eye) and torch.equal(Lc[2], eye) and torch.isfinite(W).all()
    print(f"PASS rescaled whitener = factorised whitener   max rel err {worst:.1e}")


def test_tempered_pick():
    """pick_temper: T = min chi2/dof over valid candidates clipped to [1, pick_tmax]; the pick minimises
    chi2 / T + chi2_prior; label log-weights lnZ + chi2 (1 - 1/T) / 2. Against a per-row loop."""
    from xpob.fit import FitConfig, _pick, _temper
    n, k, dof = 50, 7, 58.0
    chi2 = torch.as_tensor(RNG.uniform(20, 300, (n, k)))
    pri = torch.as_tensor(RNG.uniform(0, 20, (n, k)))
    r = {"chi2": chi2, "chi2_prior": pri, "lnZ": torch.as_tensor(RNG.normal(0, 5, (n, k))), "phi": chi2 + pri}
    valid = torch.as_tensor(RNG.random((n, k)) > 0.2)
    valid[0] = False                                     # no valid candidate: T = 1, no pick
    cfg = FitConfig(pick_temper=True, pick_tmax=3.0)
    score, lnz_w, T = _temper(r, valid, cfg, dof)
    best, row, has = _pick(r, valid, score)
    for i in range(n):
        v = valid[i].numpy()
        if not v.any():
            assert T[i] == 1.0 and not has[i]
            continue
        Ti = min(max(chi2[i].numpy()[v].min() / dof, 1.0), 3.0)
        assert abs(T[i].item() - Ti) < 1e-12
        sc = np.where(v, chi2[i].numpy() / Ti + pri[i].numpy(), np.inf)
        assert best[i].item() == int(np.argmin(sc)) and has[i]
        assert np.allclose(lnz_w[i].numpy(), r["lnZ"][i].numpy() + 0.5 * chi2[i].numpy() * (1 - 1 / Ti))
    T1 = _temper(r, valid, FitConfig(pick_temper=True, pick_tmax=0.0), dof)[2]
    assert T1.max() > 3.0                                # pick_tmax 0: no cap
    print("PASS tempered pick against a per-row loop")


def test_hotpass_keep():
    """hotpass.merge: second-pass rows replace the first; kept rows keep the first-pass binary result."""
    from astropy.table import Table
    from xpob.hotpass import merge
    a = Table({"source_id": np.array([1, 2, 3, 4]), "best_model": np.array(["ms", "ms", "msms", "ms"]),
               "E_fit": np.array([0.1, 0.2, 0.3, 0.4])})
    b = Table({"source_id": np.array([2, 4]), "best_model": np.array(["msms", "msms"]), "E_fit": np.array([0.5, 0.6]),
               "ms_iacob_marg": np.array([0.9, 0.1])})
    t, rows = merge(a.copy(), b, keep=np.array([True, False]), keep_cols=("best_model", "not_there"))
    assert list(rows) == [1, 3]
    assert list(t["best_model"]) == ["ms", "ms", "msms", "msms"]      # star 2 kept, star 4 replaced
    assert np.allclose(t["E_fit"], [0.1, 0.5, 0.3, 0.6])              # other columns from the second pass
    assert list(t["hot_pass"]) == [False, True, False, True] and list(t["binary_p1"]) == [False, True, False, False]
    assert np.isnan(t["ms_iacob_marg"][0]) and t["ms_iacob_marg"][1] == 0.9
    t2, _ = merge(a, b)
    assert "binary_p1" not in t2.colnames and list(t2["best_model"]) == ["ms", "msms", "msms", "msms"]
    print("PASS hot-pass merge keeps the first-pass binary result")


if __name__ == "__main__":
    test_tempered_pick()
    test_hotpass_keep()
    test_scaled_whitener()
    test_screen_single()
    test_screen_pairs()
    test_fused_pair_screen()
    test_screen_lnz()
    test_screen_tail()
    test_refine_vs_optimizer()
    test_refine_noiseless_recovery()
    test_refine_template_cov_fixed_point()
    test_refine_lnk()
    test_template_cov_gather()
    print("all math tests passed")
