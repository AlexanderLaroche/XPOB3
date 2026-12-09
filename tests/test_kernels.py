"""
The CUDA pair-screen kernels (xpob/kernels.py) must reproduce the PyTorch reference paths, also with a
prior mean c0 of the extinction term, and c0 = 0 must equal no c0. GPU only.

    python tests/test_kernels.py            # + a timing of the pair screen at M = 2000 (--no-time to skip)

  pair_kernel        element-wise stage of screen.screen_pairs vs its PyTorch path
  pair_fused_kernel  screen.screen_pairs_fused with the kernel vs with its PyTorch pass (same algorithm),
                     and vs screen_pairs with pair_kernel (the current screen): same admissible top k,
                     S / lnz to 1e-3, lse_all and mass_out
  refine_kernel      kernels.refine_f32 vs refine._refine_block in float32 (single and pair, with the
                     distance parameter, template covariances by index): theta, chi2, lnZ to 1e-4 where
                     the PyTorch pass converged; the same failed flags
"""

import sys
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xpob import kernels                                             # noqa: E402
from xpob.linalg import amplitude_prior_precision                    # noqa: E402
from xpob import screen as scr                                       # noqa: E402
from xpob.screen import screen_pairs, screen_pairs_fused, template_stats   # noqa: E402


def problem(seed, N, M, L):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = dict(device="cuda", dtype=torch.float32)
    T = torch.rand((N, M, L), generator=g, **dev) * 3 + 0.5
    U = T * torch.linspace(4, 1, L, **dev)
    y = (T[:, 3] + 0.6 * T[:, 7]) + 0.05 * torch.randn((N, L), generator=g, **dev)
    q = amplitude_prior_precision(torch.rand(N, generator=g, **dev) * 0.2 + 0.02, 0.03, 0.03)
    ivc = 1 / (torch.rand(N, generator=g, **dev) * 0.1 + 0.01) ** 2
    c0 = (torch.rand(N, generator=g, **dev) - 0.5) * 0.6
    return (T, U, template_stats(T, U, y), *q, ivc, 1 / (y * y).sum(1), T.sum(-1)[0], 0.1), c0, g


def run_fused(seed=1, N=6, M=333, L=60, k=128):
    common, c0, g = problem(seed, N, M, L)
    extra = torch.randint(0, M * M, (N, 16), generator=g, device="cuda")
    extra[:, 0] = -1
    a = screen_pairs_fused(*common, k, c0=c0, extra=extra)                        # CUDA kernel
    b = screen_pairs_fused(*common, k, c0=c0, extra=extra,
                           backend=partial(scr._fused_pass_torch, nsub=2))         # its PyTorch pass
    c = screen_pairs(*common, k, 2, use_kernel=True, c0=c0, extra=extra)          # current screen
    for name, r in (("torch pass", b), ("screen_pairs", c)):
        fin = torch.isfinite(r["S"])
        assert torch.equal(fin, torch.isfinite(a["S"])), name
        rel = lambda x, y: ((x - y).abs() / y.abs().clamp_min(1e-3))[fin].max().item()
        # sorted S of the top k agree even where near-ties swap places
        err = max(rel(a["S"], r["S"]), rel(a["lnz"].nan_to_num(0, 0, 0), r["lnz"].nan_to_num(0, 0, 0)))
        same = ((a["i"] * M + a["j"])[:, :, None] == (r["i"] * M + r["j"])[:, None, :]).any(-1)[fin]
        d_lse = (a["lse_all"] - r["lse_all"]).abs().max().item()
        d_mass = (a["mass_out"] - r["mass_out"]).abs().max().item()
        assert err < 1e-3 and same.float().mean() > 0.97 and d_lse < 1e-2 and d_mass < 1e-3, \
            (name, err, same.float().mean().item(), d_lse, d_mass)
        print(f"PASS fused kernel == {name} (M = {M}): S/lnz rel err {err:.1e}, top-{k} overlap "
              f"{same.float().mean():.3f}, |d lse_all| {d_lse:.1e}, |d mass_out| {d_mass:.1e}")


def run_refine(seed=3, N=8, K=37, L=60, M=50, pair=True, n_iter=10):
    from xpob.refine import STEP_CAP32, TemplateCov, _refine_block, prior_matrix
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = dict(device="cuda", dtype=torch.float32)
    lam = torch.linspace(0, 1, L, **dev)
    grid = 1.0 + 0.5 * torch.sin(6 * lam[None] + torch.rand((M, 1), generator=g, **dev) * 6)
    A = 1.6 - lam
    X = torch.randn((N, L, L + 5), generator=g, **dev)
    C = X @ X.transpose(1, 2) * 1e-4 + torch.eye(L, **dev) * 1e-3
    Lc = torch.linalg.cholesky(C)
    Y = torch.randn((M, L, 4), generator=g, **dev)
    tab = Y @ Y.transpose(1, 2) * 1e-3 + torch.eye(L, **dev) * 1e-4
    i = torch.randint(0, M, (N, K), generator=g, device="cuda")
    j = torch.randint(0, M, (N, K), generator=g, device="cuda")
    f = grid[i[:, 0]] * 1.1 + (grid[j[:, 0]] * 0.4 if pair else 0)
    f = f * torch.exp(-A * 0.1) + (Lc @ torch.randn((N, L, 1), generator=g, **dev))[..., 0]
    F = lambda idx: TemplateCov({torch.float32: tab, torch.float64: tab.double()}, idx)
    P = 4 if pair else 3
    q = ((torch.full((N,), 25.0, **dev), torch.zeros(N, **dev), torch.full((N,), 100.0, **dev)) if pair
         else torch.full((N,), 25.0, **dev))
    Lam = prior_matrix(q, torch.full((N,), 10.0, **dev), torch.full((N,), 4.0, **dev)).float()
    mu = torch.tensor([1.0, 1.0, 0.0, 0.0] if pair else [1.0, 0.0, 0.0], **dev).repeat(N, 1, 1)
    mu[:, 0, P - 2] = 0.2 * torch.randn(N, generator=g, **dev)     # per-star dE prior mean, as fit_batch
    th0 = mu.expand(N, K, P) + 0.1 * torch.randn((N, K, P), generator=g, **dev)
    t1, t2 = grid[i], (grid[j] if pair else None)
    F1, F2 = F(i), (F(j) if pair else None)
    a = kernels.refine_f32(Lc, C, f, A, t1, t2, th0, Lam, mu, n_iter, F1, F2, True, STEP_CAP32)
    b = _refine_block(None, Lc, f, A, t1, t2, th0, Lam, mu, n_iter, F1.take(slice(None), torch.float32),
                      None if F2 is None else F2.take(slice(None), torch.float32), True, C=C)
    assert torch.equal(a["failed"], b["failed"]), "failed flags differ"
    ok = ~b["failed"] & (b["step"] < 1e-3) & torch.isfinite(b["lnZ"])
    rel = lambda x, y: ((x - y).abs() / y.abs().clamp_min(1.0))[ok].max().item()
    errs = {"theta": rel(a["theta"], b["theta"]), "chi2": rel(a["chi2"], b["chi2"]), "lnZ": rel(a["lnZ"], b["lnZ"])}
    assert max(errs.values()) < 1e-4, errs
    print(f"PASS refine kernel == _refine_block ({'pair' if pair else 'single'}, {int(ok.sum())} of {N * K} "
          f"converged candidates): " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def time_screens(N=128, M=2000, L=60, k=128, reps=3):
    """ms per 128-star screen: screen_pairs with pair_kernel (nsub 8) vs screen_pairs_fused."""
    common, c0, _ = problem(2, N, M, L)
    out = {}
    for name, f in (("screen_pairs + pair_kernel", lambda: screen_pairs(*common, k, 8, use_kernel=True, c0=c0)),
                    ("screen_pairs_fused", lambda: screen_pairs_fused(*common, k, c0=c0))):
        f()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.reset_peak_memory_stats()
        a.record()
        for _ in range(reps):
            f()
        b.record()
        torch.cuda.synchronize()
        out[name] = (a.elapsed_time(b) / reps, torch.cuda.max_memory_allocated() / 2 ** 20)
    print(f"pair screen, {N} stars, M = {M}, {torch.cuda.get_device_name()}:")
    for name, (ms, mb) in out.items():
        print(f"  {name:28s} {ms:8.1f} ms   peak {mb:7.0f} MB")


def run(seed=0, N=5, M=40, L=60, with_c0=False):
    base, c0, _ = problem(seed, N, M, L)
    common = (*base, M * M, 2)
    c0 = c0 if with_c0 else None
    a = screen_pairs(*common, use_kernel=True, c0=c0)
    b = screen_pairs(*common, use_kernel=False, c0=c0)
    if with_c0:
        z = screen_pairs(*common, use_kernel=True, c0=c0 * 0)
        n = screen_pairs(*common, use_kernel=True)
        assert torch.equal(z["S"], n["S"]) and torch.equal(z["i"], n["i"]), "c0 = 0 differs from no c0"
    # Results come back sorted by S; compare per pair by putting both on (i, j).
    def grid(r, key):
        g = torch.full((N, M, M), float("nan"), device="cuda")
        g[torch.arange(N, device="cuda")[:, None], r["i"], r["j"]] = r[key]
        return g
    Sa, Sb = grid(a, "S"), grid(b, "S")
    fin = torch.isfinite(Sb)
    assert torch.equal(fin, torch.isfinite(Sa)), "admissible sets differ"
    rel = lambda x, y, m: ((x - y).abs() / y.abs().clamp_min(1e-3))[m].max().item()
    errs = {"S": rel(Sa, Sb, fin)}
    # theta is only determined where the 3x3 system is well conditioned (finite
    # lnz); elsewhere it is numerically arbitrary and S is an upper bound.
    well = torch.isfinite(grid(b, "lnz")) & fin
    for key in ("a1", "a2", "c"):
        errs[key] = rel(grid(a, key), grid(b, key), well)
    top_same = (a["i"][:, :20] == b["i"][:, :20]).float().mean().item()
    assert max(errs.values()) < 1e-3, errs
    assert abs(a["lse_all"] - b["lse_all"]).max().item() < 1e-2
    print(f"PASS kernel == torch{' (c0)' if with_c0 else ''}: max rel err {max(errs.values()):.1e}, "
          f"top-20 order agreement {top_same:.3f}, admissible {int(fin.sum())}")


if __name__ == "__main__":
    if not kernels.available():
        raise SystemExit("the CUDA kernel library is not available")
    for c in (False, True):
        run(with_c0=c)
    run_fused()
    run_fused(M=64, k=40)
    run_refine(pair=False)
    run_refine(pair=True)
    if "--no-time" not in sys.argv:
        time_screens()
