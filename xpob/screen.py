"""
Stage 1: closed-form screen over every template and every template pair.

Model (whitened, linearised in the extinction correction):

    single:  y ~ a T + c U
    pair:    y ~ a1 T_i + a2 T_j + c (U_i + U_j),   j >= i

with T = W t, U = W (A_lam * t), W the whitener, and c ~ -dE the linearised
extinction correction relative to the map (dE = E_true - E_map). Priors:

    amplitudes  ~ N(1, P_a)      P_a from parallax + grid spacing
                                 (linalg.amplitude_prior_precision)
    c           ~ N(0, sigma_E^2)

Phi = |y - M theta|^2 + (theta - mu)^T Lam (theta - mu) is quadratic, so the
MAP is one small solve per model, H theta = b with H = M^T M + Lam,
b = M^T y + Lam mu, and the marginal likelihood (exact for this linear model,
up to the per-star constant -1/2 ln det(2 pi C)) is

    lnZ = -Phi_min/2 - ln det H / 2 + ln det Lam / 2.

The screen ranks by S = Phi(theta) - y2 and reports lnz_rel = lnZ + y2/2.

Numerics (float32). For near-collinear pairs (twins, adjacent templates, or
templates much brighter than the star) the 3x3 solve is inaccurate. So:

  * S is the FULL objective evaluated at the computed theta,
        S = theta^T H theta - 2 b^T theta + mu^T Lam mu,
    not the shortcut mu^T Lam mu - b^T theta, which is only valid at the exact
    solution and turns solve errors into spuriously LOW scores. The full form
    is >= the true minimum for any theta, so an inaccurate solve can only make
    a candidate look worse. Amplitudes are clamped to [0, A_MAX] and c to
    |c| <= C_MAX first, which keeps every term bounded.
  * The evidence needs ln det H, which is unreliable when H is nearly
    singular in float32. Entries whose correlation-matrix determinant
    det H / prod(diag H) is below RD_MIN are left out of the evidence sums
    (lse_all, mass_out) but still ranked by S.

Reported numbers come from the float64 refinement (refine.py) of the top-k.
"""

import math
from functools import partial

import torch

from . import profiling
from .kernels import FUSED_TILE as TILE   # fused pair screen: pairs in TILE x TILE tiles (kernels.py FT)
from .linalg import solve_sym2, solve_sym3

A_MAX = 10.0     # amplitude clamp before evaluating S (prior mean is 1)
C_MAX = 5.0      # |linearised dE| clamp, in units of E
RD_MIN = 1e-5    # min det(H)/prod(diag H) for a float32 ln det to be trusted
FUSED_CAP = 4096  # fused pair screen: per-star buffer for the pairs under the threshold (>= 2 k)
FUSED_PASSES = 6  # fused pair screen: most passes before the buffer's best k are taken as they are


def template_stats(T, U, y):
    """Per-template dot products. T, U (N, M, L); y (N, L). All (N, M)."""
    return {
        "ty": torch.einsum("nml,nl->nm", T, y),
        "uy": torch.einsum("nml,nl->nm", U, y),
        "tt": (T * T).sum(-1),
        "tu": (T * U).sum(-1),
        "uu": (U * U).sum(-1),
    }


def _topk_and_mass(S, lnz, k, extra=None):
    """
    Best k (smallest S) per row of the flattened (N, P) arrays; the log of the
    summed linear-model evidence over all trusted entries (lse_all, lnz_rel
    units); the fraction of it falling OUTSIDE the k kept and the extra
    entries (mass_out); and the kept entries' own lnz_rel.

    extra (N, R), optional: flat indices of further entries the caller refines
    besides the k kept (seeds from an earlier stage; -1 = none, repeats and
    entries already kept count once). They leave the tail, so that no entry is
    counted both refined and in the tail.
    """
    k = min(k, S.shape[1])
    S_k, loc = torch.topk(S, k=k, dim=1, largest=False, sorted=True)
    lse_all = torch.logsumexp(lnz, dim=1)
    lse_top = torch.logsumexp(lnz.gather(1, loc), dim=1)
    if extra is not None:
        sel = torch.zeros_like(lnz, dtype=torch.bool)
        sel.scatter_(1, torch.where(extra >= 0, extra, loc[:, :1]), True)
        sel.scatter_(1, loc, False)
        lse_top = torch.logaddexp(lse_top, torch.logsumexp(lnz.masked_fill(~sel, float("-inf")), dim=1))
    return S_k, loc, _mass_out(lse_top, lse_all), lse_all, lnz.gather(1, loc)


def _mass_out(lse_top, lse_all):
    """Fraction of the evidence outside the refined entries; NaN where lse_all is not finite."""
    m = (1.0 - torch.exp(lse_top - lse_all)).clamp(0.0, 1.0)
    return torch.where(torch.isfinite(lse_all), m, torch.full_like(m, float("nan")))


def screen_single(st, q, ivc, kappa, k, c0=None, extra=None):
    """
    st: template_stats; q (N,) amplitude prior precision; ivc (N,) = 1/sigma_E^2;
    kappa (N,) = 1/y2, a per-star scale applied to H (keeps det in float32
    range; theta is unchanged and ln det is corrected for it).
    extra (N, R): template indices refined besides the top k (-1 = none); they
    are left out of mass_out (see _topk_and_mass).

    Returns dict with idx, a, c, S, lnz (N, k) sorted best first; mass_out,
    lse_all (N,).
    """
    qn, ivn, kn = q[:, None], ivc[:, None], kappa[:, None]
    h11 = (st["tt"] + qn) * kn
    h12 = st["tu"] * kn
    h22 = (st["uu"] + ivn) * kn
    b1, b2 = st["ty"] + qn, st["uy"]
    mlm = qn                # mu^T Lam mu (amplitude prior mean 1); qn itself stays the precision in ln det Lam
    if c0 is not None:      # prior mean of c (data dereddened at E_s, dE prior on E_map: c0 = E_s - E_map)
        b2 = b2 + (ivc * c0)[:, None]
        mlm = qn + (ivc * c0 * c0)[:, None]
    a, c, det_s = solve_sym2(h11, h12, h22, b1 * kn, b2 * kn)
    a = a.clamp(0.0, A_MAX)
    c = c.clamp(-C_MAX, C_MAX)

    S = ((h11 * a * a + 2.0 * h12 * a * c + h22 * c * c) / kn
         - 2.0 * (b1 * a + b2 * c) + mlm)
    lnz = (-0.5 * S - 0.5 * (torch.log(det_s) - 2.0 * torch.log(kn))
           + 0.5 * (torch.log(qn) + torch.log(ivn)))

    bad = ~torch.isfinite(S)
    trusted = (det_s / (h11 * h22) >= RD_MIN) & ~bad
    S = S.masked_fill(bad, float("inf"))
    lnz = lnz.masked_fill(~trusted, float("-inf"))

    S_k, idx, mass_out, lse_all, lnz_k = _topk_and_mass(S, lnz, k, extra)
    return {
        "idx": idx, "a": a.gather(1, idx), "c": c.gather(1, idx),
        "S": S_k, "lnz": lnz_k, "mass_out": mass_out, "lse_all": lse_all,
    }


def screen_pairs(T, U, st, q11, q12, q22, ivc, kappa, tsum, sec_frac_min, k, nsub,
                 use_kernel=None, c0=None, extra=None):
    """
    Every unordered pair (i, j >= i) of the grid, INCLUDING i == j (an
    equal-mass twin is template i counted twice).

    sec_frac_min: pairs whose fitted secondary light fraction,
    min(l1, l2) / (l1 + l2) with l = a * sum(t), is below this are excluded.

    T, U (N, M, L); st template_stats; q11, q12, q22, ivc, kappa (N,); tsum (M,).
    Processes nsub stars at a time: memory ~ 30 * nsub * M * M * 4 bytes with the
    PyTorch element-wise stage, 5 * nsub * M * M * 4 bytes with the CUDA kernel.
    use_kernel: fused CUDA kernel for the element-wise stage (xpob.kernels);
    None = automatic (CUDA float32 inputs and the kernel library available).
    c0 (N,): prior mean of c (see screen_single).
    extra (N, R): pairs refined besides the top k, as flat indices i * M + j
    (-1 = none); they are left out of mass_out (see _topk_and_mass).

    screen_pairs_fused gives the same without (nsub, M, M) arrays (FitConfig.fused_screen).

    Returns dict with i, j, a1, a2, c, S, lnz (N, k) sorted best first;
    mass_out, lse_all (N,).
    """
    N, M = st["tt"].shape
    k = min(k, M * M)
    dev, dt = T.device, T.dtype

    out = {key: torch.empty((N, k), device=dev, dtype=dt)
           for key in ("a1", "a2", "c", "S", "lnz")}
    out["i"] = torch.empty((N, k), device=dev, dtype=torch.int64)
    out["j"] = torch.empty((N, k), device=dev, dtype=torch.int64)
    out["mass_out"] = torch.empty(N, device=dev, dtype=dt)
    out["lse_all"] = torch.empty(N, device=dev, dtype=dt)

    st, lndet_lam, sum_q = _pair_prior(st, q11, q12, q22, ivc, c0)
    ar = torch.arange(M, device=dev)
    lower = ar[None, :] < ar[:, None]                    # (M, M): j < i
    if use_kernel is None:
        from . import kernels
        use_kernel = T.is_cuda and dt == torch.float32 and kernels.available()

    pr = (q11, q12, q22, ivc, kappa, lndet_lam, sum_q)
    for n0 in range(0, N, nsub):
        sl = slice(n0, min(n0 + nsub, N))
        with profiling.stage("pairs.gram"):
            g_tt, g_tu, g_uu = _grams(T, U, sl)

        with profiling.stage("pairs.elementwise"):
            if use_kernel:
                from .kernels import pair_elementwise
                g_tt, g_tu, g_uu = g_tt.contiguous(), g_tu.contiguous(), g_uu.contiguous()
                S, lnz = pair_elementwise(
                    g_tt, g_tu, g_uu, st, sl, q11, q12, q22, ivc,
                    kappa, lndet_lam, sum_q, tsum, sec_frac_min, A_MAX, C_MAX, RD_MIN)
            else:
                S, lnz = _pair_grid_torch(g_tt, g_tu, g_uu, st, pr, sl, tsum, sec_frac_min, lower)

        nn = S.shape[0]
        with profiling.stage("pairs.topk"):
            S_k, loc, mass_out, lse_all, lnz_k = _topk_and_mass(
                S.reshape(nn, -1), lnz.reshape(nn, -1), k, None if extra is None else extra[sl])
        del S, lnz
        ii, jj = torch.div(loc, M, rounding_mode="floor"), loc % M
        # The amplitudes of the k pairs kept, recomputed from the Gram entries with the screen's arithmetic
        # (the kernel no longer writes 3 (nn, M, M) amplitude arrays only to gather k entries of each).
        a1, a2, c = _pair_solve(
            {key: st[key][sl].gather(1, ii) for key in _STATS}, {key: st[key][sl].gather(1, jj) for key in _STATS},
            g_tt.reshape(nn, -1).gather(1, loc), g_tu.reshape(nn, -1).gather(1, loc),
            g_tu.reshape(nn, -1).gather(1, jj * M + ii), g_uu.reshape(nn, -1).gather(1, loc),
            *(v[sl][:, None] for v in (q11, q12, q22, ivc, kappa)))[:3]
        del g_tt, g_tu, g_uu
        out["S"][sl] = S_k
        out["lnz"][sl] = lnz_k
        out["mass_out"][sl] = mass_out
        out["lse_all"][sl] = lse_all
        out["i"][sl], out["j"][sl] = ii, jj
        out["a1"][sl], out["a2"][sl], out["c"][sl] = a1, a2, c

    return out


_STATS = ("tt", "tu", "uu", "ty", "uy")


def _grams(T, U, sl):
    """T_i . T_j, T_i . U_j, U_i . U_j (nn, M, M) of the stars sl."""
    return (T[sl] @ T[sl].transpose(-1, -2), T[sl] @ U[sl].transpose(-1, -2), U[sl] @ U[sl].transpose(-1, -2))


def _pair_grid_torch(g_tt, g_tu, g_uu, st, pr, sl, tsum, sec_frac_min, lower):
    """S, lnz (nn, M, M) of every pair of the stars sl from their Gram matrices (PyTorch element-wise
    stage). pr: (q11, q12, q22, ivc, kappa, lndet_lam, sum_q) of all stars; lower: (M, M) j < i."""
    return _pair_elementwise_torch(
        g_tt, g_tu, g_tu.transpose(-1, -2), g_uu, {key: st[key][sl][:, :, None] for key in _STATS},
        {key: st[key][sl][:, None, :] for key in _STATS}, *(v[sl][:, None, None] for v in pr),
        tsum[None, :, None], tsum[None, None, :], sec_frac_min, lower)


def _pair_solve(si, sj, g_tt, g_tu, g_ut, g_uu, q11, q12, q22, ivc, kp):
    """
    The pair screen's 3x3 system and its clamped solution, element-wise over broadcastable shapes (the
    arithmetic of the CUDA kernel, kernels.py). si, sj: template_stats entries of templates i and j;
    g_*: T_i.T_j, T_i.U_j, T_j.U_i, U_i.U_j. Returns (a1, a2, c, det, h, b) with h = (h11, h12, h13,
    h22, h23, h33) and b = (b1, b2, b3).
    """
    h11 = (si["tt"] + q11) * kp
    h22 = (sj["tt"] + q22) * kp
    h12 = (g_tt + q12) * kp
    h13 = (si["tu"] + g_tu) * kp
    h23 = (g_ut + sj["tu"]) * kp
    h33 = (si["uu"] + 2.0 * g_uu + sj["uu"] + ivc) * kp
    b1 = si["ty"] + (q11 + q12)
    b2 = sj["ty"] + (q12 + q22)
    b3 = si["uy"] + sj["uy"]
    a1, a2, c, det_s = solve_sym3(h11, h12, h13, h22, h23, h33, b1 * kp, b2 * kp, b3 * kp)
    a1 = a1.clamp_(0.0, A_MAX)
    a2 = a2.clamp_(0.0, A_MAX)
    c = c.clamp_(-C_MAX, C_MAX)
    return a1, a2, c, det_s, (h11, h12, h13, h22, h23, h33), (b1, b2, b3)


def _pair_prior(st, q11, q12, q22, ivc, c0=None):
    """(st, ln det Lam, mu^T Lam mu) of the pair screen. With a prior mean c0 of the shared c, b3 gains
    ivc c0 and mu^T Lam mu gains ivc c0^2; b3 is uy_i + uy_j here and in the CUDA kernels, so half the
    shift goes into a copy of the uy statistic."""
    lndet_lam = torch.log(q11 * q22 - q12 * q12) + torch.log(ivc)
    sum_q = q11 + 2.0 * q12 + q22
    if c0 is not None:
        st = dict(st, uy=st["uy"] + 0.5 * (ivc * c0)[:, None])
        sum_q = sum_q + ivc * c0 * c0
    return st, lndet_lam, sum_q


def _pair_elementwise_torch(g_tt, g_tu, g_ut, g_uu, si, sj, q11, q12, q22, ivc, kp, lndet_lam, sum_q,
                            tsi, tsj, sec_frac_min, invalid, return_amps=False):
    """
    Reference (PyTorch) element-wise stage of screen_pairs; see kernels.py. All arguments broadcast
    against each other: g_* the dot products of the pairs, si, sj template_stats of templates i and j,
    the per-star priors, tsi, tsj the templates' summed flux, invalid the pairs left out (j < i).
    Returns S, lnz (and the clamped a1, a2, c with return_amps).
    """
    a1, a2, c, det_s, (h11, h12, h13, h22, h23, h33), (b1, b2, b3) = _pair_solve(
        si, sj, g_tt, g_tu, g_ut, g_uu, q11, q12, q22, ivc, kp)
    del g_tt, g_tu, g_uu, g_ut

    quad = (h11 * a1 * a1 + h22 * a2 * a2 + h33 * c * c
            + 2.0 * (h12 * a1 * a2 + h13 * a1 * c + h23 * a2 * c))
    ok_det = torch.isfinite(det_s) & (det_s > 0)
    trusted = ok_det & (det_s / (h11 * h22 * h33) >= RD_MIN)
    del h11, h12, h13, h22, h23, h33
    S = quad / kp - 2.0 * (b1 * a1 + b2 * a2 + b3 * c) + sum_q
    del quad, b1, b2, b3
    lnz = (-0.5 * S - 0.5 * (torch.log(det_s) - 3.0 * torch.log(kp))
           + 0.5 * lndet_lam)
    del det_s

    l1 = a1 * tsi
    l2 = a2 * tsj
    frac = torch.minimum(l1, l2) / (l1 + l2)
    del l1, l2

    bad = ~(torch.isfinite(S) & (frac >= sec_frac_min) & ok_det) | invalid
    del frac
    S = S.masked_fill_(bad, float("inf"))
    lnz = lnz.masked_fill_(bad | ~trusted, float("-inf"))
    return (S, lnz, a1, a2, c) if return_amps else (S, lnz)


# ---------------- fused pair screen (FitConfig.fused_screen, kernels.pair_fused) ----------------
#
# The pair screen without any (N, M, M) array: a pass evaluates every pair (dot products, the 3x3 solve, S
# and lnz) tile by tile and keeps only
#   * per tile (TILE x TILE pairs): min S and the (max, sum exp) of its trusted lnz, from which lse_all and
#     a guaranteed threshold follow,
#   * per star: the pairs with S <= tau (a per-star threshold) in a buffer of `cap` entries, with a counter.
# The top k of the buffer is the exact top k as soon as k <= count <= cap. tau starts from pairs of the best
# single templates (any k evaluated pairs bound the k-th best S from above). Each further pass, for the
# stars not yet done, tightens or loosens tau with a bound that is guaranteed to hold:
#   * count < k: tau = the k-th smallest tile minimum. Those k tiles each hold a pair at or below it, so at
#     least k pairs pass; and at most k TILE^2 do, since no other tile has a pair below it.
#   * count > cap: tau = the smaller of that and the k-th smallest S in the buffer (k of the kept pairs
#     are at or below it).
# The winners' amplitudes, and the lnz of the seed ("extra") pairs for mass_out, are recomputed from their
# rows of T and U (_pair_eval). kernels.pair_fused is the CUDA pass; _fused_pass_torch the same pass in
# PyTorch (reference and CPU path; it builds the (nsub, M, M) arrays, so it is not fast).

def _pair_eval(T, U, st, ii, jj, pr, tsum, sec_frac_min):
    """S, lnz, a1, a2, c of the pairs (ii[n, p], jj[n, p]) of each star with the screen's arithmetic; pairs
    with jj < ii are left out (S = inf). pr: (q11, q12, q22, ivc, kappa, lndet_lam, sum_q)."""
    L = T.shape[-1]

    def rows(X, idx):
        return X.gather(1, idx[..., None].expand(-1, -1, L))

    Ti, Ui, Tj, Uj = rows(T, ii), rows(U, ii), rows(T, jj), rows(U, jj)
    return _pair_elementwise_torch(
        (Ti * Tj).sum(-1), (Ti * Uj).sum(-1), (Tj * Ui).sum(-1), (Ui * Uj).sum(-1),
        {key: st[key].gather(1, ii) for key in _STATS}, {key: st[key].gather(1, jj) for key in _STATS},
        *(v[:, None] for v in pr), tsum[ii], tsum[jj], sec_frac_min, jj < ii, return_amps=True)


def _tau_seed(T, U, st, pr, tsum, sec_frac_min, k):
    """A first threshold per star: the k-th best S among the pairs of the q best single templates
    (q (q + 1) / 2 >= 2 k; ranked by the unconstrained single-template fit, ty^2 / tt), with a margin for
    the rounding of the dot products, which the kernel sums in another order. inf with fewer than k
    admissible pairs."""
    M = st["tt"].shape[1]
    q = min(M, math.ceil((math.sqrt(16 * k + 1) - 1) / 2))
    top = torch.topk(st["ty"].clamp_min(0) ** 2 / st["tt"], q, dim=1).indices.sort(1).values
    a, b = torch.triu_indices(q, q, device=T.device)
    S = _pair_eval(T, U, st, top[:, a], top[:, b], pr, tsum, sec_frac_min)[0]
    if S.shape[1] < k:
        return torch.full_like(S[:, 0], float("inf"))
    tau = torch.kthvalue(S, k, dim=1).values
    return tau + 1e-4 * tau.abs() + 1e-3


def _fused_pass_torch(T, U, st, pr, tsum, sec_frac_min, tau, active, cap, out, retry=False, nsub=8):
    """One pass of the fused screen in PyTorch, for the stars with active set: the outputs of
    kernels.pair_fused (out: cnt, bS, bI, bZ, bmin, lm, ls; rows of inactive stars untouched). The tile
    statistics are written on every pass (the kernel skips them on a retry; the caller reads pass 0)."""
    cnt, bS, bI, bZ, bmin, lm, ls = out
    N, M = st["tt"].shape
    nb = -(-M // TILE)
    ar = torch.arange(M, device=T.device)
    lower = ar[None, :] < ar[:, None]
    for n0 in range(0, N, nsub):
        sl = torch.arange(n0, min(n0 + nsub, N), device=T.device)
        sl = sl[active[sl]]
        if len(sl) == 0:
            continue
        nn = len(sl)
        S, lnz = _pair_grid_torch(*_grams(T, U, sl), st, pr, sl, tsum, sec_frac_min, lower)
        # per-tile min S and log sum exp of lnz (as (lse, 1) for the kernel's (max, sum exp)), tile (ib, jb)
        # at ib * nb + jb as in the kernel
        P = nb * TILE
        Sp = S.new_full((nn, P, P), float("inf"))
        Sp[:, :M, :M] = S
        Zp = lnz.new_full((nn, P, P), float("-inf"))
        Zp[:, :M, :M] = lnz
        bmin[sl] = Sp.view(nn, nb, TILE, nb, TILE).amin((2, 4)).reshape(nn, -1)
        lm[sl] = torch.logsumexp(Zp.view(nn, nb, TILE, nb, TILE), (2, 4)).reshape(nn, -1)
        ls[sl] = 1.0
        # compaction of the pairs at or below tau (row-major order; the kernel's order is arbitrary)
        S, lnz = S.reshape(nn, -1), lnz.reshape(nn, -1)
        keep = torch.isfinite(S) & (S <= tau[sl][:, None])
        cnt[sl] = keep.sum(1).to(cnt.dtype)
        pos = torch.where(keep, keep.cumsum(1) - 1, torch.full_like(S, cap, dtype=torch.int64)).clamp(max=cap)
        for buf, v in ((bS, S), (bI, torch.arange(M * M, device=T.device).expand(nn, -1)), (bZ, lnz)):
            tmp = buf.new_zeros((nn, cap + 1))
            tmp.scatter_(1, pos, v.to(buf.dtype))
            buf[sl] = tmp[:, :cap]


def _kept(c, cap):
    """(N, cap) mask of the filled buffer entries for counts c."""
    return torch.arange(cap, device=c.device)[None] < c.clamp(max=cap)[:, None]


def screen_pairs_fused(T, U, st, q11, q12, q22, ivc, kappa, tsum, sec_frac_min, k, nsub=8, c0=None,
                       extra=None, backend=None, cap=FUSED_CAP, tau0=None):
    """
    screen_pairs (same arguments and outputs) without (N, M, M) arrays: see the comment above. backend:
    a pass function (kernels.pair_fused or _fused_pass_torch); None = the CUDA kernel when it is
    available for these inputs, else the PyTorch pass. tau0 (N,): first threshold (default _tau_seed;
    for tests). k is at most the number of pairs M (M + 1) / 2 (screen_pairs: M^2); entries past a star's
    admissible pairs have S = inf and i = j = 0. Stars whose threshold has not settled after FUSED_PASSES
    passes (not expected) are redone with screen_pairs, so the top k is always exact.
    """
    N, M = st["tt"].shape
    dev = T.device
    k = min(k, M * (M + 1) // 2)
    cap = max(cap, 2 * k)
    st0 = st
    st, lndet_lam, sum_q = _pair_prior(st, q11, q12, q22, ivc, c0)
    pr = (q11, q12, q22, ivc, kappa, lndet_lam, sum_q)
    if backend is None:
        from . import kernels
        use = T.is_cuda and T.dtype == torch.float32 and T.shape[-1] <= kernels.FUSED_LMAX and kernels.available()
        backend = (partial(kernels.pair_fused, a_max=A_MAX, c_max=C_MAX, rd_min=RD_MIN) if use
                   else partial(_fused_pass_torch, nsub=nsub))

    nb = -(-M // TILE)
    f32 = dict(device=dev, dtype=T.dtype)
    out = (torch.zeros(N, device=dev, dtype=torch.int32), torch.empty((N, cap), **f32),
           torch.empty((N, cap), device=dev, dtype=torch.int32), torch.empty((N, cap), **f32),
           torch.empty((N, nb * nb), **f32), torch.empty((N, nb * nb), **f32), torch.empty((N, nb * nb), **f32))
    cnt, bS, bI, bZ, bmin, lm, ls = out
    with profiling.stage("pairs.fused.seed"):
        tau = (_tau_seed(T, U, st, pr, tsum, sec_frac_min, k) if tau0 is None else tau0).to(T.dtype)
    active = torch.ones(N, device=dev, dtype=torch.bool)
    with profiling.stage("pairs.fused"):
        for p in range(FUSED_PASSES):
            cnt.masked_fill_(active, 0)       # done stars keep their count
            backend(T, U, st, pr, tsum, sec_frac_min, tau, active, cap, out, retry=p > 0)
            if p == 0:                        # tile statistics do not depend on tau
                lse_all = torch.logsumexp(lm + ls.log(), 1)
                tb = (torch.kthvalue(bmin, k, dim=1).values if bmin.shape[1] >= k
                      else torch.full_like(tau, float("inf")))
            c = cnt.long()
            active &= ~((c <= cap) & ((c >= k) | (tau == float("inf"))))   # +inf: every admissible pair kept
            if not bool(active.any()):        # host sync, once per pass
                break
            tc = torch.kthvalue(bS.masked_fill(~_kept(c, cap), float("inf")), k, dim=1).values
            tau = torch.where(active, torch.where(c < k, tb, torch.minimum(tc, tb)), tau)

    with profiling.stage("pairs.fused.select"):
        S_k, loc = torch.topk(bS.masked_fill(~_kept(cnt.long(), cap), float("inf")), k, dim=1, largest=False,
                              sorted=True)
        ok = torch.isfinite(S_k)
        flat = torch.where(ok, bI.gather(1, loc).long(), torch.zeros_like(loc))
        lnz_k = bZ.gather(1, loc).masked_fill(~ok, float("-inf"))
        ii, jj = torch.div(flat, M, rounding_mode="floor"), flat % M
        a1, a2, c = _pair_eval(T, U, st, ii, jj, pr, tsum, sec_frac_min)[2:]
        lse_top = torch.logsumexp(lnz_k, dim=1)
        if extra is not None:
            # seeds refined besides the k kept leave the tail too, each once (as in _topk_and_mass)
            R = extra.shape[1]
            e = extra.clamp_min(0)
            use = (extra >= 0) & ~(extra[:, :, None] == torch.where(ok, flat, -2)[:, None, :]).any(-1)
            earlier = torch.ones(R, R, device=dev, dtype=torch.bool).tril(-1)
            use &= ~((extra[:, :, None] == extra[:, None, :]) & earlier).any(-1)
            lnz_e = _pair_eval(T, U, st, torch.div(e, M, rounding_mode="floor"), e % M, pr, tsum,
                               sec_frac_min)[1]
            lse_top = torch.logaddexp(lse_top, torch.logsumexp(lnz_e.masked_fill(~use, float("-inf")), 1))
    res = {"i": ii, "j": jj, "a1": a1, "a2": a2, "c": c, "S": S_k, "lnz": lnz_k,
           "mass_out": _mass_out(lse_top, lse_all), "lse_all": lse_all}
    if bool(active.any()):                    # did not settle: the exact screen for those stars
        n = active.nonzero()[:, 0]
        sub = screen_pairs(T[n], U[n], {key: v[n] for key, v in st0.items()}, q11[n], q12[n], q22[n], ivc[n],
                           kappa[n], tsum, sec_frac_min, k, nsub, c0=None if c0 is None else c0[n],
                           extra=None if extra is None else extra[n])
        for key, v in res.items():
            v[n] = (sub[key] if v.dim() == 1 else sub[key][:, :v.shape[1]]).to(v.dtype)
    return res
