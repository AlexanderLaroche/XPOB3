"""
Stage 2: float64 refinement of the screen's top-k candidates.

Exact extinction model instead of the screen's linearisation:

    m(theta) = e^u (a1 t1 + a2 t2) exp(-A_lam dE)      (a2 term absent for singles)

theta = (a1, [a2,] dE, [u]). Gaussian priors as in the screen, with the
extinction prior now on dE itself: dE ~ N(0, sigma_E^2). With lnk=True the
distance factor is an explicit parameter u = ln k - m_u ~ N(0, s_u^2) (data
already rescaled by exp(-m_u); xpob/distance.py) shared by both components,
and the amplitude priors carry only the grid-spacing freedom; with
lnk=False (fitter <= 0.2) the distance error is inside the amplitude prior.
Gauss-Newton on

    Phi = r^T C_k^-1 r + (theta - mu)^T Lam (theta - mu),   r = f - m(theta),

started from the screen solution; amplitudes are projected onto >= 0 after
every step.

Covariance. Without template scatter C_k = C (the XP covariance), shared by
every candidate, and a single whitener is used. With template scatter
(empirical MS templates), each component adds its own model-built term,

    C_k = C + sum_i a_i^2 D_i F_i D_i,   D_i = diag(t_i exp(-A dE)),

with F_i the template's fractional covariance (intrinsic shape scatter plus
the uncertainty of the template mean). C_k is re-evaluated at the current
theta every iteration (iteratively reweighted GN). Built from the model, never
the data, so it does not bias the amplitudes (no Peelle effect).

Evidence by Laplace (exact for a linear model away from the a >= 0 bound):

    lnZ = -Phi/2 - ln det(J^T C_k^-1 J + Lam)/2 + ln det(Lam)/2
          - [ln det C_k - ln det C]/2

The last term is zero without template scatter. Constants common to every
model of a star are dropped, so lnZ is comparable across the four models.
"""

import torch

from . import profiling

STEP_TOL = 1e-9    # stop Gauss-Newton once every |step| is below this
N_POLISH = 2       # float64 iterations after the float32 ones (template-covariance path)
N_TOP64 = 2        # candidates per star re-run in float64 (template-covariance path)
STEP_CAP32 = 2.0   # max |step| in dE and u per float32 iteration (fitter 0.3.4)


def prior_matrix(q_amp, ivc, iv_u=None):
    """
    Block-diagonal prior precision (N, P, P): amplitude block q_amp ((N,) for
    a single, or (q11, q12, q22) for a pair), 1/sigma_E^2 for dE, and, if
    iv_u is given, 1/s_u^2 for the distance parameter u (last).
    """
    pair = isinstance(q_amp, tuple)
    n_amp = 2 if pair else 1
    ref = q_amp[0] if pair else q_amp
    P = n_amp + 1 + (iv_u is not None)
    Lam = ref.new_zeros((ref.shape[0], P, P))
    if pair:
        q11, q12, q22 = q_amp
        Lam[:, 0, 0], Lam[:, 0, 1], Lam[:, 1, 0], Lam[:, 1, 1] = q11, q12, q12, q22
    else:
        Lam[:, 0, 0] = q_amp
    Lam[:, n_amp, n_amp] = ivc
    if iv_u is not None:
        Lam[:, -1, -1] = iv_u
    return Lam


class TemplateCov:
    """
    Per-candidate fractional template covariances table[idx], idx (N, K), gathered one block of candidates
    at a time in the block's dtype, so the full (N, K, L, L) array is never built (in float64 that was
    ~1 GB per 128-star batch for the MS+MS stage 2). tables: {dtype: (M, L, L) tensor}, any scale applied.
    """

    def __init__(self, tables, idx):
        self.tables, self.idx = tables, idx

    def take(self, sl, dtype):
        return self.tables[dtype][self.idx[:, sl]]

    def pick(self, top):
        return TemplateCov(self.tables, self.idx.gather(1, top))


def _model(theta, A, t1, t2, lnk):
    """
    Model, Jacobian (N, K, L, P) and the scaled, reddened components
    c_i = e^u t_i e^{-A dE} (their amplitudes are a_i, so D_i = diag(a_i c_i)).
    """
    n_amp = 1 if t2 is None else 2
    dE = theta[..., n_amp:n_amp + 1]
    scale = torch.exp(-A * dE)
    if lnk:
        scale = scale * torch.exp(theta[..., -1:])
    c1 = t1 * scale
    s = theta[..., 0:1] * c1
    cols, comps = [c1], [c1]
    if t2 is not None:
        c2 = t2 * scale
        s = s + theta[..., 1:2] * c2
        cols.append(c2)
        comps.append(c2)
    cols.append(-A * s)                      # d m / d dE
    if lnk:
        cols.append(s)                       # d m / d u
    return s, torch.stack(cols, dim=-1), comps


def _refine_block(W, Lc0, f, A, t1, t2, theta, Lam, mu, n_iter, F1=None, F2=None, lnk=False, C=None):
    """
    One block of candidates. W: shared whitener (no template covariance), or None with C = Lc0 Lc0^T and
    F1, F2 the block's (N, K, L, L) template covariances (or None).
    """
    n_amp = 1 if t2 is None else 2
    lam = Lam[:, None]
    step = torch.zeros_like(theta)
    failed = torch.zeros(theta.shape[:-1], dtype=torch.bool, device=theta.device)
    lndet0 = torch.log(torch.diagonal(Lc0, dim1=-2, dim2=-1)).sum(-1)[:, None]

    def evaluate(theta):
        m, J, comps = _model(theta, A, t1, t2, lnk)
        r = f[:, None, :] - m
        if W is not None:                                   # shared covariance
            rw = torch.einsum("nij,nkj->nki", W, r)
            Jw = torch.einsum("nij,nkjp->nkip", W, J)
            ldiff = torch.zeros(theta.shape[:-1], dtype=theta.dtype, device=theta.device)
        else:                                               # per-candidate covariance
            Ck = C[:, None].expand(-1, theta.shape[1], -1, -1).clone()
            for i, (Fi, ci) in enumerate(((F1, comps[0]), (F2, comps[-1] if t2 is not None else None))):
                if Fi is None or ci is None:
                    continue
                ai = theta[..., i]
                # same products in the same order as fitter <= 1.2.0 (in place): ((a^2 c_i) F) c_j
                Ck.add_((ai * ai)[..., None, None] * ci[..., :, None] * Fi * ci[..., None, :])
            Lk, info = torch.linalg.cholesky_ex(Ck)
            bad = info != 0
            Lk = torch.where(bad[..., None, None], Lc0[:, None], Lk)
            X = torch.linalg.solve_triangular(Lk, torch.cat([r.unsqueeze(-1), J], -1), upper=False)
            rw, Jw = X[..., 0], X[..., 1:]                  # one solve for the residual and the Jacobian
            ldiff = 2.0 * (torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(-1) - lndet0)
            ldiff = ldiff.masked_fill(bad, float("nan"))
        d = theta - mu
        prior = (d.unsqueeze(-2) @ lam @ d.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        H = Jw.transpose(-1, -2) @ Jw + lam
        g = ((Jw.transpose(-1, -2) @ rw.unsqueeze(-1)).squeeze(-1)
             - (lam @ d.unsqueeze(-1)).squeeze(-1))
        return rw, prior, H, g, ldiff

    # Early stop once every |step| of the block is below STEP_TOL. float64: a host test (break). float32: the
    # same rule on the device (no host sync): after the stop, steps are computed but neither taken nor allowed
    # to mark a candidate failed, so the result equals fitter <= 1.2.0's break.
    done = torch.zeros((), dtype=torch.bool, device=theta.device)
    step_out = step
    for _ in range(n_iter):
        _, _, H, g, _ = evaluate(theta)
        step, info = torch.linalg.solve_ex(H, g)
        if theta.dtype == torch.float32:
            # Trust region for the float32 pass: dE and u move at most STEP_CAP32 per
            # step. Uncapped, weak candidates of reddened stars ran away (u, dE -> 10+),
            # overflowed and were marked failed, and when a star's good templates all
            # failed its best fit was a bad one (mostly at E > 1).
            step = torch.cat([step[..., :n_amp],
                              step[..., n_amp:].clamp(-STEP_CAP32, STEP_CAP32)], dim=-1)
        bad = (info != 0) | ~torch.isfinite(step).all(-1)
        if theta.dtype == torch.float64:
            failed |= bad
            step = step.masked_fill(bad[..., None], 0.0)
            theta = theta + step
            theta[..., :n_amp] = theta[..., :n_amp].clamp_min(0.0)   # amplitudes are fluxes
            step_out = step
            if float(step.abs().max()) < STEP_TOL:
                break
        else:
            failed |= bad & ~done
            step = step.masked_fill(bad[..., None], 0.0)
            th_new = theta + step
            th_new[..., :n_amp] = th_new[..., :n_amp].clamp_min(0.0)   # amplitudes are fluxes
            theta = torch.where(done, theta, th_new)
            step_out = torch.where(done, step_out, step)
            done = done | (step.abs().max() < STEP_TOL)

    rw, prior, H, _, ldiff = evaluate(theta)
    chi2 = (rw * rw).sum(-1)
    phi = (chi2 + prior).masked_fill(failed, float("nan"))
    lnZ = (-0.5 * phi - 0.5 * torch.linalg.slogdet(H)[1]
           + 0.5 * torch.linalg.slogdet(Lam)[1][:, None] - 0.5 * ldiff)
    return {"theta": theta, "chi2": chi2, "chi2_prior": prior, "phi": phi,
            "lnZ": lnZ, "step": step_out.abs().amax(-1), "failed": failed}


def refine(W, Lc0, f, A, t1, t2, theta0, Lam, mu, n_iter=10,
           F1=None, F2=None, k_chunk=16, lnk=False, fused=False):
    """
    W, Lc0 (N, L, L): whitener and Cholesky factor of the XP covariance;
    f (N, L) dereddened 10 pc flux; A (L,); t1, t2 (N, K, L) candidate templates
    (t2 None for singles); theta0 (N, K, P) start; Lam (N, P, P) prior
    precision; mu (P,) prior mean; F1, F2 fractional template covariances
    as TemplateCov (gathered per block of candidates), or None; lnk: theta ends
    with the distance parameter u. fused: the float32 pass of the
    template-covariance case in one CUDA launch (kernels.refine_f32;
    FitConfig.fused_refine), when the kernel library is available.
    All float64.

    Returns dict of (N, K): chi2 (data term), chi2_prior, phi, lnZ, step (max
    |last GN step|), failed (a solve was singular; phi is NaN), and theta
    (N, K, P).
    """
    # Screen entries past a star's last admissible candidate can be NaN/inf;
    # start those at the prior mean (the caller discards them).
    theta0 = torch.where(torch.isfinite(theta0), theta0, mu.expand_as(theta0))
    if F1 is None and F2 is None:
        return _refine_block(W, Lc0, f, A, t1, t2, theta0, Lam, mu, n_iter, lnk=lnk)

    # Per-candidate covariances: iterate every candidate in float32 (32x
    # faster on this GPU), then re-run the N_TOP64 best per star (by the float32
    # Phi) in float64 for N_POLISH iterations. The best candidate's reported
    # values are therefore float64; the rest only enter evidence sums, where
    # float32 is ample.
    def take(F, sl, dtype):
        return None if F is None else F.take(sl, dtype)

    lo = torch.float32
    C = Lc0 @ Lc0.transpose(-1, -2)
    Lc_lo, f_lo, A_lo, Lam_lo, mu_lo = (x.to(lo) for x in (Lc0, f, A, Lam, mu))
    C_lo = Lc_lo @ Lc_lo.transpose(-1, -2)     # formed in float32 from the float32 factor, as fitter <= 1.2.0
    parts = []
    if fused:
        from . import kernels
        fused = (Lc0.is_cuda and f.shape[-1] <= kernels.REFINE_LMAX and theta0.shape[-1] <= kernels.REFINE_PMAX
                 and kernels.available())
    with profiling.stage("refine.f32"):
        if fused:
            parts.append(kernels.refine_f32(Lc_lo, C_lo, f_lo, A_lo, t1.to(lo), None if t2 is None else t2.to(lo),
                                            theta0.to(lo), Lam_lo, mu_lo, n_iter, F1, F2, lnk, STEP_CAP32))
        else:
            for k0 in range(0, theta0.shape[1], k_chunk):
                sl = slice(k0, k0 + k_chunk)
                parts.append(_refine_block(
                    None, Lc_lo, f_lo, A_lo, t1[:, sl].to(lo), None if t2 is None else t2[:, sl].to(lo),
                    theta0[:, sl].to(lo), Lam_lo, mu_lo, n_iter, take(F1, sl, lo), take(F2, sl, lo), lnk,
                    C=C_lo))
    out = {k: torch.cat([p[k] for p in parts], dim=1) for k in parts[0]}
    out = {k: (v.double() if v.is_floating_point() else v) for k, v in out.items()}

    m = min(N_TOP64, theta0.shape[1])
    if m == 0:
        return out
    top = torch.topk(out["phi"].nan_to_num(float("inf")), m, dim=1, largest=False).indices
    def pick(x):
        if x is None or isinstance(x, TemplateCov):
            return None if x is None else x.pick(top)
        return torch.gather(x, 1, top.view(top.shape + (1,) * (x.dim() - 2)).expand((-1, -1) + x.shape[2:]))
    th = pick(out["theta"])
    th = torch.where(torch.isfinite(th), th, pick(theta0))
    every = slice(None)
    with profiling.stage("refine.polish64"):
        pol = _refine_block(None, Lc0, f, A, pick(t1), pick(t2), th, Lam, mu, N_POLISH,
                            take(pick(F1), every, torch.float64), take(pick(F2), every, torch.float64),
                            lnk, C=C)
    for k, v in pol.items():
        if k == "theta":
            out[k].scatter_(1, top[..., None].expand(-1, -1, v.shape[-1]), v)
        elif k == "failed":
            out[k] = out[k].scatter(1, top, v)
        else:
            out[k].scatter_(1, top, v)
    return out
