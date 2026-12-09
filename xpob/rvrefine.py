"""
Refinement with a free extinction-curve shape, for the R_V diagnostic column only (step 15b). NOT used by the fit.

A copy of xpob.refine (fitter 0.7.0) with the curve-shape nuisance rho = E (R_V - 3.1) of the research code's
R_V test (xp-ob analysis/catalog/rv_test/xpob/refine.py, 2026-11-30): with B (L,) given, the model is

    m(theta) = e^u a t exp(-A dE - B rho),     theta = (a, dE, rho, u),

rho has its own prior precision (prior_matrix iv_rho, placed right after dE), and the result adds the Laplace
posterior sds of dE and rho and their correlation (dE_sd, rho_sd, rho_cE; rho_cu with lnk). With B = None it is
xpob.refine exactly. Kept separate so the fitter's refinement is untouched; the column reproduces the research
table only with this code (float32 iterations, float64 polish), so it is copied rather than re-derived.
See xpob.refine for the model, covariance and evidence.
"""

import torch

STEP_TOL = 1e-9    # stop Gauss-Newton once every |step| is below this
N_POLISH = 2       # float64 iterations after the float32 ones (template-covariance path)
N_TOP64 = 2        # candidates per star re-run in float64 (template-covariance path)
STEP_CAP32 = 2.0   # max |step| in dE and u per float32 iteration (fitter 0.3.4)


def prior_matrix(q_amp, ivc, iv_u=None, iv_rho=None):
    """
    Block-diagonal prior precision (N, P, P): amplitude block q_amp ((N,) for
    a single, or (q11, q12, q22) for a pair), 1/sigma_E^2 for dE, and, if
    iv_u is given, 1/s_u^2 for the distance parameter u (last). iv_rho (rv_test): 1/sigma_rho^2 for the
    curve-shape nuisance rho, placed right after dE.
    """
    pair = isinstance(q_amp, tuple)
    n_amp = 2 if pair else 1
    ref = q_amp[0] if pair else q_amp
    P = n_amp + 1 + (iv_u is not None) + (iv_rho is not None)
    Lam = ref.new_zeros((ref.shape[0], P, P))
    if pair:
        q11, q12, q22 = q_amp
        Lam[:, 0, 0], Lam[:, 0, 1], Lam[:, 1, 0], Lam[:, 1, 1] = q11, q12, q12, q22
    else:
        Lam[:, 0, 0] = q_amp
    Lam[:, n_amp, n_amp] = ivc
    if iv_rho is not None:
        Lam[:, n_amp + 1, n_amp + 1] = iv_rho
    if iv_u is not None:
        Lam[:, -1, -1] = iv_u
    return Lam


def _model(theta, A, t1, t2, lnk, B=None):
    """
    Model, Jacobian (N, K, L, P) and the scaled, reddened components
    c_i = e^u t_i e^{-A dE} (their amplitudes are a_i, so D_i = diag(a_i c_i)).
    B (L,), rv_test: curve-shape direction; theta then has rho after dE and the screen is e^{-A dE - B rho}.
    """
    n_amp = 1 if t2 is None else 2
    dE = theta[..., n_amp:n_amp + 1]
    if B is None:
        scale = torch.exp(-A * dE)
    else:
        scale = torch.exp(-A * dE - B * theta[..., n_amp + 1:n_amp + 2])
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
    if B is not None:
        cols.append(-B * s)                  # d m / d rho
    if lnk:
        cols.append(s)                       # d m / d u
    return s, torch.stack(cols, dim=-1), comps


def _refine_block(W, Lc0, f, A, t1, t2, theta, Lam, mu, n_iter, F1, F2, lnk=False, B=None):
    """One block of candidates. W: shared whitener (no scatter) or None."""
    n_amp = 1 if t2 is None else 2
    lam = Lam[:, None]
    step = torch.zeros_like(theta)
    failed = torch.zeros(theta.shape[:-1], dtype=torch.bool, device=theta.device)
    C = Lc0 @ Lc0.transpose(-1, -2) if W is None else None

    def evaluate(theta):
        m, J, comps = _model(theta, A, t1, t2, lnk, B)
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
                Ck = Ck + (ai * ai)[..., None, None] * ci[..., :, None] * Fi * ci[..., None, :]
            Lk, info = torch.linalg.cholesky_ex(Ck)
            bad = info != 0
            Lk = torch.where(bad[..., None, None], Lc0[:, None], Lk)
            rw = torch.linalg.solve_triangular(Lk, r.unsqueeze(-1), upper=False).squeeze(-1)
            Jw = torch.linalg.solve_triangular(Lk, J, upper=False)
            ldiff = 2.0 * (torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(-1)
                           - torch.log(torch.diagonal(Lc0, dim1=-2, dim2=-1)).sum(-1)[:, None])
            ldiff = ldiff.masked_fill(bad, float("nan"))
        d = theta - mu
        prior = (d.unsqueeze(-2) @ lam @ d.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        H = Jw.transpose(-1, -2) @ Jw + lam
        g = ((Jw.transpose(-1, -2) @ rw.unsqueeze(-1)).squeeze(-1)
             - (lam @ d.unsqueeze(-1)).squeeze(-1))
        return rw, prior, H, g, ldiff

    for _ in range(n_iter):
        _, _, H, g, _ = evaluate(theta)
        step, info = torch.linalg.solve_ex(H, g)
        if theta.dtype == torch.float32:
            # Trust region for the float32 pass: dE and u move at most STEP_CAP32 per
            # step. Uncapped, weak candidates of reddened stars ran away (u, dE -> 10+),
            # overflowed and were marked failed, and when a star's good templates all
            # failed its best fit was a bad one (2.2% of r2 single-MS fits, 95% at E > 1).
            step = torch.cat([step[..., :n_amp],
                              step[..., n_amp:].clamp(-STEP_CAP32, STEP_CAP32)], dim=-1)
        bad = (info != 0) | ~torch.isfinite(step).all(-1)
        failed |= bad
        step = step.masked_fill(bad[..., None], 0.0)
        theta = theta + step
        theta[..., :n_amp] = theta[..., :n_amp].clamp_min(0.0)   # amplitudes are fluxes
        if float(step.abs().max()) < STEP_TOL:              # all converged
            break

    rw, prior, H, _, ldiff = evaluate(theta)
    chi2 = (rw * rw).sum(-1)
    phi = (chi2 + prior).masked_fill(failed, float("nan"))
    lnZ = (-0.5 * phi - 0.5 * torch.linalg.slogdet(H)[1]
           + 0.5 * torch.linalg.slogdet(Lam)[1][:, None] - 0.5 * ldiff)
    res = {"theta": theta, "chi2": chi2, "chi2_prior": prior, "phi": phi,
           "lnZ": lnZ, "step": step.abs().amax(-1), "failed": failed}
    if B is not None:
        # Laplace posterior covariance H^-1 (Phi = -2 ln P): sd of rho and dE, correlations of rho with dE and u
        cov, info = torch.linalg.inv_ex(H.double())
        cov = cov.masked_fill((info != 0)[..., None, None], float("nan")).to(theta.dtype)
        i_e, i_r = n_amp, n_amp + 1
        sd_e, sd_r = cov[..., i_e, i_e].clamp_min(0).sqrt(), cov[..., i_r, i_r].clamp_min(0).sqrt()
        res.update({"dE_sd": sd_e, "rho_sd": sd_r, "rho_cE": cov[..., i_e, i_r] / (sd_e * sd_r)})
        if lnk:
            res["rho_cu"] = cov[..., i_r, -1] / (sd_r * cov[..., -1, -1].clamp_min(0).sqrt())
    return res


def refine(W, Lc0, f, A, t1, t2, theta0, Lam, mu, n_iter=10,
           F1=None, F2=None, k_chunk=16, lnk=False, B=None):
    """
    W, Lc0 (N, L, L): whitener and Cholesky factor of the XP covariance;
    f (N, L) dereddened 10 pc flux; A (L,); t1, t2 (N, K, L) candidate templates
    (t2 None for singles); theta0 (N, K, P) start; Lam (N, P, P) prior
    precision; mu (P,) prior mean; F1, F2 (N, K, L, L) fractional template
    covariances or None; lnk: theta ends with the distance parameter u.
    All float64.

    Returns dict of (N, K): chi2 (data term), chi2_prior, phi, lnZ, step (max
    |last GN step|), failed (a solve was singular; phi is NaN), and theta
    (N, K, P).
    """
    # Screen entries past a star's last admissible candidate can be NaN/inf;
    # start those at the prior mean (the caller discards them).
    theta0 = torch.where(torch.isfinite(theta0), theta0, mu.expand_as(theta0))
    if F1 is None and F2 is None:
        return _refine_block(W, Lc0, f, A, t1, t2, theta0, Lam, mu, n_iter, None, None, lnk, B)

    # Per-candidate covariances: iterate every candidate in float32 (32x
    # faster on this GPU), then re-run the N_TOP64 best per star (by the float32
    # Phi) in float64 for N_POLISH iterations. The best candidate's reported
    # values are therefore float64; the rest only enter evidence sums, where
    # float32 is ample.
    def f32(x):
        return None if x is None else x.float()

    parts = []
    for k0 in range(0, theta0.shape[1], k_chunk):
        sl = slice(k0, k0 + k_chunk)
        parts.append(_refine_block(
            None, Lc0.float(), f.float(), A.float(), f32(t1[:, sl]),
            None if t2 is None else f32(t2[:, sl]), theta0[:, sl].float(), Lam.float(),
            mu.float(), n_iter, None if F1 is None else f32(F1[:, sl]),
            None if F2 is None else f32(F2[:, sl]), lnk, f32(B)))
    out = {k: torch.cat([p[k] for p in parts], dim=1) for k in parts[0]}
    out = {k: (v.double() if v.is_floating_point() else v) for k, v in out.items()}

    m = min(N_TOP64, theta0.shape[1])
    if m == 0:
        return out
    top = torch.topk(out["phi"].nan_to_num(float("inf")), m, dim=1, largest=False).indices
    def pick(x):
        return None if x is None else torch.gather(
            x, 1, top.view(top.shape + (1,) * (x.dim() - 2)).expand((-1, -1) + x.shape[2:]))
    th = pick(out["theta"])
    th = torch.where(torch.isfinite(th), th, pick(theta0))
    pol = _refine_block(None, Lc0, f, A, pick(t1), pick(t2), th, Lam, mu, N_POLISH,
                        pick(F1), pick(F2), lnk, B)
    for k, v in pol.items():
        if k == "theta":
            out[k].scatter_(1, top[..., None].expand(-1, -1, v.shape[-1]), v)
        elif k == "failed":
            out[k] = out[k].scatter(1, top, v)
        else:
            out[k].scatter_(1, top, v)
    return out
