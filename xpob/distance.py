"""
Distance-scale prior for the fit, valid down to parallax S/N ~ 2.

The fit scales each spectrum to 10 pc with the observed (corrected) parallax,
f_10 = f_obs (100 / plx_obs)^2. The true scale differs by

    k = (plx_obs / plx_true)^2 = (plx_obs r)^2,     r = 1 / plx_true,

i.e. the true 10 pc flux is k f_10: every component's amplitude in the fitter's
frame is divided by k (fitter >= 0.3.6; 0.3.0-0.3.5 multiplied, a sign error). For high parallax S/N,
k ~ N(1, (2 sigma/plx)^2) (the original linearised prior). Below S/N ~ 5 that
fails (skewed, biased: Lutz-Kelker). Here the posterior of r is computed
exactly on a grid,

    p(r | plx_obs) ∝ r^2 exp(-r / L) N(plx_obs; 1/r, sigma^2)

(exponentially decreasing space density, Bailer-Jones 2015; L = 1.35 kpc as in
Quintana+25).

k itself is strongly right-skewed below S/N ~ 10, but u = ln k is close to
Gaussian (16-84% range within ~0.05 down to S/N 2). The fitter therefore uses
lnk_moments(): the data are rescaled by exp(+m_u) and u' = m_u - u is fitted
as an explicit parameter with prior N(0, s_u^2).
"""

import numpy as np

L_PRIOR_KPC = 1.35


def k_moments(plx_mas, sigma_mas, L_kpc=L_PRIOR_KPC, n_grid=2000, r_max_kpc=None):
    """
    Posterior mean and standard deviation of k = (plx r)^2 per star.
    plx, sigma in mas (plx > 0). Returns (mu_k, s_k, r_mode_kpc).
    Grid in r from 0 to r_max (default: 1/plx + 8 sigma-equivalent, at least
    10 L), processed in chunks to bound memory.
    """
    plx = np.asarray(plx_mas, float)
    sig = np.asarray(sigma_mas, float)
    mu, sd, mode = (np.empty(len(plx)) for _ in range(3))
    for s0 in range(0, len(plx), 50_000):
        p, s = plx[s0:s0 + 50_000, None], sig[s0:s0 + 50_000, None]
        r_hi = (np.full_like(p, r_max_kpc) if r_max_kpc is not None
                else np.maximum(1.0 / np.maximum(p - 8 * s, p / 20), 10 * L_kpc))
        u = (np.arange(n_grid) + 0.5) / n_grid
        r = u[None, :] * r_hi                                  # kpc, (n, n_grid)
        logp = 2 * np.log(r) - r / L_kpc - 0.5 * ((p - 1.0 / r) / s) ** 2
        w = np.exp(logp - logp.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        k = (p * r) ** 2
        m1 = (w * k).sum(1)
        m2 = (w * k * k).sum(1)
        mu[s0:s0 + 50_000] = m1
        sd[s0:s0 + 50_000] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
        mode[s0:s0 + 50_000] = r[np.arange(len(r)), np.argmax(w, 1)]
    return mu, sd, mode


def lnk_moments(plx_mas, sigma_mas, L_kpc=L_PRIOR_KPC, n_grid=2000):
    """
    Posterior mean and standard deviation of u = ln k = 2 ln(plx r), the
    fitter's distance parameter (same posterior as k_moments). plx > 0, mas.
    Returns (m_u, s_u).
    """
    plx = np.asarray(plx_mas, float)
    sig = np.asarray(sigma_mas, float)
    m, s = np.empty(len(plx)), np.empty(len(plx))
    for s0 in range(0, len(plx), 50_000):
        p, e = plx[s0:s0 + 50_000, None], sig[s0:s0 + 50_000, None]
        r_hi = np.maximum(1.0 / np.maximum(p - 8 * e, p / 20), 10 * L_kpc)
        r = ((np.arange(n_grid) + 0.5) / n_grid)[None, :] * r_hi
        logp = 2 * np.log(r) - r / L_kpc - 0.5 * ((p - 1.0 / r) / e) ** 2
        w = np.exp(logp - logp.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        u = 2 * np.log(p * r)
        m1 = (w * u).sum(1)
        m[s0:s0 + 50_000] = m1
        s[s0:s0 + 50_000] = np.sqrt(np.maximum((w * u * u).sum(1) - m1 * m1, 0.0))
    return m, s


def r_quantiles(plx_mas, sigma_mas, q=(0.16, 0.5, 0.84), L_kpc=L_PRIOR_KPC, n_grid=800):
    """Quantiles of the EDSD distance posterior (kpc), shape (len(q), N).
    plx may be <= 0 (the posterior is still proper); sigma > 0, mas.
    n_grid = 800 with the interpolated CDF: max relative error 0.55%, median
    2e-7, vs a 200k-point brute-force integral (20k stars, S/N 1.8-200)."""
    plx = np.asarray(plx_mas, float)
    sig = np.asarray(sigma_mas, float)
    out = np.empty((len(q), len(plx)))
    for s0 in range(0, len(plx), 50_000):
        p, e = plx[s0:s0 + 50_000, None], sig[s0:s0 + 50_000, None]
        # grid over the likelihood's +-8 sigma in parallax; where plx - 8 sigma
        # <= 0 the upper end is set by the prior instead (20 L; mode is 2L)
        r_lo = 1.0 / (np.maximum(p, 0) + 8 * e)
        r_hi = np.where(p - 8 * e > 0, 1.0 / np.maximum(p - 8 * e, 1e-9), 20 * L_kpc)
        r_hi = np.minimum(r_hi, 20 * L_kpc + 1.0 / np.maximum(p + 8 * e, 1e-9))
        r = r_lo + ((np.arange(n_grid) + 0.5) / n_grid)[None, :] * (r_hi - r_lo)
        logp = 2 * np.log(r) - r / L_kpc - 0.5 * ((p - 1.0 / r) / e) ** 2
        w = np.exp(logp - logp.max(1, keepdims=True))
        # CDF at the cell edges (midpoint rule), linearly interpolated: far
        # more accurate than snapping to grid points (see notes)
        cdf = np.cumsum(w, 1)
        cdf /= cdf[:, -1:]
        dr = (r_hi - r_lo) / n_grid
        rows = np.arange(len(r))
        for i, qq in enumerate(q):
            j = np.minimum((cdf < qq).sum(1), n_grid - 1)       # first edge with cdf >= q
            c_hi = cdf[rows, j]
            c_lo = np.where(j > 0, cdf[rows, np.maximum(j - 1, 0)], 0.0)
            frac = (qq - c_lo) / np.where(c_hi > c_lo, c_hi - c_lo, 1.0)
            out[i, s0:s0 + 50_000] = r_lo[:, 0] + (j + frac) * dr[:, 0]
    return out
