"""
Small dense linear algebra used by the fitter, batched over stars and models.

All functions are dtype-generic: the screen runs them in float32, the
refinement and the tests in float64.
"""

import torch


def whitener(cov):
    """
    W = Lc^-1 with C = Lc Lc^T, so that chi2 = |W r|^2 = r^T C^-1 r.

    Any W with W^T W = C^-1 gives identical chi2 (e.g. an eigendecomposition
    whitener; no eigenvalue floor is needed on these covariances).

    cov (N, L, L). Returns (W, bad, Lc): whitener (N, L, L), bad (N,) bool,
    and the Cholesky factor (N, L, L). Non-finite or non-positive-definite
    covariances give bad=True and identity W, Lc.
    """
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    N, L = cov.shape[0], cov.shape[-1]
    eye = torch.eye(L, device=cov.device, dtype=cov.dtype)

    finite = torch.isfinite(cov).reshape(N, -1).all(dim=1)
    cov = torch.where(finite[:, None, None], cov, eye)
    Lc, info = torch.linalg.cholesky_ex(cov)
    bad = (~finite) | (info != 0)
    Lc = torch.where(bad[:, None, None], eye, Lc)

    W = torch.linalg.solve_triangular(Lc, eye.expand(N, L, L), upper=False)
    return W, bad, Lc


def scale_whitener(white, s):
    """
    (W, bad, Lc) of diag(s) C diag(s) from white = whitener(C), for s > 0 per pixel: the Cholesky factor
    of D C D is D Lc, so W = W_C D^-1, exact up to rounding and with no factorisation. white is for N
    stars and s (g N, L) for g copies of them (virtual star k N + i is star i), broadcast without copying
    the factors first. As in whitener(), bad rows (bad in white, or a scale that is not finite and > 0)
    get identity W and Lc.
    """
    W, bad, Lc = white
    N, L = W.shape[0], W.shape[-1]
    g = s.shape[0] // N
    s4 = s.view(g, N, L)
    Wg = (W[None] / s4[:, :, None, :]).reshape(g * N, L, L)
    Lg = (Lc[None] * s4[:, :, :, None]).reshape(g * N, L, L)
    badg = bad.repeat(g) | ~(torch.isfinite(s) & (s > 0)).all(-1)
    eye = torch.eye(L, device=W.device, dtype=W.dtype)
    m = badg[:, None, None]
    return torch.where(m, eye, Wg), badg, torch.where(m, eye, Lg)


def solve_sym2(h11, h12, h22, b1, b2):
    """Elementwise solve of [[h11, h12], [h12, h22]] x = b. Returns (x1, x2, det)."""
    det = h11 * h22 - h12 * h12
    x1 = (h22 * b1 - h12 * b2) / det
    x2 = (h11 * b2 - h12 * b1) / det
    return x1, x2, det


def solve_sym3(h11, h12, h13, h22, h23, h33, b1, b2, b3):
    """
    Elementwise solve of a symmetric 3x3 system via cofactors.
    Returns (x1, x2, x3, det).
    """
    c11 = h22 * h33 - h23 * h23
    c12 = h13 * h23 - h12 * h33
    c13 = h12 * h23 - h13 * h22
    c22 = h11 * h33 - h13 * h13
    c23 = h12 * h13 - h11 * h23
    c33 = h11 * h22 - h12 * h12
    det = h11 * c11 + h12 * c12 + h13 * c13
    x1 = (c11 * b1 + c12 * b2 + c13 * b3) / det
    x2 = (c12 * b1 + c22 * b2 + c23 * b3) / det
    x3 = (c13 * b1 + c23 * b2 + c33 * b3) / det
    return x1, x2, x3, det


def amplitude_prior_precision(s_a, s1, s2=None):
    """
    Prior precision of the component amplitudes.

    Each amplitude is a_i = k * alpha_i: k ~ N(1, s_a^2) is the distance
    factor, SHARED by both components of a binary (they are at one distance),
    and alpha_i ~ N(1, s_i^2) is the intrinsic freedom of template i (grid
    spacing). So

        single:  var(a) = s_a^2 + s1^2
        pair:    cov(a1, a2) = [[s_a^2 + s1^2, s_a^2], [s_a^2, s_a^2 + s2^2]]

    s_a (N,) tensor; s1, s2 floats. Returns precision entries:
        single -> q (N,);   pair -> (q11, q12, q22) each (N,).
    """
    va = s_a * s_a
    if s2 is None:
        return 1.0 / (va + s1 * s1)
    p11, p22, p12 = va + s1 * s1, va + s2 * s2, va
    det = p11 * p22 - p12 * p12
    return p22 / det, -p12 / det, p11 / det
