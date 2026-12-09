"""
Fit every star with two models: a single main-sequence star (MS) and an
unresolved pair of main-sequence stars (MS+MS).

  * Distance: the spectrum is scaled to 10 pc with the observed parallax and
    the remaining distance factor k = (plx_obs r)^2 is fitted as u = ln k with
    a Gaussian prior from the exact parallax-distance posterior (xpob/distance.py,
    valid to parallax S/N ~ 2). k multiplies every component, so both stars of
    a binary share it.
  * Amplitudes: Gaussian prior alpha ~ N(1, sint_ms^2), the grid-spacing freedom
    of the template set.
  * Extinction: a per-model nuisance dE ~ N(0, sigma_E^2) about the dust-map
    value, fitted with the exact exp(-A dE) model. dE per star per model is an
    output.
  * No term in the covariance depends on the data or on any one model.
  * Twins (MS+MS with i == j) are allowed.
  * Screen (float32, closed form, all templates / pairs) -> refine top-k
    (float64, Gauss-Newton). Reported chi2 / amplitudes come from the refinement.
  * Each model runs its own two-stage extinction search (FitConfig); no model's
    result seeds or constrains the other's.
  * Outputs a marginal likelihood lnZ per model (comparable across the models
    of one star), plus the data chi2 and the prior penalty separately.

Run from the repo root:
    python -m xpob.fit --release r31 --limit 4096 --out runs/test.fits
"""

import argparse
import json
import math
import datetime as _dt
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import profiling
from .linalg import amplitude_prior_precision, scale_whitener, whitener
from .refine import TemplateCov, prior_matrix, refine
from .screen import screen_pairs, screen_pairs_fused, screen_single, template_stats

FITTER_VERSION = "1.3.1"   # 1.1.0: seeds leave the evidence tail (were counted twice in lnZ_model)
                           # 1.2.0: tempered template pick (pick_temper, pick_tmax; off by default)
                           # 1.3.0: speed-ups (#1): one factorisation per star, batched E starts, no host
                           #        syncs, leaner pair kernel; equal to 1.2.0 within float tolerance, not
                           #        bit for bit (tests/acceptance.py fit with --rtol/--atol/--max-frac)
                           # 1.3.1: r3.4 weekend branch: the float32 refinement pass is 1.2.0's again (template
                           #        covariance formed from the float32 factor, the same product order, and the
                           #        early stop kept, now on the device with no host sync); fused paths unchanged
MODELS = ("ms", "msms")
E_FOLD = 3         # extinction starts per batched call (speed only): 3 x the batch size virtual stars
SEED_TOP = 4       # MS stage 1: refined candidates kept per E start
SEED_MAX = 16      # MS stage 1: seeds kept
DOF_MS, DOF_MSMS = 58.0, 57.0   # chi2 degrees of freedom of the tempered pick (60 pixels; a, dE / a1, a2, dE)


@dataclass
class FitConfig:
    sint_ms: float = 0.03      # MS grid: 0.1 mag M_G bins -> 0.092 in ln(flux)
    sec_frac_min: float = 0.10  # MS+MS: minimum light fraction of the fainter star
    sigma_E_min: float = 1e-3  # floor on the E prior width (the map table's sigma)
    n_iter: int = 10
    tcov_scale: float = 0.02   # kappa on the MS template covariance F; calibrated so
                               # grid members have median chi2 = chi2_58 median (step 9b)
    screen_scatter: bool = True  # approximate model-built scatter term in the single-MS screen
    nsub: int = 8              # stars per MS x MS screen chunk (memory knob)
    fused_screen: bool = False  # MS x MS screen without (nsub, M, M) arrays (screen.screen_pairs_fused,
                                # kernels.pair_fused); the same top k up to float32 rounding of S (its dot
                                # products are summed in another order than cuBLAS's), so near-tied pairs can
                                # swap (#2; 2026-12-03 TITAN Xp: 0.1-0.2% of stars get another MS+MS pair,
                                # 1.6x faster ms,msms; r34 turns it on)
    fused_refine: bool = False  # refine's float32 template-covariance pass in one CUDA launch
                                # (kernels.refine_f32); opt-in until checked and timed on the GPU (#2)
    distance_L_kpc: float = 1.35  # exponential space-density prior scale (Quintana+25)
    # Single MS, two stages. Stage 1 refines the model at every E_s = s E_map of e_scan_grid with
    # k_ms_scan candidates each (dE prior on E_map); E* = the best refined solution's E, and the
    # SEED_TOP best refined templates per start (SEED_MAX after de-duplication, each with its own
    # E) are seeds. Stage 2 fits once, dereddened at E*, refining the screen's k_ms candidates
    # plus the seeds.
    e_scan_grid: str = "0.2,0.35,0.5,0.65,0.8,0.9,1.0,1.1,1.25"
    k_ms_scan: int = 12
    k_ms: int = 64
    # MS+MS, the same two stages from its own candidates only. Stage 1: pair screens at
    # E_s = s E_map for s in e_pair_grid, each with its linearised dE prior centred on E_map and
    # ranked with the XP covariance alone; every screen's best pair_k1 pairs are refined once in
    # the E_map frame, each from its own E start; duplicates keep their best refined solution.
    # The best refined solution sets the model's own E*, and its pair_seed_n best refined pairs
    # (each with its own E) are its seeds. Stage 2: the pair screen at E* (k_msms pairs) plus the
    # seeds, refined once. Every refined pair must keep the secondary-light floor sec_frac_min.
    e_pair_grid: str = "0.35,0.6,0.85,1.1"
    pair_k1: int = 8
    pair_seed_n: int = 16
    k_msms: int = 128
    free_amp: bool = True       # the likelihood-only amplitude refit (ms_a_free, ms_chi2_free)
    ret_top: int = 0            # also return the ret_top best refined candidates (<model>_top_*)
    # evidence-weighted MS labels over the refined candidates and their own dE
    # (ms_bp_rp_marg / _sd, ms_mg_marg / _sd, ms_dE_marg / _sd, ms_neff, and the grid's
    # .template_mass.npz labels)
    marg_labels: bool = True
    # Tempered template pick. The distance prior on u is applied at face value, but the data chi2 is not on the same
    # scale where the best MS fit is poor (chi2/dof ~ 1.5-3.5 at E_map > 0.65): chi2 differences between templates of
    # one colour (10-30) then outweigh a 2-3 sigma parallax pull (4-9). With pick_temper, a model's best candidate
    # minimises chi2 / T + chi2_prior with T = min chi2 / dof over its valid refined candidates, clipped to
    # [1, pick_tmax], and the marginal labels weight the candidates by lnZ + chi2 (1 - 1/T) / 2. T = 1 (no change)
    # where the model fits. The cap keeps the spectral shape counting for stars no MS template describes (giants at
    # the red edge, emission-line stars), which an uncapped T would hand to the parallax alone. Only the choice among
    # a model's refined candidates changes: the E search, the candidates, their chi2 / prior / lnZ and lnZ_model
    # are those of the untempered fit, so the model comparison is unchanged. Output: <model>_T.
    pick_temper: bool = False
    pick_tmax: float = 3.0


class Grids:
    """The MS template grid on one device, in the dtypes each stage needs."""

    def __init__(self, ms_flux, A_lam, device, ms_cov=None, ms_counts=None):
        """ms_cov (M, L, L): fractional MS template covariance, or None;
        ms_counts (M,): members per template (weights for the pooled F)."""
        f64 = dict(device=device, dtype=torch.float64)
        self.ms_lab = None          # (bp_rp, mg) for marginal labels, set by the caller
        self.ms_lab_extra = {}      # {name: (M,) tensor}: more per-template labels to marginalise (e.g. mass)
        self.msF = None if ms_cov is None else torch.as_tensor(ms_cov, **f64)
        self._tcov = {}             # tcov_tables cache
        self.msF_pool = None
        if ms_cov is not None and ms_counts is not None:
            w = torch.as_tensor(np.asarray(ms_counts, float), **f64)
            self.msF_pool = torch.einsum("m,mij->ij", w, self.msF) / w.sum()
        self.A64 = torch.as_tensor(A_lam, **f64)
        self.ms64 = torch.as_tensor(ms_flux, **f64)
        self.ms_sum64 = self.ms64.sum(1)
        self.ms32 = self.ms64.float()
        self.msA32 = (self.ms64 * self.A64).float()
        self.ms_sum32 = self.ms_sum64.float()

    def tcov_tables(self, scale):
        """{dtype: scale * msF} in float64 and float32, built once per scale (refine.TemplateCov)."""
        if scale not in self._tcov:
            t = scale * self.msF
            self._tcov[scale] = {torch.float64: t, torch.float32: t.float()}
        return self._tcov[scale]


@dataclass
class Stars:
    """
    One batch of stars in the observed frame, with what every frame of the fit is derived from:
    flux (N, L), plx, E_map, m_u, s_u, sigma_E (N,) and white = whitener() of the observed covariance,
    factorised once per star. rep(g) stacks g copies of the stars (virtual star k N + i is star i at the
    k-th extinction start of a group) without copying the factorisation.
    """
    flux: torch.Tensor
    plx: torch.Tensor
    E_map: torch.Tensor
    m_u: torch.Tensor
    s_u: torch.Tensor
    sigma_E: torch.Tensor
    white: tuple

    @classmethod
    def from_observed(cls, flux, cov, plx, E_map, m_u, s_u, sigma_E):
        with profiling.stage("whitener"):
            white = whitener(cov.double())
        return cls(flux.double(), plx, E_map, m_u, s_u, sigma_E, white)

    def rep(self, g):
        r = (lambda x: x.repeat((g,) + (1,) * (x.dim() - 1))) if g > 1 else (lambda x: x)
        return Stars(r(self.flux), r(self.plx), r(self.E_map), r(self.m_u), r(self.s_u), r(self.sigma_E),
                     self.white)


def prepare(st, E, A64):
    """The stars' frame dereddened at E (N,) (or g N for st.rep(g)): flux scaled to 10 pc with the observed
    parallax and by the prior median of k, f exp(m_u) (then f exp(m_u) = exp(u') alpha t with
    u' = m_u - ln k ~ N(0, s_u^2)), and the whitener (W, bad, Lc) of its covariance. Pixel l is multiplied
    by s_l = (100 / plx)^2 exp(m_u) / e_l, so the covariance is D C_obs D (D = diag(s)) and its factors
    come from the observed ones by scale_whitener, with no factorisation. float64."""
    g = (100.0 / st.plx) ** 2 * torch.exp(st.m_u)    # (d / 10 pc)^2, d = 1000/plx, times exp(m_u)
    sc = g[:, None] / torch.exp(-A64[None, :] * E[:, None])
    return st.flux * sc, scale_whitener(st.white, sc)


def _logsumexp_valid(x, valid):
    return torch.logsumexp(x.masked_fill(~valid, float("-inf")), dim=1)


def _key_lnZ0(key, lnZ, ok):
    """(N,) the best finite refined lnZ among candidates with candidate 0's key (ok: base validity, before
    de-duplication and cuts), and whether there is one: the screen-to-refined offset of the MS+MS model."""
    same = (key == key[:, :1]) & ok & torch.isfinite(lnZ)
    z = lnZ.masked_fill(~same, -float("inf")).amax(1)
    return z, same.any(1)


def _model_evidence(lnZ, valid, sc, y2, n_templates, off0=None):
    """
    ln p(data | model), marginalised over templates with a uniform prior:
    exact (refined) evidence for the refined candidates plus the screen's
    linear-model evidence for every other template/pair, minus ln(n_templates).
    Binaries with a faint secondary spread their evidence over many pairs, so
    the refined candidates alone would understate them. The refined candidates
    are the screen's top k and the seeds of an earlier stage; the screen leaves
    both out of its tail (sc["mass_out"], see screen._topk_and_mass), so every
    template or pair is counted once.

    The screen has no template scatter, so its tail is put on the refined
    scale with the per-star offset between refined and screen evidence of
    the screen's best candidate. Returns (lnZ_model, offset).
    """
    # A candidate whose per-candidate covariance had no Cholesky factor has a
    # finite phi but a NaN lnZ (a runaway fit: u -> 10-30, >1e7 in ln Z below
    # the best). It carries no evidence, and must not make the sum NaN.
    top = _logsumexp_valid(lnZ, valid & torch.isfinite(lnZ))
    # off0 (MS+MS): (lnZ0, ok0) from _key_lnZ0. There candidate 0 is often a duplicate of another E screen's
    # candidate, so de-duplication (or the secondary-light cut) can drop it; its offset is then taken from the
    # best refined solution of the same pair instead of falling back to 0 (uncorrected tail).
    z0, ok0 = (lnZ[:, 0], valid[:, 0]) if off0 is None else off0
    offset = z0 - (sc["lnz"][:, 0].double() - 0.5 * y2)
    offset = torch.where(ok0 & torch.isfinite(offset), offset, torch.zeros_like(offset))
    rest = (sc["lse_all"].double() - 0.5 * y2
            + torch.log(sc["mass_out"].double()) + offset)
    rest = torch.where(torch.isfinite(rest), rest, torch.full_like(rest, float("-inf")))
    return torch.logaddexp(top, rest) - math.log(n_templates), offset


def _marg_labels(r, valid, idx, G, lnz=None):
    """Evidence-weighted mean and sd of the MS template labels and of the fitted dE over the
    refined candidates (relative weights exp(lnZ_j), or exp(lnz)); n_eff = 1 / sum w^2."""
    lnz = r["lnZ"] if lnz is None else lnz
    lz = lnz.masked_fill(~(valid & torch.isfinite(lnz)), float("-inf"))
    w = torch.softmax(lz, dim=1)
    w = torch.nan_to_num(w, nan=0.0)
    res = {}
    labs = [("bp_rp", G.ms_lab[0][idx]), ("mg", G.ms_lab[1][idx]), ("dE", r["theta"][..., 1])]
    labs += [(k, v[idx]) for k, v in G.ms_lab_extra.items()]
    for key, v in labs:
        m = (w * v).sum(1)
        sd = torch.sqrt(torch.clamp((w * (v - m[:, None]) ** 2).sum(1), min=0.0))
        res[f"ms_{key}_marg"], res[f"ms_{key}_sd"] = m, sd
    res["ms_neff"] = 1.0 / (w * w).sum(1)
    return res


def _temper(r, valid, cfg, dof):
    """pick_temper (see FitConfig): (score, label log-weights, T) for a model's refined candidates."""
    cmin = r["chi2"].masked_fill(~valid, float("inf")).amin(1) / dof
    T = torch.where(torch.isfinite(cmin), cmin, torch.ones_like(cmin)).clamp_min(1.0)
    if cfg.pick_tmax > 0:
        T = T.clamp_max(cfg.pick_tmax)
    return r["chi2"] / T[:, None] + r["chi2_prior"], r["lnZ"] + 0.5 * r["chi2"] * (1.0 - 1.0 / T[:, None]), T


def _pick(r, valid, score=None):
    """Best candidate by phi (or score) among valid ones. Returns (best, row, has_any)."""
    phi = (r["phi"] if score is None else score).masked_fill(~valid, float("inf"))
    best = torch.argmin(phi, dim=1)
    row = torch.arange(phi.shape[0], device=phi.device)
    return best, row, torch.isfinite(phi[row, best])


def _dedupe(keys, ref=None):
    """(N, K) int keys (-1 = none) -> bool (N, K): first occurrence, not -1, and not in ref (N, R)."""
    K = keys.shape[1]
    same = keys[:, :, None] == keys[:, None, :]
    earlier = torch.tril(torch.ones(K, K, dtype=torch.bool, device=keys.device), -1)
    ok = (keys >= 0) & ~(same & earlier[None]).any(-1)
    if ref is not None:
        ok &= ~(keys[:, :, None] == ref[:, None, :]).any(-1)
    return ok


def _keep_best_per_key(key, phi, valid):
    """valid & (no other valid candidate with the same key has a lower phi; ties: the first)."""
    ph = phi.masked_fill(~valid, float("inf"))
    K = key.shape[1]
    ar = torch.arange(K, device=key.device)
    same = key[:, :, None] == key[:, None, :]
    better = (ph[:, None, :] < ph[:, :, None]) | ((ph[:, None, :] == ph[:, :, None]) & (ar[None, None, :] < ar[None, :, None]))
    return valid & ~(same & better & valid[:, None, :]).any(-1)


def _screens(f, W, Lc, yw, ivc, q_ms, q_msms, G, cfg, scr, k_screen, screen_c0, seeds, screen_extra, screen_only):
    """Stage 1 of fit_batch: the float32 screens of the models in scr. Returns ({model: screen}, y2)."""
    # The single-MS screen ranks with an approximate covariance
    # C + kappa D_m F_pool D_m, D_m = diag(best single-MS screen model). Built
    # from a model, never the data; used for ranking only (the refinement has
    # each candidate's exact covariance). The pair screens (screen_only) rank
    # with the XP covariance alone.
    Ws, ys = W, yw
    c0 = None if screen_c0 is None else screen_c0.float()
    if G.msF_pool is not None and cfg.screen_scatter and not screen_only:
        Tm = torch.matmul(G.ms32, W.float().transpose(-1, -2))
        st0 = template_stats(Tm, torch.matmul(G.msA32, W.float().transpose(-1, -2)), yw.float())
        y20 = (yw * yw).sum(1)
        s0 = screen_single(st0, q_ms.float(), ivc.float(), (1.0 / y20).float(), 1, c0=c0)
        del Tm, st0
        m0 = s0["a"][:, 0].double().clamp_min(0.05)[:, None] * G.ms64[s0["idx"][:, 0]]
        Cs = Lc @ Lc.transpose(-1, -2) + cfg.tcov_scale * m0[:, :, None] * G.msF_pool * m0[:, None, :]
        Ws, bad_s, _ = whitener(Cs)
        Ws = torch.where(bad_s[:, None, None], W, Ws)
        ys = (Ws @ f.unsqueeze(-1)).squeeze(-1)
    y2 = (ys * ys).sum(1)
    W32, y32 = Ws.float(), ys.float()
    kappa, ivc32 = (1.0 / y2.clamp_min(1e-30)).float(), ivc.float()
    Wt = W32.transpose(-1, -2)
    Tms, Ums = torch.matmul(G.ms32, Wt), torch.matmul(G.msA32, Wt)
    st_ms = template_stats(Tms, Ums, y32)

    def f32(q):
        return tuple(x.float() for x in q) if isinstance(q, tuple) else q.float()

    kk = {"ms": cfg.k_ms, "msms": cfg.k_msms, **(k_screen or {})}
    ex = {"ms": None if seeds is None else seeds[0], **(screen_extra or {})}
    sc = {
        "ms": screen_single(st_ms, f32(q_ms), ivc32, kappa, kk["ms"], c0=c0, extra=ex["ms"])
              if "ms" in scr else None,
        "msms": (screen_pairs_fused if cfg.fused_screen else screen_pairs)(
                    Tms, Ums, st_ms, *f32(q_msms), ivc32, kappa, G.ms_sum32,
                    cfg.sec_frac_min, kk["msms"], nsub=cfg.nsub, c0=c0, extra=ex.get("msms"))
                if "msms" in scr else None,
    }
    return sc, y2


def fit_batch(f, white, st, G, cfg, models=MODELS, dE_mu=None, seeds=None, cands=None,
              screen_only=False, k_screen=None, screen_c0=None, screen_extra=None):
    """
    f (N, L), white = (W, bad, Lc): a frame of the stars st from prepare (float64).
    st (Stars): m_u, s_u (N,), prior mean and sd of u = ln k (xpob.distance.lnk_moments), and
    sigma_E (N,), the extinction uncertainty (already floored).
    models: subset of MODELS to fit. The skipped model's screen and refinement
    are not run; every other output is unchanged.
    Returns a dict of (N,) float64/int64 tensors. Amplitudes are intrinsic
    (alpha, prior N(1, s_int^2)); <m>_lnk is the fitted ln k, k = (plx_obs r)^2.
    The data are scaled to 10 pc with the observed parallax, so the true 10 pc
    flux is k times larger: f_10,obs = alpha * template / k.
    dE_mu (N,), optional: prior mean of dE, for data dereddened with
    E_s != E_map (dE_mu = E_map - E_s). Only the refinement uses it; the
    reported dE is relative to E_s.
    seeds (single MS, stage 2): (idx (N, ks) MS template indices, -1 = none, best first;
    dE0 (N, ks) their dE start relative to E_s) found by the stage-1 refinement. They are appended
    to the screen's candidates; duplicates of screen candidates are dropped.
    cands: {model: screen-like dict} of precomputed candidates that replace that model's screen
    (pair_candidates, fit_msms): i, j, a1, a2, c (encodes each candidate's dE start), S, lnz, mass_out,
    lse_all, y2 (of the screen whose tail is used) and key (duplicates keep their best refined solution).
    screen_only: return {"sc": screens, "y2": y2} without refining. k_screen: {model: k} overrides the
    screens' candidate counts. screen_c0 (N,): prior mean of the screens' linear extinction term c
    (E_s - E_map), i.e. the screens' dE prior centred on E_map. screen_extra: {model: (N, R) flat
    indices} of candidates that a later call refines besides the screen's own (the MS+MS seeds of
    fit_msms); like the single-MS seeds, they leave the screen's evidence tail (mass_out).
    """
    m_u, s_u, sigma_E = st.m_u, st.s_u, st.sigma_E
    W, bad, Lc = white
    yw = (W @ f.unsqueeze(-1)).squeeze(-1)
    ivc = 1.0 / (sigma_E * sigma_E)
    iv_u = 1.0 / (s_u * s_u)

    # Screen (ranking only): the linear machinery with an equivalent Gaussian
    # amplitude prior; var of a log-normal with median 1: exp(s_u^2) - 1.
    s_a = torch.sqrt(torch.expm1(s_u * s_u))
    q_ms = amplitude_prior_precision(s_a, cfg.sint_ms)
    q_msms = amplitude_prior_precision(s_a, cfg.sint_ms, cfg.sint_ms)

    # Refinement: intrinsic amplitude priors only; the distance is u.
    ones = torch.ones_like(s_u)
    r_ms = ones / cfg.sint_ms ** 2
    r_msms = (ones / cfg.sint_ms ** 2, 0.0 * ones, ones / cfg.sint_ms ** 2)

    # ---------------- stage 1: float32 screen (_screens) ----------------
    cands = cands or {}
    scr = [m for m in models if m not in cands]
    if scr or screen_only:
        with profiling.stage("screen"):
            sc, y2 = _screens(f, W, Lc, yw, ivc, q_ms, q_msms, G, cfg, scr, k_screen, screen_c0, seeds,
                              screen_extra, screen_only)
        if screen_only:
            return {"sc": sc, "y2": y2}
    else:
        # every model's candidates are given (fit_msms): no screen runs; each candidate set carries
        # its own tail statistics (y2)
        sc, y2 = {}, None
    sc.update(cands)

    # ---------------- stage 2: float64 refinement ----------------
    out = {}
    mu1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=f.device)       # alpha, dE, u'
    mu2 = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64, device=f.device)  # a1, a2, dE, u'
    if dE_mu is not None:
        mu1 = mu1.repeat(f.shape[0], 1, 1)
        mu2 = mu2.repeat(f.shape[0], 1, 1)
        mu1[:, 0, 1] = dE_mu
        mu2[:, 0, 2] = dE_mu

    def tcov(model_idx):
        """MS template covariances for candidate indices (gathered per block by refine), or None."""
        return None if G.msF is None else TemplateCov(G.tcov_tables(cfg.tcov_scale), model_idx)

    if "ms" in models:
        name, grid, q = "ms", G.ms64, r_ms
        s = sc[name]
        idx = s["idx"]
        a0 = s["a"].double().clamp_min(0.05)
        theta0 = torch.stack([a0, -s["c"].double() / a0, torch.zeros_like(a0)], dim=-1)
        sok = torch.isfinite(s["S"])
        if seeds is not None:
            sidx, sdE = seeds
            keep = _dedupe(sidx, idx)
            th_s = torch.stack([torch.ones_like(sdE), sdE, torch.zeros_like(sdE)], dim=-1)
            idx = torch.cat([idx, sidx.clamp_min(0)], 1)
            theta0 = torch.cat([theta0, th_s], 1)
            sok = torch.cat([sok, keep], 1)
        F = tcov(idx)
        with profiling.stage("refine.ms"):
            r = refine(W, Lc, f, G.A64, grid[idx], None, theta0,
                       prior_matrix(q, ivc, iv_u), mu1, cfg.n_iter, F1=F, lnk=True, fused=cfg.fused_refine)
        valid = torch.isfinite(r["phi"]) & sok
        if cfg.pick_temper:
            score, lnz_w, T = _temper(r, valid, cfg, DOF_MS)
            best, row, has = _pick(r, valid, score)
        else:
            lnz_w = None
            best, row, has = _pick(r, valid)
        ib = idx[row, best]
        th = r["theta"][row, best]

        # Likelihood-only amplitude on the chosen template, with the distance
        # fixed at the prior median (u' = 0) and no amplitude prior (dE prior
        # kept): what the data alone ask for relative to the exp(-m_u)/plx_obs^2
        # scaling. Reported relative to 1/plx_obs^2, i.e. times exp(-m_u).
        th_f = th.clone()
        th_f[:, -1] = 0.0
        if cfg.free_amp:
            rf = refine(W, Lc, f, G.A64, grid[ib][:, None, :], None, th_f[:, None, :],
                        prior_matrix(torch.full_like(q, 1e-12), ivc, torch.full_like(q, 1e12)), mu1,
                        cfg.n_iter, F1=tcov(ib[:, None]), lnk=True, fused=cfg.fused_refine)
        else:
            nan = torch.full_like(th[:, :1], float("nan"))
            rf = {"theta": nan[:, None, :].expand(-1, 1, 3), "chi2": nan}
        lnz_model, offset = _model_evidence(r["lnZ"], valid, s, y2, grid.shape[0])
        if cfg.marg_labels and G.ms_lab is not None:
            out.update(_marg_labels(r, valid, idx, G, lnz_w))
        if cfg.ret_top:
            lz = r["lnZ"].masked_fill(~(valid & torch.isfinite(r["lnZ"])), -float("inf"))
            o_ = torch.argsort(lz, 1, descending=True)[:, :cfg.ret_top]
            out[f"{name}_top_lnZ"] = lz.gather(1, o_)
            out[f"{name}_top_idx"] = torch.where(torch.isfinite(out[f"{name}_top_lnZ"]), idx.gather(1, o_),
                                                 -torch.ones_like(o_))
            out[f"{name}_top_dE"] = r["theta"][..., 1].gather(1, o_)

        out.update({
            f"{name}_idx": torch.where(has, ib, -1),
            f"{name}_a": th[:, 0], f"{name}_dE": th[:, 1], f"{name}_lnk": m_u - th[:, 2],
            f"{name}_chi2": r["chi2"][row, best],
            f"{name}_chi2_prior": r["chi2_prior"][row, best],
            f"{name}_lnZ": r["lnZ"][row, best],
            f"{name}_lnZ_model": lnz_model, f"{name}_lnZ_offset": offset,
            f"{name}_rank": best, f"{name}_mass_out": s["mass_out"].double(),
            f"{name}_step": r["step"][row, best],
            f"{name}_nfail": r["failed"].sum(1),
            f"{name}_a_free": rf["theta"][:, 0, 0] * torch.exp(-m_u),
            f"{name}_chi2_free": rf["chi2"][:, 0],
        })
        if cfg.pick_temper:
            out[f"{name}_T"] = T
        _blank(out, name, ~has)

    if "msms" in models:
        name, grid, tsum, q = "msms", G.ms64, G.ms_sum64, r_msms
        s = sc[name]
        i, j = s["i"], s["j"]
        a10 = s["a1"].double().clamp_min(0.05)
        a20 = s["a2"].double().clamp_min(0.05)
        theta0 = torch.stack(
            [a10, a20, -2.0 * s["c"].double() / (a10 + a20), torch.zeros_like(a10)], dim=-1)
        sok = torch.isfinite(s["S"])
        with profiling.stage("refine.msms"):
            r = refine(W, Lc, f, G.A64, grid[i], grid[j], theta0,
                       prior_matrix(q, ivc, iv_u), mu2, cfg.n_iter, F1=tcov(i), F2=tcov(j), lnk=True,
                       fused=cfg.fused_refine)
        l1 = r["theta"][..., 0] * tsum[i]
        l2 = r["theta"][..., 1] * tsum[j]
        secfrac = torch.minimum(l1, l2) / (l1 + l2)
        valid = torch.isfinite(r["phi"]) & sok
        off0 = _key_lnZ0(s["key"], r["lnZ"], valid) if "key" in s else None
        valid &= secfrac >= cfg.sec_frac_min            # every refined pair keeps the screen's floor
        if "key" in s:
            valid = _keep_best_per_key(s["key"], r["phi"], valid)
        n_pairs = grid.shape[0] * (grid.shape[0] + 1) // 2
        if cfg.pick_temper:
            score, _, T = _temper(r, valid, cfg, DOF_MSMS)
            best, row, has = _pick(r, valid, score)
        else:
            best, row, has = _pick(r, valid)
        th = r["theta"][row, best]
        lnz_model, offset = _model_evidence(r["lnZ"], valid, s, s.get("y2", y2), n_pairs, off0)
        if cfg.ret_top:
            lz = r["lnZ"].masked_fill(~(valid & torch.isfinite(r["lnZ"])), -float("inf"))
            o_ = torch.argsort(lz, 1, descending=True)[:, :cfg.ret_top]
            out[f"{name}_top_lnZ"] = lz.gather(1, o_)
            ok_ = torch.isfinite(out[f"{name}_top_lnZ"])
            out[f"{name}_top_i"] = torch.where(ok_, i.gather(1, o_), -torch.ones_like(o_))
            out[f"{name}_top_j"] = torch.where(ok_, j.gather(1, o_), -torch.ones_like(o_))
            out[f"{name}_top_dE"] = r["theta"][..., 2].gather(1, o_)

        out.update({
            f"{name}_idx1": torch.where(has, i[row, best], -1),
            f"{name}_idx2": torch.where(has, j[row, best], -1),
            f"{name}_a1": th[:, 0], f"{name}_a2": th[:, 1],
            f"{name}_dE": th[:, 2], f"{name}_lnk": m_u - th[:, 3],
            f"{name}_chi2": r["chi2"][row, best],
            f"{name}_chi2_prior": r["chi2_prior"][row, best],
            f"{name}_lnZ": r["lnZ"][row, best],
            f"{name}_lnZ_model": lnz_model, f"{name}_lnZ_offset": offset,
            f"{name}_rank": best, f"{name}_mass_out": s["mass_out"].double(),
            f"{name}_step": r["step"][row, best],
            f"{name}_nfail": r["failed"].sum(1),
            f"{name}_secfrac": secfrac[row, best],
        })
        if cfg.pick_temper:
            out[f"{name}_T"] = T
        _blank(out, name, ~has)

    for key in out:
        bk = bad if out[key].dim() == 1 else bad[:, None]
        out[key] = torch.where(
            bk, torch.full_like(out[key], -1 if not out[key].is_floating_point()
                                else float("nan")), out[key])
    out["y2"] = (yw * yw).sum(1)
    return out


def parse_starts(spec):
    return [float(x) for x in str(spec).split(",") if x.strip()]


def _fit_at(st, E_s, G, cfg, seeds=None):
    """Single-MS fit_batch with the data dereddened at E_s and the dE prior on st.E_map; dE reported vs E_map.
    seeds: (idx, E_fit absolute) -> passed with dE0 = E_fit - E_s."""
    E_map = st.E_map
    f, white = prepare(st, E_s, G.A64)
    sd = None if seeds is None else (seeds[0], seeds[1] - E_s[:, None])
    o = fit_batch(f, white, st, G, cfg, ("ms",), dE_mu=E_map - E_s, seeds=sd)
    o["ms_dE"] = o["ms_dE"] + (E_s - E_map)
    if "ms_dE_marg" in o:
        o["ms_dE_marg"] = o["ms_dE_marg"] + (E_s - E_map)
    if "ms_top_dE" in o:
        o["ms_top_dE"] = o["ms_top_dE"] + (E_s - E_map)[:, None]
    return o


def _start_groups(starts, st, e_fold):
    """The extinction starts in groups of at most e_fold (0: one group), each fitted as one call over
    st.rep(len(group)): yields (group, its stars, their E_s = s E_map start by start)."""
    n = e_fold if e_fold > 0 else len(starts)
    for i in range(0, len(starts), n):
        group = starts[i:i + n]
        yield group, st.rep(len(group)), torch.cat([st.E_map * s for s in group])


def _unfold(x, g):
    """(g N, K) results of a group of g starts -> (N, g K): start k's K columns become columns k K to
    (k + 1) K - 1, as if each start's (N, K) results were concatenated along axis 1 in grid order."""
    return torch.cat(x.chunk(g), 1)


def ms_e_search(st, G, cfg, e_fold=E_FOLD):
    """Single MS, stage 1: refinement with k_ms_scan candidates at every E_s of e_scan_grid;
    E* = E of the refined solution with the highest lnZ, and the s it came from."""
    c1 = replace(cfg, k_ms=cfg.k_ms_scan, marg_labels=False, free_amp=False, ret_top=SEED_TOP,
                 pick_temper=False)                 # the E search is never tempered
    E_map = st.E_map
    Z, EF, IX, SF = [], [], [], []
    for group, sg, E_s in _start_groups(parse_starts(cfg.e_scan_grid), st, e_fold):
        g = len(group)
        o = _fit_at(sg, E_s, G, c1)
        s_of = E_s.new_tensor(group).repeat_interleave(len(E_map))[:, None]          # (g N, 1)
        Z.append(_unfold(torch.nan_to_num(o["ms_top_lnZ"], nan=-float("inf")), g))
        EF.append(_unfold(torch.clamp(sg.E_map[:, None] + o["ms_top_dE"], min=0.0), g))
        IX.append(_unfold(o["ms_top_idx"].long(), g))
        SF.append(_unfold(s_of.expand_as(o["ms_top_lnZ"]), g))
    Z, EF, IX, SF = torch.cat(Z, 1), torch.cat(EF, 1), torch.cat(IX, 1), torch.cat(SF, 1)
    order = torch.argsort(Z, 1, descending=True)
    Z, EF, IX, SF = Z.gather(1, order), EF.gather(1, order), IX.gather(1, order), SF.gather(1, order)
    IX = torch.where(torch.isfinite(Z), IX, -torch.ones_like(IX))
    IX = torch.where(_dedupe(IX), IX, -torch.ones_like(IX))         # one seed per template (best E)
    # compact: valid seeds first, keeping the lnZ order
    pos = torch.argsort((IX < 0).to(torch.int8), stable=True, dim=1)
    IX, EF = IX.gather(1, pos), EF.gather(1, pos)
    IX, EF, SF = IX[:, :SEED_MAX], EF[:, :SEED_MAX], SF.gather(1, pos)[:, :SEED_MAX]
    has = IX[:, 0] >= 0
    E_star = torch.where(has, EF[:, 0], E_map)
    s_best = SF[:, 0]
    EF = torch.where(IX >= 0, EF, E_star[:, None])
    return E_star, s_best, (IX, EF)


def fit_ms(st, G, cfg, e_fold=E_FOLD):
    """The single-MS model (see FitConfig) of the stars st (Stars). dE is reported relative to E_map; adds
    E_scan (E*), s_scan (the stage-1 start of the best seed), seed_idx / seed_E (N, SEED_MAX)."""
    E_star, s_best, seeds = ms_e_search(st, G, cfg, e_fold)
    o = _fit_at(st, E_star, G, cfg, seeds)
    o["E_scan"], o["s_scan"] = E_star, s_best
    o["seed_idx"], o["seed_E"] = seeds[0].to(torch.int32), seeds[1]
    return o


def pair_candidates(st, G, cfg, e_fold=E_FOLD):
    """MS+MS, stage-1 candidates: pairs screened at E_s = s E_map for every s of e_pair_grid, with the
    dE prior on E_map. Returns a candidate dict for fit_batch(cands={"msms": ...}) in the E_map frame:
    every screen's best pair_k1 pairs, each started at its own screen's E (dE0 = E_s - E_map + the
    screen's linear dE). The evidence tail (lse_all, mass_out, y2, and candidate 0 for the offset) is
    the screen with the highest screen evidence (lse_all - y2/2)."""
    grid = parse_starts(cfg.e_pair_grid)
    nE, N = len(grid), len(st.E_map)
    L = []
    for group, sg, E_s in _start_groups(grid, st, e_fold):
        f, white = prepare(sg, E_s, G.A64)
        shift = E_s - sg.E_map
        o = fit_batch(f, white, sg, G, cfg, ("msms",), dE_mu=-shift, screen_only=True,
                      k_screen={"msms": cfg.pair_k1}, screen_c0=shift)
        for k in range(len(group)):
            p = slice(k * N, (k + 1) * N)
            L.append(({key: v[p] for key, v in o["sc"]["msms"].items()}, o["y2"][p], shift[p]))
    ev = torch.stack([t[0]["lse_all"].double() - 0.5 * t[1] for t in L], 1)            # (N, nE)
    ev = torch.where(torch.isfinite(ev), ev, torch.full_like(ev, -float("inf")))
    tail = torch.argmax(ev, 1)
    row = torch.arange(len(tail), device=tail.device)
    # E order per star: the tail screen first, then the others in grid order
    rank = torch.arange(nE, device=tail.device)[None].expand(len(tail), -1).clone()
    rank[row, tail] = -1
    perm = torch.argsort(rank, 1)                                                          # (N, nE)

    def stack(key):
        return torch.stack([t[0][key] for t in L], 1)                                     # (N, nE, k)

    def take(x):
        idxp = perm.view(perm.shape + (1,) * (x.dim() - 2)).expand(x.shape)
        return x.gather(1, idxp).reshape(x.shape[0], -1)

    def tail_of(key):
        return torch.stack([t[0][key] for t in L], 1)[row, tail]

    shift = torch.stack([t[2] for t in L], 1)                                              # (N, nE)
    a1 = stack("a1").double().clamp_min(0.05)
    a2 = stack("a2").double().clamp_min(0.05)
    dE0 = -2.0 * stack("c").double() / (a1 + a2) + shift[..., None]
    c = {"i": take(stack("i")), "j": take(stack("j")), "a1": take(a1), "a2": take(a2),
         "c": take(-dE0 * (a1 + a2) / 2.0), "S": take(stack("S")), "lnz": take(stack("lnz"))}
    c["key"] = c["i"] * G.ms64.shape[0] + c["j"]
    c.update({"mass_out": tail_of("mass_out"), "lse_all": tail_of("lse_all"),
              "y2": torch.stack([t[1] for t in L], 1)[row, tail]})
    return c


def fit_msms(st, G, cfg, e_fold=E_FOLD):
    """The MS+MS model (see FitConfig) of the stars st (Stars). dE reported relative to E_map; adds
    msms_Estar (the model's own stage-1 E*)."""
    m, My, E_map = "msms", G.ms64.shape[0], st.E_map
    c1 = replace(cfg, ret_top=cfg.pair_seed_n, free_amp=False, pick_temper=False)   # stage 1 is never tempered
    cands = pair_candidates(st, G, c1, e_fold)
    f, white = prepare(st, E_map, G.A64)
    o1 = fit_batch(f, white, st, G, c1, (m,), cands={m: cands})
    dE1 = o1[f"{m}_dE"]
    E_st = torch.where(torch.isfinite(dE1), torch.clamp(E_map + dE1, min=0.0), E_map)
    top_lnZ = o1[f"{m}_top_lnZ"]
    okk = torch.isfinite(top_lnZ)
    si, sj = o1[f"{m}_top_i"].long(), o1[f"{m}_top_j"].long()
    seed_key = torch.where(okk, si * My + sj, -torch.ones_like(si))
    f2, white2 = prepare(st, E_st, G.A64)
    sc = fit_batch(f2, white2, st, G, cfg, (m,), screen_only=True, k_screen={m: cfg.k_msms},
                   screen_c0=E_st - E_map, screen_extra={m: seed_key})
    s, y2 = sc["sc"][m], sc["y2"]
    dE0 = torch.where(okk, E_map[:, None] + o1[f"{m}_top_dE"] - E_st[:, None], torch.zeros_like(top_lnZ))
    one = torch.ones_like(dE0)
    S_seed = torch.where(okk, torch.zeros_like(top_lnZ), torch.full_like(top_lnZ, float("inf"))).to(s["S"].dtype)
    lnz_seed = torch.full_like(top_lnZ, -float("inf")).to(s["lnz"].dtype)
    a1 = s["a1"].double().clamp_min(0.05)
    a2 = s["a2"].double().clamp_min(0.05)
    c = {"S": torch.cat([s["S"], S_seed], 1), "lnz": torch.cat([s["lnz"], lnz_seed], 1),
         "mass_out": s["mass_out"], "lse_all": s["lse_all"], "y2": y2,
         "i": torch.cat([s["i"], si.clamp_min(0)], 1), "j": torch.cat([s["j"], sj.clamp_min(0)], 1),
         "a1": torch.cat([a1, one], 1), "a2": torch.cat([a2, one], 1),
         "c": torch.cat([s["c"].double(), -dE0], 1)}
    kk = c["i"] * My + c["j"]
    c["key"] = torch.where(torch.cat([torch.ones_like(s["i"], dtype=torch.bool), okk], 1), kk,
                           -1 - torch.arange(kk.shape[1], device=E_map.device)[None])
    o2 = fit_batch(f2, white2, st, G, cfg, (m,), dE_mu=E_map - E_st, cands={m: c})
    o2[f"{m}_dE"] = o2[f"{m}_dE"] + (E_st - E_map)
    o2[f"{m}_Estar"] = E_st
    o2.pop("y2", None)
    return o2


def fit_observed(flux, cov, plx, E_map, m_u, s_u, sigma_E, G, cfg, models=MODELS, e_fold=E_FOLD):
    """Observed-frame spectra -> fit: each model in models with its own search (fit_ms, fit_msms). The
    observed covariance is factorised once; every frame's whitener is a rescaling of it (prepare).
    e_fold (speed only): extinction starts per batched call, 0 = all (memory of the single-MS screens
    ~ e_fold x the batch size; the default E_FOLD = 3 keeps a 128-star batch near 400 virtual stars)."""
    o = {}
    st = Stars.from_observed(flux, cov, plx, E_map, m_u, s_u, sigma_E)
    if "ms" in models:
        with profiling.stage("model.ms"):
            o.update(fit_ms(st, G, cfg, e_fold))
    if "msms" in models:
        with profiling.stage("model.msms"):
            o.update(fit_msms(st, G, cfg, e_fold))
    return o


def _rel_path(path, root):
    """path relative to the repo root where it lies inside it, else absolute (for header cards)."""
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(Path(path).resolve())


def prior_sigma_E(sigE_map, cfg):
    """E prior width: the map table's sigma (step 6c: map error and per-map fractional floor),
    floored at sigma_E_min."""
    return np.maximum(np.abs(np.asarray(sigE_map, np.float64)), cfg.sigma_E_min)


def fit_arrays(flux, cov, plx, eplx, E_map, sigE_map, G, cfg, device, batch_size=256, e_fold=E_FOLD):
    """
    Fit stars given as arrays in the observed frame (XP flux (N, L) and
    covariance (N, L, L) as stored in xp_processed, parallax and its error in
    mas, map E and its error): the same steps as the command-line loop
    (lnk_moments, prior_sigma_E -> fit_observed). Used by the injections, which
    modify the observed spectra. Returns a dict of (N,) numpy arrays, plus
    m_u, s_u and sigma_E (prior width, prior_sigma_E) as in the run tables.
    """
    from .distance import lnk_moments
    plx, eplx = np.asarray(plx, np.float64), np.asarray(eplx, np.float64)
    E_map = np.asarray(E_map, np.float64)
    m_u, s_u = lnk_moments(plx, eplx, cfg.distance_L_kpc)
    sigE = prior_sigma_E(sigE_map, cfg)
    dev = dict(device=device, dtype=torch.float64)
    res = {}
    for b0 in range(0, len(plx), batch_size):
        b = slice(b0, min(b0 + batch_size, len(plx)))
        o = fit_observed(torch.as_tensor(np.asarray(flux[b]), device=device),
                         torch.as_tensor(np.asarray(cov[b]), device=device),
                         torch.as_tensor(plx[b], **dev), torch.as_tensor(E_map[b], **dev),
                         torch.as_tensor(m_u[b], **dev), torch.as_tensor(s_u[b], **dev),
                         torch.as_tensor(sigE[b], **dev), G, cfg, e_fold=e_fold)
        for key, v in to_host(o).items():
            res.setdefault(key, []).append(v)
    res = {key: np.concatenate(v) for key, v in res.items()}
    res.update({"m_u": m_u, "s_u": s_u, "sigma_E": sigE})
    return res


def to_host(o):
    """{key: tensor} -> {key: numpy array}: one device-to-host copy per dtype instead of one per column."""
    keys = {}
    for k, v in o.items():
        keys.setdefault(v.dtype, []).append(k)
    res = {}
    for ks in keys.values():
        flat = torch.cat([o[k].reshape(-1) for k in ks]).cpu().numpy()
        off = 0
        for k in ks:
            n = o[k].numel()
            res[k] = flat[off:off + n].reshape(tuple(o[k].shape))
            off += n
    return res


def _blank(out, name, mask):
    """NaN / -1 for stars where model `name` had no admissible candidate."""
    for key, v in out.items():
        if key.startswith(name + "_"):
            fill = float("nan") if v.is_floating_point() else -1
            out[key] = v.masked_fill(mask if v.dim() == 1 else mask[:, None], fill)


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def _take(values, idx):
    v = np.asarray(values, dtype=np.float64)
    res = np.full(idx.shape, np.nan)
    ok = idx >= 0
    res[ok] = v[idx[ok]]
    return res


def load_grids(ms_grid_path, A_lam, device, cfg):
    """Grids for a fit: the MS grid with its template covariance and, with cfg.marg_labels, the labels to
    marginalise ((BP-RP)_0, M_G,0 and every per-template array of the grid's .template_mass.npz sidecar,
    if it exists). Returns (G, ms_par, labels file or None)."""
    from . import io as xio
    ms_grid_path = Path(ms_grid_path)
    ms_flux, ms_par, ms_cov = xio.load_ms_grid(ms_grid_path)
    G = Grids(ms_flux, A_lam, device, ms_cov, ms_par["count"])
    G.ms_lab = (torch.as_tensor(ms_par["bp_rp"], device=device, dtype=torch.float64),
                torch.as_tensor(ms_par["mg"], device=device, dtype=torch.float64))
    side = ms_grid_path.with_suffix(".template_mass.npz")      # row-matched template masses etc.
    ms_labels = side if cfg.marg_labels and side.exists() else None
    if ms_labels:
        z = np.load(ms_labels, allow_pickle=True)
        # row-matching is checked on the colour labels, so the file must carry them
        assert ("bp_rp" in z.files and len(z["bp_rp"]) == ms_flux.shape[0]
                and np.allclose(z["bp_rp"], ms_par["bp_rp"])), \
            f"{ms_labels}: no bp_rp labels row-matched to the MS grid {ms_grid_path.name}"
        for k in z.files:
            v = np.asarray(z[k])
            if (v.ndim == 1 and len(v) == ms_flux.shape[0] and v.dtype.kind in "fiu"
                    and k not in ("bp_rp", "mg", "dE", "count", "mg_bin")):
                G.ms_lab_extra[k] = torch.as_tensor(v.astype(np.float64), device=device)
    return G, ms_par, ms_labels


def main(argv=None):
    from astropy.table import Table
    import h5py
    from tqdm import tqdm

    from . import io as xio
    from .astrometry import selection_error
    from .distance import lnk_moments
    from .fitargs import add_config_args, config_from_namespace
    from .provenance import file_info, git_info, run_record, write_sidecar

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", choices=tuple(xio.RELEASES), required=True,
                    help="data release: input files, parallax columns and fit defaults (xpob/io.py)")
    ap.add_argument("--ms-grid", default=None,
                    help="override: MS grid file (a path, or a name in grids/main_sequence_stars/)")
    ap.add_argument("--limit", type=int, default=None,
                    help="fit only the first N selected stars")
    ap.add_argument("--every", type=int, default=1,
                    help="take every K-th selected star (spreads a subset over the sky)")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="comma-separated subset of " + ",".join(MODELS) + " to fit (e.g. ms for the step-9b kappa "
                         "scan; a fitted model's columns do not depend on the other)")
    ap.add_argument("--source-ids", default=None,
                    help="only these stars: .npy of source_ids (e.g. the fit sample, held-out members)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=128, help="stars per GPU batch")
    ap.add_argument("--io-chunk", type=int, default=8192)
    ap.add_argument("--e-fold", type=int, default=E_FOLD,
                    help="extinction starts per batched call (0 = all; speed only, results unchanged): "
                         "memory of the single-MS screens ~ e_fold x --batch-size; raise it if the GPU "
                         "has room, lower it on out-of-memory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-torch-screen", action="store_true",
                    help="run without the fused CUDA pair kernel (no nvcc): PyTorch pair screen, recorded as "
                         "PAIRSCR = torch in the header")
    ap.add_argument("--profile", action="store_true",
                    help="time the fitter's stages (xpob.profiling) and print the table; stored in the sidecar")
    add_config_args(ap)
    args = ap.parse_args(argv)
    cfg = config_from_namespace(args, args.release)       # the release's fit defaults + overrides
    rel = xio.RELEASES[args.release]
    plx_col, plx_err_col, snr_min = rel["plx_col"], rel["plx_err_col"], rel["snr_min"]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    paths = xio.input_paths(args.release, ms_grid=args.ms_grid)

    xp_data = h5py.File(paths["xp_processed"], "r",
                        rdcc_nbytes=256 * 1024 ** 2, rdcc_nslots=1_000_003)
    # Pre-filter on the same parallax S/N as the step-7b selection: the RUWE > 1.4 factor of the
    # external parallax error is undone for the cut (xpob.astrometry.selection_error). The distance
    # prior keeps the full error.
    meta, ext = xio.load_star_tables(paths, xp_data, [plx_col, plx_err_col, "phot_g_mean_mag", "ruwe"],
                                     ["E_param", "E_param_error", "dust_map"])
    meta["_sel_err"] = selection_error(np.asarray(meta[plx_err_col], float),
                                       np.asarray(meta["phot_g_mean_mag"], float),
                                       np.asarray(meta["ruwe"], float))
    sel = xio.select_parallax(meta, snr_min, plx_col, "_sel_err")
    src_counts = {}
    if args.source_ids:
        keep = np.unique(np.load(args.source_ids).astype(np.int64))
        all_sid = np.asarray(meta["source_id"], np.int64)
        has_xp = np.isin(keep, all_sid)
        sel = sel[np.isin(all_sid[sel], keep)]
        dropped = np.setdiff1d(keep, all_sid[sel])
        src_counts = {"SRCREQ": len(keep), "SRCNOXP": int((~has_xp).sum()),
                      "SRCPLXCT": int(has_xp.sum()) - len(sel)}
        print(f"--source-ids: {len(keep):,} stars; {src_counts['SRCNOXP']:,} have no XP spectrum, "
              f"{src_counts['SRCPLXCT']:,} fail the parallax S/N pre-filter; {len(sel):,} kept")
        if len(dropped):
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            np.save(Path(args.out).with_suffix(".dropped.npy"), dropped)
            print(f"  dropped source_ids -> {Path(args.out).with_suffix('.dropped.npy')}")
    sel = sel[::args.every]
    if args.limit is not None:
        sel = sel[:args.limit]
    N = len(sel)
    # the fitted stars' inputs; the full tables are not needed after this
    sid = np.asarray(meta["source_id"], dtype=np.int64)[sel]
    plx = np.asarray(meta[plx_col], dtype=np.float64)[sel]
    eplx = np.asarray(meta[plx_err_col], dtype=np.float64)[sel]
    E_map = np.asarray(ext["E_param"], dtype=np.float64)[sel]
    sigE_map = np.asarray(ext["E_param_error"], dtype=np.float64)[sel]
    dust_map = np.asarray(ext["dust_map"])[sel]
    del meta, ext

    models = tuple(m for m in MODELS if m in args.models.split(","))
    assert models and set(args.models.split(",")) <= set(MODELS), f"--models {args.models}: subset of {MODELS}"
    from . import kernels
    pair_screen = kernels.pair_screen_path(args.allow_torch_screen) if "msms" in models else "none"
    if cfg.fused_screen and pair_screen != "none":       # the code path that runs, not the option
        pair_screen += "-fused"

    A_lam = xio.load_extinction_curve(paths["extinction_curve"])
    G, ms_par, ms_labels = load_grids(paths["ms_grid"], A_lam, args.device, cfg)
    refine32 = ("cuda-fused" if cfg.fused_refine and args.device.startswith("cuda") and kernels.available()
                and G.msF is not None else "torch")
    n_ms = G.ms64.shape[0]
    print(f"{N:,} stars | MS grid {tuple(G.ms64.shape)} | device {args.device}")

    m_u, s_u = lnk_moments(plx, eplx, cfg.distance_L_kpc)
    sigE = prior_sigma_E(sigE_map, cfg)

    res = {}
    profiling.enable(args.profile, args.device)
    prefetch = xio.Prefetcher(xp_data, sel, args.io_chunk)
    pbar = tqdm(total=N, desc="fit", mininterval=10)
    t0 = _dt.datetime.now()
    try:
        for s0, s1, flux_h, cov_h in prefetch:
            for b0 in range(s0, s1, args.batch_size):
                b1 = min(b0 + args.batch_size, s1)
                dev = dict(device=args.device, dtype=torch.float64)
                # non_blocking: the pinned buffer is only refilled after this chunk's last batch has been
                # copied back to the host (to_host), which waits for these copies in stream order
                o = fit_observed(
                    flux_h[b0 - s0:b1 - s0].to(args.device, non_blocking=True),
                    cov_h[b0 - s0:b1 - s0].to(args.device, non_blocking=True),
                    torch.as_tensor(plx[b0:b1], **dev),
                    torch.as_tensor(E_map[b0:b1], **dev),
                    torch.as_tensor(m_u[b0:b1], **dev),
                    torch.as_tensor(s_u[b0:b1], **dev),
                    torch.as_tensor(sigE[b0:b1], **dev), G, cfg, models, e_fold=args.e_fold)
                with profiling.stage("d2h"):
                    for key, v in to_host(o).items():
                        if key not in res:
                            res[key] = np.empty((N,) + v.shape[1:], dtype=np.float64 if v.dtype.kind == "f"
                                                else np.int32)
                        res[key][b0:b1] = v
                profiling.flush()                # after the batch's host copy: its events are done
                pbar.update(b1 - b0)
    finally:
        pbar.close()
        prefetch.close()
    elapsed = (_dt.datetime.now() - t0).total_seconds()
    prof = {}
    if args.profile:
        print(profiling.report(N, elapsed))
        prof = {k: {"s": v[0], "calls": v[1]} for k, v in profiling.totals().items()}

    t = Table()
    t["source_id"] = sid
    t["parallax"], t["parallax_error"] = plx, eplx      # the release's parallax columns
    t["m_u"], t["s_u"] = m_u, s_u                       # prior on u = ln k
    t["E_map"], t["sigma_E_map"], t["sigma_E"] = E_map, sigE_map, sigE
    t["dust_map"] = dust_map
    for key, v in res.items():
        t[key] = v
    # template labels of the chosen templates (only for the fitted models)
    for k in ("bp_rp", "mg"):
        for col, idx in ((f"ms_{k}", "ms_idx"), (f"msms_{k}_1", "msms_idx1"), (f"msms_{k}_2", "msms_idx2")):
            if idx in res:
                t[col] = _take(ms_par[k], res[idx])

    gi = git_info(xio.ROOT)
    t.meta.update({
        "FITTER": "xpob.fit", "FITVER": FITTER_VERSION,
        "GITHASH": gi["commit"] or "unknown", "GITDIRTY": gi["dirty"],
        "NMS": n_ms, "RELEASE": args.release, "XPFILE": paths["xp_processed"].name,
        "MSGRID": paths["ms_grid"].name, "MSGRIDP": _rel_path(paths["ms_grid"], xio.ROOT),   # xpob.select's SED grid
        "MODELS": ",".join(models), "PAIRSCR": pair_screen, "REFINE32": refine32, **src_counts, "TCOV": G.msF is not None,
        "TCOVSCL": cfg.tcov_scale, "SCRSCAT": cfg.screen_scatter,
        "ESCANGRD": cfg.e_scan_grid, "EPAIRGRD": cfg.e_pair_grid,
        "PAIRK1": cfg.pair_k1, "PAIRSEED": cfg.pair_seed_n,
        "MARGLAB": cfg.marg_labels, "MSLABELS": Path(ms_labels).name if ms_labels else "",
        "FITCFG": json.dumps(asdict(cfg), sort_keys=True),      # the full FitConfig (xpob.stack)
        "EVERY": args.every, "SRCIDS": Path(args.source_ids).name if args.source_ids else "",
        "NPIX": len(A_lam), "EXTUNIT": "tau", "PLXSNR": snr_min, "PLXCOL": plx_col,
        "SNRERR": "selection_error", "PLXECOL": plx_err_col,
        "AMPPRIOR": "alpha ~ N(1, sint^2), intrinsic only", "ECORR": "nuisance dE, exact exp",
        "DISTPAR": "u = ln k fitted, prior N(m_u, s_u) from EDSD posterior",
        "DISTL": cfg.distance_L_kpc,
        "SINTMS": cfg.sint_ms, "SECFMIN": cfg.sec_frac_min,
        "SIGEMIN": cfg.sigma_E_min, "KMS": cfg.k_ms, "KMSMS": cfg.k_msms, "NITER": cfg.n_iter,
        # Fitted parameters include u, but u and the amplitudes are degenerate
        # in the data (only k*alpha is constrained): goodness-of-fit dof use
        # the data-constrained count NDOF_* (= 60 - 2 single, 60 - 3 pair).
        "NPAR_MS": 3, "NPAR_MM": 4, "NDOF_MS": 58, "NDOF_MM": 57,
        "COMMENT": "lnZ_model: ln p(data|model), uniform template prior, up to a "
                   "per-star constant; compare models of one star. lnZ: best "
                   "template only. Provenance in .json sidecar.",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, overwrite=True)

    inputs = {k: file_info(p, md5=(k not in ("xp_processed", "xp_metadata")))
              for k, p in paths.items()}
    rec = run_record(xio.ROOT, asdict(cfg), inputs, extra={
        "fitter": "xpob.fit", "version": FITTER_VERSION, "args": vars(args),
        "n_stars": N, "elapsed_s": elapsed, "torch": torch.__version__, "profile": prof,
        "device_name": (torch.cuda.get_device_name()
                        if args.device.startswith("cuda") else "cpu"),
    })
    side = write_sidecar(out, rec)
    print(f"wrote {out} and {side} ({elapsed:.0f} s)")


if __name__ == "__main__":
    main()
