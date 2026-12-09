"""
Step 6d (r3.3): the blended extinction prior "g2b", for EVERY step-1 star. It replaces step 6c's output
(product "extinction_params") for releases with it; the cuts and the fit use it as they use 6c's.

Two changes to 6c's glued prior (g1), both at the switch from Edenhofer23 to the deep maps. Edenhofer23 ends at its
last radial centre, 1244.6 pc, so the switch is at D_S = 1244 pc:

(1) g2 glue. For Bayestar19 and DECaPS, 6c's glue rule times an E-dependent seam factor:

        E_prior = c_m(E_g1) E_g1,   c_m piecewise linear in log E_g1 through cE_knots (flat outside),
                                     in full at d <= 1.25 kpc, fading linearly in log d to 1 at 2.0 kpc
        sigma_E = max(hypot(s sigma_raw, f_m E_prior), 1e-3),   s = E_prior / E_raw

    Coefficients: the release's ext_prior_glue file (calibration/glue_coeff_g2.json: 6c's g1 numbers plus cE_knots,
    cE, cE_fade_d_kpc). Edenhofer23, SFD and ZeroNearby rows as 6c.

(2) Blend over D0 = 1.0 kpc to D1 = 1.4 kpc instead of the hard switch at D_S:

        w    = clip((d - D0) / (D1 - D0), 0, 1)
        E_A  = E_Eden(min(d, D_S)) + max(0, E_g(d) - E_g(D_S))   Edenhofer, continued by the deep map's increment
        E_B  = E_g(d)                                             the g2 prior of the deep map
        E    = (1 - w) E_A + w E_B,    sigma = (1 - w) sigma_A + w sigma_B

    E_g, sigma_B: the g2 prior of the deep map M. M follows step 6's chain (reliable and converged Bayestar19, else
    DECaPS in footprint, reliable, converged and not infilled, else SFD), taken at max(d, D_S): stars beyond D_S keep
    step 6's map, stars inside get the chain at D_S. The deep-map values at d and at D_S are used whatever their flags
    (finite and >= 0 only). sigma_A: 6c's Edenhofer23 rule on E_A, with Edenhofer's own sigma at min(d, D_S). Stars
    inside D_S without an Edenhofer value (step 6 fell back to a deep map) are not blended. Missing values: no deep
    value at D_S -> zero increment; none at d -> the D_S value; no Edenhofer at D_S -> the deep map alone (w = 1);
    no deep map at all -> Edenhofer alone (w = 0). dust_map stays step 6's.

Stages (they run in this order; each refuses to overwrite its output without --overwrite):

    query   map values for the blend-band stars (D0 <= d < D1): Edenhofer23 at D_S (beyond it; inside, step 6's
            value at d), Bayestar19 and DECaPS at D_S (all) and at d (inside D_S), SFD. Units and statistics as
            step 6: E = median of the posterior samples x xpob.io.map_to_E, sigma = their std (ddof = 1;
            sample_stats of step 6); Edenhofer23: mean and std over its samples. Edenhofer23 at D_S comes from an
            edge table (--eden-edge, built on first use): per HEALPix pixel and posterior sample, the integrated E at
            the last two radial centres, streamed from samples_healpix.fits in pixel chunks (~12 GB RAM, ~2 min)
            instead of dustmaps' in-memory integration (~60 GB). DECaPS: only the two distance bins around each
            star are read from decaps_mean_and_samples.h5, in 6 worker processes.
    fitc    c_m(E) for calibration/glue_coeff_g2.json, from the r3.1 stars at D0 <= d < D_S whose chain at D_S gives
            m: step 6's Edenhofer E against g1 of m at d (the query stage's values). Medians per HEALPix level-7
            pixel (>= 15 stars), the ratio binned by the geometric mean of the two pixel medians; two passes (c
            from pass 1, then the residual of E_Eden / (c E_g1) multiplies c); knots below E = 0.05 dropped, c
            clipped to 0.6-1.3. Run with --release r31.
    build   the prior for every step-6 row.

    python pipeline/06d_blend_prior.py query --release r33 [--eden-edge PATH] [--out Q.npz]
    python pipeline/06d_blend_prior.py fitc  --release r31 [--q Q.npz] [--out calibration/glue_coeff_g2.json]
    python pipeline/06d_blend_prior.py build --release r33 [--q Q.npz [Q2.npz ...]] [--out ...]

Inputs: product("extinction_step6") (source_id, E_param, E_param_error, dust_map, distance_used_pc,
used_inverse_parallax), product("query") (l, b), the release's ext_prior_scale / ext_prior_frac / ext_prior_sfd_ec /
ext_prior_glue (--step6, --query-table and --coeff override them; fitc reads g1 from --g1). The query file defaults to
product("extinction_params") with suffix _blendq.npz; build takes several (rows of one step-6 table, e.g. built per
part of a concatenated release).
Output of build (default product("extinction_params")): 6c's columns (source_id, E_param, E_param_error, dust_map,
distance_used_pc, used_inverse_parallax, E_param_step6, E_param_error_step6, prior_scale = s of the g2 rule) plus
blend_w (w; NaN outside the band) and dust_map_deep (M; "" outside the band). Asserts N_in = N_out, that the query
file holds exactly the band rows at the table's distances, and finite E / sigma wherever step 6 is finite.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S6 = _load("s06c", "06c_extinction_prior.py")      # prior(), parse(), latitudes(), load_glue(), SIG_MIN
sample_stats = _load("s06", "06_query_extinction.py").sample_stats

D0, D_S, D1 = 1000.0, 1244.0, 1400.0     # pc
DEEP = ("Bayestar19", "DECaPS", "SFD")
EDGE = ROOT / "data/extinction/eden_edge_samples.npz"
G1 = ROOT / "calibration/glue_coeff_g1.json"
G2 = ROOT / "calibration/glue_coeff_g2.json"
# fitc
FIT_EB = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5)    # bins of the geometric-mean E
FIT_NMIN, FIT_PIX_MIN, FIT_CLIP, EMIN_KNOT = 100, 15, (0.6, 1.3), 0.05
DC_CHUNK = 200842        # pixels per gzip chunk of DECaPS' samples dataset


def read_cols(path, cols):
    import h5py
    with h5py.File(path, "r") as f:
        return f["__astropy_table__"].fields(cols)[:]


# ---------------------------------------------------------------------------------------------- the g2 rule
def e_glue(c, coeff, E_in, d_pc, b_deg):
    """6c's glue rule (g1): E_prior of one map's stars, coefficients c = coeff["maps"][m]."""
    kd = coeff["knots_d_kpc"]
    E = np.clip(np.asarray(E_in, float), 0, None)
    Ec = S6.knots_log_d(d_pc, kd, (c["Ec"],) * 3)
    y = Ec * -np.expm1(-E / Ec) if c["n"] == 0 else E / (1.0 + (E / Ec) ** c["n"]) ** (1.0 / c["n"])
    out = S6.knots_log_d(d_pc, kd, c["s"]) * y
    if c.get("beta", 0.0) != 0:
        out = out * (1.0 + c["beta"] * (np.minimum(np.abs(b_deg), coeff["b_max"]) - coeff["b_piv"]))
    return out


def seam_corr(c, E_g1, d_pc, fade):
    """c_m(E_g1), in full at d <= fade[0] kpc, fading linearly in log d to 1 at fade[1]."""
    cE = np.interp(np.log10(np.clip(np.asarray(E_g1, float), 1e-4, None)), np.log10(c["cE_knots"]), c["cE"])
    f = np.interp(np.log10(np.clip(np.asarray(d_pc, float), 1.0, None) / 1e3), np.log10(fade), (1.0, 0.0))
    return 1.0 + (cE - 1.0) * f


def g2_scale(m, E_raw, d_pc, b_deg, coeff):
    """s = E_prior / E_raw (at E_raw ~ 0: the slope at 1e-3); g1 if the map has no cE."""
    c = coeff["maps"][m]
    E_raw = np.asarray(E_raw, float)
    Eg = e_glue(c, coeff, E_raw, d_pc, b_deg)
    s0 = e_glue(c, coeff, np.full(np.shape(E_raw), 1e-3), d_pc, b_deg) / 1e-3
    s = np.where(E_raw > 1e-6, Eg / np.where(E_raw > 1e-6, E_raw, 1.0), s0)
    if "cE" in c:
        s = s * seam_corr(c, np.where(E_raw > 1e-6, Eg, 1e-3 * s0), d_pc, coeff["cE_fade_d_kpc"])
    return s


def specs(rel):
    """(glue maps, 6c's scale and frac specs without them)."""
    sc, fr = S6.parse(rel["ext_prior_scale"]), S6.parse(rel["ext_prior_frac"])
    glue = [m for m, r in sc.items() if r == "glue"]
    rest = lambda p: ",".join(f"{m}:{r}" for m, r in p.items() if m not in glue)
    return glue, rest(sc), rest(fr)


def g2_prior(E_raw, s_raw, dmap, d, b_deg, rel, coeff):
    """(E, sigma, s): 6c's rules, with the glue maps' rule replaced by g2."""
    glue, sc, fr = specs(rel)
    E, sig, s = S6.prior(E_raw, s_raw, dmap, d, sc, fr, rel["ext_prior_sfd_ec"])
    for m in glue:
        q = dmap == m
        s[q] = g2_scale(m, E_raw[q], d[q], b_deg[q], coeff)
        E[q] = s[q] * E_raw[q]
        sig[q] = np.maximum(np.hypot(s[q] * s_raw[q], coeff["maps"][m]["frac"] * E[q]), S6.SIG_MIN)
    return E, sig, s


def load_coeff(rel, path):
    """g2 coefficients; the glue maps must have them (with cE) and 6c's fractional floor."""
    sc, fr = S6.parse(rel["ext_prior_scale"]), S6.parse(rel["ext_prior_frac"])
    coeff = S6.load_glue({**rel, "ext_prior_glue": str(path)}, sc, fr)
    for m in (m for m, r in sc.items() if r == "glue"):
        assert "cE" in coeff["maps"][m], f"{path}: no seam factor cE for {m} (a g1 file?)"
    return coeff


# ---------------------------------------------------------------------------------------------- the blend
def deep_prior(M, E_raw, s_raw, d, b, rel, coeff):
    """(E, sigma) of the g2 prior for rows whose map is M (per row)."""
    glue, sc, fr = specs(rel)
    E, sig = np.full(len(E_raw), np.nan), np.full(len(E_raw), np.nan)
    for m in DEEP:
        k = M == m
        if not k.any():
            continue
        if m in glue:
            s = g2_scale(m, E_raw[k], d[k], b[k], coeff)
            E[k] = s * E_raw[k]
            sig[k] = np.maximum(np.hypot(s * s_raw[k], coeff["maps"][m]["frac"] * E[k]), S6.SIG_MIN)
        else:
            E[k], sig[k], _ = S6.prior(E_raw[k], s_raw[k], np.full(k.sum(), m), d[k], sc, fr,
                                       rel["ext_prior_sfd_ec"])
    return E, sig


def chain(q):
    """Deep map per band star: step 6's beyond D_S; inside, step 6's chain at D_S."""
    near = q["near"]
    M = q["dust_map6"].astype("<U12").copy()
    M[near] = np.where(q["bay_s_ok"][near], "Bayestar19", np.where(q["dec_s_ok"][near], "DECaPS", "SFD"))
    return M


def blend(q, E6, s6, rel, coeff):
    """(E, sigma, w, M) for the band stars of q; E6, s6: their step-6 E and sigma."""
    _, sc, fr = specs(rel)
    d, b, near = q["d"], q["b"], q["near"]
    M = chain(q)
    pick = lambda a, b_, c: np.where(M == "Bayestar19", a, np.where(M == "DECaPS", b_, c))
    zero = np.zeros(len(d))
    # deep map at d: step 6's beyond D_S, the queried value inside; at D_S: queried
    Ed = np.where(near, pick(q["bay_d"], q["dec_d"], q["sfd"]), E6)
    sd = np.where(near, pick(q["bay_d_sig"], q["dec_d_sig"], zero), s6)
    Es = pick(q["bay_s"], q["dec_s"], q["sfd"])
    ss = pick(q["bay_s_sig"], q["dec_s_sig"], zero)
    bad_s = ~np.isfinite(Es) | (Es < 0)
    Es, ss = np.where(bad_s, Ed, Es), np.where(bad_s, sd, ss)      # no value at D_S: zero increment
    bad_d = ~np.isfinite(Ed) | (Ed < 0)
    Ed, sd = np.where(bad_d, Es, Ed), np.where(bad_d, ss, sd)      # no value at d: the D_S value
    EB, sB = deep_prior(M, Ed, sd, d, b, rel, coeff)
    EgS, _ = deep_prior(M, Es, ss, np.full(len(d), D_S), b, rel, coeff)
    # Edenhofer: step 6's at d inside D_S, queried at D_S beyond it
    eE = np.where(near, E6, q["eden_s"])
    eS = np.where(near, s6, q["eden_s_sig"])
    noE = ~np.isfinite(eE) | (eE < 0)
    EA_raw = np.where(noE, 0.0, eE) + np.where(near, 0.0, np.maximum(EB - EgS, 0.0))
    dA = np.minimum(d, D_S)
    EA, sA, _ = S6.prior(EA_raw, np.where(noE, 0.0, eS), np.full(len(d), "Edenhofer23"), dA, sc, fr,
                         rel["ext_prior_sfd_ec"])
    w = np.clip((d - D0) / (D1 - D0), 0, 1)
    w = np.where(noE, 1.0, w)                                      # no Edenhofer: the deep map alone
    bad = ~np.isfinite(EB)
    w = np.where(bad, 0.0, w)                                      # no deep map: Edenhofer alone
    EB, sB = np.where(bad, EA, EB), np.where(bad, sA, sB)
    E = (1 - w) * EA + w * EB
    sig = np.maximum((1 - w) * sA + w * sB, S6.SIG_MIN)
    print(f"band {len(d):,}: no Edenhofer at D_S {noE.sum():,}; no deep map {bad.sum():,}", flush=True)
    return E, sig, w, M


def band_rows(dmap, d):
    """Rows in the blend band: D0 <= d < D1, except stars inside D_S without an Edenhofer value."""
    skip = (d >= D0) & (d < D_S) & (dmap != "Edenhofer23")
    return np.flatnonzero((d >= D0) & (d < D1) & ~skip), int(skip.sum())


def load_q(paths):
    """Query files, concatenated (rows of one step-6 table)."""
    zs = [np.load(p) for p in paths]
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files}


def g2b(sid, dmap, E_raw, s_raw, d, b_deg, q, rel, coeff):
    """(E, sigma, s, blend_w, dust_map_deep) for every row (sorted unique sid); q: the band query values."""
    E, sig, s = g2_prior(E_raw, s_raw, dmap, d, b_deg, rel, coeff)
    k = np.searchsorted(sid, q["source_id"])
    k = np.clip(k, 0, len(sid) - 1)
    assert np.array_equal(sid[k], q["source_id"]), "query file rows missing from the step-6 table"
    band, _ = band_rows(dmap, d)
    assert np.array_equal(np.sort(k), band), "query file rows != the blend band of the step-6 table"
    assert np.array_equal(q["d"], d[k]) and np.array_equal(q["near"], dmap[k] == "Edenhofer23"), \
        "query file made for other distances or maps"
    Eb, sb, w, M = blend(q, E_raw[k], s_raw[k], rel, coeff)
    for lo, hi in ((1000, 1125), (1125, 1250), (1250, 1325), (1325, 1400)):
        r = (q["d"] >= lo) & (q["d"] < hi) & (E_raw[k] > 0.3)
        if r.any():
            x = Eb[r] / E[k][r]
            print(f"  d {lo}-{hi} pc: n {r.sum():9,d}  E_blend / E_g2 median {np.median(x):.3f} "
                  f"[5-95%: {np.percentile(x, 5):.3f}, {np.percentile(x, 95):.3f}]  "
                  f"sigma/E {np.median(sb[r] / Eb[r]):.3f}", flush=True)
    E[k], sig[k] = Eb, sb
    bw = np.full(len(sid), np.nan, np.float32)
    bw[k] = w
    dm_deep = np.full(len(sid), "", "<U12")
    dm_deep[k] = M
    return E, sig, s, bw, dm_deep


# ---------------------------------------------------------------------------------------------- map queries
def coords(l, b, d):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    return SkyCoord(l=l * u.deg, b=b * u.deg, distance=d * u.pc, frame="galactic")


def eden_edge_table(path):
    """(log E (n_sample, 2, n_pix) float32, the two radii, nside): the integrated Edenhofer23 E per posterior sample at
    its last two radial centres (1237.6, 1244.6 pc), as dustmaps' integrated=True, load_samples=True query stores it
    (density x shell volume, plus the inner 68.8 pc layer, cumulated, logged). Built once by streaming the 19.5 GB
    samples file in pixel chunks (~1.6 GB each), then read from path."""
    path = Path(path)
    if path.exists():
        z = np.load(path)
        return z["logE"], z["radii"], int(z["nside"])
    import os
    from astropy.io import fits
    from dustmaps.std_paths import data_dir
    fn = os.path.join(data_dir(), "edenhofer_2023", "samples_healpix.fits")
    with fits.open(fn, memmap=True) as h:
        smp = h["SAMPLES"].data                         # (n_sample, n_r, n_pix)
        nside = int(h["SAMPLES"].header["NSIDE"])
        assert h["SAMPLES"].header["ORDERING"].lower().startswith("nest")
        radii = np.asarray(h["RADIAL PIXEL CENTERS"].data["radial pixel centers"], float)
        dvol = np.diff(np.asarray(h["RADIAL PIXEL BOUNDARIES"].data["radial pixel boundaries"], float))
        inner = np.asarray(h["INTEGRATED INNER 68.8 PC"].data, np.float64)     # (n_sample, n_pix)
        ns, nr, npix = smp.shape
        out = np.empty((ns, 2, npix), np.float64)
        step = 32768                                     # ~1.6 GB float64 per block
        for p0 in range(0, npix, step):
            blk = np.asarray(smp[:, :, p0:p0 + step], np.float64) * dvol[None, :, None]
            tot = blk.sum(axis=1) + inner[:, p0:p0 + step]                # through the last shell
            out[:, 1, p0:p0 + step] = tot
            out[:, 0, p0:p0 + step] = tot - blk[:, -1, :]                  # through the second-to-last shell
            print(f"  Edenhofer edge: pixels {min(p0 + step, npix):,}/{npix:,}", flush=True)
    logE = np.log(out).astype(np.float32)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, logE=logE, radii=radii[-2:], nside=nside)
    tmp.rename(path)
    return logE, radii[-2:], nside


def q_eden(l, b, d, edge):
    """Edenhofer23 integrated E (mean, std over the posterior samples) at d in [1237.6, 1244.6] pc: dustmaps'
    _interp_hpxr2lbd (bilinear on the sphere, linear in distance, both on log E) on the edge table."""
    from dustmaps.edenhofer2023 import _interp_hpxr2lbd
    logE, radii, nside = eden_edge_table(edge)
    assert np.all((d >= radii[0]) & (d <= radii[1])), "q_eden: only the last radial interval is tabulated"
    m, s = np.full(len(l), np.nan), np.full(len(l), np.nan)
    for c0 in range(0, len(l), 500_000):
        k = slice(c0, c0 + 500_000)
        v = np.exp(_interp_hpxr2lbd(logE, radii, nside, True, l[k], b[k], d[k]))     # (n_sample, n)
        m[k], s[k] = v.mean(axis=0), v.std(axis=0)
    return m, s


_BAYESTAR = []


def q_bayestar(l, b, d, C, stats=sample_stats):
    """Bayestar19 (E, sigma, ok = reliable_dist & converged & finite & >= 0); stats: samples -> (median, sigma)."""
    if not _BAYESTAR:
        from dustmaps.bayestar import BayestarQuery
        _BAYESTAR.append(BayestarQuery(max_samples=100, version="bayestar2019"))
    q = _BAYESTAR[0]
    m, s, ok = np.full(len(l), np.nan), np.full(len(l), np.nan), np.zeros(len(l), bool)
    for c0 in range(0, len(l), 1_000_000):
        k = slice(c0, c0 + 1_000_000)
        smp, fl = q(coords(l[k], b[k], d[k]), mode="samples", return_flags=True)
        med, sd = stats(smp)
        m[k], s[k] = C * med, C * sd
        ok[k] = fl["reliable_dist"] & fl["converged"]
        print(f"  Bayestar19 {min(c0 + 1_000_000, len(l)):,}/{len(l):,}", flush=True)
    return m, s, ok & np.isfinite(m) & np.isfinite(s) & (m >= 0) & (s >= 0)


def _dc_file():
    import os
    from dustmaps.std_paths import data_dir
    return os.path.join(data_dir(), "decaps", "decaps_mean_and_samples.h5")


def _dc_worker(args):
    """Samples of the needed distance bins for the pixels of one gzip chunk."""
    import h5py
    c, pix_local, bins = args
    out = np.empty((len(pix_local), 5, len(bins)), np.float32)
    with h5py.File(_dc_file(), "r") as f:
        ds = f["samples"]
        c0 = c * DC_CHUNK
        c1 = min(c0 + DC_CHUNK, ds.shape[0])
        for s in range(5):
            for ib, k in enumerate(bins):
                out[:, s, ib] = ds[c0:c1, s, k][pix_local]
    return c, out


def q_decaps(l, b, d, C, stats=sample_stats, nproc=6):
    """DECaPS (E, sigma, ok = in footprint, reliable, converged, not infilled, finite, >= 0). The samples are
    dustmaps.decaps.DECaPSQueryLite's (linear in distance modulus between bin edges, scaled below the first edge),
    but only the two distance bins around each star are read: dustmaps' reader decompresses every plane of a pixel
    window (34 GB for the whole footprint)."""
    import h5py
    from multiprocessing import Pool
    from dustmaps.decaps import lb2pix
    n = len(l)
    med, sd, ok = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    with h5py.File(_dc_file(), "r") as f:
        edges = np.asarray(f["pixel_info"].attrs["DM_bin_edges"], float)
        nside = int(f["pixel_info"].attrs["nside"])
        hpx = f["pixel_info/healpix_index"][:]
        ipix = lb2pix(nside, l, b, nest=True)
        idx = np.searchsorted(hpx, ipix)
        idx[idx >= len(hpx)] = 0
        foot = hpx[idx] == ipix
        del hpx
        q = np.flatnonzero(foot)
        if not len(q):
            return med, sd, ok
        up, inv = np.unique(idx[q], return_inverse=True)
        dmn = f["pixel_info/DM_reliable_min"][:][up][inv]
        dmx = f["pixel_info/DM_reliable_max"][:][up][inv]
        cvg = f["pixel_info/converged"][:][up][inv].astype(bool)
        inf = f["pixel_info/infilled"][:][up][inv].astype(bool)
    dm = 5.0 * (np.log10(d[q] / 1e3) + 2.0)
    nb = len(edges)
    ceil = np.searchsorted(edges, dm)
    k_hi, k_lo = np.clip(ceil, 0, nb - 1), np.clip(ceil - 1, 0, nb - 1)
    bins = np.unique(np.r_[k_hi, k_lo])
    chunk_of = up // DC_CHUNK
    jobs = [(int(c), up[chunk_of == c] - int(c) * DC_CHUNK, bins) for c in np.unique(chunk_of)]
    data = np.empty((len(up), 5, len(bins)), np.float32)
    with Pool(nproc) as pool:
        for i, (c, o) in enumerate(pool.imap_unordered(_dc_worker, jobs)):
            data[chunk_of == c] = o
            if (i + 1) % 32 == 0:
                print(f"  DECaPS pixel chunk {i + 1}/{len(jobs)}", flush=True)
    ih, il = np.searchsorted(bins, k_hi), np.searchsorted(bins, k_lo)
    v_hi, v_lo = data[inv, :, ih].astype(float), data[inv, :, il].astype(float)
    near, far = ceil == 0, ceil == nb
    a = np.where(near | far, 0.0, (edges[k_hi] - dm) / np.where(k_hi > k_lo, edges[k_hi] - edges[k_lo], 1.0))
    smp = (1.0 - a[:, None]) * v_hi + a[:, None] * v_lo
    smp[near] = (10.0 ** (0.2 * (dm[near] - edges[0])))[:, None] * v_hi[near]
    med[q], sd[q] = stats(smp)
    ok[q] = (dm >= dmn) & (dm <= dmx) & np.isfinite(dmn) & np.isfinite(dmx) & cvg & ~inf
    m, s = C * med, C * sd
    return m, s, ok & np.isfinite(m) & np.isfinite(s) & (m >= 0) & (s >= 0)


def q_sfd(l, b, C):
    from dustmaps.sfd import SFDQuery
    return C * np.asarray(SFDQuery()(coords(l, b, np.full(len(l), 1e3))), float)


def lb_of(query, sid):
    x = read_cols(query, ["source_id", "l", "b"])
    o = np.argsort(x["source_id"])
    k = np.clip(np.searchsorted(x["source_id"][o], sid), 0, len(o) - 1)
    assert np.array_equal(x["source_id"][o][k], sid), f"{query}: band rows missing"
    return x["l"][o][k].astype(float), x["b"][o][k].astype(float)


def query_band(sid, dmap, d, l, b, C, edge, stats=sample_stats):
    """The query file's arrays for the band stars (sid etc.: band rows; C: xpob.io.map_to_E factors)."""
    near = dmap == "Edenhofer23"                       # step 6's Edenhofer value at d (d <= 1244.6 pc)
    ds = np.full(len(d), D_S)
    out = {"source_id": sid, "d": d, "l": l, "b": b, "dust_map6": dmap, "near": near}
    e, s = np.full(len(d), np.nan), np.full(len(d), np.nan)
    if (~near).any():
        e[~near], s[~near] = q_eden(l[~near], b[~near], ds[~near], edge)
    out["eden_s"], out["eden_s_sig"] = e, s
    print(f"Edenhofer23 at D_S: {np.isfinite(e[~near]).sum():,}/{(~near).sum():,}", flush=True)
    for key, fn, m in (("bay", q_bayestar, "Bayestar19"), ("dec", q_decaps, "DECaPS")):
        r_s = fn(l, b, ds, C[m], stats)
        r_d = [np.full(len(d), np.nan), np.full(len(d), np.nan), np.zeros(len(d), bool)]
        if near.any():
            for i, v in enumerate(fn(l[near], b[near], d[near], C[m], stats)):
                r_d[i][near] = v
        out.update({f"{key}_s": r_s[0], f"{key}_s_sig": r_s[1], f"{key}_s_ok": r_s[2],
                    f"{key}_d": r_d[0], f"{key}_d_sig": r_d[1], f"{key}_d_ok": r_d[2]})
        print(f"{m}: ok at D_S {r_s[2].sum():,}; ok at d (inside D_S) {r_d[2][near].sum():,}", flush=True)
    out["sfd"] = q_sfd(l, b, C["SFD"])
    return out


# ---------------------------------------------------------------------------------------------- c(E) fit
def binned(x, y, by):
    """(knots = median of `by`, median of y / x, counts) in the bins FIT_EB with >= FIT_NMIN points."""
    kn, val, num = [], [], []
    for lo, hi in zip(FIT_EB[:-1], FIT_EB[1:]):
        s = (by >= lo) & (by < hi)
        if s.sum() >= FIT_NMIN:
            kn.append(np.median(by[s]))
            val.append(np.median(y[s] / x[s]))
            num.append(int(s.sum()))
    return np.array(kn), np.array(val), num


def c_of(E, kn, val):
    return np.interp(np.log10(np.clip(E, 1e-4, None)), np.log10(kn), val)


def ratio_table(x, y, label):
    out = []
    for name, by in (("by E_map", x), ("by E_Eden", y), ("by gmean", np.sqrt(x * y))):
        row = []
        for lo, hi in zip(FIT_EB[:-1], FIT_EB[1:]):
            s = (by >= lo) & (by < hi)
            row.append(f"{np.median(y[s] / x[s]):5.2f}" if s.sum() >= FIT_NMIN else "  -  ")
        out.append(f"  {label:18s} {name:10s} " + " ".join(row))
    return "\n".join(out)


def fit_c(q, E6, g1):
    """{map: (cE_knots, cE)} from the band stars inside D_S (q) and their step-6 Edenhofer E (E6)."""
    near = q["near"]
    M = chain(q)
    pix = q["source_id"] >> 35 >> 10                  # HEALPix level 7 from the level-12 index in source_id
    res = {}
    print("E_Eden / E_map, per-pixel medians (>= 15 stars), 1.0-1.244 kpc; bins", FIT_EB)
    for m, key in (("Bayestar19", "bay"), ("DECaPS", "dec")):
        s = near & (M == m) & q[f"{key}_d_ok"] & np.isfinite(E6) & (E6 > 0)
        raw = q[f"{key}_d"][s]
        x1 = raw * g2_scale(m, raw, q["d"][s], q["b"][s], g1)
        y1, p1 = E6[s], pix[s]
        o = np.argsort(p1, kind="stable")
        x1, y1 = x1[o], y1[o]
        _, st, ct = np.unique(p1[o], return_index=True, return_counts=True)
        gd = ct >= FIT_PIX_MIN
        X = np.array([np.median(x1[a:a + c]) for a, c in zip(st[gd], ct[gd])])
        Y = np.array([np.median(y1[a:a + c]) for a, c in zip(st[gd], ct[gd])])
        v = (X > 0) & (Y > 0)
        X, Y = X[v], Y[v]
        print(f"\n## {m}: {s.sum():,} stars, {len(X):,} pixels")
        print(ratio_table(X, Y, "g1"))
        kn, val, num = binned(X, Y, np.sqrt(X * Y))
        lo = kn >= EMIN_KNOT                          # below: ratios of two tiny columns (noise); c flat there
        kn, val, num = kn[lo], val[lo], [v_ for v_, k_ in zip(num, lo) if k_]
        val = np.clip(val, *FIT_CLIP)
        c = c_of(X, kn, val)
        k2, v2, _ = binned(c * X, Y, np.sqrt(c * X * Y))     # pass 2: the residual multiplies c
        k2_ok = k2 >= EMIN_KNOT
        k2, v2 = k2[k2_ok], v2[k2_ok]
        val = np.clip(val * np.interp(np.log10(kn), np.log10(k2), v2), *FIT_CLIP)
        c = c_of(X, kn, val)
        print(ratio_table(c * X, Y, "g2 (g1 x cE)"))
        print("  knots E   " + " ".join(f"{v_:6.3f}" for v_ in kn))
        print("  cE        " + " ".join(f"{v_:6.3f}" for v_ in val))
        print("  n pix     " + " ".join(f"{v_:6d}" for v_ in num))
        res[m] = ([round(float(v_), 4) for v_ in kn], [round(float(v_), 4) for v_ in val])
    return res


# ---------------------------------------------------------------------------------------------- stages
def read_step6(path):
    x = read_cols(path, ["source_id", "dust_map", "distance_used_pc", "used_inverse_parallax", "E_param",
                         "E_param_error"])
    sid = x["source_id"].astype(np.int64)
    assert np.all(np.diff(sid) > 0), f"{path}: not sorted by unique source_id"
    return x, sid, np.char.strip(x["dust_map"].astype("U20")), x["distance_used_pc"].astype(float)


def refuse(out, overwrite):
    if Path(out).exists() and not overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")


def stage_query(a, rel):
    out = Path(a.out) if a.out else a.q_default
    refuse(out, a.overwrite)
    src = a.step6
    _, sid, dmap, d = read_step6(src)
    band, n_skip = band_rows(dmap, d)
    near = dmap[band] == "Edenhofer23"
    print(f"{src.name}: band {len(band):,} (inside D_S {near.sum():,}, beyond {(~near).sum():,}); "
          f"inside D_S without Edenhofer, not blended: {n_skip:,}", flush=True)
    l, b = lb_of(a.query_table, sid[band])
    C = xio.map_to_E(a.release)[0]
    res = query_band(sid[band], dmap[band], d[band], l, b, C, a.eden_edge)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez(tmp, **res)
    tmp.rename(out)
    print(f"wrote {out}: {len(band):,} band rows", flush=True)


def stage_fitc(a, rel):
    out = Path(a.out) if a.out else G2
    refuse(out, a.overwrite)
    q = load_q(a.q or [a.q_default])
    x, sid, _, _ = read_step6(a.step6)
    k = np.searchsorted(sid, q["source_id"])
    assert np.array_equal(sid[np.clip(k, 0, len(sid) - 1)], q["source_id"]), "query rows missing from step 6"
    E6 = x["E_param"][k].astype(float)
    del x
    g1 = json.loads(Path(a.g1).read_text())
    assert not any("cE" in c for c in g1["maps"].values()), f"{a.g1}: not a g1 file"
    new = json.loads(json.dumps(g1))
    new.update({"name": "g2", "cE_fade_d_kpc": [1.25, 2.0],
                "source": g1["source"] + "; cE: step 6d fitc, per-pixel medians of the 1.0-1.244 kpc stars of the "
                                         f"{a.release} table, both maps at the star's distance"})
    for m, (kn, cE) in fit_c(q, E6, g1).items():
        new["maps"][m]["cE_knots"], new["maps"][m]["cE"] = kn, cE
    out.write_text(json.dumps(new, indent=1))
    print(f"\nwrote {out}", flush=True)


def stage_build(a, rel):
    from astropy.table import Table
    out = Path(a.out) if a.out else xio.product("extinction_params", a.release)
    refuse(out, a.overwrite)
    if not (a.coeff or rel["ext_prior_glue"]):
        raise SystemExit(f"release {a.release} has no ext_prior_glue; pass --coeff")
    coeff_path = Path(a.coeff) if a.coeff else xio.ROOT / rel["ext_prior_glue"]
    coeff = load_coeff(rel, coeff_path)
    src = a.step6
    x, sid, dmap, d = read_step6(src)
    n_in = len(sid)
    E_raw, s_raw = x["E_param"].astype(float), x["E_param_error"].astype(float)
    print(f"{src.name}: {n_in:,} rows; " + ", ".join(f"{m} {np.sum(dmap == m):,}" for m in np.unique(dmap)),
          flush=True)
    b_deg = S6.latitudes(a.query_table, sid)
    q = load_q(a.q or [a.q_default])
    E, sig, s, bw, dm_deep = g2b(sid, dmap, E_raw, s_raw, d, b_deg, q, rel, coeff)
    ok_in = np.isfinite(E_raw) & np.isfinite(s_raw)
    assert np.all(np.isfinite(E[ok_in]) & np.isfinite(sig[ok_in]) & (sig[ok_in] > 0)), "non-finite prior"

    t = Table({"source_id": sid, "E_param": E, "E_param_error": sig, "dust_map": x["dust_map"],
               "distance_used_pc": d, "used_inverse_parallax": x["used_inverse_parallax"],
               "E_param_step6": x["E_param"], "E_param_error_step6": x["E_param_error"],
               "prior_scale": s.astype(np.float32), "blend_w": bw, "dust_map_deep": dm_deep})
    assert len(t) == n_in, "N_out != N_in"
    t.meta.update({"STEP": "06d blended prior g2b",
                   "PSCALE": rel["ext_prior_scale"], "PFRAC": rel["ext_prior_frac"], "PFLOOR": "in E_param_error",
                   "PGLUE": f"{coeff_path.name}: g2 = g1 x c_m(E), fade {coeff['cE_fade_d_kpc']} kpc",
                   "PBLEND": f"D0={D0} D_S={D_S} D1={D1} pc; E=(1-w)E_A+wE_B, sigma linear in w",
                   "SRCFILE": src.name, "NROWS": n_in})
    tmp = out.with_suffix(".part.h5")
    t.write(tmp, serialize_meta=True, compression="lzf", overwrite=True)
    tmp.rename(out)
    print(f"wrote {out}: {n_in:,} rows", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("query", "fitc", "build"))
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--q", nargs="+", default=None, help="fitc, build: query file(s) (default: the release's)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--coeff", default=None, help="build: g2 coefficients (default: the release's ext_prior_glue)")
    ap.add_argument("--g1", default=str(G1), help="fitc: the g1 coefficients that c_m(E) multiplies")
    ap.add_argument("--eden-edge", default=str(EDGE), help="query: Edenhofer23 edge table (built if missing)")
    ap.add_argument("--step6", default=None, help="step-6 table (default: the release's extinction_step6)")
    ap.add_argument("--query-table", default=None, help="query, build: table with l, b (default: the release's query)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    a.step6 = Path(a.step6) if a.step6 else xio.product("extinction_step6", a.release)
    a.query_table = Path(a.query_table) if a.query_table else xio.product("query", a.release)
    if a.step6 is None or (a.stage != "fitc" and a.query_table is None):
        raise SystemExit(f"release {a.release} has no extinction_step6 / query product; pass --step6 / --query-table")
    ep = xio.product("extinction_params", a.release)
    a.q_default = ep.with_name(ep.stem + "_blendq.npz")
    {"query": stage_query, "fitc": stage_fitc, "build": stage_build}[a.stage](a, rel)


if __name__ == "__main__":
    main()
