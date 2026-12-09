"""
Step 6c: the extinction prior, a per-map rule on the step-6 map E for EVERY step-1 star.
The candidate cuts (7b) and the fit use the same E.

    E_prior   = s_m(d, E_raw) * E_raw
    sigma_E^2 = (s_m sigma_raw)^2 + (f_m E_prior)^2      (the fractional floor is in the table)

E_raw, sigma_raw, d: step 6 (E_param, E_param_error, distance_used_pc; for Bayestar19 and DECaPS
sigma_raw is the std of the map's released samples). Rules (release keys ext_prior_scale /
ext_prior_frac, "Map:rule,..."):
    number     constant factor
    pw         DECaPS: piecewise linear in log d, 0.85 / 0.90 / 1.00 at 1.25 / 2.8 / 4.5 kpc, flat
               outside (Hunt & Reffert 2023 clusters and 2MASS)
    X@g        times the high-E shrinkage: 1 at E_raw <= 1.2, linear to g at E_raw >= 2.5
               (E[E_true | E_raw] from Hunt & Reffert 2023 clusters binned on E_raw)
    satd       SFD: E_prior = E_c (1 - exp(-E_SFD / E_c)) (SFD is a total column), with E_c(d)
               piecewise linear in log d through the release key ext_prior_sfd_ec
               ((d_kpc, ...), (E_c, ...)), flat outside
    glue       the glued prior (Bayestar19, DECaPS; release key ext_prior_glue, a coefficient file):
               E_prior = s(d) [1 + beta (min(|b|, b_max) - b_piv)] E_raw / [1 + (E_raw / E_c)^n]^(1/n),
               s(d) piecewise linear in log d through knots_d_kpc, flat outside; E_c, n, beta per map
               (n = 0: E_c (1 - exp(-E_raw / E_c))). Calibrated on overlapping map sightlines, with
               Edenhofer23 as the reference, against cluster and spectroscopic extinctions. b: Galactic
               latitude from the step-1 query table.
    f "lo/hi"  fractional floor lo at E_prior <= 0.65 rising linearly to hi at E_prior >= 2
Maps not listed (ZeroNearby) keep step 6's E and error.

    python pipeline/06c_extinction_prior.py --release r31 [--out ...]

Input: product("extinction_step6"). Output (default
product("extinction_params")): source_id, E_param, E_param_error, dust_map, distance_used_pc,
used_inverse_parallax, E_param_step6, E_param_error_step6, prior_scale (s_m).
Asserts N_in = N_out, sorted ids and finite E / sigma wherever step 6 is finite.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402

MAPS = ("Edenhofer23", "Bayestar19", "DECaPS", "SFD")
PW_D_KPC = (1.25, 2.8, 4.5)
PW_S = (0.85, 0.90, 1.00)
SHRINK_E = (1.2, 2.5)
FRAC_E = (0.65, 2.0)
SIG_MIN = 1e-3


def decaps_pw(d_pc):
    x = np.log10(np.clip(d_pc, 1.0, None) / 1e3)
    return np.interp(x, np.log10(PW_D_KPC), PW_S)


def shrink(E_raw, g_hi):
    return 1.0 + (g_hi - 1.0) * np.clip((E_raw - SHRINK_E[0]) / (SHRINK_E[1] - SHRINK_E[0]), 0, 1)


def sat_ec(d_pc, knots):
    """Distance-dependent saturation E_c(d): piecewise linear in log d through knots ((d_kpc, ...), (E_c, ...)),
    flat outside."""
    dk, ec = map(np.asarray, knots)
    x = np.log10(np.clip(d_pc, 1.0, None) / 1e3)
    return np.interp(x, np.log10(dk), ec)


def knots_log_d(d_pc, d_kpc, vals):
    """Piecewise linear in log d through (d_kpc, vals), flat outside."""
    x = np.log10(np.clip(np.asarray(d_pc, float), 1.0, None) / 1e3)
    return np.interp(x, np.log10(d_kpc), vals)


def glue_scale(m, E_raw, d_pc, b_deg, coeff):
    """'glue' rule: s = E_prior / E_raw for one map's stars (at E_raw ~ 0: the slope at E_raw = 1e-3)."""
    c, kd = coeff["maps"][m], coeff["knots_d_kpc"]

    def e_glue(E_in):
        E = np.clip(np.asarray(E_in, float), 0, None)
        Ec = knots_log_d(d_pc, kd, (c["Ec"],) * 3)
        y = Ec * -np.expm1(-E / Ec) if c["n"] == 0 else E / (1.0 + (E / Ec) ** c["n"]) ** (1.0 / c["n"])
        out = knots_log_d(d_pc, kd, c["s"]) * y
        if c.get("beta", 0.0) != 0:
            out = out * (1.0 + c["beta"] * (np.minimum(np.abs(b_deg), coeff["b_max"]) - coeff["b_piv"]))
        return out

    E_raw = np.asarray(E_raw, float)
    s0 = e_glue(np.full(np.shape(E_raw), 1e-3)) / 1e-3
    return np.where(E_raw > 1e-6, e_glue(E_raw) / np.where(E_raw > 1e-6, E_raw, 1.0), s0)


def scale_of(rule, E_raw, d_pc, sat_knots):
    """s_m for one map's stars (see the module docstring; 'glue' is applied in prior())."""
    if rule == "satd":
        Ec = sat_ec(d_pc, sat_knots)
        Ep = np.maximum(E_raw, 1e-9)
        return np.where(E_raw > 0, Ec * -np.expm1(-Ep / Ec) / Ep, 1.0)
    base, _, g = rule.partition("@")
    s = decaps_pw(d_pc) if base == "pw" else np.full(np.shape(E_raw), float(base))
    return s * shrink(E_raw, float(g)) if g else s


def frac_of(rule, E):
    if "/" in rule:
        lo, hi = map(float, rule.split("/"))
        return lo + np.clip((E - FRAC_E[0]) / (FRAC_E[1] - FRAC_E[0]), 0, 1) * (hi - lo)
    return np.full(np.shape(E), float(rule))


def parse(spec):
    return {k.strip(): v.strip() for k, v in (x.split(":") for x in spec.split(",") if x.strip())}


def prior(E_raw, s_raw, dmap, d_pc, scale_spec, frac_spec, sat_knots, b_deg=None, glue=None):
    """(E_prior, sigma_E, s) for arrays of stars; maps not in the specs keep (E_raw, s_raw). sat_knots: E_c(d) knots
    for the 'satd' rule (release key ext_prior_sfd_ec); b_deg, glue: latitudes and coefficients of the 'glue' rule."""
    sc, fr = parse(scale_spec), parse(frac_spec)
    s = np.ones_like(E_raw)
    f = np.zeros_like(E_raw)
    for m, rule in sc.items():
        k = dmap == m
        s[k] = (glue_scale(m, E_raw[k], d_pc[k], b_deg[k], glue) if rule == "glue"
                else scale_of(rule, E_raw[k], d_pc[k], sat_knots))
    E = s * E_raw
    for m, rule in fr.items():
        k = dmap == m
        f[k] = frac_of(rule, E[k])
    sig = np.maximum(np.hypot(s * s_raw, f * E), SIG_MIN)
    other = ~np.isin(dmap, list(sc))
    sig[other] = s_raw[other]
    return E, sig, s


def load_glue(rel, scale, frac):
    """The release's glue coefficients; the maps with the 'glue' rule must have them, with the same fractional floor
    as the release's ext_prior_frac."""
    import json
    coeff = json.loads((xio.ROOT / rel["ext_prior_glue"]).read_text())
    for m in (m for m, r in scale.items() if r == "glue"):
        assert m in coeff["maps"], f"{rel['ext_prior_glue']}: no coefficients for {m}"
        assert float(frac[m]) == coeff["maps"][m]["frac"], f"{m}: ext_prior_frac {frac[m]} != coefficient file"
    return coeff


def latitudes(query, sid):
    """Galactic latitude b [deg] of every id in sid, from the step-1 query table."""
    import h5py
    with h5py.File(query, "r") as f:
        x = f["__astropy_table__"].fields(["source_id", "b"])[:]
    q = x["source_id"].astype(np.int64)
    o = None if np.all(np.diff(q) > 0) else np.argsort(q)
    qs = q if o is None else q[o]
    k = np.clip(np.searchsorted(qs, sid), 0, len(qs) - 1)
    assert np.array_equal(qs[k], sid), f"{query}: step-6 rows missing from the query table"
    b = x["b"].astype(float)
    return b[k] if o is None else b[o][k]


def main():
    import h5py
    from astropy.table import Table

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    out = Path(a.out) if a.out else xio.product("extinction_params", a.release)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    src = xio.product("extinction_step6", a.release)
    cols = ["source_id", "dust_map", "distance_used_pc", "used_inverse_parallax", "E_param", "E_param_error"]
    with h5py.File(src, "r") as f:
        x = f["__astropy_table__"].fields(cols)[:]
    n_in = len(x)
    sid = x["source_id"].astype(np.int64)
    assert np.all(np.diff(sid) > 0), "input not sorted by unique source_id"
    dmap = np.char.strip(x["dust_map"].astype("U20"))
    E_raw = x["E_param"].astype(float)
    s_raw = x["E_param_error"].astype(float)
    d = x["distance_used_pc"].astype(float)
    print(f"{src.name}: {n_in:,} rows; " + ", ".join(f"{m} {np.sum(dmap == m):,}" for m in np.unique(dmap)),
          flush=True)

    from astropy.table import meta as table_meta
    with h5py.File(src, "r") as f:
        hdr = table_meta.get_header_from_yaml(
            v.decode() if isinstance(v, bytes) else v for v in f["__astropy_table__.__table_column_meta__"][()])
    mapsig = str(hdr.get("meta", {}).get("MAPSIG", ""))
    if "std (ddof=1)" not in mapsig:
        raise SystemExit(f"{src}: no MAPSIG header with the sample std of Bayestar19/DECaPS; rerun step 6")

    b_deg, glue = None, None
    if "glue" in parse(rel["ext_prior_scale"]).values():
        glue = load_glue(rel, parse(rel["ext_prior_scale"]), parse(rel["ext_prior_frac"]))
        b_deg = latitudes(xio.product("query", a.release), sid)
    E, sig, s = prior(E_raw, s_raw, dmap, d, rel["ext_prior_scale"], rel["ext_prior_frac"],
                      rel["ext_prior_sfd_ec"], b_deg, glue)
    ok_in = np.isfinite(E_raw) & np.isfinite(s_raw)
    assert np.all(np.isfinite(E[ok_in]) & np.isfinite(sig[ok_in]) & (sig[ok_in] > 0)), "non-finite prior"

    for m in MAPS:
        q = (dmap == m) & (E_raw > 0.3)
        if q.any():
            print(f"  {m:12s} n(E_raw > 0.3) {q.sum():11,}: median s {np.median(s[q]):.3f}, "
                  f"sigma/E {np.median(sig[q] / E[q]):.3f}", flush=True)

    t = Table({"source_id": sid, "E_param": E, "E_param_error": sig, "dust_map": x["dust_map"],
               "distance_used_pc": d, "used_inverse_parallax": x["used_inverse_parallax"],
               "E_param_step6": x["E_param"], "E_param_error_step6": x["E_param_error"],
               "prior_scale": s.astype(np.float32)})
    assert len(t) == n_in, "N_out != N_in"
    t.meta.update({"STEP": "06c per-map prior",
                   "PSCALE": rel["ext_prior_scale"], "PFRAC": rel["ext_prior_frac"],
                   "PFLOOR": "in E_param_error",
                   "PSIGRAW": "step 6 (Bayestar19/DECaPS: std of the released samples)",
                   "PDECAPS": f"pw: {PW_S} at {PW_D_KPC} kpc (log d)", "PSHRINK": f"1 at E_raw<={SHRINK_E[0]}, g at >={SHRINK_E[1]}",
                   "SRCFILE": src.name, "NROWS": n_in})
    if glue is not None:
        t.meta["PGLUE"] = f"{Path(rel['ext_prior_glue']).name}: " + str(
            {m: {k: c[k] for k in ("s", "Ec", "n", "beta", "frac")} for m, c in glue["maps"].items()})
    tmp = out.with_suffix(".part.h5")
    t.write(tmp, serialize_meta=True, compression="lzf", overwrite=True)
    with h5py.File(tmp, "r") as f:
        assert f["__astropy_table__"].shape[0] == n_in, "written rows != N_in"
    tmp.rename(out)
    print(f"wrote {out}: {n_in:,} rows", flush=True)


if __name__ == "__main__":
    main()
