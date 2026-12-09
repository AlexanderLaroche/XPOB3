"""
Step 7j (r3.4): the "P1" extra fits -- stars the step-7b/7c preselection dropped because their prior extinction is
too low, and that already have an XP spectrum -- and the metadata rows they lack.

Why (Paper I Sec. 2.5): of the R26 hot stars that could enter the
catalogue, 4% are never fitted, 14% above 20 kK. All of them fail the preselection colour cut because the map
extinction is too low (median needed / prior = 1.6); none fails on M_G,0. The rule "the map may be 2 sigma low"
recovers most of them for few extra fits.

Stages:

  select  stars of the release's query with
              colour at E + 2 sigma_E < 0.5:   (BP-RP) - k_c (E + 2 sigma_E) < 0.5,  k_c = (A_BP - A_RP) / E
                                               (1.41 where E <= 1e-4)
              M_G,0(r_hi) < 0                  G - 5 log10(r_hi / 10 pc) - A_G at the prior E, far (84%) distance
              parallax S/N > 2                 parallax / xpob.astrometry.selection_error (as step 7b)
              outside the Magellanic Clouds    xpob.sky.magellanic
              not in the release's fit sample, and with a spectrum in the release's xp_processed (or --spectra)
          on the release's tables (query, distances, A_X, extinction_params; r3.4: r3.3's, prior g2b). The quantities
          are computed in float32 as the research build (xp-ob analysis/catalog/completeness_fix/presel_build.py +
          p1_list.py), so the list is reproduced bit for bit. Output: product("extra_fits") (sorted source_ids).
  meta    the metadata of the release = the base metadata (xp_metadata_base) plus an add-on of the rows of
          extra-fit stars that it lacks, taken from xp_metadata_addon_source (r3.4: 122,280 stars whose spectra are
          left over in xp_processed_r3b from the r2 selections; their rows exist only in xp_metadata_r2_a540). The
          add-on has the base's dtype (columns the source lacks: fidelity_v2.mask = isnan(fidelity_v2), member_only =
          False), sorted by source_id, in <xp_metadata stem>.addon.h5; product("xp_metadata") is an HDF5 virtual
          table: base rows then add-on rows, with the base's column metadata (xp-ob analysis/runs/r34/build_meta_r34.py).
          Rows are not globally sorted (xpob.io.subset_rows sorts).

    python pipeline/07j_extra_fits.py select --release r34 [--check | --from-rule [--spectra IDS.npy]] [--out IDS.npy] [--overwrite]
    python pipeline/07j_extra_fits.py meta   --release r34 [--ids IDS.npy] [--out META.h5] [--overwrite]

The spectrum condition makes the list depend on which spectra exist: r3.4's are those of xp_processed_r3b (which
holds 2.1M spectra of earlier selections beyond step 7d's targets) and the re-query. A rerun from the Gaia query
whose step 7d / 2b extract only the 7d targets has spectra for 227 of the 403,043 r3.4 extra fits. So the r3.4 list
is a FROZEN input: calibration/p1/ids_p1_extra_r34.npy (= xp-ob analysis/runs/r34/ids_p1_extra.npy),
registry key extra_fits_frozen. For such a release `select` copies the frozen list to product("extra_fits");
`--check` also evaluates the rule on the release's tables and reports how many frozen ids pass it and have a
spectrum; `--from-rule` derives the list from the rule instead (the original build, and releases without a frozen
list). See docs/rerun.md, stage A4.
Copy: seconds. Rule (--check, --from-rule): reads ~25 GB (110M rows of four tables); ~12 GB RAM. CPU, ~10 min.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402

COLOUR_MAX = 0.5        # colour at E + K_SIGMA sigma_E
K_SIGMA = 2.0
MG_MAX = 0.0            # M_G,0 at r_hi and the prior E
SNR_MIN = 2.0
KC_FLAT = 1.41          # E(BP-RP) / E where E <= 1e-4
T = "__astropy_table__"


def read(path, cols):
    import h5py
    with h5py.File(path, "r") as f:
        return f[T].fields(cols)[:]


def stage_select(a, rel):
    out = Path(a.out) if a.out else xio.product("extra_fits", a.release)
    if out is None:
        raise SystemExit(f"release {a.release} has no extra_fits: pass --out")
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    frozen = xio.product("extra_fits_frozen", a.release)
    if frozen is None or a.from_rule:
        ids, nrule, what = rule_ids(a, rel)
        print(f"rule (colour at E + {K_SIGMA:g} sigma_E < {COLOUR_MAX}, M_G,0(r_hi) < {MG_MAX}, S/N > {SNR_MIN}, "
              f"not MC, not in the fit sample): {nrule:,}; with a spectrum in {what}: {len(ids):,}")
    else:
        ids = np.load(frozen).astype(np.int64)
        assert np.all(np.diff(ids) > 0), f"{frozen} is not sorted and unique"
        print(f"frozen list {frozen.relative_to(xio.ROOT)}: {len(ids):,} ids", flush=True)
        if a.check:
            rids, nrule, what = rule_ids(a, rel)
            print(f"check: rule {nrule:,}, rule + spectrum in {what}: {len(rids):,}; frozen ids in that list: "
                  f"{np.isin(ids, rids).sum():,} of {len(ids):,}; identical: {np.array_equal(ids, rids)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, ids)
    print(f"-> {out}")


def rule_ids(a, rel):
    """The P1 rule on the release's tables: (sorted ids passing it with a spectrum, n passing it, spectra source)."""
    import h5py
    from xpob.astrometry import selection_error
    from xpob.sky import magellanic
    pc, pe = rel["plx_col"], rel["plx_err_col"]
    q = read(xio.product("query", a.release),
             ["source_id", "l", "b", pc, pe, "ruwe", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"])
    sid = q["source_id"].astype(np.int64)
    print(f"query: {len(sid):,} rows", flush=True)
    G = q["phot_g_mean_mag"].astype(np.float32)
    c = (q["phot_bp_mean_mag"] - q["phot_rp_mean_mag"]).astype(np.float32)
    snr = (q[pc] / selection_error(q[pe], q["phot_g_mean_mag"], q["ruwe"])).astype(np.float32)
    mc = magellanic(q["l"].astype(np.float32).astype(float), q["b"].astype(np.float32).astype(float))
    del q
    d = read(xio.product("distances", a.release), ["source_id", "r_hi"])
    assert np.array_equal(d["source_id"], sid), "distances not row-aligned with the query"
    rhi = d["r_hi"].astype(np.float32)
    del d
    x = read(xio.product("A_X", a.release), ["source_id", "A_G", "A_BP", "A_RP"])
    assert np.array_equal(x["source_id"], sid), "A_X not row-aligned with the query"
    AG, ebr = x["A_G"].astype(np.float32), (x["A_BP"] - x["A_RP"]).astype(np.float32)
    del x
    e = read(xio.product("extinction_params", a.release), ["source_id", "E_param", "E_param_error"])
    assert np.array_equal(e["source_id"], sid), "extinction_params not row-aligned with the query"
    E, sE = e["E_param"].astype(np.float32), e["E_param_error"].astype(np.float32)
    del e
    with np.errstate(all="ignore"):
        kc = np.where(E > 1e-4, ebr / E, KC_FLAT).astype(np.float32)
        ce2 = c - kc * (E + K_SIGMA * sE)
        mgb = G - 5 * np.log10(rhi / 10) - AG
    infs = np.isin(sid, np.load(xio.product("fit_sample", a.release)))
    rule = (snr > SNR_MIN) & ~mc & ~infs & (ce2 < COLOUR_MAX) & (mgb < MG_MAX)
    if a.spectra:
        xs = np.load(a.spectra).astype(np.int64)
        what = Path(a.spectra).name
    else:
        with h5py.File(xio.product("xp_processed", a.release), "r") as f:
            xs = f["source_id"][:].astype(np.int64)
        what = xio.product("xp_processed", a.release).name
    m = rule & np.isin(sid, xs)
    ids = np.sort(sid[m])
    assert len(np.unique(ids)) == len(ids)
    return ids, int(rule.sum()), what


def stage_meta(a, rel):
    import h5py
    ids_p = Path(a.ids) if a.ids else xio.product("extra_fits", a.release)
    out = Path(a.out) if a.out else xio.product("xp_metadata", a.release)
    base_p, src_p = xio.product("xp_metadata_base", a.release), xio.product("xp_metadata_addon_source", a.release)
    if base_p is None or src_p is None:
        raise SystemExit(f"release {a.release} has no xp_metadata_base / xp_metadata_addon_source")
    add = out.with_name(out.stem + ".addon.h5")
    for p in (out, add):
        if p.exists() and not a.overwrite:
            raise SystemExit(f"{p} exists; pass --overwrite to replace it")
    base = base_p.resolve()                              # the virtual table points at the real file
    ids = np.unique(np.load(ids_p).astype(np.int64))
    with h5py.File(base, "r") as f:
        dt, nb = f[T].dtype, f[T].shape[0]
        have = np.zeros(len(ids), bool)
        for s0 in range(0, nb, 8_000_000):
            s = f[T].fields(["source_id"])[s0:s0 + 8_000_000]["source_id"].astype(np.int64)
            have |= np.isin(ids, s)
    miss = ids[~have]
    print(f"{len(ids):,} extra-fit ids, {have.sum():,} in {base.name}, {len(miss):,} missing", flush=True)
    if not len(miss):
        raise SystemExit("nothing missing: the release can use the base metadata as it is")
    rows = np.zeros(len(miss), dt)
    found = np.zeros(len(miss), bool)
    with h5py.File(src_p, "r") as f:
        d = f[T]
        common = [c for c in dt.names if c in d.dtype.names]
        extra = set(dt.names) - set(common)
        assert extra <= {"fidelity_v2.mask", "member_only"}, extra
        for s0 in range(0, d.shape[0], 4_000_000):
            blk = d[s0:s0 + 4_000_000]
            s = blk["source_id"].astype(np.int64)
            k = np.clip(np.searchsorted(miss, s), 0, len(miss) - 1)
            ok = miss[k] == s
            for c in common:
                rows[c][k[ok]] = blk[c][ok]
            found[k[ok]] = True
    assert found.all(), f"{(~found).sum():,} ids in neither {base.name} nor {src_p.name}"
    if "fidelity_v2.mask" in extra:
        rows["fidelity_v2.mask"] = ~np.isfinite(rows["fidelity_v2"])
    if "member_only" in extra:
        rows["member_only"] = False
    assert np.array_equal(rows["source_id"].astype(np.int64), miss)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = add.with_suffix(".part")
    with h5py.File(tmp, "w") as g, h5py.File(base, "r") as f:
        g.create_dataset(T, data=rows)
        f.copy(f[T + ".__table_column_meta__"], g, T + ".__table_column_meta__")
        for k, v in f[T].attrs.items():
            g[T].attrs[k] = v
    tmp.rename(add)
    lay = h5py.VirtualLayout(shape=(nb + len(miss),), dtype=dt)
    lay[:nb] = h5py.VirtualSource(str(base), T, shape=(nb,))
    lay[nb:] = h5py.VirtualSource(str(add.resolve()), T, shape=(len(miss),))
    tmp = out.with_suffix(".part")
    with h5py.File(tmp, "w") as g, h5py.File(base, "r") as f:
        g.create_virtual_dataset(T, lay)
        f.copy(f[T + ".__table_column_meta__"], g, T + ".__table_column_meta__")
        for k, v in f[T].attrs.items():
            g[T].attrs[k] = v
        g.attrs["R34SRC"] = f"virtual: {base.name} ({nb:,}) + {add.name} ({len(miss):,} rows of {src_p.name})"
    tmp.rename(out)
    with h5py.File(out, "r") as g, h5py.File(base, "r") as f:
        d = g[T]
        assert d.shape[0] == nb + len(miss)
        assert d[nb]["source_id"] == miss[0] and d[-1]["source_id"] == miss[-1] and d[0].tobytes() == f[T][0].tobytes()
    print(f"wrote {add} ({len(miss):,} rows) and {out} (virtual, {nb + len(miss):,} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("select", help="the extra-fit list")
    p.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--from-rule", action="store_true", help="derive the list from the rule, not the frozen list")
    g.add_argument("--check", action="store_true", help="copy the frozen list and compare it with the rule")
    p.add_argument("--spectra", default=None, help="source_ids with a spectrum, for the rule (default: the release's "
                   "xp_processed)")
    p.add_argument("--out", default=None, help="default: the release's extra_fits")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("meta", help="the release's metadata: base + add-on rows of the extra fits")
    p.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    p.add_argument("--ids", default=None, help="default: the release's extra_fits")
    p.add_argument("--out", default=None, help="default: the release's xp_metadata")
    p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    {"select": stage_select, "meta": stage_meta}[a.stage](a, rel)


if __name__ == "__main__":
    main()
