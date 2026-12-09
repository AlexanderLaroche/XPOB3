"""
Step 7i: the inputs of a release made of two others (merge_from = (base, re-query); r33 = r31 + r33ext): the base
release's tables and fit sample plus the re-query stars (steps 1b-7h). The two never share a star.

    python pipeline/07i_merge_inputs.py --release r33 fit_sample | query | distances | metadata | ext | xp

  fit_sample  the base fit sample + the re-query XP targets with parallax S/N > snr_min (the fitter's cut:
              plx_col / selection_error(plx_err_col) > snr_min, xpob.io.select_parallax), from the re-query
              release's xp_metadata
  query       the two step-1 tables (slim columns)
  distances   the two step-5 tables
  metadata    the two xp_metadata tables; columns missing from the re-query rows (the five gaiaedr3_spurious
              columns, not in gaia_source) are NaN and masked, member_only False; bp_rp (re-query only) is dropped
  ext         the two extinction tables of merge_ext (step 6d's g2b tables of the two releases);
              sigma_raw_from_samples (base rows only) is False for the re-query rows
  xp          an HDF5 virtual dataset over the two xp_processed files (base rows, then re-query rows; no copy,
              absolute source paths): source_id, flux, flux_error, flux_covariance

Tables: row-concatenated (the re-query table's columns in the base table's order), sorted by source_id, written
atomically; --inputs BASE REQUERY replaces the two input tables. Output: the release's product of each stage (--out
overrides); refuses to overwrite without --overwrite.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                   # noqa: E402

PRODUCT = {"fit_sample": "fit_sample", "query": "query", "distances": "distances", "metadata": "xp_metadata",
           "ext": "extinction_params", "xp": "xp_processed"}


def fit_sample(release, out):
    from xpob.astrometry import selection_error
    rel = xio.RELEASES[release]
    base, ext = rel["merge_from"]
    m = xio.read_table(xio.product("xp_metadata", ext),
                       [rel["plx_col"], rel["plx_err_col"], "phot_g_mean_mag", "ruwe"])
    m["_sel"] = selection_error(np.asarray(m[rel["plx_err_col"]], float), np.asarray(m["phot_g_mean_mag"], float),
                                np.asarray(m["ruwe"], float))
    new_ids = np.asarray(m["source_id"], np.int64)[xio.select_parallax(m, rel["snr_min"], rel["plx_col"], "_sel")]
    old = np.load(xio.product("fit_sample", base)).astype(np.int64)
    assert not np.isin(new_ids, old).any()
    ids = np.sort(np.concatenate([old, new_ids]))
    assert np.all(np.diff(ids) > 0)
    np.save(out, ids)
    print(f"wrote {out}: {len(ids):,} = {base} {len(old):,} + {ext} {len(new_ids):,}")


def concat(a, b, out, fill=None, drop=()):
    """Row-concatenate two astropy HDF5 tables (b's missing columns filled per `fill`), sorted by source_id."""
    import h5py
    from astropy.table import Table, vstack
    ta, tb = Table.read(a), Table.read(b)
    for c in drop:
        if c in tb.colnames:
            tb.remove_column(c)
    for c in ta.colnames:
        if c not in tb.colnames:
            col = ta[c]
            v = fill(c, col, len(tb)) if fill else None
            if v is None:
                raise SystemExit(f"column {c} missing from {b}")
            tb[c] = v
    extra = [c for c in tb.colnames if c not in ta.colnames]
    assert not extra, f"columns only in {b}: {extra}"
    tb = tb[ta.colnames]
    sa, sb = np.asarray(ta["source_id"], np.int64), np.asarray(tb["source_id"], np.int64)
    assert not np.isin(sb, sa).any(), "overlapping source_ids"
    t = vstack([ta, tb], join_type="exact", metadata_conflicts="silent")
    t.sort("source_id")
    t.meta["MERGESRC"] = f"{Path(a).name} + {Path(b).name} (pipeline/07i_merge_inputs.py)"
    tmp = out.with_name(out.stem + ".part.h5")           # atomic: a killed job leaves no partial output
    tmp.unlink(missing_ok=True)
    t.write(tmp, serialize_meta=True, compression="lzf" if len(t) > 50_000_000 else None)
    tmp.rename(out)
    print(f"wrote {out}: {len(t):,} rows ({len(ta):,} + {len(tb):,}), {len(t.colnames)} columns")
    with h5py.File(out, "r") as f:
        assert f["__astropy_table__"].shape[0] == len(t)


def meta_fill(c, col, n):
    from astropy.table import MaskedColumn
    if c == "member_only":
        return np.zeros(n, bool)
    if col.dtype.kind == "f":
        return MaskedColumn(np.full(n, np.nan, col.dtype), mask=np.ones(n, bool))
    return None


def ext_fill(c, col, n):
    return np.zeros(n, bool) if c == "sigma_raw_from_samples" else None


def xp(release, out):
    import h5py
    base, ext = xio.RELEASES[release]["merge_from"]
    srcs = [xio.product("xp_processed", base), xio.product("xp_processed", ext)]
    shapes = {}
    for s in srcs:
        with h5py.File(s, "r") as f:
            shapes[s] = {k: (f[k].shape, f[k].dtype) for k in ("source_id", "flux", "flux_error", "flux_covariance")}
    n = [shapes[s]["source_id"][0][0] for s in srcs]
    tmp = out.with_name(out.stem + ".part.h5")
    with h5py.File(tmp, "w") as f:
        for k in ("source_id", "flux", "flux_error", "flux_covariance"):
            sh, dt = shapes[srcs[0]][k]
            assert all(shapes[s][k][1] == dt and shapes[s][k][0][1:] == sh[1:] for s in srcs)
            lay = h5py.VirtualLayout(shape=(sum(n),) + sh[1:], dtype=dt)
            r0 = 0
            for s, ni in zip(srcs, n):
                lay[r0:r0 + ni] = h5py.VirtualSource(str(s), k, shape=(ni,) + sh[1:])
                r0 += ni
            f.create_virtual_dataset(k, lay, fillvalue=np.nan if dt.kind == "f" else 0)
        f.attrs["MERGESRC"] = "virtual: " + " + ".join(f"{s.name} ({ni:,})" for s, ni in zip(srcs, n))
    tmp.rename(out)
    with h5py.File(out, "r") as f:
        sid = f["source_id"][:]
        assert len(sid) == sum(n) and len(np.unique(sid)) == len(sid)
        for s, r0, ni in ((srcs[0], 0, n[0]), (srcs[1], n[0], n[1])):
            with h5py.File(s, "r") as g:
                for r in (r0, r0 + ni // 2, r0 + ni - 1):
                    assert np.array_equal(f["flux_covariance"][r], g["flux_covariance"][r - r0])
                    assert f["source_id"][r] == g["source_id"][r - r0]
    msg = f"wrote {out}: {sum(n):,} rows (virtual: {n[0]:,} + {n[1]:,})"
    fsp = xio.product("fit_sample", release)
    if fsp is not None and fsp.exists():
        fs = np.load(fsp)
        msg += f"; fit sample with spectra {np.isin(fs, sid).sum():,} / {len(fs):,}"
    print(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=tuple(PRODUCT))
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--inputs", nargs=2, default=None, metavar=("BASE", "REQUERY"),
                    help="table stages: the two input tables (default: the products of merge_from; ext: merge_ext)")
    ap.add_argument("--out", default=None, help="default: the release's product")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    if rel["merge_from"] is None:
        raise SystemExit(f"release {a.release} is not merged from two releases (merge_from)")
    base, ext = rel["merge_from"]
    out = Path(a.out) if a.out else xio.product(PRODUCT[a.stage], a.release)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.stage == "fit_sample":
        return fit_sample(a.release, out)
    if a.stage == "xp":
        return xp(a.release, out)
    if a.inputs:
        ins = [Path(p) for p in a.inputs]
    elif a.stage == "ext":
        ins = [xio.ROOT / p for p in rel["merge_ext"]]
    else:
        ins = [xio.product(PRODUCT[a.stage], r) for r in (base, ext)]
    if a.stage == "ext":
        return concat(*ins, out, fill=ext_fill)
    if a.stage == "metadata":
        return concat(*ins, out, fill=meta_fill, drop=("bp_rp",))
    concat(*ins, out)


if __name__ == "__main__":
    main()
