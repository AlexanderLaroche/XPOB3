"""
Step 1d: Gaia DR3 astrophysical parameters (GSP-Phot, ESP-HS) of every re-query star (product("requery"), step 1c),
from a local copy of the DR3 astrophysical_parameters table, and the AP pre-filter

    ap_keep = teff_gspphot > 6000 K  OR  no GSP-Phot Teff  OR  any ESP-HS solution (teff_esphs not null)

On a 100-file sample it keeps 99.8% of the Teff > 10 kK stars of Rix et al. and 24% of the re-query rows. It is
applied at the pre-selection (step 7h subset), not in the query. Run the parts on the machine that holds the copy.

    python pipeline/01d_ap_prefilter.py --release r33ext --workers 12      # per-file parts (resumable)
    python pipeline/01d_ap_prefilter.py --release r33ext --assemble        # one table, row-aligned with requery
    (--files NAME ... or --limit N: only those AstrophysicalParameters files, for tests; --assemble then uses only
     those, and the re-query stars in their source_id ranges)

Output: product("requery_ap_parts")/AstrophysicalParameters_<range>.npz,
        product("requery_ap"): source_id, in_ap, teff_gspphot, ebpminrp_gspphot, teff_esphs,
        classprob_dsc_combmod_star, spectraltype_esphs, ap_keep; sorted by source_id = product("requery")'s order.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402

SRC = xio.gaia_mirror("Astrophysical_parameters", "astrophysical_parameters")   # $XPOB_GAIA_MIRROR
FCOLS = ["teff_gspphot", "ebpminrp_gspphot", "teff_esphs", "classprob_dsc_combmod_star"]
TEFF_MIN = 6000.0


def query_ids(path):
    import h5py
    with h5py.File(path, "r") as f:
        sid = f["__astropy_table__"].fields(["source_id"])[:]["source_id"].astype(np.int64)
    assert np.all(np.diff(sid) > 0)
    return sid


def file_range(fn):
    """HEALPix-8 range of a DR3 file name -> source_id bounds [lo, hi)."""
    lo, hi = (int(x) for x in fn.name.split("_")[-1].split(".")[0].split("-"))
    return lo << 43, (hi + 1) << 43


def part_path(parts, fn):
    return parts / fn.name.replace(".csv.gz", ".npz")


def one(job):
    """One AP file -> the AP columns of the re-query stars in its range (worker); (name, rows), -1 if done."""
    import polars as pl
    fn, ids, parts = job
    out = part_path(parts, fn)
    if out.exists():
        return fn.name, -1
    # polars (1.7x pandas here; gunzip dominates), every column read as text, then cast
    a = pl.read_csv(fn, comment_prefix="#", columns=["source_id", "spectraltype_esphs"] + FCOLS,
                    null_values="null", n_threads=1, infer_schema_length=0)
    asid = a["source_id"].cast(pl.Int64).to_numpy()
    o = np.argsort(asid)
    k = np.clip(np.searchsorted(asid[o], ids), 0, max(len(asid) - 1, 0))
    found = (asid[o][k] == ids) if len(asid) else np.zeros(len(ids), bool)
    j = o[k]
    res = {}
    for c in FCOLS:
        v = a[c].cast(pl.Float64).to_numpy()[j] if len(asid) else np.zeros(len(ids))
        res[c] = np.where(found, v, np.nan)
    st = a["spectraltype_esphs"].fill_null("").to_numpy().astype("U8")[j] if len(asid) else np.zeros(len(ids), "U8")
    res["spectraltype_esphs"] = np.where(found, st, "")
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, source_id=ids, in_ap=found, **res)
    tmp.rename(out)
    return fn.name, len(ids)


def ap_keep(teff_gsp, teff_esphs):
    with np.errstate(invalid="ignore"):
        return (teff_gsp > TEFF_MIN) | ~np.isfinite(teff_gsp) | np.isfinite(teff_esphs)


def assemble(sid, parts, out, src, overwrite=False):
    from astropy.table import Table
    Z = [np.load(p) for p in parts]
    cols = ["source_id", "in_ap"] + FCOLS + ["spectraltype_esphs"]
    D = {k: np.concatenate([z[k] for z in Z]) for k in cols}
    o = np.argsort(D["source_id"])
    D = {k: v[o] for k, v in D.items()}
    assert np.array_equal(D["source_id"], sid), "AP rows != re-query rows"
    t = Table(D)
    t["ap_keep"] = ap_keep(D["teff_gspphot"], D["teff_esphs"])
    t.meta.update({"RULE": f"teff_gspphot > {TEFF_MIN} or teff_gspphot null or teff_esphs not null",
                   "SRC": str(src)})
    t.write(out, serialize_meta=True, compression="lzf", overwrite=overwrite)
    print(f"wrote {out}: {len(t):,} rows; in AP table {t['in_ap'].sum():,}; "
          f"GSP-Phot Teff {np.isfinite(D['teff_gspphot']).sum():,}; ESP-HS {np.isfinite(D['teff_esphs']).sum():,}; "
          f"ap_keep {t['ap_keep'].sum():,} ({t['ap_keep'].mean():.3f})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--src", default=str(SRC), help="directory of the AstrophysicalParameters_*.csv.gz files")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (tests)")
    ap.add_argument("--files", nargs="*", default=None, help="only these AP file names (tests)")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    query, parts, out = (xio.product(k, a.release) for k in ("requery", "requery_ap_parts", "requery_ap"))
    if query is None:
        raise SystemExit(f"release {a.release} has no re-query (requery)")
    files = sorted(Path(a.src).glob("AstrophysicalParameters_*.csv.gz"))
    if a.files:
        files = [f for f in files if f.name in set(a.files)]
        assert len(files) == len(set(a.files)), "some --files are not in --src"
    files = files[:a.limit] if a.limit else files
    sid = query_ids(query)
    ranges = [file_range(fn) for fn in files]
    sub = [sid[np.searchsorted(sid, lo):np.searchsorted(sid, hi)] for lo, hi in ranges]

    if a.assemble:
        if out.exists() and not a.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to replace it")
        pp = [part_path(parts, f) for f in files]
        missing = [p.name for p in pp if not p.exists()]
        assert not missing, f"{len(missing)} parts missing, e.g. {missing[:3]}"
        want = np.concatenate(sub) if (a.files or a.limit) else sid      # all files: every re-query star
        return assemble(want, pp, out, a.src, a.overwrite)

    from concurrent.futures import ProcessPoolExecutor
    parts.mkdir(parents=True, exist_ok=True)
    print(f"{len(sid):,} re-query ids; {len(files)} AP files; {sum(len(s) for s in sub):,} ids in them", flush=True)
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (name, k) in enumerate(ex.map(one, [(fn, s, parts) for fn, s in zip(files, sub)])):
            n += max(k, 0)
            print(f"{i + 1}/{len(files)} {name}: {k if k >= 0 else 'exists'} ({n:,} this run)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
