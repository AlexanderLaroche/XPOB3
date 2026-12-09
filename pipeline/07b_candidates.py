"""
Step 7b: hot-star candidates, from dereddened photometry, before any XP
spectra are extracted. Step 1 keeps every star that COULD be hot for some
extinction up to the SFD ceiling; here each star gets its own extinction
(step 6c, at the EDSD median distance; band extinctions from step 7) and is kept if

    (BP-RP)_0 = BP-RP - (A_BP - A_RP)          < COLOUR_MAX
    M_G,0     = G - 5 log10(r / 10 pc) - A_G   < MG_MAX,   r = r_hi (84%)
    parallax / sigma                           > release snr_min

M_G,0 uses the far end of the distance posterior, so a star passes if it is
bright enough within 1 sigma (the fit later marginalises the distance). The
thresholds are looser than those of the fit sample (step 7c): the candidates
are also the parent sample of the MS template members (step 8).
The parallax S/N uses xpob.astrometry.selection_error (the RUWE > 1.4 factor
of the external parallax error undone).

Full metadata: step 1 keeps slim columns only, so every step-1 column of the
candidates is fetched from the Gaia archive by source_id (fetch_metadata, also
used by step 7g; resumable batches), with the corrected parallaxes and emax_sfd
of step 1, checked against the query table.

    python pipeline/07b_candidates.py --release r31

Output: product("candidates"): source_id, bp_rp0, mg0_med, mg0_bright, plx_snr
        product("xp_metadata_candidates"): every step-1 column for the candidates
        (step 7g adds the member-only stars to make product("xp_metadata"))
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402
from xpob.tables import match_rows  # noqa: E402
import importlib.util           # noqa: E402

_spec = importlib.util.spec_from_file_location("q01", ROOT / "pipeline/01_query_gaia.py")
Q01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Q01)     # archive helpers (COLUMNS, session, run) for the re-fetch

COLOUR_MAX = 1.0
MG_MAX = 2.0


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    rel = xio.RELEASES[args.release]
    out = xio.product("candidates", args.release)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    tabs = {k: Table.read(xio.product(k, args.release)) for k in ("query", "distances", "A_X")}
    for t in tabs.values():
        t.sort("source_id")
    sid = np.asarray(tabs["query"]["source_id"])
    for k in ("distances", "A_X"):
        assert np.array_equal(sid, np.asarray(tabs[k]["source_id"])), k
    meta, dist, ax = tabs["query"], tabs["distances"], tabs["A_X"]

    g = np.asarray(meta["phot_g_mean_mag"], float)
    bp_rp0 = (np.asarray(meta["phot_bp_mean_mag"], float) - np.asarray(meta["phot_rp_mean_mag"], float)
              - (np.asarray(ax["A_BP"], float) - np.asarray(ax["A_RP"], float)))
    a_g = np.asarray(ax["A_G"], float)
    mg0_med = g - 5 * np.log10(np.asarray(dist["r_med"], float) / 10) - a_g
    mg0_bright = g - 5 * np.log10(np.asarray(dist["r_hi"], float) / 10) - a_g
    from xpob.astrometry import selection_error
    err = selection_error(np.asarray(meta[rel["plx_err_col"]], float), g, np.asarray(meta["ruwe"], float))
    snr = np.asarray(meta[rel["plx_col"]], float) / err

    cuts = {"colour": bp_rp0 < COLOUR_MAX, "M_G": mg0_bright < MG_MAX,
            "plx S/N": snr > rel["snr_min"]}
    keep = np.ones(len(sid), bool)
    print(f"step-1 stars: {len(sid):,}")
    for name, c in cuts.items():
        keep &= c
        print(f"  after {name:8s} {keep.sum():>12,}")

    t = Table({"source_id": sid[keep], "bp_rp0": bp_rp0[keep], "mg0_med": mg0_med[keep],
               "mg0_bright": mg0_bright[keep], "plx_snr": snr[keep]})
    t.meta.update({"COLMAX": COLOUR_MAX, "MGMAX": MG_MAX, "SNRMIN": rel["snr_min"],
                   "PLXCOL": rel["plx_col"], "MGDIST": "r_hi (84%)",
                   "AXFILE": xio.product("A_X", args.release).name, "SNRERR": "selection_error"})
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, serialize_meta=True, overwrite=args.overwrite)
    print(f"wrote {out}: {len(t):,} candidates")
    write_full_metadata(np.asarray(t["source_id"]), meta, args)


FETCH_BATCH = 2000


def _fetch(args):
    """One batch of source_ids -> FITS file in the batch directory (worker)."""
    k, ids, batch_dir = args
    out = Path(batch_dir) / f"b{k:05d}.fits"
    if out.exists():
        return k, -1
    lst = ",".join(str(int(i)) for i in ids)
    adql = f"""SELECT {Q01.COLUMNS}
FROM gaiadr3.gaia_source AS g
LEFT OUTER JOIN external.gaiaedr3_spurious AS spur ON g.source_id = spur.source_id
    AND spur.source_id IN ({lst})
WHERE g.source_id IN ({lst})"""
    t = Q01.run(Q01.session(), adql)
    if len(t) != len(ids):
        raise RuntimeError(f"batch {k}: {len(t)} rows for {len(ids)} ids")
    t["phot_variable_flag"] = np.asarray(t["phot_variable_flag"]).astype("U13")
    t.write(out.with_suffix(".part.fits"), format="fits", overwrite=True)
    out.with_suffix(".part.fits").rename(out)
    return k, len(t)


def fetch_metadata(ids, batch_dir, query, plx_cols, workers=4):
    """
    Step-1 rows of the sorted source_ids `ids`, re-fetched from the Gaia archive in resumable FITS batches
    of FETCH_BATCH in batch_dir (existing batches are reused), with the corrected parallaxes and the
    step-1 emax_sfd. query: the step-1 table (or a structured array of its columns, any row order);
    plx_cols: columns that must reproduce step 1 exactly. Returns the checked Table, sorted by source_id.
    """
    from concurrent.futures import ProcessPoolExecutor
    from astropy.table import Table, vstack
    from xpob.astrometry import add_parallax_columns
    bdir = Path(batch_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, ids[i:i + FETCH_BATCH], str(bdir)) for k, i in enumerate(range(0, len(ids), FETCH_BATCH))]
    todo = [j for j in jobs if not (bdir / f"b{j[0]:05d}.fits").exists()]
    print(f"  {len(jobs)} batches, {len(todo)} to fetch ({workers} workers)", flush=True)
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for i, _ in enumerate(ex.map(_fetch, todo)):
                if (i + 1) % 25 == 0 or i + 1 == len(todo):
                    print(f"  fetched {i + 1}/{len(todo)} batches", flush=True)
    extra = vstack([Table.read(bdir / f"b{k:05d}.fits") for k, _, _ in jobs])
    extra.rename_columns(extra.colnames, [c.lower() for c in extra.colnames])
    extra.sort("source_id")
    if not np.array_equal(np.asarray(extra["source_id"], np.int64), ids):
        raise SystemExit("fetched rows != requested source_ids")
    add_parallax_columns(extra)
    rows = match_rows(query["source_id"], ids)
    if (rows < 0).any():
        raise SystemExit(f"{(rows < 0).sum():,} fetched source_ids are not in the query table")
    extra["emax_sfd"] = np.asarray(query["emax_sfd"])[rows]
    for c in plx_cols:
        if not np.allclose(np.asarray(extra[c], float), np.asarray(query[c], float)[rows],
                           rtol=1e-6, atol=1e-9):
            raise SystemExit(f"{c} of the fetched rows differs from the query table")
    return extra


def append_rows(base, extra, flag=None):
    """
    base + extra (disjoint source_ids, the same columns; extra cast to base's dtypes) sorted by
    source_id, with base's metadata. flag: a bool column, False for base rows and True for extra.
    """
    from astropy.table import vstack
    if set(base.colnames) != set(extra.colnames):
        raise SystemExit(f"column mismatch: {set(base.colnames) ^ set(extra.colnames)}")
    if np.isin(np.asarray(extra["source_id"], np.int64), np.asarray(base["source_id"], np.int64)).any():
        raise SystemExit("extra rows overlap the base rows")
    extra = extra[base.colnames]
    for c in base.colnames:
        if extra[c].dtype != base[c].dtype:
            extra[c] = np.asarray(extra[c]).astype(base[c].dtype)
    if flag:
        base[flag] = np.zeros(len(base), bool)
        extra[flag] = np.ones(len(extra), bool)
    meta = dict(base.meta)
    t = vstack([base, extra], metadata_conflicts="silent")
    t.sort("source_id")
    assert len(t) == len(base) + len(extra), "N_out != N_base + N_extra"
    t.meta.update(meta)
    return t


def write_full_metadata(cand, query, args, workers=4):
    """All step-1 columns for the candidates -> product("xp_metadata_candidates"), fetched from the Gaia
    archive (resumable batches in <out>_batches/)."""
    rel = xio.RELEASES[args.release]
    out = xio.product("xp_metadata_candidates", args.release)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    cand = np.sort(np.asarray(cand, np.int64))
    print(f"metadata: {len(cand):,} rows to fetch from the archive", flush=True)
    t = fetch_metadata(cand, out.with_name(out.stem + "_batches"), query,
                       (rel["plx_col"], rel["plx_err_col"]), workers)
    assert np.array_equal(np.asarray(t["source_id"], np.int64), cand), "metadata rows != candidates"
    tmp = out.with_suffix(".part.h5")
    t.write(tmp, serialize_meta=True, compression="lzf", chunks=True, overwrite=True)
    tmp.rename(out)
    print(f"wrote {out}: {len(t):,} candidates, {len(t.colnames)} columns")


if __name__ == "__main__":
    main()
