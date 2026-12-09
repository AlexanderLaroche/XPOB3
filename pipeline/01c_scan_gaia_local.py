"""
Step 1c: step 1b's selection (01b_query_gaia_ext.py) on a local copy of Gaia DR3 gaia_source instead of the
archive (the route used for r3.3: the archive was down for DR4 preparation). Read-only; reads every
GaiaSource_*.csv.gz file once. Run it on the machine that holds the copy.

Selection, per star (the numpy form of 1b's ADQL; step 1's constants):
    new = has_xp_continuous, parallax / parallax_error / bp_rp / G not null,
          step-1 cuts with p = max(parallax - 2 parallax_error, 0.05 mas)
    old = step-1 cuts with p = parallax, parallax > 0.15 mas, parallax_over_error > 1.8   (step 1's query)
    kept: new AND NOT old
step-1 cuts at E_max of the star's sky interval (product("emax_map")), R = 2.1, margin 0.3 mag:
    p < P(MG0_MAX - R C0_MIN + MARGIN + R (BP-RP)),  p < P(MG0_MAX + MARGIN + R E_max),  BP-RP < 1 + MARGIN + E_max
with P(x) = 100 x 10^((x - G) / 5) mas, the parallax at which M_G = x.

Columns: step 1's COLUMNS that gaia_source has, plus bp_rp. The six external.gaiaedr3_spurious columns
(fidelity_v2, norm_dg, ...) are not in gaia_source; they can be fetched by source_id later.

    python pipeline/01c_scan_gaia_local.py --release r33ext --workers 12     # per-file parts (resumable)
    python pipeline/01c_scan_gaia_local.py --release r33ext --assemble       # the slim table
    (--files NAME ... or --limit N: only those GaiaSource files, for tests; --assemble then uses only those)

Output: product("requery_parts")/GaiaSource_<range>.fits (all columns above; atomic rename, existing parts are
        skipped), product("requery") (step 1's SLIM_COLUMNS + emax_sfd, 01b_query_gaia_ext.write_slim).
"""

import argparse
import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402

_spec = importlib.util.spec_from_file_location("q01b", ROOT / "pipeline/01b_query_gaia_ext.py")
Q1B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Q1B)
Q01 = Q1B.Q01

SRC = xio.gaia_mirror("gaia_source")                    # local copy of gaia_source (GaiaSource_*.csv.gz); $XPOB_GAIA_MIRROR
SPUR = {"fidelity_v2", "norm_dg", "theta_arcsec_worst_source",
        "dist_nearest_neighbor_at_least_m2_brighter",
        "dist_nearest_neighbor_at_least_0_brighter", "dist_nearest_neighbor_at_least_2_brighter"}
COLS = [c.strip().split(".")[-1] for c in Q01.COLUMNS.replace("\n", " ").split(",") if c.strip()]
COLS = [c for c in COLS if c not in SPUR] + ["bp_rp"]      # bp_rp: step 1 cuts on it (not in COLUMNS)

_em = None          # E_max map (sid_lo, emax), loaded once per worker


def cuts(p, G, c, e):
    """Step 1's M_G and colour cuts at parallax p, E_max e."""
    R, MG0, C0, MAR = Q01.R, Q01.MG0_MAX, Q01.C0_MIN, Q01.MARGIN
    P = lambda x: 100 * 10 ** ((x - G) / 5)
    return (p < P(MG0 - R * C0 + MAR + R * c)) & (p < P(MG0 + MAR + R * e)) & (c < 1 + MAR + e)


def select(d, emax):
    xp = d["has_xp_continuous"].astype(str).str.lower().eq("true").to_numpy()
    plx, err, poe = (d[k].to_numpy(float) for k in ("parallax", "parallax_error", "parallax_over_error"))
    G, c = d["phot_g_mean_mag"].to_numpy(float), d["bp_rp"].to_numpy(float)
    with np.errstate(all="ignore"):
        base = xp & np.isfinite(plx) & np.isfinite(err) & np.isfinite(c) & np.isfinite(G)
        old = base & (plx > Q01.PLX_MIN) & (poe > Q01.PLX_SNR_MIN) & cuts(plx, G, c, emax)
        new = base & cuts(np.maximum(plx - Q1B.K_SIGMA * err, Q1B.PLX_FAR), G, c, emax)
    return new & ~old


def part_path(parts, fn):
    return parts / fn.name.replace(".csv.gz", ".fits")


def one(fn, parts, emax_map):
    """One GaiaSource file -> its part (worker); returns (name, rows), rows -1 if the part existed."""
    import pandas as pd
    from astropy.table import Table
    global _em
    out = part_path(parts, fn)
    if out.exists():
        return fn.name, -1
    if _em is None:
        m = Table.read(emax_map)
        _em = (np.asarray(m["sid_lo"]), np.asarray(m["emax"], float))
    d = pd.read_csv(fn, comment="#", usecols=COLS, na_values=["null"], low_memory=False)
    sid = d["source_id"].to_numpy(np.int64)
    e = _em[1][np.searchsorted(_em[0], sid, side="right") - 1]
    d = d[select(d, e)]
    t = Table.from_pandas(d.reset_index(drop=True))
    t["phot_variable_flag"] = np.asarray(t["phot_variable_flag"]).astype("U13")
    for k in ("has_xp_continuous", "has_rvs"):
        t[k] = np.asarray(t[k]).astype(str) == "True"
    tmp = out.with_suffix(".fits.tmp")
    t.write(tmp, format="fits", overwrite=True)
    tmp.rename(out)
    return fn.name, len(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--src", default=str(SRC), help="directory of the GaiaSource_*.csv.gz files")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (tests)")
    ap.add_argument("--files", nargs="*", default=None, help="only these GaiaSource file names (tests)")
    ap.add_argument("--assemble", action="store_true", help="write the slim table from the parts")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    Q01.set_release(a.release)          # the E_max map
    out, parts = xio.product("requery", a.release), xio.product("requery_parts", a.release)
    if out is None:
        raise SystemExit(f"release {a.release} has no re-query (requery)")
    files = sorted(Path(a.src).glob("GaiaSource_*.csv.gz"))
    if a.files:
        files = [f for f in files if f.name in set(a.files)]
        assert len(files) == len(set(a.files)), "some --files are not in --src"
    files = files[:a.limit] if a.limit else files

    if a.assemble:
        if out.exists() and not a.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to replace it")
        pp = [part_path(parts, f) for f in files]
        missing = [p.name for p in pp if not p.exists()]
        assert not missing, f"{len(missing)} parts missing, e.g. {missing[:3]}"
        return Q1B.write_slim(pp, out, f"local DR3 gaia_source ({a.src})", a.overwrite)

    from concurrent.futures import ProcessPoolExecutor
    parts.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    job = functools.partial(one, parts=parts, emax_map=Q01.EMAX_MAP)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (name, n) in enumerate(ex.map(job, files)):
            n_rows += max(n, 0)
            print(f"{i + 1}/{len(files)} {name}: {n if n >= 0 else 'exists'} ({n_rows:,} this run)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
