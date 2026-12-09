"""
Step 1b: the re-query (r3.3) through the Gaia archive. Step 1's selection (01_query_gaia.py) loses distant hot
stars with weak parallaxes; this query keeps them. Same archive machinery, columns and E_max map as step 1, with
two changes:

  * no parallax floor and no parallax S/N cut (any S/N cut loses 6-12% of the Teff > 10 kK stars of Rix et al.,
    who keep stars with weak or negative parallaxes out to 20 kpc);
  * the M_G cuts use the far end of the parallax, p = max(parallax - K_SIGMA sigma, PLX_FAR): a star passes if,
    at 2 sigma, it could be bright enough within 20 kpc (PLX_FAR = 0.05 mas).

Only stars NOT in step 1's query are returned: since p <= parallax wherever parallax > 0.15 mas, every step-1 star
passes these cuts too, so step 1's condition (with its parallax floor and S/N cut) is negated in the ADQL.
max(a, b) < P is written a < P AND b < P (no GREATEST, no log of the data). Step 1c runs the same selection on a
local copy of gaia_source (the route used for r3.3, while the archive was down); 1c's per-star cuts are the
numpy form of this ADQL.

    python pipeline/01b_query_gaia_ext.py --release r33ext --count-range LO HI       # one source_id range: COUNT
    python pipeline/01b_query_gaia_ext.py --release r33ext --fetch-range LO HI OUT   # one range: rows
    python pipeline/01b_query_gaia_ext.py --release r33ext [--jobs 8]                 # all parts, then the table

Logged in as step 1 (credentials: 01_query_gaia.session). Resumable: finished part files are skipped.

Output: product("requery"): step 1's SLIM_COLUMNS + emax_sfd of every new star, sorted by source_id;
        product("requery_parts")/part_<k>_of_096_csv.fits: the parts, all step-1 columns.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402

_spec = importlib.util.spec_from_file_location("q01", ROOT / "pipeline/01_query_gaia.py")
Q01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Q01)

K_SIGMA = 2.0       # far end of the parallax: parallax - K_SIGMA * parallax_error
PLX_FAR = 0.05      # mas: the 20 kpc cap


def _P(x):
    """Parallax (mas) at which M_G = x, as ADQL."""
    return f"100*POWER(10, ({x} - g.phot_g_mean_mag)/5.)"


def query(p_lo, p_hi, groups, count=False):
    """One block: the far-end cuts, minus step 1's cuts (01_query_gaia.query)."""
    R, MG0, C0, MAR = Q01.R, Q01.MG0_MAX, Q01.C0_MIN, Q01.MARGIN

    def far_lt(x):          # max(parallax - k sigma, PLX_FAR) < P(x)
        return f"(g.parallax - {K_SIGMA}*g.parallax_error < {_P(x)} AND {PLX_FAR} < {_P(x)})"

    def plx_lt(x):          # step 1's form
        return f"g.parallax < {_P(x)}"

    rf = f"{MG0 - R * C0 + MAR:.3f} + {R}*g.bp_rp"
    new_terms, old_terms = [], []
    for emax, ranges in groups:
        sky = " OR ".join(f"g.source_id BETWEEN {a} AND {b}" for a, b in ranges)
        x = f"{MG0 + MAR + R * emax:.3f}"
        col = f"g.bp_rp < {1 + MAR + emax:.3f}"
        new_terms.append(f"(({sky}) AND {far_lt(x)} AND {col})")
        old_terms.append(f"(({sky}) AND {plx_lt(x)} AND {col})")
    sel = "COUNT(*) AS n" if count else Q01.COLUMNS
    join = "" if count else (
        "\nLEFT OUTER JOIN external.gaiaedr3_spurious AS spur ON g.source_id = spur.source_id"
        f"\n    AND spur.source_id BETWEEN {p_lo} AND {p_hi}")
    return f"""SELECT {sel}
FROM gaiadr3.gaia_source AS g{join}
WHERE g.source_id BETWEEN {p_lo} AND {p_hi}
    AND g.has_xp_continuous = 'True'
    AND g.parallax IS NOT NULL AND g.parallax_error IS NOT NULL AND g.bp_rp IS NOT NULL
    AND {far_lt(rf)}
    AND ({' OR '.join(new_terms)})
    AND NOT (g.parallax > {Q01.PLX_MIN} AND g.parallax_over_error > {Q01.PLX_SNR_MIN}
             AND {plx_lt(rf)}
             AND ({' OR '.join(old_terms)}))"""


def groups_for(lo, hi):
    """E_max groups clipped to an arbitrary source_id range [lo, hi] (inside one part)."""
    for _, p_lo, p_hi, groups in Q01.query_parts():
        if p_lo <= lo and hi <= p_hi:
            s = Q01.slices(lo, hi, groups, 1)
            assert len(s) == 1
            return s[0][2]
    raise ValueError("range spans two parts")


def fetch_part(k, name, p_lo, p_hi, groups, parts):
    """Download one part slice by slice (worker); returns (k, rows). Each slice is checked against its COUNT and
    split when the sync endpoint truncates it (as step 1)."""
    from astropy.table import Table, vstack
    part = parts / f"part_{name}_csv.fits"
    S = Q01.session()
    tabs = []

    def fetch(s_lo, s_hi, s_groups, depth=0):
        ts = Q01.run(S, query(s_lo, s_hi, s_groups))
        n = int(Q01.run(S, query(s_lo, s_hi, s_groups, count=True))["n"][0])
        if len(ts) == n:
            tabs.append(ts)
            return
        if depth >= 8:
            raise RuntimeError(f"part {name}: slice still short after 8 splits ({len(ts)} of {n})")
        for sub in Q01.slices(s_lo, s_hi, s_groups, 2):
            fetch(*sub, depth=depth + 1)

    for sl in Q01.slices(p_lo, p_hi, groups, Q01.N_SLICES):
        fetch(*sl)
    tabs = [t for t in tabs if len(t)]
    t = vstack(tabs) if tabs else Table()
    if len(t):
        t["phot_variable_flag"] = np.asarray(t["phot_variable_flag"]).astype("U13")
    t.write(part.with_suffix(".fits.part"), format="fits", overwrite=True)
    part.with_suffix(".fits.part").rename(part)
    return k, len(t)


def write_slim(part_files, out, source, overwrite=False):
    """The slim table of the re-query from its part files: step 1's SLIM_COLUMNS (corrected parallaxes added) and
    the E_max of each star's interval, sorted by source_id. Shared with step 1c."""
    from astropy.table import Table, vstack
    from xpob.astrometry import add_parallax_columns
    slim = []
    for p in part_files:                # one part at a time
        t = Table.read(p)
        if not len(t):
            continue
        t.rename_columns(t.colnames, [c.lower() for c in t.colnames])
        add_parallax_columns(t)
        slim.append(t[Q01.SLIM_COLUMNS])
    t = vstack(slim)
    del slim
    t.sort("source_id")
    m = Table.read(Q01.EMAX_MAP)
    i = np.searchsorted(np.asarray(m["sid_lo"]), np.asarray(t["source_id"]), side="right") - 1
    t["emax_sfd"] = np.asarray(m["emax"])[i]
    t.meta.update({"R": Q01.R, "E_MAX": Q01.E_MAX, "EMAXMAP": Q01.EMAX_MAP.name, "C0_MIN": Q01.C0_MIN,
                   "MG0_MAX": Q01.MG0_MAX, "MARGIN": Q01.MARGIN, "KSIGMA": K_SIGMA, "PLXFAR": PLX_FAR,
                   "SOURCE": source, "EXCLUDES": f"step 1 (PLX_MIN {Q01.PLX_MIN}, PLXSNR {Q01.PLX_SNR_MIN})"})
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, serialize_meta=True, compression="lzf", chunks=True, overwrite=overwrite)
    print(f"wrote {out}: {len(t):,} sources (slim; new stars only, disjoint from step 1's query)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--count-range", nargs=2, type=int, metavar=("LO", "HI"))
    ap.add_argument("--fetch-range", nargs=3, metavar=("LO", "HI", "OUT"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    Q01.set_release(args.release)       # the E_max map
    out, parts = xio.product("requery", args.release), xio.product("requery_parts", args.release)
    if out is None:
        raise SystemExit(f"release {args.release} has no re-query (requery)")

    if args.count_range or args.fetch_range:
        lo, hi = (int(x) for x in (args.count_range or args.fetch_range[:2]))
        g = groups_for(lo, hi)
        S = Q01.session()
        n = int(Q01.run(S, query(lo, hi, g, count=True))["n"][0])
        print(f"COUNT [{lo}, {hi}]: {n:,}")
        if args.fetch_range:
            t = Q01.run(S, query(lo, hi, g))
            assert len(t) == n, (len(t), n)
            t["phot_variable_flag"] = np.asarray(t["phot_variable_flag"]).astype("U13")
            t.write(args.fetch_range[2], overwrite=args.overwrite)
            print(f"wrote {args.fetch_range[2]}: {len(t):,} rows")
        return

    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    from concurrent.futures import ProcessPoolExecutor, as_completed
    qparts = Q01.query_parts()
    parts.mkdir(parents=True, exist_ok=True)
    todo = [(k,) + tuple(p) + (parts,) for k, p in enumerate(qparts)
            if not (parts / f"part_{p[0]}_csv.fits").exists()]
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(fetch_part, *x) for x in todo]
        for i, f in enumerate(as_completed(futs)):
            k, n = f.result()
            print(f"part {k + 1}/{len(qparts)}: {n:,} rows ({i + 1}/{len(todo)} this run)", flush=True)
    write_slim([parts / f"part_{p[0]}_csv.fits" for p in qparts], out, "Gaia archive", args.overwrite)


if __name__ == "__main__":
    main()
