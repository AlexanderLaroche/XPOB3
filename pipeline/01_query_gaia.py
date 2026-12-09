"""
Step 1: query Gaia DR3 for every star with an XP spectrum that COULD be a hot
star once dereddened, and attach corrected parallaxes.

Why the cuts look like this. The archive cannot apply a 3D dust map, so the
query keeps every star that passes the dereddened cuts of step 7b,
(BP-RP)_0 < 1 and M_G,0 < 2, for SOME extinction E(BP-RP) in [0, E_max] and
intrinsic colour no bluer than C0_MIN. E_max is a per-sky-region ceiling on the
total line-of-sight reddening (SFD; see build_emax_map), so a star can never be
dereddened by more dust than its whole sightline holds. Without that ceiling
(a flat E_max = 4) the query returns 125M rows (F/G dwarfs and giants are
photometrically degenerate with reddened OB stars). Reddening moves a star along
A_G = R E(BP-RP), so with the observed M_G and BP-RP this is equivalent to

    M_G - R (BP-RP) < MG0_MAX + R * (-C0_MIN)    (reddening-free; removes red dwarfs)
    M_G             < MG0_MAX + R * E_max        (no more than E_max of reddening)
    BP-RP           < 1 + E_max                  (dereddened colour can reach < 1)

(a star reddened by E from intrinsic colour c0 >= C0_MIN has
M_G - R (BP-RP) = M_G,0 - R c0). Red giants pass these cuts unavoidably (they
look like reddened hot stars) and are removed by the dereddened cuts in step 7b,
before any XP spectra are extracted. Margins: R = 2.1 (Gaia A_G/E(BP-RP) for hot
stars ~1.9-2.0), E_MAX = 4 (A_V ~ 10), +0.3 mag and a looser parallax floor for
the parallax corrections applied afterwards.

Parallaxes (all in mas, all kept):
    parallax_raw          catalogue value
    parallax_l21          minus the Lindegren+21 zero point (official package)
    parallax_ma22         minus the Maiz Apellaniz (2022) zero point (xpob.astrometry)
    parallax_error        catalogue (internal) uncertainty
    parallax_error_ext    external uncertainty, Maiz Apellaniz+21/22
`parallax` = parallax_l21. The release registry (xpob.io) names the columns the pipeline uses
(plx_col, plx_err_col).

    python pipeline/01_query_gaia.py --release r31 --build-emax    # once: the E_max map
    python pipeline/01_query_gaia.py --release r31 --count         # rows per part (anonymous is fine)
    python pipeline/01_query_gaia.py --release r31                 # logs in (GAIA_USER, GAIA_PASSWORD)

The sky is split into parts of constant E_max (query_parts); each part's
source_id intervals are written into its ADQL (TAP uploads of the map were
dropped by the archive). Logged in, because anonymous results stop at 3M rows.

Output: product("query"), the SLIM_COLUMNS of every star (~94M; step 7b fetches
all columns for the candidates); per-part files in <query stem>_parts/ (all
columns) make the query resumable; the E_max map is product("emax_map").
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402
OUT = PARTS = EMAX_MAP = None   # the release's query table, its part files and E_max map (set_release)
# columns steps 5-7b need, kept for every star (all columns: candidates only, step 7b)
SLIM_COLUMNS = ["source_id", "ra", "dec", "l", "b", "parallax", "parallax_error",
                "parallax_raw", "parallax_l21", "parallax_ma22", "parallax_error_ext",
                "ruwe", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]

R = 2.1             # A_G / E(BP-RP), generous for hot stars
E_MAX = 4.0         # cap on E_max(BP-RP) (A_V ~ 10)
# E_max map: HEALPix (nested, ICRS, = Gaia's source_id pixelisation) at level
# HPX_LEVEL, each pixel the maximum of SFD over its level-HPX_SUB sub-pixels
# (3.4', SFD's beam is 6.1'), converted with E(BP-RP) = EBV_TO_BPRP x SFD
# (~1.45 for hot-star SEDs, larger than for cool stars because BP weights the
# blue; no 0.86 recalibration, which would lower it), times EMAX_SAFETY, plus
# EMAX_FLOOR, capped at E_MAX.
HPX_LEVEL = 5       # 1.8 deg pixels (6,501 intervals; finer makes the ADQL too long)
N_PARTS = 96        # equal-area source_id blocks (resume units, one file each)
N_SLICES = 32       # sync queries per part
HPX_SUB = 10
EMAX_LEVELS = np.array([0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0])
EBV_TO_BPRP = 1.5
EMAX_SAFETY = 1.2
EMAX_FLOOR = 0.1
C0_MIN = -0.55      # bluest intrinsic BP-RP (O stars ~ -0.45)
MG0_MAX = 2.0       # step-5 dereddened M_G limit
MARGIN = 0.3        # mag, for parallax corrections and colour-term scatter
PLX_MIN = 0.15      # mas (5 kpc is 0.2; corrections shift by << 0.05)
PLX_SNR_MIN = 1.8   # catalogue S/N; external errors are larger, cut at 2 later

COLUMNS = """
    g.random_index, g.source_id, g.ref_epoch,
    g.ra, g.ra_error, g.dec, g.dec_error, g.l, g.b,
    g.parallax, g.parallax_error, g.parallax_over_error,
    g.pmra, g.pmra_error, g.pmdec, g.pmdec_error,
    g.radial_velocity, g.radial_velocity_error,
    g.ruwe, g.astrometric_excess_noise, g.astrometric_sigma5d_max,
    g.rv_renormalised_gof, g.rv_chisq_pvalue, g.rv_expected_sig_to_noise, g.rv_nb_transits,
    g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat, g.astrometric_params_solved,
    spur.fidelity_v2, spur.norm_dg, spur.theta_arcsec_worst_source,
    spur.dist_nearest_neighbor_at_least_m2_brighter,
    spur.dist_nearest_neighbor_at_least_0_brighter,
    spur.dist_nearest_neighbor_at_least_2_brighter,
    g.phot_g_mean_mag, g.phot_g_mean_flux, g.phot_g_mean_flux_error, g.phot_g_n_obs,
    g.phot_bp_mean_mag, g.phot_bp_mean_flux, g.phot_bp_mean_flux_error, g.phot_bp_n_obs,
    g.phot_rp_mean_mag, g.phot_rp_mean_flux, g.phot_rp_mean_flux_error, g.phot_rp_n_obs,
    g.phot_bp_rp_excess_factor, g.phot_variable_flag,
    g.has_xp_continuous, g.has_rvs, g.non_single_star, g.visibility_periods_used
"""


def build_emax_map():
    """Per-sky-region ceiling on E(BP-RP) from SFD (constants above), as a table
    of source_id intervals (sid_lo, sid_hi, emax) written to EMAX_MAP.

    E_max is rounded UP to the levels EMAX_LEVELS (the bound stays a bound)
    and runs of consecutive nested pixels with the same level are merged.
    Because source_id = HEALPix12 * 2^35 + ..., each run is one source_id
    interval, which the archive selects with its source_id index."""
    import healpy as hp
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from dustmaps.sfd import SFDQuery
    nside = 2 ** HPX_SUB
    ra, dec = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=True, lonlat=True)
    sfd = np.asarray(SFDQuery()(SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")), float)
    # nested ordering: the sub-pixels of a level-HPX_LEVEL pixel are contiguous
    sfd = sfd.reshape(-1, 4 ** (HPX_SUB - HPX_LEVEL)).max(1)
    emax = np.minimum(EMAX_FLOOR + EMAX_SAFETY * EBV_TO_BPRP * sfd, E_MAX)
    q = EMAX_LEVELS[np.searchsorted(EMAX_LEVELS, emax - 1e-9)]
    start = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    stop = np.r_[start[1:], len(q)]                       # exclusive, in pixels
    shift = 35 + 2 * (12 - HPX_LEVEL)
    t = Table({"sid_lo": start.astype(np.int64) << shift,
               "sid_hi": (stop.astype(np.int64) << shift) - 1,
               "emax": q[start].astype(np.float32)})
    t.meta.update({"LEVEL": HPX_LEVEL, "SUB": HPX_SUB, "EBV2BPRP": EBV_TO_BPRP,
                   "SAFETY": EMAX_SAFETY, "FLOOR": EMAX_FLOOR, "E_MAX": E_MAX})
    EMAX_MAP.parent.mkdir(parents=True, exist_ok=True)
    t.write(EMAX_MAP, format="votable", overwrite=True)
    print(f"wrote {EMAX_MAP}: {len(t):,} ranges; sky-mean E_max {q.mean():.3f} "
          f"(unrounded {emax.mean():.3f}), {np.mean(q >= E_MAX):.1%} of sky at the cap")


def query_parts(n_parts=N_PARTS):
    """[(name, lo, hi, [(emax, [(sid_lo, sid_hi), ...]), ...])]: the sky in
    n_parts equal-area source_id blocks (the archive finds a block with its
    source_id index); inside a block, the E_max intervals overlapping it,
    grouped by E_max level. No upload: the intervals go into the ADQL (TAP
    uploads of the map were dropped by the archive), and a query over the
    whole sky with only interval conditions timed out (HTTP 500)."""
    from astropy.table import Table
    t = Table.read(EMAX_MAP)
    lo, hi, e = (np.asarray(t[k]) for k in ("sid_lo", "sid_hi", "emax"))
    shift = 35 + 2 * (12 - HPX_LEVEL)
    pix = np.linspace(0, 12 * 4 ** HPX_LEVEL, n_parts + 1).astype(np.int64)
    parts = []
    for k in range(n_parts):
        p_lo, p_hi = int(pix[k]) << shift, (int(pix[k + 1]) << shift) - 1
        m = (hi >= p_lo) & (lo <= p_hi)
        groups = []
        for v in np.unique(e[m]):
            ii = np.flatnonzero(m & (e == v))
            groups.append((float(v), [(max(int(lo[i]), p_lo), min(int(hi[i]), p_hi)) for i in ii]))
        parts.append((f"{k:03d}_of_{n_parts:03d}", p_lo, p_hi, groups))
    return parts


def slices(p_lo, p_hi, groups, n):
    """Split one part into n equal source_id slices, clipping its intervals."""
    edges = np.linspace(p_lo, p_hi + 1, n + 1, dtype=object)   # exact big ints
    out = []
    for k in range(n):
        lo, hi = int(edges[k]), int(edges[k + 1]) - 1
        g = [(v, [(max(a, lo), min(b, hi)) for a, b in r if a <= hi and b >= lo]) for v, r in groups]
        g = [x for x in g if x[1]]
        if g:
            out.append((lo, hi, g))
    return out


def query(p_lo, p_hi, groups, count=False):
    """One block: base cuts, then the E_max-dependent cuts per level."""
    # M_G < X is written as parallax < 100 * 10^((X - G)/5): no log of the data.
    # (The database may evaluate log10(parallax) before the parallax > 0
    # filter, and then fails on negative parallaxes.)
    def mg_lt(x):
        return f"g.parallax < 100*POWER(10, ({x} - g.phot_g_mean_mag)/5.)"
    terms = []
    for emax, ranges in groups:
        sky = " OR ".join(f"g.source_id BETWEEN {a} AND {b}" for a, b in ranges)
        terms.append(f"(({sky})\n         AND {mg_lt(f'{MG0_MAX + MARGIN + R * emax:.3f}')}"
                     f" AND g.bp_rp < {1 + MARGIN + emax:.3f})")
    sel = "COUNT(*) AS n" if count else COLUMNS
    # The source_id range is repeated on the spurious table so that the join
    # uses its index too (otherwise every block scans all 1.8B rows of it).
    join = "" if count else (
        "\nLEFT OUTER JOIN external.gaiaedr3_spurious AS spur ON g.source_id = spur.source_id"
        f"\n    AND spur.source_id BETWEEN {p_lo} AND {p_hi}")
    return f"""SELECT {sel}
FROM gaiadr3.gaia_source AS g{join}
WHERE g.source_id BETWEEN {p_lo} AND {p_hi}
    AND g.has_xp_continuous = 'True'
    AND g.parallax > {PLX_MIN} AND g.parallax_over_error > {PLX_SNR_MIN}
    AND {mg_lt(f'{MG0_MAX - R * C0_MIN + MARGIN:.3f} + {R}*g.bp_rp')}
    AND ({chr(10).join(('    OR ' if i else '') + t for i, t in enumerate(terms))})"""


TAP = "https://gea.esac.esa.int/tap-server"


def session():
    """Logged-in requests session. Credentials: a file (user on line 1, password on line 2,
    chmod 600; GAIA_CREDENTIALS, default .gaia_credentials next to the repository, never inside
    it) or GAIA_USER / GAIA_PASSWORD. Never put them in code."""
    import requests
    cred = Path(os.environ.get("GAIA_CREDENTIALS", ROOT.parent / ".gaia_credentials"))
    if cred.exists():
        user, pw = cred.read_text().split("\n")[:2]
    else:
        user, pw = os.environ["GAIA_USER"], os.environ["GAIA_PASSWORD"]
    S = requests.Session()
    r = S.post(f"{TAP}/login", data={"username": user, "password": pw}, timeout=60)
    r.raise_for_status()
    if "html" in r.headers.get("content-type", ""):
        raise SystemExit(f"Gaia archive login at {TAP} returned an HTML page: the archive is probably down "
                         "for maintenance (https://www.cosmos.esa.int/web/gaia/news); try again later")
    return S


def run(S, adql, tries=4, wait=60):
    """Synchronous TAP query -> astropy Table (lower-case names), with retries.

    Sync, not async: async jobs can sit ~4-50 min in the archive's
    queue while the same query runs in seconds on the sync endpoint. Sync
    errors carry the database's message (async ones say only "500: null").
    CSV, not VOTable: parsing a 56k-row VOTable took 10.7 s in Python (and
    holds the GIL), the same rows as CSV 0.6 s with pandas."""
    import io
    import time
    import pandas as pd
    from astropy.table import Table
    for i in range(tries):
        try:
            r = S.post(f"{TAP}/tap/sync", data={"REQUEST": "doQuery", "LANG": "ADQL",
                                                "FORMAT": "csv", "QUERY": adql}, timeout=900)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[-400:]}")
            if "html" in r.headers.get("content-type", "") or r.content.lstrip()[:1] == b"<":
                # the archive answers with its web page (HTTP 200) while down for maintenance
                raise RuntimeError("the archive returned an HTML page, not CSV (down for maintenance?)")
            df = pd.read_csv(io.BytesIO(r.content))
            df.columns = [c.lower() for c in df.columns]
            return Table.from_pandas(df)
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  retry {i + 1}/{tries - 1} after: {str(e)[:200]}", flush=True)
            time.sleep(wait)


def count_slice(args):
    """COUNT of one slice (worker process)."""
    s_lo, s_hi, s_groups = args
    return int(run(session(), query(s_lo, s_hi, s_groups, count=True))["n"][0])


def fetch_part(k, name, p_lo, p_hi, groups):
    """Download one part slice by slice (worker process); returns (k, rows).
    Each slice's rows are checked against its COUNT (no silent truncation)."""
    from astropy.table import vstack
    part = PARTS / f"part_{name}_csv.fits"
    S = session()
    tabs = []

    def fetch(s_lo, s_hi, s_groups, depth=0):
        # The sync endpoint silently truncates large results (seen: 209,592 of
        # 228,805 rows), so a short slice is split in two and refetched.
        ts = run(S, query(s_lo, s_hi, s_groups))
        n = int(run(S, query(s_lo, s_hi, s_groups, count=True))["n"][0])
        if len(ts) == n:
            tabs.append(ts)
            return
        if depth >= 8:
            raise RuntimeError(f"part {name}: slice still short after 8 splits ({len(ts)} of {n})")
        for sub in slices(s_lo, s_hi, s_groups, 2):
            fetch(*sub, depth=depth + 1)

    for sl in slices(p_lo, p_hi, groups, N_SLICES):
        fetch(*sl)
    t = vstack(tabs)
    t["phot_variable_flag"] = np.asarray(t["phot_variable_flag"]).astype("U13")
    t.write(part.with_suffix(".fits.part"), format="fits", overwrite=True)
    part.with_suffix(".fits.part").rename(part)
    return k, len(t)


def set_release(release):
    """Point the module's output paths at a release's products."""
    global OUT, PARTS, EMAX_MAP
    OUT = xio.product("query", release)
    PARTS = OUT.with_name(OUT.stem + "_parts")
    EMAX_MAP = xio.product("emax_map", release)


def main():
    from astropy.table import Table, vstack
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--count", action="store_true", help="only count rows")
    ap.add_argument("--build-emax", action="store_true", help="build the E_max map and exit")
    ap.add_argument("--jobs", type=int, default=4, help="worker processes (parts or count slices)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    set_release(args.release)

    if args.build_emax:
        return build_emax_map()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    parts = query_parts()
    if args.count:
        jobs = [(k, sl) for k, p in enumerate(parts) for sl in slices(*p[1:], N_SLICES)]
        per_part = np.zeros(len(parts), np.int64)
        with ProcessPoolExecutor(args.jobs) as ex:
            for (k, _), n in zip(jobs, ex.map(count_slice, [sl for _, sl in jobs], chunksize=8)):
                per_part[k] += n
        for (name, *_), n in zip(parts, per_part):
            print(f"{name}: {n:,}")
        print(f"{per_part.sum():,} rows in {len(parts)} parts (max part {per_part.max():,})")
        return
    if OUT.exists() and not args.overwrite:
        raise SystemExit(f"{OUT} exists; pass --overwrite to replace it")

    PARTS.mkdir(parents=True, exist_ok=True)
    todo = [(k,) + tuple(p) for k, p in enumerate(parts)
            if not (PARTS / f"part_{p[0]}_csv.fits").exists()]
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(fetch_part, *x) for x in todo]
        for i, f in enumerate(as_completed(futs)):
            k, n = f.result()
            print(f"part {k + 1}/{len(parts)}: {n:,} rows ({i + 1}/{len(todo)} this run)", flush=True)

    from xpob.astrometry import add_parallax_columns
    slim = []
    for p in parts:              # one part at a time: ~94M rows x 53 columns do not fit
        t = Table.read(PARTS / f"part_{p[0]}_csv.fits")
        t.rename_columns(t.colnames, [c.lower() for c in t.colnames])
        add_parallax_columns(t)
        slim.append(t[SLIM_COLUMNS])
    t = vstack(slim)
    del slim
    t.sort("source_id")
    # E_max of each star's interval (the cut it passed), for the record
    m = Table.read(EMAX_MAP)
    i = np.searchsorted(np.asarray(m["sid_lo"]), np.asarray(t["source_id"]), side="right") - 1
    t["emax_sfd"] = np.asarray(m["emax"])[i]
    t.meta.update({"R": R, "E_MAX": E_MAX, "EMAXMAP": EMAX_MAP.name, "C0_MIN": C0_MIN, "MG0_MAX": MG0_MAX,
                   "MARGIN": MARGIN, "PLX_MIN": PLX_MIN, "PLXSNR": PLX_SNR_MIN})
    t.write(OUT, serialize_meta=True, compression="lzf", chunks=True, overwrite=args.overwrite)
    print(f"wrote {OUT}: {len(t):,} sources (slim; all columns for the candidates come in step 7b)")


if __name__ == "__main__":
    main()
