"""
Step 5: distance posterior of every star under the exponentially-decreasing
space density (EDSD) prior, L = 1.35 kpc (Quintana+25), from the release's
parallax (Maiz Apellaniz 2022 zero point) and its external error:

    p(r | plx) ∝ r^2 exp(-r/L) N(plx; 1/r, sigma_ext^2)       (xpob.distance)

Used for the dust-map lookups (step 6) and the dereddened candidate cuts
(step 7b). The fit itself uses the same posterior through u = ln k
(xpob.distance.lnk_moments), computed at fit time.

    python pipeline/05_edsd_distance.py --release r31 [--workers 24]

Output: product("distances")
        source_id, r_lo, r_med, r_hi (16/50/84%, pc), plx_snr (parallax / external error)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                      # noqa: E402
from xpob.distance import L_PRIOR_KPC, r_quantiles   # noqa: E402


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    rel = xio.RELEASES[args.release]
    out = xio.product("distances", args.release)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    meta = Table.read(xio.product("query", args.release))
    plx = np.asarray(meta[rel["plx_col"]], float)
    sig = np.asarray(meta[rel["plx_err_col"]], float)
    # ~1 s per 16k stars per process; 94M stars -> worker processes
    from concurrent.futures import ProcessPoolExecutor
    edges = np.linspace(0, len(plx), 4 * args.workers + 1).astype(int)
    with ProcessPoolExecutor(args.workers) as ex:
        r = 1e3 * np.concatenate(list(ex.map(
            r_quantiles, [plx[a:b] for a, b in zip(edges[:-1], edges[1:])],
            [sig[a:b] for a, b in zip(edges[:-1], edges[1:])])), axis=1)    # pc
    t = Table({"source_id": np.asarray(meta["source_id"], np.int64),
               "r_lo": r[0], "r_med": r[1], "r_hi": r[2], "plx_snr": plx / sig})
    t.meta.update({"PRIOR": "EDSD", "L_KPC": L_PRIOR_KPC, "PLXCOL": rel["plx_col"],
                   "PLXECOL": rel["plx_err_col"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, serialize_meta=True, overwrite=args.overwrite)
    print(f"wrote {out}: {len(t):,} stars, median r {np.median(r[1]):.0f} pc")


if __name__ == "__main__":
    main()
