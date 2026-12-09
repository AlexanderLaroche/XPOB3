"""
Step 7: Gaia G, BP, RP band extinctions from E, for CMD placement and the
dereddened cuts (the fit dereddens each XP pixel directly):

    A_X = -2.5 log10( int T_X lam F_lam exp(-E A(lam)) dlam / int T_X lam F_lam dlam )

T_X the photon response of the passband, A the extinction curve as an optical depth.
F_lam, the source spectrum, is a blackbody of the release's A_X_Tbb (20000 K) for
every star: within 0.15 mag in A_G of the MS-template SED for OB stars at E = 1;
0.06-0.27 mag too large for B9-F stars, so the cuts err toward inclusion.
Implementation in xpob.bands, shared with xpob.select.

    python pipeline/07_band_extinction.py --release r31 [--out ...] [--overwrite]

Input: E from product("extinction_params") (step 6c).
Output (default product("A_X")): source_id, A_G, A_BP, A_RP
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402
from xpob.bands import band_extinctions      # noqa: E402


def main():
    import h5py
    from astropy.table import Table

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    rel = xio.RELEASES[args.release]
    OUT = Path(args.out) if args.out else xio.product("A_X", args.release)
    if OUT.exists() and not args.overwrite:
        raise SystemExit(f"{OUT} exists; pass --overwrite to replace it")
    src = xio.product("extinction_params", args.release)

    with h5py.File(xio.product("query", args.release), "r") as f:
        q = f["__astropy_table__"].fields(["source_id"])[:]
    with h5py.File(src, "r") as f:
        e = f["__astropy_table__"].fields(["source_id", "E_param"])[:]
    o, oe = np.argsort(q["source_id"], kind="stable"), np.argsort(e["source_id"], kind="stable")
    sid = np.asarray(q["source_id"][o], np.int64)
    assert np.array_equal(sid, np.asarray(e["source_id"][oe], np.int64)), "query and E tables differ"
    E = np.asarray(e["E_param"][oe], float)
    curve = xio.product("extinction_curve", args.release)
    T_bb = float(rel["A_X_Tbb"])
    print(f"{len(E):,} stars; E from {src.name}; {T_bb:g} K blackbody; curve {curve.name}", flush=True)
    A = band_extinctions(E, curve, progress=True, T_bb=T_bb)

    t = Table({"source_id": sid, **A})
    t.meta.update({"AXWEIGHT": "bb", "AXSED": "", "AXTBB": T_bb, "ESRC": src.name, "CURVE": curve.name})
    t.write(OUT, serialize_meta=True, compression="lzf", chunks=True, overwrite=args.overwrite)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
