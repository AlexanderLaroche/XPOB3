"""
Step 7c: the stars the production fits cover, a subset of the step-7b candidates:

    (BP-RP)_0 < FIT_COLOUR_MAX  and  M_G,0(r_hi) < FIT_MG_MAX

i.e. the cuts of Quintana et al. (2025) ((BP-RP)_0 < 0.5, M_G,0 < 1.5) with the bright
(84%) end of the distance posterior as margin. The wider candidate set is the
parent sample of the MS template members (step 8).

Stars toward the Magellanic Clouds (xpob.sky.MAGELLANIC: within 8 deg of the
LMC, 3 deg of the SMC) are removed: they are mostly Cloud members with
spurious parallaxes.

    python pipeline/07c_fit_sample.py --release r31 [--out PATH]

Output: product("fit_sample") (.npy, sorted source_ids)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402
from xpob.sky import magellanic  # noqa: E402

FIT_COLOUR_MAX = 0.5
FIT_MG_MAX = 1.5


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--out", default=None, help="default: the release's fit_sample")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) if a.out else xio.product("fit_sample", a.release)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    t = Table.read(xio.product("candidates", a.release))
    keep = ((np.asarray(t["bp_rp0"], float) < FIT_COLOUR_MAX)
            & (np.asarray(t["mg0_bright"], float) < FIT_MG_MAX))
    sid = np.sort(np.asarray(t["source_id"], np.int64)[keep])
    n_cut = len(sid)
    import h5py
    with h5py.File(xio.product("xp_metadata", a.release), "r") as f:
        m = f["__astropy_table__"].fields(["source_id", "l", "b"])[:]
    o = np.argsort(m["source_id"])
    j = o[np.searchsorted(m["source_id"][o], sid)]
    assert np.array_equal(m["source_id"][j], sid), "fit stars missing from xp_metadata"
    sid = sid[~magellanic(m["l"][j], m["b"][j])]
    np.save(out, sid)
    print(f"wrote {out}: {len(sid):,} of {len(t):,} candidates "
          f"((BP-RP)_0 < {FIT_COLOUR_MAX}, M_G,0(r_hi) < {FIT_MG_MAX}: {n_cut:,}; "
          f"Magellanic Clouds removed: {n_cut - len(sid):,})")


if __name__ == "__main__":
    main()
