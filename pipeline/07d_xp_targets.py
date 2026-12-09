"""
Step 7d: the stars that get XP spectra = the fit sample (step 7c) plus
the MS-grid members (step 8 SINGLE_MS), capped at MEMBER_CAP per fine CMD
cell of step 9.

Why the cap: a template is the mean spectrum of its cell's members; beyond a
few thousand members the mean barely improves, while the populous faint main
sequence has tens of thousands per cell. Capping keeps every template
essentially as precise and saves disk (XP products are ~15 kB per star
sampled, ~24 kB raw). Members kept in a cell (the release's step-9 box,
grid_edges) are the MEMBER_CAP with the smallest hash_u64(source_id, CAP_SEED)
(xpob.holdout.cap_per_cell): reproducible and independent of row order.
Members outside the fit sample are mostly fainter (M_G,0 > 1.5, needed for
MS+MS secondaries) or redder (0.5-0.6) stars.

    python pipeline/07d_xp_targets.py --release r31

Output: product("xp_targets") (.npy, sorted source_ids)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                       # noqa: E402
from xpob.holdout import cap_per_cell, fine_cell, grid_edges  # noqa: E402

MEMBER_CAP = 2000
CAP_SEED = 7          # distinct from the holdout split seeds (0, 1)


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = xio.product("xp_targets", a.release)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    fit = np.load(xio.product("fit_sample", a.release))
    mask = Table.read(xio.product("ms_mask", a.release))
    print(f"member mask: {xio.product('ms_mask', a.release).name}")
    m = np.asarray(mask["SINGLE_MS"])
    sid = np.asarray(mask["source_id"], np.int64)[m]
    cell = fine_cell(np.asarray(mask["BP_RP_0"], float)[m], np.asarray(mask["M_G_0"], float)[m],
                     *grid_edges(a.release))
    inside = cell >= 0
    members = sid[cap_per_cell(sid, cell, MEMBER_CAP, CAP_SEED)]
    targets = np.union1d(fit, members)
    np.save(out, targets)
    print(f"fit sample {len(fit):,}; members {m.sum():,} ({inside.sum():,} on the grid), "
          f"kept {len(members):,} (cap {MEMBER_CAP}/cell), of which outside the fit sample "
          f"{len(np.setdiff1d(members, fit)):,}; targets {len(targets):,} -> {out}")


if __name__ == "__main__":
    main()
