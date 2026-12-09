"""
Step 8c: step-8 template members that have no XP spectrum in the release's xp_processed.

Step 9 silently drops members without spectra, so the grid would lose them. The list goes to an
XP add-on (step 2b for extra targets, merged with step 4b) before step 9 runs.

Only members step 7d would have targeted count: SINGLE_MS stars inside the release's grid box, capped at
MEMBER_CAP per fine cell by the same hash ranking as 7d. Of those, the list keeps the ones step 9 would
use: E_param below ms_grid_emax.

    python pipeline/08c_members_without_xp.py MASK --release r31 [--out MASK_STEM.noxp.npy]
        [--xp FILE.h5 ...] [--queued IDS.npy ...]

--xp: spectra files to check against (default: the release's xp_processed). --queued: source_id lists
already queued for an add-on, counted as covered ("spectrum exists or is queued").

Writes the sorted source_ids (.npy, int64) and prints the count; exit status 0 either way.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.holdout import cap_per_cell, fine_cell, grid_edges  # noqa: E402
from xpob.tables import lookup, read_columns  # noqa: E402


def _load(name, file):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def capped_members(sid, c, mg, cap, seed, release):
    """The 7d selection: per step-9 fine cell of the release's box, the `cap` members with the smallest
    hash_u64(sid, seed). Sorted source_ids."""
    cell = fine_cell(c, mg, *grid_edges(release))
    return np.sort(sid[cap_per_cell(sid, cell, cap, seed)])


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mask")
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--out", default=None)
    ap.add_argument("--xp", nargs="+", default=None, help="spectra files (default: the release's xp_processed)")
    ap.add_argument("--queued", nargs="+", default=[], help=".npy source_id lists already queued for 2b")
    a = ap.parse_args()
    mask = Path(a.mask)
    out = Path(a.out) if a.out else mask.with_suffix(".noxp.npy")
    flag = "SINGLE_MS"
    t = read_columns(mask, ["source_id", flag, "BP_RP_0", "M_G_0"])
    s7d = _load("step7d", "07d_xp_targets.py")
    m = np.asarray(t[flag])
    sid = capped_members(np.asarray(t["source_id"], np.int64)[m], np.asarray(t["BP_RP_0"], float)[m],
                         np.asarray(t["M_G_0"], float)[m], s7d.MEMBER_CAP, s7d.CAP_SEED, a.release)
    print(f"{m.sum():,} members, {len(sid):,} within the 7d cap ({s7d.MEMBER_CAP}/cell)")
    emax = xio.RELEASES[a.release]["ms_grid_emax"]
    ext = read_columns(xio.product("extinction_params", a.release), ["source_id", "E_param"])
    sel = lookup(ext, sid, "E_param", fill=np.inf) < emax
    covered = []
    for x in (a.xp or [xio.product("xp_processed", a.release)]):
        with h5py.File(x, "r") as f:
            covered.append(f["source_id"][:])
        print(f"  spectra: {Path(x).name} ({len(covered[-1]):,})")
    for q in a.queued:
        covered.append(np.load(q))
        print(f"  queued: {Path(q).name} ({len(covered[-1]):,})")
    members = sid[sel]
    missing = np.sort(members[~np.isin(members, np.concatenate(covered))])
    np.save(out, missing)
    print(f"{mask.name}: {len(members):,} capped members with E < {emax}; {len(missing):,} without XP spectra{' or queued' if a.queued else ''} -> {out}")


if __name__ == "__main__":
    main()
