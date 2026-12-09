"""
Archive path of steps 1, 7b and 7g (network; Gaia archive login from ../.gaia_credentials or GAIA_USER /
GAIA_PASSWORD): re-fetch N random stars of a release's candidate metadata with step 7b's fetch_metadata
(the function 7g also uses, on the step-1 query of pipeline/01_query_gaia.py) and compare every column with
the stored table.

    python tests/test_archive_fetch.py --release r31 [--n 2000] [--work runs/test_archive_fetch]
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from xpob import io as xio      # noqa: E402

b7 = importlib.import_module("07b_candidates")


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--work", default=str(ROOT / "runs/test_archive_fetch"))
    a = ap.parse_args()
    p = xio.product("xp_metadata_candidates", a.release)
    with h5py.File(p) as f:
        sid = f["__astropy_table__"]["source_id"][:].astype(np.int64)
    ids = np.sort(np.random.default_rng(a.seed).choice(sid, min(a.n, len(sid)), replace=False))
    ref = xio.subset_rows(xio.read_table(p), ids)
    rel = xio.RELEASES[a.release]
    t = b7.fetch_metadata(ids, a.work, ref, (rel["plx_col"], rel["plx_err_col"]), workers=1)
    bad = []
    for c in ref.colnames:
        if c not in t.colnames:
            bad.append((c, "missing"))
            continue
        x, y = np.asarray(t[c]), np.asarray(ref[c])
        if x.dtype.kind in "SU" or y.dtype.kind in "SU":
            eq = np.char.strip(x.astype(str)) == np.char.strip(y.astype(str))
        elif x.dtype.kind == "f" or y.dtype.kind == "f":
            eq = np.isclose(x.astype(float), y.astype(float), rtol=1e-9, atol=0, equal_nan=True)
        else:
            eq = x == y
        if not eq.all():
            bad.append((c, int((~eq).sum())))
    print(f"{len(t)} stars re-fetched; {len(ref.colnames) - len(bad)} of {len(ref.colnames)} columns equal")
    if bad:
        print("differ:", bad)
        sys.exit(1)
    print("archive fetch test passed")


if __name__ == "__main__":
    main()
