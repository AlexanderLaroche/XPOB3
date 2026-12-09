"""
Step 4: merge the per-chunk files from step 3 into one row-aligned file,
sorted by source_id (checked).

    python pipeline/04_merge_xp.py --release r31 [--in DIR] [--out FILE.h5]

Output datasets: source_id (N,), flux (N, 60), flux_error (N, 60),
flux_covariance (N, 60, 60); uncompressed float32 for fast random reads.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--in", dest="inp", default=None, help="default: the release's xp_tmp")
    ap.add_argument("--out", default=None, help="default: the release's xp_processed")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.inp = args.inp or str(xio.product("xp_tmp", args.release))
    args.out = args.out or str(xio.product("xp_processed", args.release))

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    files = sorted(Path(args.inp).glob("*.h5"))
    if any(Path(args.inp).glob("*.part")):
        raise SystemExit("unfinished .part files present; rerun step 3 first")

    sizes, L = [], None
    for fn in files:
        with h5py.File(fn, "r") as f:
            sizes.append(f["source_id"].shape[0])
            L = f["flux"].shape[1]
    N = int(np.sum(sizes))
    print(f"{len(files)} chunks, {N:,} rows")

    tmp = out.with_suffix(".h5.part")
    with h5py.File(tmp, "w") as fo:
        sid = fo.create_dataset("source_id", (N,), "int64")
        flux = fo.create_dataset("flux", (N, L), "float32")
        ferr = fo.create_dataset("flux_error", (N, L), "float32")
        cov = fo.create_dataset("flux_covariance", (N, L, L), "float32")
        s0, last = 0, -1
        for fn, n in tqdm(zip(files, sizes), total=len(files)):
            with h5py.File(fn, "r") as f:
                ids = f["source_id"][:].reshape(-1)
                if ids[0] <= last or np.any(np.diff(ids) <= 0):
                    raise SystemExit(f"{fn.name}: source_id not strictly increasing")
                last = ids[-1]
                sid[s0:s0 + n] = ids
                flux[s0:s0 + n] = f["flux"][:]
                ferr[s0:s0 + n] = f["flux_error"][:]
                cov[s0:s0 + n] = f["flux_covariance"][:]
            s0 += n
    tmp.rename(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
