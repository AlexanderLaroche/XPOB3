"""
Step 4b: merge an add-on set of sampled XP spectra (step 2b --targets --out, e.g.
the members without spectra of step 8c) into an existing merged file, writing a NEW file. Both
inputs are sorted by source_id and disjoint (checked); the output is the
row-aligned, source_id-sorted union, written in blocks (bounded RAM).

    python pipeline/04b_merge_addon.py --base data/xp_data/xp_processed.h5 \\
        --addon data/xp_data/tmp_processed_addon \\
        --out data/xp_data/xp_processed_with_addon.h5
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

KEYS = ("flux", "flux_error", "flux_covariance")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--addon", required=True, help="directory of step-2b .h5 files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=50_000)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    adir = Path(a.addon)
    if any(adir.glob("*.part")):
        raise SystemExit("unfinished .part files in the add-on directory")

    # add-on: small enough (~0.5M x 60 x 60 float32 = 7.7 GB) to read whole
    files = sorted(adir.glob("*.h5"))
    parts = {k: [] for k in ("source_id",) + KEYS}
    for fn in tqdm(files, desc="read add-on"):
        with h5py.File(fn, "r") as f:
            for k in parts:
                parts[k].append(f[k][:].reshape(-1) if k == "source_id" else f[k][:])
    add = {k: np.concatenate(v) for k, v in parts.items()}
    o = np.argsort(add["source_id"], kind="stable")
    add = {k: v[o] for k, v in add.items()}
    if np.any(np.diff(add["source_id"]) <= 0):
        raise SystemExit("add-on source_ids not unique")

    with h5py.File(a.base, "r") as fb:
        bsid = fb["source_id"][:]
        if np.any(np.diff(bsid) <= 0):
            raise SystemExit("base not strictly sorted")
        if np.isin(add["source_id"], bsid).any():
            raise SystemExit("add-on overlaps the base")
        L = fb["flux"].shape[1]
        nb, na = len(bsid), len(add["source_id"])
        N = nb + na
        # final position of every base / add-on row
        pos_a = np.searchsorted(bsid, add["source_id"]) + np.arange(na)
        is_add = np.zeros(N, bool)
        is_add[pos_a] = True
        pos_b = np.flatnonzero(~is_add)
        print(f"base {nb:,} + add-on {na:,} = {N:,}", flush=True)
        tmp = out.with_suffix(".h5.part")
        with h5py.File(tmp, "w") as fo:
            sid = fo.create_dataset("source_id", (N,), "int64")
            ds = {"flux": fo.create_dataset("flux", (N, L), "float32"),
                  "flux_error": fo.create_dataset("flux_error", (N, L), "float32"),
                  "flux_covariance": fo.create_dataset("flux_covariance", (N, L, L), "float32")}
            out_sid = np.empty(N, np.int64)
            out_sid[pos_b] = bsid
            out_sid[pos_a] = add["source_id"]
            if np.any(np.diff(out_sid) <= 0):
                raise SystemExit("merged source_id not strictly increasing")
            sid[:] = out_sid
            # stream: output blocks; fill from the base (contiguous runs) and the add-on
            for o0 in tqdm(range(0, N, a.block), desc="write"):
                o1 = min(o0 + a.block, N)
                m_add = is_add[o0:o1]
                b_lo = o0 - np.sum(is_add[:o0])            # base rows before this block
                b_hi = b_lo + np.sum(~m_add)
                a_lo = o0 - b_lo
                a_hi = a_lo + np.sum(m_add)
                for k in KEYS:
                    blk = np.empty((o1 - o0,) + ds[k].shape[1:], np.float32)
                    if b_hi > b_lo:
                        blk[~m_add] = fb[k][b_lo:b_hi]
                    if a_hi > a_lo:
                        blk[m_add] = add[k][a_lo:a_hi]
                    ds[k][o0:o1] = blk
        tmp.rename(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
