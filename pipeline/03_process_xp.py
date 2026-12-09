"""
Step 3: sample every star's XP coefficients onto the 60-pixel grid
(392-982 nm, 10 nm) with full covariance, one HDF5 file per input chunk.

    python pipeline/03_process_xp.py --release r31 [--workers 10] [--out DIR]

Input:  <release xp_chunks>/*.parquet          (step 2)
Output: <out>/<chunk>.h5 with source_id, flux, flux_error, flux_covariance
        in units of 1e-18 W m^-2 nm^-1 (float32).
Resumable: chunks whose output already exists are skipped (files are written
to a temporary name and renamed when complete).
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                      # one BLAS thread per worker

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.io import FLUX_SCALE, SAMPLING  # noqa: E402

COLUMNS = ["bp_coefficients", "rp_coefficients", "bp_n_parameters", "rp_n_parameters",
           "bp_coefficient_errors", "rp_coefficient_errors",
           "bp_coefficient_correlations", "rp_coefficient_correlations",
           "bp_standard_deviation", "rp_standard_deviation"]

_sampler = None


def sample_rows(df):
    """XP coefficients (polars DataFrame as written by step 2) -> source_id,
    flux, flux_error, flux_covariance on SAMPLING (float32, FLUX_SCALE units)."""
    global _sampler
    from xpob.xpsampler import XPSampler
    warnings.simplefilter("ignore")
    if _sampler is None:
        _sampler = XPSampler(SAMPLING, flux_scale=FLUX_SCALE)
    cols = {c: df[c].to_numpy() for c in COLUMNS}
    sid = df["source_id"].to_numpy()
    n, L = len(sid), len(SAMPLING)
    flux = np.empty((n, L), np.float32)
    ferr = np.empty((n, L), np.float32)
    cov = np.empty((n, L, L), np.float32)
    for i in range(n):
        flux[i], ferr[i], cov[i] = _sampler.sample(*(cols[c][i] for c in COLUMNS))
    return sid, flux, ferr, cov


def write_h5(out_path, sid, flux, ferr, cov):
    """Atomic write of one sampled chunk (temporary name, then rename)."""
    n, L = len(sid), len(SAMPLING)
    tmp = out_path.with_suffix(".h5.part")
    with h5py.File(tmp, "w") as h5:
        h5.create_dataset("source_id", data=sid)
        h5.create_dataset("flux", data=flux, compression="lzf")
        h5.create_dataset("flux_error", data=ferr, compression="lzf")
        h5.create_dataset("flux_covariance", data=cov, chunks=(min(8, n), L, L),
                          compression="lzf")
    tmp.rename(out_path)


def process_chunk(in_path, out_path):
    import polars as pl
    sid, flux, ferr, cov = sample_rows(pl.read_parquet(in_path))
    write_h5(out_path, sid, flux, ferr, cov)
    return out_path.name, len(sid)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=None, help="default: the release's xp_tmp")
    ap.add_argument("--limit", type=int, default=None, help="process only N chunks")
    args = ap.parse_args()

    out = Path(args.out) if args.out else xio.product("xp_tmp", args.release)
    out.mkdir(parents=True, exist_ok=True)
    chunks = sorted(xio.product("xp_chunks", args.release).glob("*.parquet"))[:args.limit]
    todo = [c for c in chunks if not (out / (c.stem + ".h5")).exists()]
    print(f"{len(chunks)} chunks, {len(chunks) - len(todo)} already done, "
          f"{len(todo)} to process with {args.workers} workers", flush=True)

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_chunk, c, out / (c.stem + ".h5")): c for c in todo}
        for fut in as_completed(futs):
            done += 1
            try:
                name, n = fut.result()
                if done % 50 == 0 or done == len(todo):
                    print(f"[{done}/{len(todo)}] {name}: {n} rows", flush=True)
            except Exception as e:                       # keep going; rerun resumes
                print(f"FAILED {futs[fut].name}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
