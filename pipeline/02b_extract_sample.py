"""
Step 2b: XP extraction and sampling in one pass, for the step-7d targets
(and, with --targets, the member-only stars of step 7g or the members without
spectra of step 8c): per archive file, keep the targets' lines (step 2's
extract_rows), sample them onto the 60-pixel grid with full covariance
(step 3's sample_rows) and write <xp_tmp>/<range>.h5 (step 3's format and
atomic write). Step 4 then merges as usual.

Why one pass: the raw coefficient chunks of step 2 cost ~24 kB per star
and are only an intermediate. Files that already have a step-2 chunk are
read from the chunk instead of the archive.

Run it on the machine that holds the archive mirror (step 2's SPEC_DIR); no GPU needed.

    python pipeline/02b_extract_sample.py --release r31 [--workers 8] [--limit N]
        [--targets IDS.npy --out DIR]

Resumable: files whose output exists are skipped. Exits non-zero if any file
with targets has no output.
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                      # one BLAS thread per worker

import argparse
import gc
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                       # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EXTRACT = _load("xp_extract", "02_query_xp.py")
SAMPLE = _load("xp_sample", "03_process_xp.py")
_targets = _chunks = _out = None


def _init(targets, chunk_dir, out_dir):
    global _targets, _chunks, _out
    _targets, _chunks, _out = targets, chunk_dir, out_dir


def process_file(fn):
    """One archive file -> <out>/<range>.h5 for its targets; (name, n) or None."""
    import polars as pl
    fid = fn.name.split("_")[-1].split(".")[0]
    out = _out / f"{fid}.h5"
    want = EXTRACT.file_ids(fn, _targets)
    if len(want) == 0 or out.exists():
        return None
    chunk = _chunks / f"{fid}.parquet"
    if chunk.exists():                     # extracted earlier (superset): filter it
        df = pl.read_parquet(chunk).filter(pl.col("source_id").is_in(want.tolist()))
    else:
        df = EXTRACT.extract_rows(fn, set(want.tolist()))
    if df is None or len(df) == 0:
        return None
    sid, flux, ferr, cov = SAMPLE.sample_rows(df.sort("source_id"))
    SAMPLE.write_h5(out, sid, flux, ferr, cov)
    gc.collect()
    return out.name, len(sid)


def main():
    from tqdm import tqdm
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N archive files (tests)")
    ap.add_argument("--out", default=None, help="default: the release's xp_tmp")
    ap.add_argument("--targets", default=None, help=".npy of source_ids (default: the release's xp_targets)")
    a = ap.parse_args()
    targets = np.load(a.targets if a.targets else xio.product("xp_targets", a.release))
    out = Path(a.out) if a.out else xio.product("xp_tmp", a.release)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(EXTRACT.SPEC_DIR.glob("XpContinuousMeanSpectrum_??????-??????.csv.gz"))[:a.limit]
    todo = [f for f in files if len(EXTRACT.file_ids(f, targets))
            and not (out / (f.name.split("_")[-1].split(".")[0] + ".h5")).exists()]
    print(f"{len(targets):,} targets; {len(files)} archive files, {len(todo)} to do "
          f"with {a.workers} workers", flush=True)
    n_stars = 0
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(targets, xio.product("xp_chunks", a.release), out)) as ex:
        futs = {ex.submit(process_file, f): f for f in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), mininterval=60):
            try:
                r = fut.result()
                n_stars += r[1] if r else 0
            except Exception as e:
                print(f"FAILED {futs[fut].name}: {e!r}", flush=True)
    missing = [f.name for f in files if len(EXTRACT.file_ids(f, targets))
               and not (out / (f.name.split("_")[-1].split(".")[0] + ".h5")).exists()]
    print(f"done: {n_stars:,} stars sampled this run", flush=True)
    if missing:
        raise SystemExit(f"{len(missing)} files with targets have no output (e.g. {missing[0]}); rerun")


if __name__ == "__main__":
    main()
