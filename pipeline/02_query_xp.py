"""
Step 2: extract the XP continuous-spectrum coefficients of the step-1 stars
from the local Gaia DR3 mirror, one parquet chunk per archive file.

    python pipeline/02_query_xp.py --release r31 [--workers 8]

Input:  $XPOB_GAIA_MIRROR/gdr3/Spectroscopy/xp_continuous_mean_spectrum/*.csv.gz (the ESA CDN files)
        the candidates of step 7b (product "candidates")
Output: <release xp_chunks>/<range>.parquet   (existing chunks are skipped)

Archive files are named by their HEALPix level-8 range, so the candidates of
a file are known in advance. The raw chunks cost ~24 kB per star; step 2b
extracts and samples the XP targets in one pass without them, reusing this
step's reader (and any chunks that exist).
"""

import argparse
import gc
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio      # noqa: E402
SPEC_DIR = xio.gaia_mirror("Spectroscopy", "xp_continuous_mean_spectrum")   # $XPOB_GAIA_MIRROR (xpob.io.gaia_mirror)
OUT_DIR = None                  # set from --release in main()
ARRAY_COLS = ["bp_coefficients", "rp_coefficients", "bp_coefficient_errors",
              "rp_coefficient_errors", "bp_coefficient_correlations",
              "rp_coefficient_correlations"]
SCALAR_COLS = ["bp_n_parameters", "rp_n_parameters",
               "bp_standard_deviation", "rp_standard_deviation"]

_source_ids = None


def _init(source_ids, out_dir):
    global _source_ids, OUT_DIR
    _source_ids, OUT_DIR = source_ids, out_dir


def file_ids(fn, ids):
    """Requested source_ids inside an archive file's HEALPix-8 range."""
    lo, hi = (int(x) for x in fn.name.split("_")[-1].split(".")[0].split("-"))
    hp8 = ids >> 43                    # source_id = HEALPix12 * 2^35; level 8 = 12 - 4
    return ids[(hp8 >= lo) & (hp8 <= hi)]


def extract_rows(fn, want):
    """
    Rows of archive file `fn` whose source_id is in the set `want`, as a polars
    DataFrame (source_id, coefficient arrays as lists, scalars), or None.

    Streams the file and keeps only lines whose leading source_id is wanted
    (~1-2% of rows), so memory stays small whatever the file size
    (reading whole files takes 5-20 GB per worker). Only the kept lines are parsed.
    """
    import io
    import polars as pl
    header, keep = None, []
    with gzip.open(fn, "rb") as f:
        for line in f:
            if line.startswith(b"#"):
                continue
            if header is None:
                header = line
                assert header.split(b",", 1)[0].strip() == b"source_id", fn.name
                continue
            if int(line[:line.index(b",")]) in want:
                keep.append(line)
    if not keep:
        return None
    df = pl.read_csv(io.BytesIO(header + b"".join(keep)),
                     columns=["source_id"] + ARRAY_COLS + SCALAR_COLS,
                     null_values=["null", "NULL", ""], ignore_errors=True)

    def parse(col):                                    # "[a, b, ...]" -> list of floats
        return [np.fromstring(x[1:-1], sep=",").tolist() for x in df[col]]
    return pl.DataFrame({"source_id": df["source_id"],
                         **{c: parse(c) for c in ARRAY_COLS},
                         **{c: df[c] for c in SCALAR_COLS}})


def process_file(fn):
    """Keep the rows of one archive file that are in step 1; write a parquet chunk."""
    import polars as pl
    fid = fn.name.split("_")[-1].split(".")[0]
    out = OUT_DIR / f"{fid}.parquet"
    if len(file_ids(fn, _source_ids)) == 0:
        return None
    df = extract_rows(fn, set(file_ids(fn, _source_ids).tolist()))
    if df is None:
        return None

    df.write_parquet(out.with_suffix(".parquet.tmp"), compression="zstd",
                                 row_group_size=10000, statistics=True)
    out.with_suffix(".parquet.tmp").rename(out)       # atomic: no partial chunks on a crash
    gc.collect()
    return out


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = xio.product("xp_chunks", args.release)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = np.sort(np.asarray(Table.read(xio.product("candidates", args.release))["source_id"]).astype(np.int64))
    files = sorted(SPEC_DIR.glob("XpContinuousMeanSpectrum_??????-??????.csv.gz"))
    todo = [f for f in files
            if not (out_dir / (f.name.split("_")[-1].split(".")[0] + ".parquet")).exists()]
    print(f"{len(files)} archive files, {len(todo)} to process")

    from tqdm import tqdm
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(ids, out_dir)) as ex:
        futs = {ex.submit(process_file, f): f for f in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), mininterval=30):
            try:
                fut.result()
            except Exception as e:                     # rerun resumes from missing chunks
                print(f"FAILED {futs[fut].name}: {e!r}", flush=True)
    print("done")
    missing = [f.name for f in files
               if not (out_dir / (f.name.split("_")[-1].split(".")[0] + ".parquet")).exists()
               and len(file_ids(f, ids))]
    if missing:
        raise SystemExit(f"{len(missing)} archive files with candidates have no chunk "
                         f"(e.g. {missing[0]}); rerun to resume")


if __name__ == "__main__":
    main()
