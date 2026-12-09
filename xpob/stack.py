"""
Stack chunked fit tables (xpob.fit --source-ids runs of disjoint star sets with
the same configuration) into one table, sorted by source_id.

    python -m xpob.stack part00.fits part01.fits ... --out full.fits [--expect ids.npy]

Refuses unless every part has the same columns and the same header values for
the configuration keys (FITVER, GITHASH, grid, priors, the full FitConfig FITCFG, ...), the parts are
disjoint, and (with --expect) together cover exactly the expected source_ids.
Per-star results do not depend on which other stars are in a batch beyond
float32 rounding in the screens' evidence tails, so the stack equals a single run.

--same-code accepts parts fitted at different commits (GITHASH) only if
`git diff` between the first part's commit and each other one is empty for
the fitter's code (FIT_CODE: xpob.fit and every xpob module it imports); all
commits are recorded in the output header (GITHASHS).
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

SAME = ("FITTER", "FITVER", "GITHASH", "GITDIRTY", "NMS", "RELEASE", "XPFILE", "MSGRID", "TCOV", "TCOVSCL",
        "SCRSCAT", "PLXSNR", "PLXCOL", "PLXECOL", "DISTL", "SINTMS", "SECFMIN", "SIGEMIN", "EXTUNIT",
        "KMS", "KMSMS", "NITER", "MODELS", "PAIRSCR", "REFINE32", "FITCFG")   # FITCFG: the full FitConfig;
# REFINE32: the float32 refinement path that actually ran (fused_refine falls back to PyTorch without the kernels)
# xpob.fit and the xpob modules it imports (incl. lazy imports in main)
FIT_CODE = ("xpob/fit.py", "xpob/linalg.py", "xpob/refine.py", "xpob/screen.py", "xpob/kernels.py",
            "xpob/distance.py", "xpob/io.py", "xpob/astrometry.py", "xpob/provenance.py", "xpob/fitargs.py",
            "xpob/profiling.py")
ROOT = Path(__file__).resolve().parents[1]


def same_fit_code(h0, h):
    """True if the fitter's code is identical at commits h0 and h."""
    r = subprocess.run(["git", "diff", "--quiet", h0, h, "--", *FIT_CODE], cwd=ROOT)
    if r.returncode not in (0, 1):
        raise SystemExit(f"git diff {h0} {h} failed")
    return r.returncode == 0


def main():
    from astropy.table import Table, vstack
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", default=None, help=".npy of the source_ids the parts must cover")
    ap.add_argument("--same-code", action="store_true",
                    help="allow different GITHASH if the fitter's code (FIT_CODE) is identical")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    tabs = [Table.read(p) for p in a.parts]
    ref = tabs[0]
    for p, t in zip(a.parts, tabs):
        if t.colnames != ref.colnames:
            raise SystemExit(f"{p}: columns differ from {a.parts[0]}")
        for k in SAME:
            v, v0 = t.meta.get(k), ref.meta.get(k)
            if k == "GITHASH" and a.same_code and v != v0:
                if not same_fit_code(v0, v):
                    raise SystemExit(f"{p}: fitter code differs between {v0[:7]} and {v[:7]}")
                continue
            if v != v0:
                raise SystemExit(f"{p}: header {k} = {v!r}, but {v0!r} in {a.parts[0]}")
    t = vstack(tabs, metadata_conflicts="silent")
    t.sort("source_id")
    sid = np.asarray(t["source_id"], np.int64)
    if np.any(np.diff(sid) <= 0):
        raise SystemExit("parts overlap (duplicate source_ids)")
    if a.expect:
        want = np.sort(np.load(a.expect).astype(np.int64))
        if not np.array_equal(sid, want):
            raise SystemExit(f"stack has {len(sid):,} stars, expected {len(want):,} "
                             f"(missing {np.setdiff1d(want, sid).size:,})")
    t.meta = dict(ref.meta)
    t.meta.update({"SRCIDS": a.expect and Path(a.expect).name or "",
                   "NPARTS": len(a.parts), "STACKED": "xpob.stack"})
    for k in ("SRCREQ", "SRCNOXP", "SRCPLXCT"):     # --source-ids bookkeeping of xpob.fit: summed over parts
        if all(k in t_.meta for t_ in tabs):
            t.meta[k] = int(sum(t_.meta[k] for t_ in tabs))
    hashes = sorted({str(t_.meta.get("GITHASH", ""))[:7] for t_ in tabs})
    if len(hashes) > 1:
        t.meta["GITHASHS"] = ",".join(hashes)    # --same-code: fitter code identical at all
    tmp = out.with_suffix(".part.fits")
    t.write(tmp, overwrite=True)
    tmp.rename(out)
    side = {"stack": {"parts": [str(Path(p).resolve()) for p in a.parts], "n_stars": int(len(t))},
            "part_sidecars": []}
    for p in a.parts:
        js = Path(p).with_suffix(".json")
        if js.exists():
            side["part_sidecars"].append(json.loads(js.read_text()))
    out.with_suffix(".json").write_text(json.dumps(side, indent=1, default=str))
    print(f"wrote {out}: {len(t):,} stars from {len(a.parts)} parts")


if __name__ == "__main__":
    main()
