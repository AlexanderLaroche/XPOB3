"""
Acceptance checks: this code must reproduce the products of a reference run of the same release.

    python tests/acceptance.py fit      --ref-fit FIT.fits [--n 5000 | --ids IDS.npy] [--ms-grid GRID.h5]
    python tests/acceptance.py select   --ref-fit FIT.fits --ref-select SELECT.fits --gof-ref REF.npz
                                        --thresholds THRESHOLDS.json
    python tests/acceptance.py holdout  --release r31 --null NULL.fits --inject INJECT.fits
                                        --ref-thresholds THRESHOLDS.json --ref-gof REF.npz

fit      fits a sample of the reference table's stars (GPU; --gpu-lock FILE to share the device) and compares
         every column the two tables share. --ms-grid: the grid the reference used, if not the release's
         (e.g. a held-out half-A grid, to check the step-11 null).
select   runs xpob.select on the reference fit table and compares every column with the reference selection.
holdout  runs steps 13 and 14 on the reference null and injection tables and compares the thresholds
         (colour bins, T*, false-positive and completeness curves) and the GOF reference arrays. Rows of the
         injection table whose `truth` column (if it has one) is not "msms" are left out.

Columns are compared with tests/compare_tables.py (default: exact equality). Against the r31 run, fit checks
need --ignore ms_lnZ_model,ms_mass_out,msms_lnZ_model,msms_mass_out since fitter 1.1.0 (the first-stage
seeds no longer count twice in the evidence; r31 ran the old sum). Since fitter 1.3.0 (speed-ups, not bit
for bit) the fit check is a tolerance check, e.g.
    --rtol 1e-4 --atol 1e-4 --max-frac 0.001 --ignore s_scan,ms_rank,msms_rank,ms_lnZ_offset,msms_lnZ_offset
(s_scan and the ranks name one of several candidates with the same solution; the lnZ offsets are a refined
lnZ minus a float32 screen value ~ y2 / 2 and move by ~0.1 under 1e-7 input changes: tests/fit_regression.py). Work files go to
runs/acceptance/ (--work). Exit status 1 if a check fails.
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from compare_tables import compare, report      # noqa: E402

PY = [sys.executable, "-u", "-W", "ignore"]


def run(cmd, lock=None):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    subprocess.run((["flock", lock] if lock else []) + cmd, cwd=ROOT, check=True)


def rows_of(path, ids):
    """Rows of a (large) FITS table for the given sorted source ids, as a Table."""
    from astropy.io import fits
    from astropy.table import Table
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        sid = np.asarray(d["source_id"], np.int64)
        o = np.argsort(sid, kind="stable")
        j = o[np.searchsorted(sid[o], ids)]
        assert np.array_equal(sid[j], ids), "ids not in the reference table"
        return Table({c: np.asarray(d[c][j]) for c in d.names}), dict(h[1].header)


def check_fit(a):
    from astropy.io import fits
    from astropy.table import Table
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if a.ids:
        ids = np.sort(np.load(a.ids).astype(np.int64))
    else:
        sid = np.asarray(fits.getdata(a.ref_fit, 1)["source_id"], np.int64)
        ids = np.sort(np.random.default_rng(a.seed).choice(sid, min(a.n, len(sid)), replace=False))
    ref, hdr = rows_of(a.ref_fit, ids)
    tag = a.tag
    if a.fit_args and tag == "fit":           # an existing default fit must not stand in for these options
        tag = "fit_" + "".join(ch if ch.isalnum() else "_" for ch in a.fit_args.strip()).strip("_")
    ids_f, out = work / f"{tag}_ids.npy", work / f"{tag}.fits"
    np.save(ids_f, ids)
    if not out.exists():
        run(PY + ["-m", "xpob.fit", "--release", hdr["RELEASE"], "--source-ids", ids_f, "--out", out]
            + (["--ms-grid", a.ms_grid] if a.ms_grid else []) + shlex.split(a.fit_args or ""), a.gpu_lock)
    new = Table.read(out)
    nsid = np.asarray(new["source_id"], np.int64)   # the fit writes stars in metadata order, not sorted
    assert np.array_equal(np.sort(nsid), ids), "the fit did not return the sample"
    new = new[np.argsort(nsid, kind="stable")]
    print(f"fit: {len(new):,} stars, {out} vs {a.ref_fit}")
    rows = compare(new, ref, rtol=a.rtol, atol=a.atol)
    ign = set(filter(None, (a.ignore or "").split(",")))
    if ign:
        print("  ignored (known changes since the reference):")
        report([r for r in rows if r[0] in ign], len(new))
        print("  checked:")
    return report([r for r in rows if r[0] not in ign], len(new), a.max_frac)


def check_select(a):
    from astropy.table import Table
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "select.fits"
    if not out.exists():
        run(PY + ["-m", "xpob.select", a.ref_fit, "--out", out, "--gof-ref", a.gof_ref,
                  "--thresholds", a.thresholds])
    new, ref = Table.read(out), Table.read(a.ref_select)
    print(f"select: {len(new):,} stars, {out} vs {a.ref_select}")
    missing = [c for c in ref.colnames if c not in new.colnames]
    if missing:
        print("  reference columns not produced:", missing)
    return report(compare(new, ref, rtol=a.rtol, atol=a.atol), len(new)) and len(new) == len(ref) and not missing


def check_holdout(a):
    from astropy.table import Table
    H = Path(a.work) / "holdout"
    H.mkdir(parents=True, exist_ok=True)
    if not (H / "null.fits").exists():
        (H / "null.fits").symlink_to(Path(a.null).resolve())
    if not (H / "inject.fits").exists():
        t = Table.read(a.inject)
        if "truth" in t.colnames:
            t = t[np.char.strip(np.asarray(t["truth"]).astype(str)) == "msms"]
            t.remove_column("truth")
        t.write(H / "inject.fits")
    for step, out in (("13_thresholds.py", "thresholds.json"), ("14_gof_reference.py", "gof_ref.npz")):
        if not (H / out).exists():
            run(PY + [f"pipeline/{step}", "--release", a.release, "--run-dir", H])
    new, ref = json.loads((H / "thresholds.json").read_text()), json.loads(Path(a.ref_thresholds).read_text())
    ok = all(new[k] == ref[k] for k in ("colour_bins", "G_bins", "T_grid"))
    ok &= all(new["criteria"][k] == ref["criteria"][k] for k in ("gof_min", "gof", "secfrac_min", "models"))
    same = new["models"]["msms"] == ref["models"]["msms"]
    print(f"thresholds: bins and criteria {'identical' if ok else 'DIFFER'}; per-bin T*, false-positive and "
          f"completeness curves {'identical' if same else 'DIFFER'}")
    g, r = np.load(H / "gof_ref.npz"), np.load(a.ref_gof)
    keys = [k for k in r.files if not k.startswith("meta_")]
    gsame = all(k in g.files and np.array_equal(g[k], r[k]) for k in keys)
    print(f"GOF reference: {len(keys)} arrays {'identical' if gsame else 'DIFFER'}")
    return ok and same and gsame


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="check", required=True)
    for name in ("fit", "select", "holdout"):
        p = sub.add_parser(name)
        p.add_argument("--work", default=str(ROOT / "runs/acceptance"))
        p.add_argument("--rtol", type=float, default=0.0)
        p.add_argument("--atol", type=float, default=0.0)
        if name == "fit":
            p.add_argument("--ref-fit", required=True)
            p.add_argument("--n", type=int, default=5000)
            p.add_argument("--seed", type=int, default=20261130)
            p.add_argument("--ids", default=None, help=".npy of source ids to fit instead of a random sample")
            p.add_argument("--ms-grid", default=None)
            p.add_argument("--tag", default="fit", help="name of the work files")
            p.add_argument("--gpu-lock", default=None)
            p.add_argument("--fit-args", default=None,
                           help="extra xpob.fit options, e.g. '--fused-screen 1 --fused-refine 1' (the work "
                                "files get a tag of their own unless --tag is given)")
            p.add_argument("--max-frac", type=float, default=0.0,
                           help="fraction of rows allowed to differ per column")
            p.add_argument("--ignore", default=None,
                           help="comma-separated columns left out of the check (known changes since the "
                                "reference); their differences are still printed")
        elif name == "select":
            p.add_argument("--ref-fit", required=True)
            p.add_argument("--ref-select", required=True)
            p.add_argument("--gof-ref", required=True)
            p.add_argument("--thresholds", required=True)
        else:
            p.add_argument("--release", required=True)
            p.add_argument("--null", required=True)
            p.add_argument("--inject", required=True)
            p.add_argument("--ref-thresholds", required=True)
            p.add_argument("--ref-gof", required=True)
    a = ap.parse_args()
    ok = {"fit": check_fit, "select": check_select, "holdout": check_holdout}[a.check](a)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
