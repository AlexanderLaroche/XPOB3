"""
Step 11: empirical false-positive null from held-out MS members.

  1. Split the release's single-MS template members (step 8 SINGLE_MS with
     XP spectra) into halves A / B, stratified by step 9's fine CMD cells and
     keyed by a hash of source_id (xpob.holdout.split_halves; reproducible
     for a --seed).
  2. Build the MS grid from A only (step 9 with --members) and apply the
     FULL grid's per-colour kappa from step 9b (its KAPBANDS; not a
     recalibration on A), so the null sees the same covariance model as the
     production fits.
  3. Fit B members with the A grid and the release's fit defaults (xpob.fit
     --source-ids): every K-th member so that at most --max-fit (400k) are
     fitted.

FP(T | bin) = fraction of B members detected as MS+MS (xpob.holdout.detected:
best == msms, log10 Z_MSMS/Z_MS > T, GOF p >= 1e-3, secondary flux share >=
0.1); see pipeline/13_thresholds.py. This is an UPPER bound on the fitter's
false positives: members still include unresolved binaries.

    python pipeline/11_holdout_null.py --release r31 [--seed 0]

Outputs (nothing existing is overwritten), in runs/<release>/holdout_s<seed>/:
    members_{A,B}.npy
    ms_grid_holdA.h5       (raw A grid)
    ms_grid_holdA_cal.h5   (with kappa)
    null.fits              (fit table of B)
(--run-dir overrides the directory, e.g. for tests.)
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                       # noqa: E402
from xpob.holdout import apply_kappa, grid_edges, run_paths, split_halves  # noqa: E402


def main():
    import h5py
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=None,
                    help="fit every K-th B member (default: enough to fit about --max-fit)")
    ap.add_argument("--max-fit", type=int, default=400_000,
                    help="cap on fitted B members (>=3000 per colour bin certifies FP 1e-3)")
    ap.add_argument("--kappa-from", default=None,
                    help="calibrated grid whose KAPBANDS to apply (default: the release's ms_grid_cal)")
    ap.add_argument("--run-dir", default=None, help="override the output directory (tests)")
    ap.add_argument("--fit-args", default="",
                    help="overrides of the release's fit defaults (xpob.fit FitConfig options), quoted; without them "
                         "the null is fitted like the real stars")
    a = ap.parse_args()
    from xpob.fitargs import config_from_args
    config_from_args(a.fit_args, a.release)          # FitConfig options only: fail before the split and grid
    P = run_paths(a.release, a.seed, a.run_dir)
    P["run"].mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-u", "-W", "ignore"]

    # 1. split (members = SINGLE_MS stars with XP spectra, as step 9 uses)
    if not P["B"].exists():
        mask = Table.read(xio.product("ms_mask", a.release))
        m = np.asarray(mask["SINGLE_MS"])
        with h5py.File(xio.product("xp_processed", a.release), "r") as f:
            m &= np.isin(np.asarray(mask["source_id"], np.int64), f["source_id"][:])
        sid = np.asarray(mask["source_id"], np.int64)[m]
        in_a = split_halves(sid, np.asarray(mask["BP_RP_0"], float)[m],
                            np.asarray(mask["M_G_0"], float)[m], *grid_edges(a.release), seed=a.seed)
        np.save(P["A"], np.sort(sid[in_a]))
        np.save(P["B"], np.sort(sid[~in_a]))
        print(f"split {len(sid):,} members: A {in_a.sum():,}, B {(~in_a).sum():,}", flush=True)

    # 2. grid from A, with the full grid's kappa calibration
    if not P["grid"].exists():
        subprocess.run(py + [str(ROOT / "pipeline/09_ms_grid.py"), "--release", a.release,
                             "--members", str(P["A"]), "--out", str(P["grid"])], cwd=ROOT, check=True)
    if not P["grid_cal"].exists():
        raw = Table.read(P["grid"])
        cal = Table.read(a.kappa_from or xio.product("ms_grid_cal", a.release))
        cal_meta = cal.meta
        if "KAPBANDS" not in cal_meta:
            # a flat-kappa grid without 09b's band cards (kappa the same everywhere)
            k = np.unique(np.asarray(cal["kappa"], float))
            if len(k) != 1:
                raise SystemExit(f"{cal_meta.get('RAWGRID', 'calibrated grid')}: no KAPBANDS and kappa not flat")
            cal_meta = {"KAPBANDS": f"{float(k[0])!r},{float(k[0])!r}", "KAPEDGES": "-1,0,1",
                        "KAPPA0": cal_meta.get("KAPPA0", k[0])}
        t = apply_kappa(raw, cal_meta)
        t.meta["HOLDSEED"] = a.seed
        t.write(P["grid_cal"], serialize_meta=True, compression="lzf", chunks=True)
        print(f"wrote {P['grid_cal']}: kappa {t['kappa'].min():.3f}-{t['kappa'].max():.3f}", flush=True)

    # 3. fit B with the A grid
    every = a.every or max(1, int(np.ceil(len(np.load(P["B"])) / a.max_fit)))
    out = P["null"]
    if out.exists():
        print(f"{out} exists; skipped")
        return
    subprocess.run(py + ["-m", "xpob.fit", "--release", a.release, "--ms-grid", str(P["grid_cal"]),
                         "--source-ids", str(P["B"]), "--every", str(every), "--out", str(out)]
                   + shlex.split(a.fit_args), cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
