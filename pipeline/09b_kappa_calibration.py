"""
Step 9b: per-colour calibration of the MS template-covariance scale kappa.

The fitter adds kappa * D_t F_t D_t to the XP covariance for MS template t
(F_t: the grid's fractional covariance, scatter + template-mean terms). A
single global kappa can under-state the scatter of hot templates, whose
members then have a median single-MS chi2 above the expected 57.3, and the
second component of a binary model absorbs the misfit.

Procedure:
  1. Fit every --every-th grid member with the release's fitter (single MS
     only) at kappa in --kappas, using the uncalibrated grid. Members are the
     stars actually in the grid's templates: <grid stem>.members.npy written
     by step 9.
  2. Per (BP-RP)_0 band of the best template's label, interpolate log kappa to
     the member median chi2_MS = 57.3 (median of chi2_58), clipped to the
     scanned range and floored at --kappa0; fill empty bands, smooth [1/4 1/2 1/4].
  3. Write the calibrated grid (product "ms_grid_cal"): the uncalibrated grid
     with both covariance terms multiplied by kappa_t / kappa0, plus a float64
     "kappa" column. The fitter keeps tcov_scale = kappa0 and applies kappa_t.

    python pipeline/09b_kappa_calibration.py --release r31 [--grid RAW.h5] [--every 50]
        [--kappas 0.02,0.05,0.1,0.2] [--out CAL.h5] [--overwrite]

Scan fits go to runs/<release>/kappa_cal/members_<grid stem>_every<K>_k<kappa>.fits
(named by grid, so a new grid never reuses another grid's scan; delete them after changing
--fit-args); the table is printed and stored in the output's metadata.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio  # noqa: E402
from xpob.holdout import apply_kappa  # noqa: E402

TARGET = 57.3                      # median of chi2 with 58 dof
EDGES = np.array([-0.6, -0.35, -0.25, -0.15, -0.1, -0.058, 0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0])
NMIN = 30                          # members per band for a calibration point


def calibrate(meds, kappas, kappa0):
    """meds (n_kappa, n_band) member median chi2 -> smoothed kappa per band."""
    lk = np.full(meds.shape[1], np.nan)
    for j in range(meds.shape[1]):
        y = meds[:, j]
        if not np.all(np.isfinite(y)):
            continue
        if y[0] <= TARGET:
            lk[j] = np.log(kappa0)
        elif y[-1] >= TARGET:
            lk[j] = np.log(kappas[-1])
        else:                                   # chi2 decreases with kappa
            lk[j] = np.interp(-TARGET, -y, np.log(kappas))
    good = np.isfinite(lk)
    if not good.any():
        raise SystemExit("no band has enough members for calibration")
    lk = np.interp(np.arange(len(lk)), np.nonzero(good)[0], lk[good])
    lk = np.convolve(np.pad(lk, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return np.maximum(np.exp(lk), kappa0)


def grid_members(raw):
    """source_ids of the stars in the grid's templates: the .members.npy file step 9 writes next to the grid."""
    side = raw.with_suffix(".members.npy")
    if not side.exists():
        raise SystemExit(f"{side} not found: step 9 writes it next to the grid")
    return np.load(side), side.name


def main():
    from astropy.table import Table
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--kappas", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--kappa0", type=float, default=0.02, help="fitter tcov_scale (FitConfig default)")
    ap.add_argument("--grid", default=None, help="uncalibrated grid (default: the release's ms_grid)")
    ap.add_argument("--fit-args", default="",
                    help="overrides of the release's fit defaults (xpob.fit FitConfig options), quoted; without them "
                         "the members are fitted like the production run")
    ap.add_argument("--out", default=None, help="default: the release's ms_grid_cal")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    from xpob.fitargs import config_from_args
    config_from_args(a.fit_args, a.release)          # FitConfig options only: fail here, not in the first scan fit
    kappas = np.array([float(k) for k in a.kappas.split(",")])
    raw = (Path(a.grid) if a.grid else xio.product("ms_grid", a.release)).resolve()
    out = Path(a.out) if a.out else xio.product("ms_grid_cal", a.release)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    scan = ROOT / f"runs/{a.release}/kappa_cal"
    scan.mkdir(parents=True, exist_ok=True)

    g = Table.read(raw)
    lab = np.asarray(g["bp_rp"], float)
    members, msrc = grid_members(raw)
    ids = scan / f"members_{raw.stem}.npy"
    np.save(ids, members)
    print(f"{len(members):,} grid members ({msrc}); every {a.every}th is fitted", flush=True)
    meds = np.full((len(kappas), len(EDGES) - 1), np.nan)
    counts = np.zeros(len(EDGES) - 1, int)
    for i, k in enumerate(kappas):
        f = scan / f"members_{raw.stem}_every{a.every}_k{k:g}.fits"
        if not f.exists():
            cmd = [sys.executable, "-W", "ignore", "-m", "xpob.fit", "--release", a.release,
                   "--ms-grid", str(raw), "--source-ids", str(ids),
                   "--every", str(a.every), "--tcov-scale", str(k), "--out", str(f),
                   "--models", "ms", "--marg-labels", "false"] + shlex.split(a.fit_args)   # only ms_chi2/ms_idx are used
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
        t = Table.read(f)
        x2 = np.asarray(t["ms_chi2"], float)
        b = np.digitize(lab[np.maximum(np.asarray(t["ms_idx"]), 0)], EDGES) - 1
        for j in range(len(EDGES) - 1):
            m = (b == j) & np.isfinite(x2) & (np.asarray(t["ms_idx"]) >= 0)
            counts[j] = m.sum()
            if m.sum() >= NMIN:
                meds[i, j] = np.median(x2[m])
    kband = calibrate(meds, kappas, a.kappa0)
    print(f"{'(BP-RP)_0 band':>18s} {'n':>6s} " + " ".join(f"k={k:<6g}" for k in kappas) + " kappa")
    for j in range(len(EDGES) - 1):
        print(f"  [{EDGES[j]:+.3f},{EDGES[j + 1]:+.3f}) {counts[j]:6d} "
              + " ".join(f"{v:8.1f}" for v in meds[:, j]) + f" {kband[j]:.3f}")

    # the full-precision band values (the header card KAPBANDS is rounded to 4 decimals)
    t = apply_kappa(g, {"KAPBANDS": kband, "KAPEDGES": EDGES, "KAPPA0": a.kappa0})
    kt = np.asarray(t["kappa"])
    t.meta.update({"KAPPA0": a.kappa0, "KAPCAL": "per-colour, step 09b", "KAPEVERY": a.every,
                   "KAPSCAN": a.kappas, "KAPBANDS": ",".join(f"{k:.4f}" for k in kband),
                   "KAPEDGES": ",".join(f"{e:g}" for e in EDGES), "RAWGRID": raw.name,
                   "KAPMEMB": msrc, "KAPNMEMB": int(len(members)), "KAPFITAR": a.fit_args or "none"})
    t.write(out, serialize_meta=True, compression="lzf", chunks=True, overwrite=a.overwrite)
    print(f"wrote {out}: kappa {kt.min():.3f}-{kt.max():.3f} (fitter tcov_scale must stay {a.kappa0})")


if __name__ == "__main__":
    main()
