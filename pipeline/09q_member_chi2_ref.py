"""
Step 9q: every template member's chi2 against its own template of a reference grid (the kappa target of step 9r).

Step 9r rebuilds the grid from fewer members and sets its per-band covariance scale kappa so that the kept
members' median chi2 per colour band equals the median the SAME members have against the reference grid: the
typical template covariance keeps the reference grid's size, only its distribution over templates changes.
For r3.3 the reference is the r3.1 grid (ms_r3p1_a10b1c3_cal, kappa 0.02 everywhere), built from the same
members.

Method: the member cache (step 9p) is summed per fine cell and merged as step 9 (xpob.gridlib.groups_of with
the release's ms_grid_nmin / ms_grid_nmin_hot / ms_grid_hot_colour), which gives each member's template in the
reference grid (the reference must have exactly these templates; checked by count and labels). Each member is
then fitted against its template with free amplitude and dE and the covariance C_i + KAPPA0 a^2 D F D, F the
calibrated reference grid's terms (which carry its kappa_t / KAPPA0, as the fitter uses them;
xpob.gridlib.member_chi2, CPU), divided by (1 - 1/n)^2 (leave one out).

    python pipeline/09q_member_chi2_ref.py --release r33 --cache CACHE.h5 --grid REF_CAL.h5 --out CHI2.npz
        [--threads 16] [--overwrite]

Defaults: the release's ms_member_cache, ms_reject_ref and ms_reject_chi2_ref (when it has them).
Output npz, row-matched to the cache: chi2, a, dE (float64; NaN where the fit failed), tmpl (template row of
the reference grid), lev (1 / count). Prints chi2 percentiles per colour band. CPU, ~20 min for 1.6M members.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import gridlib as gl  # noqa: E402
from xpob import io as xio  # noqa: E402


def release_path(rel, key, opt, what):
    """An option's path, else the release's registry entry `key`, else an error naming the option."""
    if opt:
        return Path(opt)
    if rel.get(key):
        return ROOT / rel[key]
    raise SystemExit(f"no {what}: pass it, or give the release a {key}")


def main():
    from astropy.table import Table
    from scipy.stats import chi2 as c2d
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--cache", default=None, help="member cache of step 9p (default: the release's ms_member_cache)")
    ap.add_argument("--grid", default=None, help="reference calibrated grid (default: the release's ms_reject_ref)")
    ap.add_argument("--out", default=None, help="output npz (default: the release's ms_reject_chi2_ref)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads (results do not depend on it)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rel = xio.RELEASES[a.release]
    cache = gl.cache_path(release_path(rel, "ms_member_cache", a.cache, "--cache"))
    ref_path = release_path(rel, "ms_reject_ref", a.grid, "--grid")
    out = release_path(rel, "ms_reject_chi2_ref", a.out, "--out")
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    t0 = time.time()

    def log(s):
        print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)

    T = gl.member_table(cache)
    N = len(T["cell"])
    log(f"{N:,} members in {cache.name}")
    S = gl.cell_sums(T, np.ones(N, bool), log=log)
    used, S2 = gl.fold_halves(S, nm=T["nm"])
    groups = gl.groups_of(S2, rel["ms_grid_nmin"], rel["ms_grid_nmin_hot"], rel["ms_grid_hot_colour"])
    tm = gl.template_index(used, groups, T["cell"])
    ref = Table.read(ref_path)
    if len(groups) != len(ref):
        raise SystemExit(f"{ref_path.name} has {len(ref)} templates, the members merge into {len(groups)}: "
                         "not the reference grid of these members")
    n = np.array([S2["n"][g].sum() for g in groups])
    dc = np.abs(np.array([S2["bp_rp"][g].sum() for g in groups]) / n - np.asarray(ref["bp_rp"], float)).max()
    if dc > 1e-9 or not np.array_equal(n, np.asarray(ref["count"], float)):
        raise SystemExit(f"{ref_path.name}: template counts or labels differ from the members' merge (colour {dc:.2e})")
    F = np.asarray(ref["scatter_frac"], float) + np.asarray(ref["mean_cov_frac"], float)
    lev = 1.0 / np.asarray(ref["count"], float)[tm]
    chi2, amp, dE, _ = gl.member_chi2(T, tm, np.asarray(ref["mean_flux"], float), F, kappa=gl.KAPPA0, leverage=lev,
                                      log=log, threads=a.threads, logdet=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, chi2=chi2, a=amp, dE=dE, tmpl=tm, lev=lev)
    log(f"wrote {out}")
    c = T["bp_rp0"]
    print(f"chi2_58: median {c2d.median(58):.1f}, 1e-3 tail at {c2d.isf(1e-3, 58):.1f}")
    for lo, hi in zip(gl.BANDS[:-1], gl.BANDS[1:]):
        k = (c >= lo) & (c < hi)
        q = np.nanpercentile(chi2[k], [16, 50, 84, 99])
        print(f"colour [{lo:5.2f},{hi:5.2f}) n={k.sum():9,}: chi2 16/50/84/99% = {q.round(1)}; "
              f"> 98.3: {np.nanmean(chi2[k] > 98.3):.4f}")


if __name__ == "__main__":
    main()
