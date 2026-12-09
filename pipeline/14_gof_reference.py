"""
Step 14: empirical goodness-of-fit reference from the held-out null (step 11).

The single-MS chi2 of step 11's half-B members (fitted with the half-A grid,
the production covariance model and fitter defaults) per (BP-RP)_0 x G cell,
for xpob.gof.empirical_p. xpob.select --gof-ref uses it for gof_p_emp and the
secure_<m> flags (the chi2_58 gof_p is kept as a column).

    python pipeline/14_gof_reference.py --release r31 [--seed 0]

Output: runs/<release>/holdout_s<seed>/gof_ref.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import gof                            # noqa: E402
from xpob import io as xio                      # noqa: E402
from xpob.holdout import map_colour_g, run_paths    # noqa: E402


def main():
    from astropy.table import Table
    from scipy.stats import chi2 as chi2d
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, choices=tuple(xio.RELEASES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="step 11's directory, if overridden")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    H = run_paths(a.release, a.seed, a.run_dir)

    src, out = H["null"], H["gof_ref"]
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    t = Table.read(src)
    sid = np.asarray(t["source_id"], np.int64)
    order = np.argsort(sid)
    sid = sid[order]
    x = np.asarray(t["ms_chi2"], float)[order]
    c0, _, g = map_colour_g(sid, a.release)
    ref = gof.build_reference(x, c0, g)
    gof.save_reference(ref, out, source=str(src), release=a.release, n_stars=len(sid))
    print(f"{len(sid):,} reference stars from {src.name} -> {out}")
    print(f"  chi2_58 p < 1e-3 among them: {np.mean(chi2d.sf(x, 58) < 1e-3):.3f}; "
          f"cells widened in G / colour: {np.mean(ref['g_hi'] - ref['g_lo'] > 1):.2f} / "
          f"{np.mean(ref['c_hi'] - ref['c_lo'] > 1):.2f}; "
          f"min cell n {ref['n'].min():,}")
    p = gof.empirical_p(x, np.full(len(x), gof.NPAR_MS), c0, g, ref)
    print(f"  self-check: p_emp < 1e-3 for {np.mean(p < 1e-3):.4f} (expect ~1e-3)")


if __name__ == "__main__":
    main()
