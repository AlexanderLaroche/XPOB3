"""
The Zenodo files as a user gets them (record B): xpob3_templates.h5 with xpob.templates.template_at, and
xpob3_global_cov.fits. Needs the deposit directory (download it, or a step-17 output):

    python tests/test_release_files.py ZENODO_DIR            # or XPOB_ZENODO_DIR=ZENODO_DIR

1. template_at(..., grid="xpob3_templates.h5") reads the deposited file in a fresh interpreter without torch.
2. With the repository's r34 grids present (grids/, as for the fit), the deposited templates are the fit's: the
   empirical rows equal the calibrated MS grid of the fit (labels, flux, fractional covariance F after the PSD
   projection) and template_at gives the same template, flux and covariance as template_at(release="r34",
   hot=True) at CMD points across the grid, at labels and between them. Skipped (with a message) without grids/.
3. xpob3_global_cov.fits: primary HDU and BAND0-2 are symmetric 60 x 60 fractional covariances on the XP pixels
   (WAVE: 392-982 nm, 10 nm); the pooled matrix's median per-pixel rms and its rms at 392 nm are Paper I's
   (App. B: 0.57% and 2.9%), from NSTARS held-out members (5% trimmed per band: 142,498).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def standalone(tpl):
    """template_at on the deposited file in a fresh interpreter: no torch, no repository data paths."""
    code = ("import sys, numpy as np; from xpob.templates import template_at; "
            f"t = template_at(-0.25, -1.0, grid={str(tpl)!r}); "
            "assert t['flux'].shape == (60,) and t['cov'].shape == (60, 60) and t['wavelength'][0] == 392; "
            "assert np.all(np.linalg.eigvalsh(t['cov']) > -1e-9 * np.abs(t['cov']).max()); "
            "assert 'torch' not in sys.modules, 'xpob.templates imported torch'; "
            "print('standalone template_at: index', t['index'], 'count', t['count'])")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONNOUSERSITE": "1"}
    r = subprocess.run([sys.executable, "-c", code], cwd="/", env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    print(r.stdout.strip())


def same_as_fit(tpl):
    from astropy.table import Table
    from xpob import io as xio
    from xpob.templates import template_at
    ms, hot = xio.product("ms_grid_cal", "r34"), xio.product("hot_grid", "r34")
    if not (ms.exists() and hot.exists()):
        print(f"skipped the fit-grid comparison: {ms} or {hot} missing (repository without grids/)")
        return
    t = Table.read(tpl, path="__astropy_table__")
    nemp = int(t.meta["NEMP"])
    f_ms, p_ms, F_ms = xio.load_ms_grid(ms)
    f_t, p_t, F_t = xio.load_ms_grid(tpl)
    assert nemp == len(f_ms) == int((~np.asarray(t["iacob"], bool)).sum()), (nemp, len(f_ms))
    assert np.array_equal(f_t[:nemp], f_ms) and np.array_equal(F_t[:nemp], F_ms)
    for k in ("bp_rp", "mg", "count"):
        assert np.array_equal(p_t[k][:nemp], p_ms[k]), k
    rng = np.random.default_rng(3)
    j = rng.choice(len(t), 40, replace=False)
    pts = list(zip(np.asarray(t["bp_rp"])[j], np.asarray(t["mg"])[j]))                  # at labels
    pts += list(zip(rng.uniform(-0.45, 0.3, 60), rng.uniform(-7.0, 2.5, 60)))          # anywhere in the CMD
    n_in = 0
    for c, m in pts:
        for method in ("cell", "linear"):
            a = template_at(c, m, grid=tpl, method=method)
            b = template_at(c, m, release="r34", hot=True, method=method)
            assert np.array_equal(np.atleast_1d(a["index"]), np.atleast_1d(b["index"])), (c, m, method)
            assert np.allclose(a["flux"], b["flux"], rtol=1e-12, atol=0) and \
                np.allclose(a["cov"], b["cov"], rtol=1e-10, atol=1e-30 * np.abs(b["cov"]).max()), (c, m, method)
        n_in += bool(a["inside"]) if method == "cell" else 0
    for jj in j[np.asarray(t["iacob"])[j] == 0][:10]:                                    # the fit's own templates
        r = template_at(t["bp_rp"][jj], t["mg"][jj], grid=tpl)
        if r["index"] < nemp:
            assert np.array_equal(r["flux"], f_ms[r["index"]])
    print(f"templates: {nemp:,} empirical rows = the fit grid {ms.name}; {len(t) - nemp} IACOB rows; template_at on the "
          f"deposited file = template_at(release='r34', hot=True) at {len(pts)} CMD points (cell and linear)")


def global_cov(path):
    from astropy.io import fits
    with fits.open(path) as h:
        assert [x.name for x in h] == ["PRIMARY", "BAND0", "BAND1", "BAND2", "WAVE"], [x.name for x in h]
        wave = np.asarray(h["WAVE"].data.field(0), float)
        assert np.array_equal(wave, np.arange(392, 992, 10)), wave
        for x in h[:4]:
            C = np.asarray(x.data, float)
            assert C.shape == (60, 60) and np.allclose(C, C.T, rtol=0, atol=1e-15), x.name
        for k in (1, 2, 3):
            assert h[k].header["C0LO"] < h[k].header["C0HI"]
        hd = h[0].header
        assert "fractional" in hd["CONTENT"] and hd["KAPPA0"] == 0.02
        C = np.asarray(h[0].data, float)
        rms = np.sqrt(np.clip(np.diag(C), 0, None))
        assert round(100 * np.median(rms), 2) == 0.57, np.median(rms)
        assert round(100 * rms[0], 1) == 2.9, rms[0]
        assert abs(hd["NSTARS"] * hd["TRIM"] - 142498) < 10, (hd["NSTARS"], hd["TRIM"])
    print(f"global covariance: 4 x (60 x 60) on 392-982 nm, median rms {100 * np.median(rms):.2f}%, "
          f"{100 * rms[0]:.1f}% at 392 nm, {hd['NSTARS']:,} members (trim {hd['TRIM']})")


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("XPOB_ZENODO_DIR", ""))
    tpl, gcov = d / "xpob3_templates.h5", d / "xpob3_global_cov.fits"
    if not tpl.exists():
        sys.exit(f"no {tpl}: pass the Zenodo directory (argument or XPOB_ZENODO_DIR)")
    standalone(tpl)
    same_as_fit(tpl)
    global_cov(gcov)
    print("release files test passed")


if __name__ == "__main__":
    main()
